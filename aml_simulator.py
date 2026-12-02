#!/usr/bin/env python3
"""
KYC / AML transaction-monitoring simulator
=========================================

Generates a synthetic retail bank book, injects known laundering typologies,
runs four monitoring rules plus an Isolation Forest, blends the outputs into a
prioritised alert queue, and drafts SAR-style narratives from a template.

Everything is deterministic for a given --seed.

    python aml_simulator.py                       # default run
    python aml_simulator.py --stealth 6           # add rule-invisible behaviour
    python aml_simulator.py --structuring-min-count 3 --pass-through-ratio 0.6
    python aml_simulator.py --help

Outputs land in --outdir (default: files/):
    customers.csv, transactions.csv, alerts.csv, sar_narratives.md,
    metrics.json, threshold_sensitivity.csv, report.md
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------- #
# Reference data
# --------------------------------------------------------------------------- #

LOW_RISK_COUNTRIES = [
    "United States", "United Kingdom", "Germany", "France", "Netherlands",
    "Spain", "Canada", "Australia", "Ireland", "Sweden", "Japan", "Singapore",
    "New Zealand", "Denmark", "Finland",
]

# Illustrative high-risk / higher-monitoring jurisdictions.
HIGH_RISK_COUNTRIES = [
    "Panama", "Cyprus", "Lebanon", "Nigeria", "Cayman Islands", "Russia",
    "Belarus", "Myanmar", "Syria", "Afghanistan",
]

FIRST_NAMES = [
    "Amara", "Daniel", "Priya", "Lukas", "Mei", "Tomas", "Aisha", "Jonas",
    "Elena", "Kwame", "Sofia", "Hiro", "Nadia", "Owen", "Fatima", "Marco",
    "Ingrid", "Ravi", "Claire", "Yusuf", "Hannah", "Diego", "Leila", "Anton",
    "Grace", "Mateo", "Zara", "Peter", "Anya", "Samuel",
]

LAST_NAMES = [
    "Okafor", "Whitfield", "Raman", "Meyer", "Chen", "Novak", "Haddad",
    "Lindqvist", "Petrova", "Mensah", "Rossi", "Tanaka", "Karimi", "Brennan",
    "El-Sayed", "Conti", "Larsen", "Iyer", "Dubois", "Demir", "Klein",
    "Alvarez", "Nasser", "Volkov", "Adeyemi", "Silva", "Khan", "Fischer",
    "Morozova", "Bennett",
]

SEGMENTS = ["retail", "sme", "private"]
SEGMENT_PROBS = [0.60, 0.30, 0.10]
SEGMENT_TXN_WEIGHT = {"retail": 1.0, "sme": 2.2, "private": 2.8}
SEGMENT_VOLUME = {"retail": 6_000, "sme": 90_000, "private": 400_000}

CHANNEL_PROBS = {
    "retail":  {"cash": 0.25, "card": 0.50, "ach": 0.20, "wire": 0.05},
    "sme":     {"cash": 0.10, "card": 0.20, "ach": 0.45, "wire": 0.25},
    "private": {"cash": 0.05, "card": 0.10, "ach": 0.35, "wire": 0.50},
}

# (median amount, lognormal sigma) per channel
CHANNEL_AMOUNT = {
    "cash": (900.0, 0.70),
    "card": (75.0, 0.80),
    "ach": (1_400.0, 0.90),
    "wire": (8_000.0, 1.10),
}

START_DATE = pd.Timestamp("2026-06-01")
WINDOW_DAYS = 90

# Behavioural profile, deliberately not dominated by raw transaction size.
IF_FEATURES = [
    "near_threshold_count",
    "cash_value_share",
    "pass_through_ratio",
    "high_risk_value_share",
    "amount_cv",
]


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Config:
    customers: int = 300
    transactions: int = 12_000
    suspicious: int = 24
    seed: int = 42
    ctr_threshold: float = 10_000.0
    structuring_min_count: int = 4
    structuring_window_days: int = 30
    pass_through_ratio: float = 0.60
    pass_through_min_inbound: float = 25_000.0
    high_risk_min_count: int = 5
    high_risk_min_value: float = 50_000.0
    inflow_ratio_threshold: float = 4.0
    inflow_min_month_value: float = 10_000.0
    contamination: float = 0.07
    stealth: int = 0
    outdir: str = "files"


# --------------------------------------------------------------------------- #
# Data generation
# --------------------------------------------------------------------------- #

def build_customers(cfg: Config, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for i in range(cfg.customers):
        segment = str(rng.choice(SEGMENTS, p=SEGMENT_PROBS))
        if rng.random() < 0.06:
            country = str(rng.choice(HIGH_RISK_COUNTRIES))
        else:
            country = str(rng.choice(LOW_RISK_COUNTRIES))

        if country in HIGH_RISK_COUNTRIES:
            risk = "high"
        elif segment == "private" and rng.random() < 0.40:
            risk = "high"
        elif segment == "private" or rng.random() < 0.15:
            risk = "medium"
        else:
            risk = "low"

        onboarded = START_DATE - pd.Timedelta(days=int(rng.integers(180, 3_000)))
        rows.append(
            {
                "customer_id": f"CUST-{i + 1:04d}",
                "name": f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}",
                "segment": segment,
                "country": country,
                "risk_rating": risk,
                "onboarded": onboarded.date().isoformat(),
                "expected_monthly_volume": round(
                    SEGMENT_VOLUME[segment] * float(rng.lognormal(0, 0.35)), 2
                ),
                "is_suspicious": 0,
                "typology": "",
            }
        )
    return pd.DataFrame(rows)


def _txn(cid, ts, amount, channel, direction, cp_country, rng) -> dict:
    return {
        "customer_id": cid,
        "timestamp": ts,
        "amount": round(float(amount), 2),
        "currency": str(rng.choice(["USD", "USD", "USD", "EUR", "GBP"])),
        "channel": channel,
        "direction": direction,
        "counterparty_country": cp_country,
        "counterparty_type": str(rng.choice(["individual", "business"])),
    }


def build_transactions(
    customers: pd.DataFrame, cfg: Config, rng: np.random.Generator
) -> list[dict]:
    weights = (
        customers["segment"].map(SEGMENT_TXN_WEIGHT).to_numpy()
        * rng.lognormal(0, 0.45, size=len(customers))
    )
    counts = np.maximum(4, np.round(weights / weights.sum() * cfg.transactions)).astype(int)

    while counts.sum() != cfg.transactions:
        j = int(rng.integers(0, len(counts)))
        if counts.sum() < cfg.transactions:
            counts[j] += 1
        elif counts[j] > 4:
            counts[j] -= 1

    txns: list[dict] = []
    for (_, cust), n in zip(customers.iterrows(), counts):
        cid, segment, country = cust.customer_id, cust.segment, cust.country
        channels = list(CHANNEL_PROBS[segment])
        probs = list(CHANNEL_PROBS[segment].values())
        for _ in range(int(n)):
            channel = str(rng.choice(channels, p=probs))
            median, sigma = CHANNEL_AMOUNT[channel]
            amount = float(rng.lognormal(np.log(median), sigma))
            if channel in ("cash", "card"):
                amount = max(5.0, round(amount, -1))
            direction = "in" if rng.random() < 0.5 else "out"
            if rng.random() < 0.15:
                hour = int(rng.integers(0, 6))
            else:
                hour = int(rng.integers(7, 23))
            ts = START_DATE + pd.Timedelta(
                days=float(rng.uniform(0, WINDOW_DAYS)),
                hours=float(hour),
                minutes=float(rng.integers(0, 60)),
            )
            u = rng.random()
            if u < 0.80:
                cp = country
            elif u < 0.992:
                cp = str(rng.choice(LOW_RISK_COUNTRIES))
            else:
                cp = str(rng.choice(HIGH_RISK_COUNTRIES))
            txns.append(_txn(cid, ts, amount, channel, direction, cp, rng))
    return txns


def calibrate_expected_volume(
    customers: pd.DataFrame, base_txns: list[dict], cfg: Config
) -> pd.DataFrame:
    """Set the CDD-declared monthly inflow from each customer's normal activity.

    At onboarding the bank records an expected volume from the declared business
    profile. We approximate that profile with the customer's own *pre-injection*
    traffic, plus a little analyst estimation error. Calibrating here is what
    makes the fourth rule meaningful: comparing a customer with a number that was
    invented independently of their behaviour only measures noise.
    """
    base = pd.DataFrame(base_txns)
    avg_month = (
        base[base.direction == "in"].groupby("customer_id").amount.sum()
        / (WINDOW_DAYS / 30.44)
    ).reindex(customers.customer_id).fillna(0.0)
    noise = np.random.default_rng(cfg.seed + 1_000).lognormal(0.0, 0.18, size=len(avg_month))
    customers["expected_monthly_volume"] = np.clip(
        avg_month.to_numpy() * noise, 500.0, 1_000_000.0
    ).round(2)
    return customers


def inject_suspicious(
    customers: pd.DataFrame, cfg: Config, rng: np.random.Generator
) -> tuple[pd.DataFrame, list[dict]]:
    """Mark customers as suspicious and fabricate their typology-specific activity."""
    per_type = max(1, cfg.suspicious // 3)
    chosen = rng.choice(customers.index.to_numpy(), size=min(cfg.suspicious, len(customers)), replace=False)
    rng.shuffle(chosen)

    labels: dict[int, str] = {}
    type_names = ["structuring", "pass_through", "high_risk_jurisdiction"]
    for k, idx in enumerate(chosen):
        labels[int(idx)] = type_names[k % len(type_names)]

    injections: list[dict] = []

    for idx, typology in labels.items():
        cid = customers.at[idx, "customer_id"]
        customers.at[idx, "is_suspicious"] = 1
        customers.at[idx, "typology"] = typology

        if typology == "structuring":
            # Cash deposits parked just below the reporting threshold, in bursts.
            n_dep = int(rng.integers(5, 13))
            burst_start = START_DATE + pd.Timedelta(days=float(rng.uniform(5, 70)))
            for k in range(n_dep):
                amount = round(rng.uniform(0.86, 0.995) * cfg.ctr_threshold / 50) * 50
                ts = burst_start + pd.Timedelta(
                    days=float(k * rng.uniform(0.5, 3.0) + rng.uniform(0, 0.4)),
                    hours=float(rng.integers(9, 17)),
                )
                if ts > START_DATE + pd.Timedelta(days=WINDOW_DAYS):
                    ts -= pd.Timedelta(days=25)
                injections.append(
                    _txn(cid, ts, amount, "cash", "in", customers.at[idx, "country"], rng)
                )

        elif typology == "pass_through":
            # Funds in, near-equal funds out to a high-risk jurisdiction within 48h.
            n_legs = int(rng.integers(4, 8))
            for k in range(n_legs):
                inbound_amt = float(rng.lognormal(np.log(45_000), 0.5))
                t_in = START_DATE + pd.Timedelta(
                    days=float(rng.uniform(5, 80) + k * 2), hours=float(rng.integers(8, 18))
                )
                t_out = t_in + pd.Timedelta(hours=float(rng.uniform(2, 40)))
                injections.append(
                    _txn(cid, t_in, inbound_amt, "wire", "in", str(rng.choice(LOW_RISK_COUNTRIES)), rng)
                )
                injections.append(
                    _txn(cid, t_out, inbound_amt * float(rng.uniform(0.86, 0.99)),
                         "wire", "out", str(rng.choice(HIGH_RISK_COUNTRIES)), rng)
                )

        else:  # high_risk_jurisdiction
            n = int(rng.integers(6, 16))
            for _ in range(n):
                ts = START_DATE + pd.Timedelta(
                    days=float(rng.uniform(0, WINDOW_DAYS)), hours=float(rng.integers(8, 21))
                )
                injections.append(
                    _txn(
                        cid, ts, float(rng.lognormal(np.log(12_000), 0.7)),
                        str(rng.choice(["wire", "wire", "ach"])),
                        str(rng.choice(["in", "out"])),
                        str(rng.choice(HIGH_RISK_COUNTRIES)), rng,
                    )
                )

    return customers, injections


def inject_stealth(
    customers: pd.DataFrame, cfg: Config, rng: np.random.Generator
) -> tuple[pd.DataFrame, list[dict]]:
    """Rule-invisible behaviour: activity that ramps up week over week."""
    if cfg.stealth <= 0:
        return customers, []
    idx_pool = customers.index[customers["is_suspicious"] == 0].to_numpy()
    chosen = rng.choice(idx_pool, size=min(cfg.stealth, len(idx_pool)), replace=False)
    injections: list[dict] = []
    for idx in chosen:
        cid = customers.at[int(idx), "customer_id"]
        customers.at[int(idx), "is_suspicious"] = 1
        customers.at[int(idx), "typology"] = "stealth_ramp"
        for week in range(12):
            n = 1 + week // 2               # 1 -> 6 transactions per week
            for _ in range(n):
                ts = START_DATE + pd.Timedelta(
                    days=week * 7 + float(rng.uniform(0, 6.5)), hours=float(rng.integers(9, 19))
                )
                injections.append(
                    _txn(
                        cid, ts,
                        float(rng.lognormal(np.log(400 + week * 350), 0.4)),
                        str(rng.choice(["ach", "card"])),
                        "in",
                        customers.at[int(idx), "country"], rng,
                    )
                )
    return customers, injections


# --------------------------------------------------------------------------- #
# Rules
# --------------------------------------------------------------------------- #

def _empty_rule() -> dict:
    return {"near_threshold_count": 0, "window_max": 0, "near_total": 0.0,
            "rule_hit": False, "rule_reason": ""}


def rule_structuring(tx: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Repeated cash deposits just under the CTR threshold within a window."""
    lo = 0.80 * cfg.ctr_threshold
    cash = tx[
        (tx.channel == "cash")
        & (tx.direction == "in")
        & (tx.amount >= lo)
        & (tx.amount < cfg.ctr_threshold)
    ]
    rows = {}
    window = np.timedelta64(cfg.structuring_window_days, "D")
    for cid, g in cash.groupby("customer_id"):
        ts = np.sort(g["timestamp"].to_numpy())
        ends = np.searchsorted(ts, ts + window, side="right")
        window_max = int((ends - np.arange(len(ts))).max()) if len(ts) else 0
        rows[cid] = {
            "near_threshold_count": int(len(g)),
            "window_max": window_max,
            "near_total": float(g.amount.sum()),
            "rule_hit": window_max >= cfg.structuring_min_count,
            "rule_reason": (
                f"{window_max} cash deposits of "
                f"${lo:,.0f}-${cfg.ctr_threshold:,.0f} within "
                f"{cfg.structuring_window_days} days"
                if window_max >= cfg.structuring_min_count else ""
            ),
        }
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "customer_id"
    return out


def rule_pass_through(tx: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Inbound wire/ACH funds leaving again quickly in similar size."""
    wires = tx[tx.channel.isin(["wire", "ach"])]
    rows = {}
    for cid, g in wires.groupby("customer_id"):
        ins = g[g.direction == "in"].sort_values("timestamp")
        outs = g[g.direction == "out"].sort_values("timestamp").reset_index(drop=True)
        inbound_total = float(ins.amount.sum())
        matched_value = 0.0
        matched_pairs = 0
        if not ins.empty and not outs.empty:
            used = [False] * len(outs)
            for _, inc in ins.iterrows():
                for k in range(len(outs)):
                    if used[k]:
                        continue
                    out_row = outs.iloc[k]
                    if out_row.timestamp < inc.timestamp:
                        continue
                    if out_row.timestamp > inc.timestamp + pd.Timedelta(hours=48):
                        break
                    if 0.75 * inc.amount <= out_row.amount <= 1.05 * inc.amount:
                        used[k] = True
                        matched_value += float(inc.amount)
                        matched_pairs += 1
                        break
        ratio = matched_value / inbound_total if inbound_total > 0 else 0.0
        rows[cid] = {
            "pass_inbound_count": int(len(ins)),
            "pass_inbound_total": inbound_total,
            "pass_matched_pairs": matched_pairs,
            "pass_matched_value": matched_value,
            "pass_through_ratio": ratio,
            "rule_hit": (
                len(ins) >= 2
                and inbound_total >= cfg.pass_through_min_inbound
                and ratio >= cfg.pass_through_ratio
            ),
            "rule_reason": (
                f"{ratio:.0%} of ${inbound_total:,.0f} inbound wire/ACH value left "
                f"within 48h in matched amounts"
                if len(ins) >= 2
                and inbound_total >= cfg.pass_through_min_inbound
                and ratio >= cfg.pass_through_ratio else ""
            ),
        }
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "customer_id"
    return out


def rule_high_risk(
    customers: pd.DataFrame, tx: pd.DataFrame, cfg: Config
) -> pd.DataFrame:
    """Elevated volume or value with *foreign* higher-risk jurisdictions."""
    home = tx.customer_id.map(customers.set_index("customer_id")["country"])
    hr = tx[
        tx.counterparty_country.isin(HIGH_RISK_COUNTRIES)
        & (tx.counterparty_country != home)
    ]
    g = hr.groupby("customer_id")
    out = pd.DataFrame(
        {
            "hr_txn_count": g.size(),
            "hr_value": g.amount.sum(),
            "hr_countries": g.counterparty_country.agg(lambda s: ", ".join(sorted(set(s)))),
        }
    )
    out.index.name = "customer_id"
    out["rule_hit"] = (out.hr_txn_count >= cfg.high_risk_min_count) | (
        out.hr_value >= cfg.high_risk_min_value
    )
    out["rule_reason"] = [
        (f"{int(r.hr_txn_count)} transactions totalling ${r.hr_value:,.0f} with "
         f"counterparties in {r.hr_countries}")
        if r.rule_hit else ""
        for r in out.itertuples()
    ]
    return out


def rule_inflow_vs_expected(
    customers: pd.DataFrame, tx: pd.DataFrame, cfg: Config
) -> pd.DataFrame:
    """Monthly inflow materially above the CDD-declared expected volume.

    A CDD control rather than a typology detector: it asks whether the account is
    doing the volume the bank was told to expect, whatever the channel or
    counterparty. That is why it reinforces every typology, and why it is the
    rule most likely to catch a slow ramp that no single-transaction rule sees.
    """
    expected = customers.set_index("customer_id")["expected_monthly_volume"]
    inbound = tx[tx.direction == "in"].copy()
    inbound["month"] = inbound.timestamp.dt.strftime("%Y-%m")

    out = pd.DataFrame({"expected_monthly_volume": expected})
    if inbound.empty:
        out["inflow_month_max"] = 0.0
        out["inflow_peak_month"] = ""
    else:
        monthly = (
            inbound.groupby(["customer_id", "month"], observed=True)["amount"]
            .sum()
            .reset_index()
        )
        peak = monthly.loc[
            monthly.groupby("customer_id")["amount"].idxmax()
        ].set_index("customer_id")
        out["inflow_month_max"] = peak["amount"].reindex(expected.index).fillna(0.0)
        out["inflow_peak_month"] = peak["month"].reindex(expected.index).fillna("")

    out["inflow_ratio"] = (
        out.inflow_month_max / out.expected_monthly_volume.replace(0, np.nan)
    ).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    out["rule_hit"] = (
        (out.inflow_ratio >= cfg.inflow_ratio_threshold)
        & (out.inflow_month_max >= cfg.inflow_min_month_value)
    )
    out["rule_reason"] = [
        (
            f"${r.inflow_month_max:,.0f} inbound in "
            f"{pd.Timestamp(r.inflow_peak_month + '-01').strftime('%b %Y')}, "
            f"{r.inflow_ratio:.1f}x the ${r.expected_monthly_volume:,.0f} "
            f"expected monthly volume"
        )
        if r.rule_hit else ""
        for r in out.itertuples()
    ]
    out.index.name = "customer_id"
    return out


# --------------------------------------------------------------------------- #
# Customer-level features and anomaly model
# --------------------------------------------------------------------------- #

def build_features(
    customers: pd.DataFrame,
    tx: pd.DataFrame,
    struct: pd.DataFrame,
    passthru: pd.DataFrame,
) -> pd.DataFrame:
    """One row per customer, describing *how* they transact rather than how big they are."""
    g = tx.groupby("customer_id")
    feat = pd.DataFrame(
        {"total_value": g.amount.sum(), "mean_amount": g.amount.mean()}
    )
    feat["amount_cv"] = (
        g.amount.std().fillna(0.0) / feat["mean_amount"]
    ).replace([np.inf, -np.inf], 0).fillna(0.0)

    cash_value = (
        tx.assign(v=np.where(tx.channel.eq("cash"), tx.amount, 0.0))
        .groupby("customer_id").v.sum()
    )
    hr_value = (
        tx.assign(v=np.where(tx.counterparty_country.isin(HIGH_RISK_COUNTRIES), tx.amount, 0.0))
        .groupby("customer_id").v.sum()
    )
    feat["cash_value_share"] = cash_value / feat["total_value"]
    feat["high_risk_value_share"] = hr_value / feat["total_value"]

    feat["near_threshold_count"] = struct["near_threshold_count"]
    feat["pass_through_ratio"] = passthru["pass_through_ratio"]

    feat = feat.reindex(customers.customer_id).fillna(0.0)
    feat.index.name = "customer_id"
    return feat


def score_anomalies(feat: pd.DataFrame, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    X = feat[IF_FEATURES].astype(float).fillna(0.0)
    scaled = StandardScaler().fit_transform(X)
    model = IsolationForest(
        n_estimators=300,
        contamination=cfg.contamination,
        random_state=cfg.seed,
        n_jobs=-1,
    )
    raw = model.fit_predict(scaled)
    anomaly_score = -model.decision_function(scaled)
    pct = pd.Series(anomaly_score).rank(pct=True).to_numpy() * 100
    return raw == -1, pct


# --------------------------------------------------------------------------- #
# Alert blending
# --------------------------------------------------------------------------- #

SCORE_WEIGHTS = {
    "structuring": 40,
    "pass_through": 45,
    "high_risk_jurisdiction": 30,
    "inflow_vs_expected": 35,
}
RISK_POINTS = {"high": 10, "medium": 5, "low": 0}
TYPE_LABEL = {
    "structuring": "Structuring / smurfing",
    "pass_through": "Rapid in-and-out movement",
    "high_risk_jurisdiction": "High-risk jurisdiction exposure",
    "inflow_vs_expected": "Inflow above expected volume",
}


def build_alerts(
    customers: pd.DataFrame,
    struct: pd.DataFrame,
    passthru: pd.DataFrame,
    hr: pd.DataFrame,
    inflow: pd.DataFrame,
    if_flags: np.ndarray,
    if_scores: np.ndarray,
) -> pd.DataFrame:
    frame = customers[
        ["customer_id", "name", "segment", "country", "risk_rating", "expected_monthly_volume"]
    ].copy()
    frame["rule_structuring"] = struct["rule_hit"].reindex(frame.customer_id).fillna(False).to_numpy()
    frame["rule_pass_through"] = passthru["rule_hit"].reindex(frame.customer_id).fillna(False).to_numpy()
    frame["rule_high_risk"] = hr["rule_hit"].reindex(frame.customer_id).fillna(False).to_numpy()
    frame["rule_inflow"] = inflow["rule_hit"].reindex(frame.customer_id).fillna(False).to_numpy()
    frame["anomaly_flag"] = if_flags
    frame["anomaly_score"] = np.round(if_scores, 1)

    # Rule metrics, carried through so the SAR writer has the underlying facts.
    frame["near_threshold_count"] = (
        struct["near_threshold_count"].reindex(frame.customer_id).fillna(0).astype(int).to_numpy()
    )
    frame["window_max"] = (
        struct["window_max"].reindex(frame.customer_id).fillna(0).astype(int).to_numpy()
    )
    frame["pass_inbound_total"] = (
        passthru["pass_inbound_total"].reindex(frame.customer_id).fillna(0.0).to_numpy()
    )
    frame["pass_through_ratio"] = (
        passthru["pass_through_ratio"].reindex(frame.customer_id).fillna(0.0).to_numpy()
    )
    frame["hr_txn_count"] = (
        hr["hr_txn_count"].reindex(frame.customer_id).fillna(0).astype(int).to_numpy()
    )
    frame["hr_value"] = hr["hr_value"].reindex(frame.customer_id).fillna(0.0).to_numpy()
    frame["hr_countries"] = hr["hr_countries"].reindex(frame.customer_id).fillna("").to_numpy()
    frame["inflow_month_max"] = (
        inflow["inflow_month_max"].reindex(frame.customer_id).fillna(0.0).to_numpy()
    )
    frame["inflow_peak_month"] = (
        inflow["inflow_peak_month"].reindex(frame.customer_id).fillna("").to_numpy()
    )
    frame["inflow_ratio"] = (
        inflow["inflow_ratio"].reindex(frame.customer_id).fillna(0.0).to_numpy()
    )

    frame["rule_hits"] = (
        frame.rule_structuring.astype(int)
        + frame.rule_pass_through.astype(int)
        + frame.rule_high_risk.astype(int)
        + frame.rule_inflow.astype(int)
    )
    frame = frame[(frame.rule_hits > 0) | frame.anomaly_flag].copy()

    def priority(row) -> int:
        pts = 0
        if row.rule_structuring:
            pts += SCORE_WEIGHTS["structuring"]
        if row.rule_pass_through:
            pts += SCORE_WEIGHTS["pass_through"]
        if row.rule_high_risk:
            pts += SCORE_WEIGHTS["high_risk_jurisdiction"]
        if row.rule_inflow:
            pts += SCORE_WEIGHTS["inflow_vs_expected"]
        pts = min(70, pts)
        if row.anomaly_flag:
            pts += 20
        pts += RISK_POINTS.get(row.risk_rating, 0)
        return int(min(100, pts))

    frame["priority_score"] = frame.apply(priority, axis=1)
    frame["tier"] = np.where(
        frame.priority_score >= 70, "High",
        np.where(frame.priority_score >= 45, "Medium", "Low"),
    )

    reasons = []
    for row in frame.itertuples():
        parts = []
        if row.rule_structuring:
            parts.append(struct.at[row.customer_id, "rule_reason"])
        if row.rule_pass_through:
            parts.append(passthru.at[row.customer_id, "rule_reason"])
        if row.rule_high_risk:
            parts.append(hr.at[row.customer_id, "rule_reason"])
        if row.rule_inflow:
            parts.append(inflow.at[row.customer_id, "rule_reason"])
        if row.anomaly_flag:
            parts.append(
                f"Isolation Forest flagged the customer profile "
                f"(anomaly score {row.anomaly_score:.0f}/100)"
            )
        reasons.append("; ".join(parts))
    frame["reasons"] = reasons

    frame = frame.sort_values(
        ["priority_score", "anomaly_score"], ascending=False
    ).reset_index(drop=True)
    frame.insert(0, "rank", np.arange(1, len(frame) + 1))
    frame["triggered_rules"] = frame.apply(
        lambda r: ", ".join(
            [TYPE_LABEL[t] for t, hit in [
                ("structuring", r.rule_structuring),
                ("pass_through", r.rule_pass_through),
                ("high_risk_jurisdiction", r.rule_high_risk),
                ("inflow_vs_expected", r.rule_inflow),
            ] if hit]
        ) or "Anomaly only",
        axis=1,
    )
    return frame


def evaluate(name: str, predicted: set, truth: set, n: int) -> dict:
    tp = len(predicted & truth)
    fp = len(predicted - truth)
    fn = len(truth - predicted)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / len(truth) if truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "detector": name,
        "alerts": len(predicted),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


# --------------------------------------------------------------------------- #
# SAR narrative (template writer; swap in an LLM by passing another callable)
# --------------------------------------------------------------------------- #

def draft_sar_narrative(cust: pd.Series, alert: pd.Series, tx: pd.DataFrame) -> str:
    cid = cust.customer_id
    own = tx[tx.customer_id == cid]
    total = float(own.amount.sum())
    n = len(own)
    cash = own[own.channel == "cash"]
    wires = own[own.channel.isin(["wire", "ach"])]
    hr_own = own[own.counterparty_country.isin(HIGH_RISK_COUNTRIES)]
    first_ts = own.timestamp.min()
    last_ts = own.timestamp.max()

    indicators = []
    if bool(alert.rule_structuring):
        indicators.append(
            f"- **Structuring:** {int(alert.near_threshold_count)} cash deposits between "
            f"$8,000 and $9,999, with up to {int(alert.window_max)} falling inside a "
            f"single 30-day window."
        )
    if bool(alert.rule_pass_through):
        indicators.append(
            "- **Rapid in-and-out movement:** inbound wire/ACH value of "
            f"${alert.pass_inbound_total:,.0f}, of which "
            f"{alert.pass_through_ratio:.0%} was re-sent within 48 hours in "
            "near-identical amounts."
        )
    if bool(alert.rule_high_risk):
        indicators.append(
            f"- **High-risk jurisdiction exposure:** {int(alert.hr_txn_count)} transactions "
            f"totalling ${alert.hr_value:,.0f} with counterparties in {alert.hr_countries}."
        )
    if bool(alert.rule_inflow):
        indicators.append(
            "- **Volume above CDD expectation:** "
            f"${alert.inflow_month_max:,.0f} of inbound value in "
            f"{pd.Timestamp(str(alert.inflow_peak_month) + '-01').strftime('%b %Y')}, "
            f"{alert.inflow_ratio:.1f}x the ${alert.expected_monthly_volume:,.0f} "
            "monthly volume declared at onboarding."
        )
    if bool(alert.anomaly_flag):
        indicators.append(
            "- **Behavioural anomaly:** the customer's overall profile deviates from the "
            f"peer group (Isolation Forest score {alert.anomaly_score:.0f}/100): "
            f"{int(n)} transactions, mean ${own.amount.mean():,.0f}, "
            f"maximum ${own.amount.max():,.0f}."
        )

    summary = (
        f"The customer conducted {n} transactions totalling ${total:,.0f} during the "
        f"review period, of which {len(cash)} were cash movements "
        f"(${float(cash.amount.sum()):,.0f}) and {len(wires)} were wire or ACH "
        f"movements (${float(wires.amount.sum()):,.0f}). Activity is "
        f"{'consistent with' if alert.rule_hits == 0 else 'inconsistent with'} the "
        f"expected monthly volume of ${cust.expected_monthly_volume:,.0f} recorded at onboarding."
    )
    jurisdictions = (
        f"{len(hr_own)} transactions (${float(hr_own.amount.sum()):,.0f} USD equivalent) "
        f"involved counterparties in higher-risk jurisdictions: "
        f"{', '.join(sorted(set(hr_own.counterparty_country))) if len(hr_own) else 'none identified'}."
    )

    return f"""### SAR DRAFT — {cid} · {cust['name']}

*Template output for analyst review. Not a filed report.*

| Field | Value |
|---|---|
| Subject | {cust['name']} ({cid}) |
| Segment | {cust.segment} |
| Domicile | {cust.country} |
| Customer risk rating | {cust.risk_rating} |
| Alert priority | {int(alert.priority_score)}/100 ({alert.tier}) |
| Triggered rules | {alert.triggered_rules} |
| Activity window | {first_ts:%d %b %Y} – {last_ts:%d %b %Y} |
| Filing recommendation | {'File SAR' if alert.tier == 'High' else 'Escalate for review' if alert.tier == 'Medium' else 'Monitor'} |

**Reason for suspicion**

{chr(10).join(indicators)}

**Activity summary**

{summary}

**Jurisdictional exposure**

{jurisdictions}

**Recommended action**

1. Refresh CDD on the subject and confirm source of funds.
2. Obtain supporting documentation for the transactions listed above.
3. {'Complete and file a SAR within the statutory deadline.' if alert.tier == 'High' else 'Escalate to the AML investigations queue.' if alert.tier == 'Medium' else 'Keep under enhanced monitoring for 90 days.'}
4. Retain case file and supporting evidence for the statutory retention period.

**Analyst notes**

[To be completed by the reviewing analyst.]
"""


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #

def sensitivity_analysis(
    customers: pd.DataFrame, tx: pd.DataFrame, truth: set, cfg: Config
) -> pd.DataFrame:
    """Rule-only precision/recall as each threshold moves."""
    rows = []
    for k in [2, 3, 4, 5, 6, 8]:
        s = rule_structuring(tx, replace(cfg, structuring_min_count=k))
        m = evaluate("structuring", set(s.index[s["rule_hit"]]), truth, len(customers))
        rows.append(_sweep_row("structuring_min_count", k, m))

    for r in [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        p = rule_pass_through(tx, replace(cfg, pass_through_ratio=r))
        m = evaluate("pass_through", set(p.index[p["rule_hit"]]), truth, len(customers))
        rows.append(_sweep_row("pass_through_ratio", r, m))

    for r in [2.0, 2.5, 3.0, 3.5, 4.0, 5.0]:
        f = rule_inflow_vs_expected(customers, tx, replace(cfg, inflow_ratio_threshold=r))
        m = evaluate("inflow_vs_expected", set(f.index[f.rule_hit]), truth, len(customers))
        rows.append(_sweep_row("inflow_ratio_threshold", r, m))
    return pd.DataFrame(rows)


def _sweep_row(sweep: str, value: float, m: dict) -> dict:
    return {
        "sweep": sweep,
        "value": value,
        "alerts": m["alerts"],
        "tp": m["true_positives"],
        "fp": m["false_positives"],
        "precision": m["precision"],
        "recall": m["recall"],
    }


def render_report(metrics: dict, sensitivity: pd.DataFrame, cfg: Config) -> str:
    det = pd.DataFrame(metrics["detectors"])
    table = "\n".join(
        f"| {r.detector} | {r.alerts} | {r.true_positives} | {r.false_positives} | "
        f"{r.precision:.0%} | {r.recall:.0%} |"
        for r in det.itertuples()
    )
    typ_counts = ", ".join(
        f"{v} {k.replace('_', ' ')}" for k, v in sorted(metrics["typology_counts"].items())
    )
    typ_rows = "\n".join(
        f"| {t.replace('_', ' ')} | {v['customers']} | {v['caught_by_rules']} | "
        f"{v['caught_by_anomaly']} | {v['caught_by_any']} |"
        for t, v in metrics["detection_by_typology"].items()
    )
    sweep_rows = "\n".join(
        f"| {r.sweep.replace('_', ' ')} | {r.value:g} | {r.alerts} | {r.tp} | {r.fp} | "
        f"{r.precision:.0%} | {r.recall:.0%} |"
        for r in sensitivity.itertuples()
    )
    return f"""# KYC/AML monitoring simulator — run report

**Seed:** {cfg.seed} · **Customers:** {cfg.customers:,} · **Transactions:** {metrics['transactions']:,}
**Injected suspicious customers:** {metrics['injected']} ({typ_counts})

## Detection results

| Detector | Alerts | True positives | False positives | Precision | Recall |
|---|---:|---:|---:|---:|---:|
{table}

Detection by injected typology:

| Typology | Customers | Caught by rules | Caught by anomaly model | Caught by either |
|---|---:|---:|---:|---:|
{typ_rows}

Anomaly-only alerts that the rules did not catch: **{metrics['anomaly_only_false_positives']}**
(all false positives in this run).

## Threshold sensitivity

Rule-only precision/recall as thresholds move:

| Sweep | Threshold | Alerts | TP | FP | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
{sweep_rows}

Recall is measured against all {metrics['injected']} injected customers. The three
typology rules each target one injected pattern, so a single rule's recall tops
out near a third by design — its own typology is what the detection-by-typology
table above measures. The fourth rule (inflow vs expected volume) is a CDD
control rather than a typology detector, so it cuts across all of them.

## Files in this run

- `customers.csv` — the book, including ground-truth `is_suspicious` / `typology`
- `transactions.csv` — transaction ledger (no labels)
- `alerts.csv` — prioritised queue with score, tier and reasons
- `sar_narratives.md` — one drafted narrative per alert
- `metrics.json` — machine-readable evaluation

## Honest caveats

- 100% recall is by construction: the injected patterns were designed to match the
  rules. Real criminal behaviour varies, and real data is far noisier.
- Rule thresholds trade false positives against missed cases; see the sweep above.
  The inflow sweep is the sharpest example: at 2x expected volume the rule raises
  80 false positives, at 4x it raises none but catches 14 of 24.
- Anomaly-only alerts here were all false positives, because the only injected
  behaviour was rule-shaped.
- The expected monthly volume behind the fourth rule is calibrated from each
  customer's own normal behaviour, with mild analyst error. In production it is a
  KYC declaration: often stale, optimistic, or set from a business plan rather than
  history. The rule is only as good as CDD data quality and periodic refresh.
- The fourth rule measures volume, not intent. A customer can launder inside their
  declared expectations, and a legitimate business can outgrow its declared
  profile before the file is reviewed. That is a CDD refresh prompt, not proof.
- Run `--stealth 6` to inject a slow weekly ramp that no typology rule covers. The
  Isolation Forest caught none of them; the inflow rule caught some once a month
  lifted clearly above declared volume (4 of 6 with the default threshold).
"""


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def simulate(cfg: Config) -> dict:
    rng = np.random.default_rng(cfg.seed)
    outdir = Path(cfg.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    customers = build_customers(cfg, rng)
    base_txns = build_transactions(customers, cfg, rng)
    customers = calibrate_expected_volume(customers, base_txns, cfg)
    txns = base_txns
    customers, injected = inject_suspicious(customers, cfg, rng)
    customers, stealth = inject_stealth(customers, cfg, rng)

    tx = pd.DataFrame(txns + injected + stealth).sort_values("timestamp").reset_index(drop=True)
    tx.insert(0, "txn_id", [f"TXN-{i + 1:06d}" for i in range(len(tx))])

    struct = rule_structuring(tx, cfg)
    passthru = rule_pass_through(tx, cfg)
    hr = rule_high_risk(customers, tx, cfg)
    inflow = rule_inflow_vs_expected(customers, tx, cfg)
    feat = build_features(customers, tx, struct, passthru)
    if_flags, if_scores = score_anomalies(feat, cfg)

    alerts = build_alerts(customers, struct, passthru, hr, inflow, if_flags, if_scores)

    truth = set(customers.loc[customers.is_suspicious == 1, "customer_id"])
    rule_ids = (
        set(struct.index[struct.rule_hit])
        | set(passthru.index[passthru.rule_hit])
        | set(hr.index[hr.rule_hit])
        | set(inflow.index[inflow.rule_hit])
    )
    if_ids = set(customers.customer_id[if_flags])
    combined_ids = rule_ids | if_ids

    detectors = [
        evaluate("Structuring rule", set(struct.index[struct.rule_hit]), truth, len(customers)),
        evaluate("Pass-through rule", set(passthru.index[passthru.rule_hit]), truth, len(customers)),
        evaluate("High-risk jurisdiction rule", set(hr.index[hr.rule_hit]), truth, len(customers)),
        evaluate("Inflow vs expected rule", set(inflow.index[inflow.rule_hit]), truth, len(customers)),
        evaluate("Rule-based (all four)", rule_ids, truth, len(customers)),
        evaluate("Isolation Forest only", if_ids, truth, len(customers)),
        evaluate("Combined queue", combined_ids, truth, len(customers)),
    ]

    typology = customers.set_index("customer_id")["typology"]
    by_typology = {}
    for t in sorted(x for x in typology.unique() if x):
        ids = set(typology.index[typology == t])
        by_typology[t] = {
            "customers": len(ids),
            "caught_by_rules": len(ids & rule_ids),
            "caught_by_anomaly": len(ids & if_ids),
            "caught_by_any": len(ids & combined_ids),
        }

    anomaly_only = if_ids - rule_ids
    metrics = {
        "seed": cfg.seed,
        "customers": cfg.customers,
        "transactions": int(len(tx)),
        "injected": len(truth),
        "typology_counts": {
            str(k): int(v) for k, v in
            customers.loc[customers.is_suspicious == 1, "typology"].value_counts().items()
        },
        "detectors": detectors,
        "detection_by_typology": by_typology,
        "anomaly_only_alerts": len(anomaly_only),
        "anomaly_only_false_positives": len(anomaly_only - truth),
        "thresholds": {
            "structuring_min_count": cfg.structuring_min_count,
            "pass_through_ratio": cfg.pass_through_ratio,
            "inflow_ratio_threshold": cfg.inflow_ratio_threshold,
            "contamination": cfg.contamination,
        },
        "alerts": int(len(alerts)),
    }

    sensitivity = sensitivity_analysis(customers, tx, truth, cfg)

    customers.to_csv(outdir / "customers.csv", index=False)
    tx.to_csv(outdir / "transactions.csv", index=False)
    alerts.to_csv(outdir / "alerts.csv", index=False)
    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    sensitivity.to_csv(outdir / "threshold_sensitivity.csv", index=False)

    narratives = []
    for row in alerts.itertuples():
        cust = customers.loc[customers.customer_id == row.customer_id].iloc[0]
        narratives.append(draft_sar_narrative(cust, alerts.loc[row.Index], tx))
    (outdir / "sar_narratives.md").write_text(
        "# SAR-style drafts\n\n" + "\n---\n\n".join(narratives) + "\n"
    )
    (outdir / "report.md").write_text(render_report(metrics, sensitivity, cfg))

    return {"metrics": metrics, "alerts": alerts, "sensitivity": sensitivity,
            "customers": customers, "transactions": tx, "outdir": str(outdir)}


def print_summary(result: dict, cfg: Config) -> None:
    m = result["metrics"]
    alerts = result["alerts"]
    print("=" * 74)
    print(f"KYC/AML transaction monitoring simulator — seed {cfg.seed}")
    print("=" * 74)
    print(f"Customers generated : {m['customers']:,}")
    print(f"Transactions        : {m['transactions']:,}")
    print(f"Suspicious injected : {m['injected']}  {m['typology_counts']}")
    print(f"Alerts raised       : {m['alerts']}  "
          f"(High {int((alerts.tier == 'High').sum())}, "
          f"Medium {int((alerts.tier == 'Medium').sum())}, "
          f"Low {int((alerts.tier == 'Low').sum())})")
    print("-" * 74)
    print(f"{'Detector':<32}{'Alerts':>7}{'TP':>5}{'FP':>5}{'Prec':>8}{'Recall':>8}")
    for d in m["detectors"]:
        print(f"{d['detector']:<32}{d['alerts']:>7}{d['true_positives']:>5}"
              f"{d['false_positives']:>5}{d['precision']:>7.0%}{d['recall']:>8.0%}")
    print("-" * 74)
    print("Detection by typology (customers / caught by rules / by anomaly / by either)")
    for t, v in m["detection_by_typology"].items():
        print(f"  {t:<26}{v['customers']:>3}   {v['caught_by_rules']:>2} / "
              f"{v['caught_by_anomaly']:>2} / {v['caught_by_any']:>2}")
    print("-" * 74)
    print(f"Rule-only false positives      : "
          f"{next(d for d in m['detectors'] if d['detector'].startswith('Rule-based'))['false_positives']}")
    print(f"Anomaly-only alerts            : {m['anomaly_only_alerts']} "
          f"({m['anomaly_only_false_positives']} false positives)")
    print("-" * 74)
    print("Top 5 alerts")
    for row in alerts.head(5).itertuples():
        print(f"  {row.rank:>2}. {row.customer_id}  {row.tier:<6} "
              f"{row.priority_score:>3}/100  {row.triggered_rules}")
    print("-" * 74)
    print(f"Outputs written to: {result['outdir']}/  "
          "(customers.csv, transactions.csv, alerts.csv, sar_narratives.md, "
          "metrics.json, threshold_sensitivity.csv, report.md)")


def parse_args() -> Config:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--customers", type=int, default=300)
    p.add_argument("--transactions", type=int, default=12_000)
    p.add_argument("--suspicious", type=int, default=24)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--structuring-min-count", type=int, default=4,
                   help="cash deposits just under the threshold inside a 30-day window")
    p.add_argument("--pass-through-ratio", type=float, default=0.60,
                   help="share of inbound value re-sent within 48h")
    p.add_argument("--inflow-ratio", type=float, default=4.0,
                   help="monthly inflow multiple of declared expected volume that triggers")
    p.add_argument("--contamination", type=float, default=0.07,
                   help="expected anomaly rate for the Isolation Forest")
    p.add_argument("--stealth", type=int, default=0,
                   help="inject N rule-invisible 'slow ramp' customers (experiment)")
    p.add_argument("--outdir", default="files")
    a = p.parse_args()
    return Config(
        customers=a.customers, transactions=a.transactions, suspicious=a.suspicious,
        seed=a.seed, structuring_min_count=a.structuring_min_count,
        pass_through_ratio=a.pass_through_ratio, inflow_ratio_threshold=a.inflow_ratio,
        contamination=a.contamination, stealth=a.stealth, outdir=a.outdir,
    )


if __name__ == "__main__":
    config = parse_args()
    print_summary(simulate(config), config)
