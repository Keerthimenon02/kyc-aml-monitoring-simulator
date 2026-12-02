"""Streamlit dashboard for the KYC/AML monitoring simulator.

Reads the latest run from files/ and gives an analyst a triage view: the ranked
alert queue, a customer drill-down with the drafted narrative, detector quality
and the threshold sensitivity sweep.

    python aml_simulator.py      # produce a run
    streamlit run dashboard.py   # explore it
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).resolve().parent / "files"
TIERS = ["High", "Medium", "Low"]


@st.cache_data(show_spinner=False)
def load_run():
    customers = pd.read_csv(DATA / "customers.csv")
    tx = pd.read_csv(DATA / "transactions.csv", parse_dates=["timestamp"])
    alerts = pd.read_csv(DATA / "alerts.csv")
    metrics = json.loads((DATA / "metrics.json").read_text())
    sensitivity = pd.read_csv(DATA / "threshold_sensitivity.csv")

    narratives: dict[str, str] = {}
    path = DATA / "sar_narratives.md"
    if path.exists():
        for chunk in path.read_text().split("\n---\n"):
            match = re.search(r"### SAR DRAFT — (CUST-\d+)", chunk)
            if match:
                narratives[match.group(1)] = chunk.strip()
    return customers, tx, alerts, metrics, sensitivity, narratives


st.set_page_config(page_title="AML alert triage", page_icon="🛡️", layout="wide")

try:
    customers, tx, alerts, metrics, sensitivity, narratives = load_run()
except FileNotFoundError:
    st.error(
        "No run found in `files/`. Generate one first:\n\n"
        "```\npython aml_simulator.py\n```"
    )
    st.stop()

detectors = pd.DataFrame(metrics["detectors"])
combined = detectors.loc[detectors.detector == "Combined queue"].iloc[0]

st.title("KYC/AML transaction monitoring — alert triage")
st.caption(
    "All customers, transactions and alerts below are **simulated**. "
    "Nothing here is real customer data, and the narratives are drafts for "
    f"review, not filed reports. Seed {metrics['seed']}."
)

head = st.columns(5)
head[0].metric("Customers", f"{metrics['customers']:,}")
head[1].metric("Transactions", f"{metrics['transactions']:,}")
head[2].metric("Alerts", metrics["alerts"])
head[3].metric("High priority", int((alerts.tier == "High").sum()))
head[4].metric(
    "Queue precision / recall",
    f"{combined.precision:.0%} / {combined.recall:.0%}",
)

with st.sidebar:
    st.header("Filters")
    tiers = st.multiselect("Priority tier", TIERS, default=TIERS)
    rule_labels = sorted(
        {label.strip() for row in alerts.triggered_rules for label in row.split(",")}
    )
    rules = st.multiselect("Triggered rule", rule_labels, default=rule_labels)
    min_score = st.slider("Minimum priority score", 0, 100, 0)
    text = st.text_input("Customer ID or name contains").strip().lower()

    st.divider()
    st.caption(
        "Thresholds in this run: "
        f"structuring ≥ {metrics['thresholds']['structuring_min_count']} deposits, "
        f"pass-through ≥ {metrics['thresholds']['pass_through_ratio']:.0%}, "
        f"inflow ≥ {metrics['thresholds']['inflow_ratio_threshold']:.1f}× expected."
    )

view = alerts[alerts.tier.isin(tiers) & (alerts.priority_score >= min_score)].copy()
if rules:
    keep = view.triggered_rules.apply(
        lambda s: any(label in [p.strip() for p in s.split(",")] for label in rules)
        or (s == "Anomaly only" and "Anomaly only" in rules)
    )
    view = view[keep]
if text:
    view = view[
        view.customer_id.str.lower().str.contains(text)
        | view.name.str.lower().str.contains(text)
    ]

queue_tab, detail_tab, quality_tab, threshold_tab = st.tabs(
    ["Alert queue", "Customer drill-down", "Detection quality", "Threshold sweep"]
)

with queue_tab:
    st.subheader(f"Ranked queue — {len(view)} of {len(alerts)} alerts")
    st.dataframe(
        view[
            [
                "rank",
                "customer_id",
                "name",
                "segment",
                "country",
                "risk_rating",
                "priority_score",
                "tier",
                "triggered_rules",
                "reasons",
            ]
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "rank": st.column_config.NumberColumn("#", width="small"),
            "customer_id": st.column_config.TextColumn("Customer", width="small"),
            "priority_score": st.column_config.ProgressColumn(
                "Priority", min_value=0, max_value=100, format="%d"
            ),
            "tier": st.column_config.TextColumn("Tier", width="small"),
            "triggered_rules": st.column_config.TextColumn("Rules triggered", width="medium"),
            "reasons": st.column_config.TextColumn("Why it fired", width="large"),
        },
    )
    st.download_button(
        "Download filtered queue (CSV)",
        view.to_csv(index=False).encode(),
        file_name="alert_queue.csv",
        mime="text/csv",
    )
    st.caption(
        "Priority score = rule weights (capped at 70) + 20 for an anomaly flag "
        "+ 10/5 for high/medium customer risk. High ≥ 70, Medium ≥ 45."
    )

with detail_tab:
    if view.empty:
        st.info("No alerts match the current filters.")
    else:
        cid = st.selectbox(
            "Alerted customer",
            view.customer_id.tolist(),
            format_func=lambda c: f"{c} — {view.loc[view.customer_id == c, 'name'].iloc[0]}",
        )
        alert = alerts.loc[alerts.customer_id == cid].iloc[0]
        own = tx[tx.customer_id == cid].sort_values("timestamp")

        kpi = st.columns(5)
        kpi[0].metric("Priority", f"{int(alert.priority_score)}/100", alert.tier)
        kpi[1].metric("Risk rating", alert.risk_rating.title())
        kpi[2].metric("Expected monthly volume", f"${alert.expected_monthly_volume:,.0f}")
        kpi[3].metric(
            "Peak month inflow",
            f"${alert.inflow_month_max:,.0f}",
            f"{alert.inflow_ratio:.1f}× expected",
        )
        kpi[4].metric("Transactions", len(own))

        st.markdown(f"**Triggered:** {alert.triggered_rules}")
        st.markdown(f"**Why it fired:** {alert.reasons}")

        monthly = (
            own.assign(month=own.timestamp.dt.strftime("%Y-%m"), signed=own.amount)
            .pivot_table(index="month", columns="direction", values="signed", aggfunc="sum")
            .reindex(columns=["in", "out"])
            .fillna(0.0)
        )
        monthly.columns = ["Inbound", "Outbound"]
        st.markdown("**Monthly flow (USD)**")
        st.bar_chart(monthly, height=260)

        st.markdown("**Activity this quarter**")
        st.dataframe(
            own[
                [
                    "timestamp",
                    "amount",
                    "currency",
                    "channel",
                    "direction",
                    "counterparty_country",
                    "counterparty_type",
                ]
            ],
            hide_index=True,
            width="stretch",
            height=260,
        )

        st.markdown("### Drafted narrative")
        narrative = narratives.get(cid)
        if narrative:
            st.markdown("\n".join(narrative.splitlines()[1:]).strip())
        else:
            st.info("No narrative was written for this customer in the current run.")

with quality_tab:
    st.subheader("Detector performance against the injected ground truth")
    st.dataframe(
        detectors,
        hide_index=True,
        width="stretch",
        column_config={
            "precision": st.column_config.NumberColumn("Precision", format="%.0f%%"),
            "recall": st.column_config.NumberColumn("Recall", format="%.0f%%"),
            "f1": st.column_config.NumberColumn("F1", format="%.2f"),
        },
    )
    st.caption(
        "Rule recall is measured across every injected typology, so a single "
        "typology rule tops out near a third. What matters for one rule is its own "
        "typology, in the table below."
    )

    typology = pd.DataFrame.from_dict(metrics["detection_by_typology"], orient="index")
    typology.index = [i.replace("_", " ") for i in typology.index]
    st.subheader("Detection by injected typology")
    st.dataframe(
        typology.rename(
            columns={
                "customers": "Customers",
                "caught_by_rules": "Caught by rules",
                "caught_by_anomaly": "Caught by anomaly model",
                "caught_by_any": "Caught by either",
            }
        ),
        width="stretch",
    )

    chart = detectors[detectors.detector != "Combined queue"].copy()
    chart["short"] = (
        chart.detector.str.replace(" rule", "", regex=False)
        .str.replace(" only", "", regex=False)
        .str.replace("Rule-based (all four)", "Rules (all four)", regex=False)
    )
    st.subheader("True vs false positives")
    st.bar_chart(
        chart.set_index("short")[["true_positives", "false_positives"]], height=300
    )
    st.caption(
        f"Anomaly-only alerts: {metrics['anomaly_only_alerts']}, all "
        f"{metrics['anomaly_only_false_positives']} of them false positives in this run."
    )

with threshold_tab:
    st.subheader("Rule-only precision and recall as a threshold moves")
    sweep = st.selectbox("Rule threshold", sorted(sensitivity.sweep.unique()))
    part = sensitivity[sensitivity.sweep == sweep].set_index("value")
    st.line_chart(part[["tp", "fp", "alerts"]], height=300)
    st.dataframe(
        sensitivity[sensitivity.sweep == sweep],
        hide_index=True,
        width="stretch",
        column_config={
            "precision": st.column_config.NumberColumn("Precision", format="%.0f%%"),
            "recall": st.column_config.NumberColumn("Recall", format="%.0f%%"),
        },
    )
    st.caption(
        "Lower the threshold and recall rises while false positives climb out of "
        "the analyst's capacity; raise it and real cases slip through. The setting "
        "in this run is a policy choice, not a property of the data."
    )
