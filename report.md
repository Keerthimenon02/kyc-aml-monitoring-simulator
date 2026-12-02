# KYC/AML monitoring simulator — run report

**Seed:** 42 · **Customers:** 300 · **Transactions:** 12,248
**Injected suspicious customers:** 24 (8 high risk jurisdiction, 8 pass through, 8 structuring)

## Detection results

| Detector | Alerts | True positives | False positives | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Structuring rule | 8 | 8 | 0 | 100% | 33% |
| Pass-through rule | 7 | 7 | 0 | 100% | 29% |
| High-risk jurisdiction rule | 17 | 16 | 1 | 94% | 67% |
| Inflow vs expected rule | 14 | 14 | 0 | 100% | 58% |
| Rule-based (all four) | 25 | 24 | 1 | 96% | 100% |
| Isolation Forest only | 21 | 15 | 6 | 71% | 62% |
| Combined queue | 31 | 24 | 7 | 77% | 100% |

Detection by injected typology:

| Typology | Customers | Caught by rules | Caught by anomaly model | Caught by either |
|---|---:|---:|---:|---:|
| high risk jurisdiction | 8 | 8 | 0 | 8 |
| pass through | 8 | 8 | 7 | 8 |
| structuring | 8 | 8 | 8 | 8 |

Anomaly-only alerts that the rules did not catch: **6**
(all false positives in this run).

## Threshold sensitivity

Rule-only precision/recall as thresholds move:

| Sweep | Threshold | Alerts | TP | FP | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| structuring min count | 2 | 8 | 8 | 0 | 100% | 33% |
| structuring min count | 3 | 8 | 8 | 0 | 100% | 33% |
| structuring min count | 4 | 8 | 8 | 0 | 100% | 33% |
| structuring min count | 5 | 8 | 8 | 0 | 100% | 33% |
| structuring min count | 6 | 7 | 7 | 0 | 100% | 29% |
| structuring min count | 8 | 7 | 7 | 0 | 100% | 29% |
| pass through ratio | 0.4 | 7 | 7 | 0 | 100% | 29% |
| pass through ratio | 0.5 | 7 | 7 | 0 | 100% | 29% |
| pass through ratio | 0.6 | 7 | 7 | 0 | 100% | 29% |
| pass through ratio | 0.7 | 6 | 6 | 0 | 100% | 25% |
| pass through ratio | 0.8 | 5 | 5 | 0 | 100% | 21% |
| pass through ratio | 0.9 | 3 | 3 | 0 | 100% | 12% |
| inflow ratio threshold | 2 | 101 | 21 | 80 | 21% | 88% |
| inflow ratio threshold | 2.5 | 48 | 19 | 29 | 40% | 79% |
| inflow ratio threshold | 3 | 26 | 16 | 10 | 62% | 67% |
| inflow ratio threshold | 3.5 | 18 | 15 | 3 | 83% | 62% |
| inflow ratio threshold | 4 | 14 | 14 | 0 | 100% | 58% |
| inflow ratio threshold | 5 | 14 | 14 | 0 | 100% | 58% |

Recall is measured against all 24 injected customers. The three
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
