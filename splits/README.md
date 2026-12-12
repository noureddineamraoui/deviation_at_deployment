# Frozen cohort and splits

Chosen once on 2026-12-11 by `scripts/build_cohort.py` from the Phase 1 audit, committed, never changed.
`build_cohort.py --check` rebuilds them from an audit and confirms they are identical.

| File | Content |
| --- | --- |
| `cohort_homes.txt` | the 48 homes, one per line |
| `split_days.csv` | `home, day, split`: every day of each home's study window, split = train / val / test / embargo / masked |
| `split_summary.csv` | one row per home: family, tier (A = labels), cross-home fold, window and split dates, day counts |
| `split_protocol.json` | the rules (also in `src/deviation_study/config.py`) |

Rules: single resident; eligible in the audit; one ID per resident; the longest stretch with no sensor-layout
change whose valid days are at most 3 invalid days apart (those days are `masked`), with >= 84 valid days. Inside it,
valid days in date order go 60 / 20 / 20 to train / validation / test; the 7 calendar days after each cut are
`embargo`. Cross-home folds: 5, homes shuffled with seed 20261211, sorted by family and dealt round-robin.
