#!/usr/bin/env python
"""From the Phase 1 audit to the frozen cohort and splits.

    python scripts/build_cohort.py --audit $OUT/audit --out $OUT/splits

Cohort: single resident (homes/residents.csv), eligible in the audit, one ID per resident
(config.DUPLICATE_IDS), and a study window of >= 84 valid days. Splits: 60/20/20 of valid days in date
order with a 7-day embargo after each cut, plus 5 cross-home folds. Writes split_days.csv,
split_summary.csv, cohort_homes.txt, split_protocol.json, cohort_candidates.csv and duplicate_pairs.csv.

splits/ in the repository is frozen: this script refuses to write there unless --force. With
--check it rebuilds in memory and compares with the committed files (exit 1 if they differ).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from deviation_study import cohort, splits  # noqa: E402

import pandas as pd  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit", required=True, type=Path, help="folder with the audit outputs")
    ap.add_argument("--residents", type=Path, default=ROOT / "homes" / "residents.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "splits")
    ap.add_argument("--force", action="store_true", help="overwrite the frozen splits/ of the repository")
    ap.add_argument("--check", action="store_true", help="compare with the committed splits/, write nothing")
    a = ap.parse_args(argv)

    H = pd.read_csv(a.audit / "home_summary.csv")
    DQ = pd.read_csv(a.audit / "day_quality.csv", parse_dates=["day"])
    INV = pd.read_csv(a.audit / "sensor_inventory.csv", parse_dates=["first_seen", "last_seen"])
    dups = cohort.duplicate_pairs(DQ)
    cand = cohort.select(H, DQ, INV, cohort.load_residents(a.residents))
    sd, summ = splits.make(cand, DQ)
    print(f"candidates {len(cand)}, cohort {int(cand.in_cohort.sum())}; tiers {summ.tier.value_counts().to_dict()}")
    print("duplicate IDs found:\n" + dups.to_string(index=False))

    if a.check:
        ref_d = pd.read_csv(ROOT / "splits" / "split_days.csv")
        ref_s = pd.read_csv(ROOT / "splits" / "split_summary.csv")
        same = (sd.astype(str).reset_index(drop=True).equals(ref_d.astype(str))
                and summ.astype(str).reset_index(drop=True).equals(ref_s.astype(str)))
        print("rebuilt splits match the committed ones" if same else "MISMATCH with the committed splits/")
        sys.exit(0 if same else 1)
    if a.out.resolve() == (ROOT / "splits").resolve() and (a.out / "split_days.csv").exists() and not a.force:
        sys.exit("splits/ is frozen; write elsewhere with --out, or use --force deliberately")
    splits.save(sd, summ, a.out)
    cand.to_csv(a.out / "cohort_candidates.csv", index=False)
    dups.to_csv(a.out / "duplicate_pairs.csv", index=False)
    print(f"written to {a.out}")


if __name__ == "__main__":
    main()
