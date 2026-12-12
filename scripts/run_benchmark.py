#!/usr/bin/env python
"""Phase 3: detectors on injected validation and test days, against the trivial floor.

    python scripts/run_benchmark.py --data-dir $LOCAL/data --fold 0 --out $OUT/phase3/fold0
    python scripts/run_benchmark.py --data-dir $LOCAL/data --homes hh101 rw103 --out ...

Detectors: floor (one trivial feature, chosen on validation), maxz, Isolation Forest, window_shift (7-day
mean shift). Thresholds are quantiles of validation scores (1 alarm per week / per month).
Writes cells_<home>.csv per home (finished homes are skipped on a re-run), cells_all.csv, home_info.csv,
summary.csv (median over homes), excess_over_floor.csv (paired Wilcoxon, Holm) and decision.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from deviation_study import config as C  # noqa: E402
from deviation_study import splits  # noqa: E402
from deviation_study.benchmark import run_home, summarise  # noqa: E402
from deviation_study.casas import home_id  # noqa: E402

import pandas as pd  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--splits-dir", type=Path, default=ROOT / "splits")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--fold", type=int, help="cross-home fold of split_summary.csv")
    g.add_argument("--homes", nargs="+")
    g.add_argument("--all", action="store_true", help="all cohort homes")
    ap.add_argument("--seeds", type=int, default=C.BENCH_SEEDS)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    summ = pd.read_csv(a.splits_dir / "split_summary.csv")
    homes = (a.homes if a.homes else summ.home.tolist() if a.all else summ[summ.xhome_fold == a.fold].home.tolist())
    sd = splits.load(a.splits_dir); sd["day"] = sd["day"].dt.date.astype(str)
    files = {home_id(f).lower(): f for f in a.data_dir.iterdir() if f.is_file()}
    cells, info = [], []
    for i, h in enumerate(homes, 1):
        done = a.out / f"cells_{h}.csv"
        if done.exists():
            print(f"[{i}/{len(homes)}] {h}: done earlier, skipped"); cells.append(pd.read_csv(done)); continue
        if h.lower() not in files:
            print(f"[{i}/{len(homes)}] {h}: no event file, skipped", flush=True); continue
        print(f"[{i}/{len(homes)}] {h}", flush=True); t0 = time.time()
        res, inf = run_home(h, files[h.lower()], sd, list(range(a.seeds)), lambda m: print(m, flush=True))
        res.to_csv(done, index=False); cells.append(res); info.append(inf)
        pd.DataFrame([inf]).to_csv(a.out / f"info_{h}.csv", index=False)
        print(f"   done in {time.time() - t0:.0f} s", flush=True)
    Cl = pd.concat(cells, ignore_index=True); Cl.to_csv(a.out / "cells_all.csv", index=False)
    infos = [pd.read_csv(p) for p in sorted(a.out.glob("info_*.csv"))]
    if infos:
        pd.concat(infos).to_csv(a.out / "home_info.csv", index=False)
    med, T = summarise(Cl)
    med.to_csv(a.out / "summary.csv", index=False); T.to_csv(a.out / "excess_over_floor.csv", index=False)
    dec = T[(T.magnitude == "medium") & (T.variant == "count_matched") & T.family.isin(C.CONTINUE_FAMILIES)]
    ok = dec[(dec.p_holm < C.CONTINUE_ALPHA) & (dec.share_homes_above_floor > 0.5)]
    decision = {"continue": bool(len(ok)), "passing": ok[["family", "detector"]].values.tolist(),
                "homes": len(Cl.home.unique()), "seeds": a.seeds,
                "rule": "medium, count_matched, family in " + ", ".join(C.CONTINUE_FAMILIES) + ": a detector beats the "
                        f"floor's AUPRC on > 50 % of homes, Holm-adjusted one-sided Wilcoxon p < {C.CONTINUE_ALPHA}"}
    (a.out / "decision.json").write_text(json.dumps(decision, indent=1))
    pd.set_option("display.width", 220)
    show = T[(T.magnitude == "medium") & (T.variant == "count_matched")]
    print("\n=== medium, count-matched: AUPRC above the floor (median over homes) ===")
    print(show[["family", "detector", "homes", "median_excess_auprc", "share_homes_above_floor", "p_greater", "p_holm"]]
          .round(3).to_string(index=False))
    print(f"\nDECISION: {'CONTINUE to all 48 homes' if decision['continue'] else 'STOP'}  {decision['passing']}")


if __name__ == "__main__":
    main()
