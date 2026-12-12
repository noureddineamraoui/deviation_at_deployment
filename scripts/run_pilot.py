#!/usr/bin/env python
"""Phase 2 pilot (v3): injection detectability against the trivial floor and the reference.

    python scripts/run_pilot.py --data-dir $LOCAL/data --homes hh118 rw103 tm019 --out $OUT/phase2/v3_confirm

Writes cells_<home>.csv (every family x size x variant x seed), cells_all.csv, home_scales.csv,
per_home.csv, summary.csv and gate.json. Homes already in <out> (cells_<home>.csv) are skipped.
The v1 and v2 runs are kept in archive/ for the record.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from deviation_study import splits  # noqa: E402
from deviation_study.casas import home_id  # noqa: E402
from deviation_study.config import CONFIRM_HOMES  # noqa: E402
from deviation_study.pilot import run_home, summarise  # noqa: E402

import pandas as pd  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--splits-dir", type=Path, default=ROOT / "splits")
    ap.add_argument("--homes", nargs="+", default=CONFIRM_HOMES)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    sd = splits.load(a.splits_dir)
    sd["day"] = sd["day"].dt.date.astype(str)          # run_home parses the days itself
    files = {home_id(f).lower(): f for f in a.data_dir.iterdir() if f.is_file()}
    cells, info = [], []
    for h in a.homes:
        done = a.out / f"cells_{h}.csv"
        if done.exists():
            print(f"{h}: already done, skipped"); cells.append(pd.read_csv(done)); continue
        if h.lower() not in files:
            print(f"no event file for {h}; skipped", flush=True); continue
        t0 = time.time()
        res, inf = run_home(h, files[h.lower()], sd, list(range(a.seeds)), lambda m: print(m, flush=True))
        res.to_csv(done, index=False); cells.append(res); info.append(inf)
        print(f"   {h} done in {time.time() - t0:.0f} s", flush=True)
    C = pd.concat(cells, ignore_index=True); C.to_csv(a.out / "cells_all.csv", index=False)
    if info:
        pd.DataFrame(info).to_csv(a.out / "home_scales.csv", index=False)
    per_home, S, gate = summarise(C)
    per_home.to_csv(a.out / "per_home.csv", index=False); S.to_csv(a.out / "summary.csv", index=False)
    gate.update({"homes": a.homes, "seeds": a.seeds})
    (a.out / "gate.json").write_text(json.dumps(gate, indent=1))
    pd.set_option("display.width", 220)
    print("\n=== median over homes ===")
    print(S.round(3).to_string(index=False))
    print(f"\nGATE: {'GO' if gate['go'] else 'NO-GO'}  (families passing: {gate['families_passing']})")


if __name__ == "__main__":
    main()
