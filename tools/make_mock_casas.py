#!/usr/bin/env python
"""Write a small fake copy of the CASAS free-living release (mapped sensor names, `date,time,sensor,state`)
to test the whole pipeline without the real data:

  mock01   150 days of a single resident's routine (eligible, long enough for the cohort)
  mock02   the same events as mock01 under another ID (a duplicate release, as found in Phase 1)
  mock03   40 days with a 10-day outage and hourly one-second test pulses (not eligible)
  residents.csv  all three marked single-resident

    python tools/make_mock_casas.py --out /tmp/mock   ->  /tmp/mock/data/*.csv, /tmp/mock/residents.csv
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

PLAN = [  # (sensor, start hour, end hour, events per minute)
    ("BedroomABed", 0, 6.8, 0.02), ("BathroomAToilet", 7, 7.4, 1), ("KitchenASink", 7.5, 8.3, 1),
    ("LivingRoomAChair", 8.5, 12, 0.6), ("KitchenAStove", 12, 13, 1), ("LivingRoomAChair", 13, 18, 0.6),
    ("KitchenASink", 18, 19, 1), ("LivingRoomAChair", 19, 22.5, 0.6), ("BathroomAToilet", 22.5, 22.8, 1),
    ("BedroomABed", 23, 23.99, 0.05), ("HallwayA", 7.4, 7.5, 3), ("MainEntryway", 9, 9.2, 2),
]


def home(days, start, rng, outage=None, pulses=False):
    lines = []
    for d in pd.date_range(start, periods=days):
        if outage and outage[0] <= (d - pd.Timestamp(start)).days < outage[1]:
            continue
        j = rng.normal(0, 0.3)
        for s, a, b, rate in PLAN:
            a2, b2 = a + j * (a > 5), min(b + j * (b > 5), 23.99)
            for t in np.sort(rng.uniform(a2 * 3600, b2 * 3600, rng.poisson(rate * (b2 - a2) * 60))):
                for k, st in enumerate(["ON", "OFF"]):
                    ts = d + pd.to_timedelta(t + k * 1.1, unit="s")
                    lines.append(f"{ts:%Y-%m-%d},{ts:%H:%M:%S.%f},{s},{st}")
        if pulses:
            for hh in range(24):
                ts = d + pd.Timedelta(hours=hh, minutes=30)
                lines += [f"{ts:%Y-%m-%d},{ts:%H:%M:%S.%f},Hall,ON",
                          f"{ts + pd.Timedelta(seconds=1):%Y-%m-%d},{ts + pd.Timedelta(seconds=1):%H:%M:%S.%f},Hall,OFF"]
    return sorted(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); (out / "data").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    (out / "data" / "mock01.csv").write_text("\n".join(home(150, "2020-01-01", rng)) + "\n")
    shutil.copy(out / "data" / "mock01.csv", out / "data" / "mock02.csv")
    (out / "data" / "mock03.csv").write_text("\n".join(home(40, "2021-03-01", rng, outage=(10, 20), pulses=True)) + "\n")
    pd.DataFrame({"home": ["mock01", "mock02", "mock03"], "residents": "1"}).to_csv(out / "residents.csv", index=False)
    print(f"mock release written to {out}")


if __name__ == "__main__":
    main()
