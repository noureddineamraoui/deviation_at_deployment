#!/usr/bin/env python3
"""
Phase 2 pilot, version 3 (written after the version-2 NO-GO, before any re-run).

Version 3 changes two measurement flaws found in version 2, nothing else:
  a. Morning timing. v2 used "first event after 04:00", which in hh104 and tm008
     falls between 04:00 and 05:00 almost every day; their timing spread hit the
     15-min floor and the 05:00-12:00 shift never moved that feature. v3 uses the
     morning onset (first event after the longest quiet gap ending 03:00-12:00)
     for the scale, the shifted block (onset to 12:00) and the trivial feature.
  b. Reference. v2's mean distance to the nearest train days diluted a change in
     one feature across ~100. v3 scores a day by its largest |robust z| over the
     same features.
  The gate is unchanged. v3 runs on the 3 confirmation homes only.

----- version 2 notes -----

Why version 1 could not answer its question
  * With 5% prevalence a test split held 2-14 injected days. The floor took the
    best of 6 features chosen with the labels, so on random labels it already
    reaches a median AUC of 0.63-0.78. The observed floors (0.69-0.79) were at
    that chance level: the run measured noise, not circularity.
  * The reference (mean |robust z| over sparse room x hour counts) was mostly
    noise too, often below 0.5.
  * Magnitudes were fixed in minutes, the same for every home, and were small
    next to each resident's own day-to-day variation.

What version 2 changes (the benchmark itself still uses 5% prevalence later; this
pilot only measures how detectable each injection is)
  1. Paired design: every test day appears twice, clean (label 0) and injected
     (label 1), so each AUC rests on 2 x (number of test days) days.
  2. Floor without label peeking: the best feature is chosen on even-numbered
     test days and its AUC is reported on odd-numbered days.
  3. Reference: distance to the 5 nearest train days in a standardised feature
     space (6 trivial features + log counts per room and 4-hour block).
  4. Magnitudes in each home's own units: small / medium / large = 1 / 2 / 3 x the
     robust day-to-day spread (train days) of what the family changes.
     Omission and spatial keep their share-of-day sizes.

Gate (fixed now, before the run)
  GO if, at medium magnitude, count-matched, in >= 3 of the 5 one-day families
  (all but drift) the held-out floor AUC < 0.80 and the reference AUC >= floor
  + 0.05 (median over homes). Run it first on the 3 development homes, then on
  3 confirmation homes (default hh118 rw103 tm019) with no change in between.

Usage
  python scripts/phase2_pilot_v3.py --data-dir /content/casas/data \
      --splits splits/split_days.csv --homes hh118 rw103 tm019 --out /content/phase2_v3_confirm
"""
import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from casas_cohort_audit import load_events  # noqa: E402
from injections import (FAMILIES, COUNT_PRESERVING, DRIFT_RAMP_DAYS, HomeContext, inject_day,  # noqa: E402
                        home_scales, magnitude, rooms_of, morning_onset)

MAG_NAMES = ["small", "medium", "large"]
TRIVIAL = ["n_events", "night_events", "active_bins_15m", "n_sensors", "morning_onset", "last_event"]
CIRC = 0.80


def day_trivial(df):
    s = (df["ts"] - df["ts"].dt.normalize()).dt.total_seconds().to_numpy()
    return [len(s), int((s < 6 * 3600).sum()), len(np.unique((s // 900).astype(int))), df["sensor"].nunique(),
            morning_onset(s), s.max() if len(s) else np.nan]


def day_room_block(df, rooms):
    ri = {x: k for k, x in enumerate(rooms)}
    r = pd.Series(rooms_of(df["sensor"].to_numpy())).map(ri).fillna(-1).astype(int).to_numpy()
    b = (df["ts"].dt.hour.to_numpy() // 4)
    m = np.zeros((len(rooms), 6)); ok = r >= 0
    np.add.at(m, (r[ok], b[ok]), 1)
    return np.log1p(m).ravel()


def features(df, rooms):
    return np.concatenate([day_trivial(df), day_room_block(df, rooms)])


def auc(y, s):
    y = np.asarray(y); s = np.asarray(s, float); ok = ~np.isnan(s); y, s = y[ok], s[ok]
    p, n = (y == 1).sum(), (y == 0).sum()
    if p == 0 or n == 0:
        return np.nan
    r = pd.Series(s).rank().to_numpy()
    return (r[y == 1].sum() - p * (p + 1) / 2) / (p * n)


class Scorer:
    """Label-free scores against train days, robust z per feature (median / 1.4826 MAD)."""

    def __init__(self, Ftr):
        self.med = np.nanmedian(Ftr, 0)
        mad = np.nanmedian(np.abs(Ftr - self.med), 0) * 1.4826
        sd = np.nanstd(Ftr, 0)
        self.scale = np.where(mad > 1e-9, mad, np.where(sd > 1e-9, sd, 1.0))

    def z(self, F):
        return np.abs((F - self.med) / self.scale)

    def trivial(self, F):
        return self.z(F)[:, :6]

    def reference(self, F):
        return np.nanmax(self.z(F), axis=1)       # v3: the single most extreme feature


def run_home(h, path, split_days, seeds, log):
    df, _ = load_events(path)
    df = df[df["behavioural"]][["ts", "sensor", "state"]].copy()
    df["sensor"] = df["sensor"].astype(str); df["state"] = df["state"].astype(str)
    df["day"] = df["ts"].dt.normalize()
    sd = split_days[split_days.home == h]
    tr = sorted(pd.to_datetime(sd.loc[sd.split == "train", "day"]))
    te = sorted(pd.to_datetime(sd.loc[sd.split == "test", "day"]))
    byday = {d: g.drop(columns="day").reset_index(drop=True) for d, g in df[df.day.isin(tr + te)].groupby("day")}
    tr = [d for d in tr if d in byday]; te = [d for d in te if d in byday]
    ctx = HomeContext({d: byday[d] for d in tr})
    scales = home_scales({d: byday[d] for d in tr}, ctx)
    rooms = ctx.rooms
    Ftr = np.vstack([features(byday[d], rooms) for d in tr])
    F0 = np.vstack([features(byday[d], rooms) for d in te])
    sc = Scorer(Ftr)
    log(f"   {h}: train {len(tr)} d, test {len(te)} d, rooms {len(rooms)}, target room {ctx.target_room}, "
        f"scales (min) {', '.join(f'{k} {v:.0f}' for k, v in scales.items())}")
    even = np.arange(len(te)) % 2 == 0
    rows = []
    for fam in FAMILIES:
        for mi in range(3):
            mag = magnitude(fam, mi, scales)
            for var in ("raw", "count_matched"):
                if fam in COUNT_PRESERVING and var == "count_matched":
                    continue
                for seed in seeds:
                    rng = np.random.default_rng([seed, FAMILIES.index(fam), mi, var == "raw", zlib.crc32(h.encode())])
                    F1 = F0.copy(); applied = np.zeros(len(te), bool); dcount = []
                    for k, d in enumerate(te):
                        m = mag
                        if fam == "drift":   # ramp: day k of each 14-day block gets (k+1)/14 of the shift
                            m = mag * ((k % DRIFT_RAMP_DAYS) + 1) / DRIFT_RAMP_DAYS
                        new, ok = inject_day(byday[d], fam, m, var, rng, ctx)
                        if ok:
                            F1[k] = features(new, rooms); applied[k] = True
                            dcount.append(len(new) - len(byday[d]))
                    if applied.sum() < 6:
                        continue
                    idx = np.where(applied)[0]
                    Fp = np.vstack([F0[idx], F1[idx]]); y = np.r_[np.zeros(len(idx)), np.ones(len(idx))]
                    ev = np.r_[even[idx], even[idx]]
                    Zt = sc.trivial(Fp)
                    sel = {f: auc(y[ev], Zt[ev, j]) for j, f in enumerate(TRIVIAL)}
                    best = max(sel, key=lambda f: -1 if np.isnan(sel[f]) else sel[f])
                    ho = ~ev
                    feat_auc = {f: auc(y[ho], Zt[ho, j]) for j, f in enumerate(TRIVIAL)}
                    ref = sc.reference(Fp)
                    rows.append({"home": h, "family": fam, "magnitude": MAG_NAMES[mi], "mag_value": round(float(mag), 3),
                                 "variant": var, "seed": seed, "days_injected": int(applied.sum()),
                                 "mean_count_change": float(np.mean(dcount)),
                                 "floor_auc": feat_auc[best], "floor_feature": best,
                                 "floor_auc_insample_best": max(v for v in sel.values() if not np.isnan(v)),
                                 "reference_auc": auc(y[ho], ref[ho]),
                                 **{f"auc_{f}": v for f, v in feat_auc.items()}})
    out = pd.DataFrame(rows)
    cp = out[out.family.isin(COUNT_PRESERVING)].copy(); cp["variant"] = "count_matched"
    out = pd.concat([out, cp], ignore_index=True)
    return out, {"home": h, **scales, "target_room": ctx.target_room, "train_days": len(tr), "test_days": len(te)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--splits", required=True, type=Path)
    p.add_argument("--homes", nargs="+", default=["hh118", "rw103", "tm019"])
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    split_days = pd.read_csv(a.splits)
    files = {f.name.split(".")[0].split("_")[0].lower(): f for f in a.data_dir.iterdir() if f.is_file()}
    cells, info = [], []
    for h in a.homes:
        if h.lower() not in files:
            print(f"no event file for {h}; skipped", flush=True); continue
        t0 = time.time()
        res, inf = run_home(h, files[h.lower()], split_days, list(range(a.seeds)), lambda m: print(m, flush=True))
        res.to_csv(a.out / f"cells_{h}.csv", index=False); cells.append(res); info.append(inf)
        print(f"   {h} done in {time.time() - t0:.0f} s", flush=True)
    C = pd.concat(cells, ignore_index=True); C.to_csv(a.out / "cells_all.csv", index=False)
    pd.DataFrame(info).to_csv(a.out / "home_scales.csv", index=False)
    cols = ["floor_auc", "floor_auc_insample_best", "reference_auc", "mean_count_change"]
    per_home = C.groupby(["home", "family", "magnitude", "variant"], as_index=False)[cols].mean()
    per_home.to_csv(a.out / "per_home.csv", index=False)
    S = per_home.groupby(["family", "magnitude", "variant"], as_index=False)[cols].median()
    S["circular"] = S.floor_auc >= CIRC
    S["ref_minus_floor"] = S.reference_auc - S.floor_auc
    fo = {f: i for i, f in enumerate(FAMILIES)}; mo = {m: i for i, m in enumerate(MAG_NAMES)}
    S = S.sort_values(["family", "variant", "magnitude"],
                      key=lambda c: c.map(fo) if c.name == "family" else c.map(mo) if c.name == "magnitude" else c)
    S.to_csv(a.out / "summary.csv", index=False)
    med = S[(S.magnitude == "medium") & (S.variant == "count_matched") & (S.family != "drift")]
    ok = med[(med.floor_auc < CIRC) & (med.ref_minus_floor >= 0.05)]
    go = len(ok) >= 3
    json.dump({"go": bool(go), "families_passing": ok.family.tolist(), "homes": a.homes, "seeds": a.seeds,
               "rule": "medium, count_matched: held-out floor AUC < 0.80 and reference >= floor + 0.05 in >= 3 of 5 "
                       "one-day families (median over homes)"}, open(a.out / "gate.json", "w"), indent=1)
    pd.set_option("display.width", 220)
    print("\n=== median over homes ===")
    print(S.round(3).to_string(index=False))
    print(f"\nGATE: {'GO' if go else 'NO-GO'}  (families passing: {ok.family.tolist()})")


if __name__ == "__main__":
    main()
