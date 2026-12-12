#!/usr/bin/env python3
"""
Phase 2 pilot: injection engine + trivial-detector floor (go/no-go gate).

For each pilot home, every (family, magnitude, variant, seed) injection is put into
the home's TEST days (frozen splits), and two label-free detectors score each day:

  trivial floor  one daily count feature at a time (total events, night events
                 00-06, active 15-min bins, distinct sensors, first event after
                 04:00, last event), scored as |robust z| against train days.
                 The cell's floor is the best single feature's ROC AUC
                 (picking the best with the labels makes the floor optimistic,
                 which is the cautious side for a circularity check).
  reference      a slightly richer, still simple detector: mean |robust z| over
                 log counts per (room, hour), against train days.

A cell is "circular" when its floor AUC >= 0.80: a model can find the injection
without learning behaviour. Gate (fixed before the run):
  GO   if, at medium magnitude, the count-matched variant is non-circular and the
       reference beats the floor by >= 0.05 AUC in at least 3 of the 5 point
       families (all but drift), on the median over pilot homes.
  else NO-GO: redesign the injections before Phase 3.

Usage (Colab, local copy of the data as in the audit notebook):
  python scripts/phase2_trivial_floor.py --data-dir /content/casas/data \
      --splits splits/split_days.csv --homes hh104 rw107 tm008 --out /content/phase2_out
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
from injections import FAMILIES, MAGS, COUNT_PRESERVING, HomeContext, inject_split, sensor_room  # noqa: E402

MAG_NAMES = ["small", "medium", "large"]
TRIVIAL = ["n_events", "night_events", "active_bins_15m", "n_sensors", "first_after_4h", "last_event"]
CIRC = 0.80


# ---------------------------------------------------------------- features
def day_trivial(df):
    s = (df["ts"] - df["ts"].dt.normalize()).dt.total_seconds().to_numpy()
    after4 = s[s >= 4 * 3600]
    return {"n_events": len(s), "night_events": int((s < 6 * 3600).sum()),
            "active_bins_15m": len(np.unique((s // 900).astype(int))), "n_sensors": df["sensor"].nunique(),
            "first_after_4h": after4.min() if len(after4) else np.nan, "last_event": s.max() if len(s) else np.nan}


def day_room_hour(df, rooms):
    ri = {x: k for k, x in enumerate(rooms)}
    r = df["sensor"].map(lambda x: ri.get(sensor_room(x), -1)).to_numpy()
    h = df["ts"].dt.hour.to_numpy()
    m = np.zeros((len(rooms), 24))
    ok = r >= 0
    np.add.at(m, (r[ok], h[ok]), 1)
    return np.log1p(m).ravel()


def robust_z(X, ref):
    med = np.nanmedian(ref, axis=0)
    mad = np.nanmedian(np.abs(ref - med), axis=0) * 1.4826
    sd = np.nanstd(ref, axis=0)
    scale = np.where(mad > 1e-9, mad, np.where(sd > 1e-9, sd, 1.0))
    return np.abs((X - med) / scale)


def auc(y, s):
    y = np.asarray(y); s = np.asarray(s, float)
    ok = ~np.isnan(s)
    y, s = y[ok], s[ok]
    p, n = (y == 1).sum(), (y == 0).sum()
    if p == 0 or n == 0:
        return np.nan
    r = pd.Series(s).rank().to_numpy()
    return (r[y == 1].sum() - p * (p + 1) / 2) / (p * n)


def auprc(y, s):
    y = np.asarray(y); s = np.asarray(s, float)
    o = np.argsort(-s, kind="stable"); y = y[o]
    tp = np.cumsum(y); prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(1, y.sum()))


# ---------------------------------------------------------------- one home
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
    rooms = ctx.rooms
    Ttr = pd.DataFrame([day_trivial(byday[d]) for d in tr])[TRIVIAL].to_numpy(float)
    Rtr = np.vstack([day_room_hour(byday[d], rooms) for d in tr])
    log(f"   {h}: train {len(tr)} d, test {len(te)} d, rooms {len(rooms)}, target room {ctx.target_room}")
    rows = []
    test_days = {d: byday[d] for d in te}
    T0 = pd.DataFrame([day_trivial(byday[d]) for d in te])[TRIVIAL].to_numpy(float)   # clean test days, once
    R0 = np.vstack([day_room_hour(byday[d], rooms) for d in te])
    pos = {d: k for k, d in enumerate(te)}
    for fam in FAMILIES:
        for mi in range(3):
            for var in ("raw", "count_matched"):
                if fam in COUNT_PRESERVING and var == "count_matched":
                    continue                      # identical to raw
                for seed in seeds:
                    rng = np.random.default_rng([seed, FAMILIES.index(fam), mi, var == "raw", zlib.crc32(h.encode())])
                    new, lab = inject_split(test_days, te, fam, mi, var, rng, ctx)
                    if lab.sum() == 0:
                        continue
                    T, R = T0.copy(), R0.copy()          # only injected days change
                    for d in lab.index[lab.to_numpy() == 1]:
                        T[pos[d]] = [day_trivial(new[d])[f] for f in TRIVIAL]
                        R[pos[d]] = day_room_hour(new[d], rooms)
                    Z = robust_z(T, Ttr)
                    ref = np.nanmean(robust_z(R, Rtr), axis=1)
                    y = lab.loc[te].to_numpy()
                    feat_auc = {f: auc(y, Z[:, k]) for k, f in enumerate(TRIVIAL)}
                    best = max(feat_auc, key=lambda f: -1 if np.isnan(feat_auc[f]) else feat_auc[f])
                    dcount = np.mean([len(new[d]) - len(test_days[d]) for d in te if lab[d] == 1])
                    rows.append({"home": h, "family": fam, "magnitude": MAG_NAMES[mi], "mag_value": MAGS[fam][mi],
                                 "variant": var, "seed": seed, "test_days": len(te), "injected_days": int(y.sum()),
                                 "mean_count_change": dcount, "floor_auc": feat_auc[best], "floor_feature": best,
                                 "reference_auc": auc(y, ref), "reference_auprc": auprc(y, ref),
                                 **{f"auc_{f}": v for f, v in feat_auc.items()}})
    # copy count-preserving families into the count_matched variant so tables line up
    out = pd.DataFrame(rows)
    cp = out[out.family.isin(COUNT_PRESERVING)].copy(); cp["variant"] = "count_matched"
    return pd.concat([out, cp], ignore_index=True)


def gate(summary):
    med = summary[(summary.magnitude == "medium") & (summary.variant == "count_matched") & (summary.family != "drift")]
    ok = med[(med.floor_auc < CIRC) & (med.reference_auc - med.floor_auc >= 0.05)]
    return len(ok) >= 3, ok.family.tolist(), med


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--splits", required=True, type=Path, help="split_days.csv")
    p.add_argument("--homes", nargs="+", default=["hh104", "rw107", "tm008"])
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    split_days = pd.read_csv(a.splits)
    files = {f.name.split(".")[0].split("_")[0].lower(): f for f in a.data_dir.iterdir() if f.is_file()}
    all_rows = []
    for h in a.homes:
        if h.lower() not in files:
            print(f"no event file for {h}; skipped", flush=True); continue
        t0 = time.time()
        res = run_home(h, files[h.lower()], split_days, list(range(a.seeds)), lambda m: print(m, flush=True))
        res.to_csv(a.out / f"cells_{h}.csv", index=False)
        all_rows.append(res)
        print(f"   {h} done in {time.time() - t0:.0f} s", flush=True)
    cells = pd.concat(all_rows, ignore_index=True)
    cells.to_csv(a.out / "cells_all.csv", index=False)
    per_home = cells.groupby(["home", "family", "magnitude", "variant"], as_index=False)[
        ["floor_auc", "reference_auc", "reference_auprc", "mean_count_change"]].mean()
    summary = per_home.groupby(["family", "magnitude", "variant"], as_index=False)[
        ["floor_auc", "reference_auc", "reference_auprc", "mean_count_change"]].median()
    summary["circular"] = summary.floor_auc >= CIRC
    order = {f: i for i, f in enumerate(FAMILIES)}
    summary = summary.sort_values(["family", "variant", "magnitude"], key=lambda c: c.map(order) if c.name == "family"
                                  else c.map({"small": 0, "medium": 1, "large": 2}) if c.name == "magnitude" else c)
    summary.to_csv(a.out / "summary.csv", index=False)
    best_feat = cells.groupby(["family", "variant"]).floor_feature.agg(lambda s: s.value_counts().index[0])
    best_feat.to_csv(a.out / "floor_feature_mode.csv")
    go, passed, med = gate(summary)
    verdict = {"go": bool(go), "families_passing": passed, "rule": "medium, count_matched: floor AUC < 0.80 and "
               "reference - floor >= 0.05 in >= 3 of 5 point families (median over homes)", "homes": a.homes,
               "seeds": a.seeds}
    json.dump(verdict, open(a.out / "gate.json", "w"), indent=1)
    pd.set_option("display.width", 200)
    print("\n=== median over homes ===")
    print(summary.round(3).to_string(index=False))
    print(f"\nGATE: {'GO' if go else 'NO-GO'}  (families passing: {passed})")


if __name__ == "__main__":
    main()
