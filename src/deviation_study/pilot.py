"""Phase 2 pilot (v3): how detectable each injection is, against the trivial floor and a reference.

Paired design: every test day is scored twice, clean (0) and injected (1). The floor's feature is chosen
on even-numbered test days and its AUC reported on odd-numbered days; so is the reference's AUC.
"""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from .casas import by_day, load_events
from .config import CIRCULAR_AUC, COUNT_PRESERVING, DRIFT_RAMP_DAYS, FAMILIES, GATE_MARGIN, GATE_MIN_FAMILIES, MAG_NAMES
from .features import TRIVIAL, Scorer, auc, features
from .injections import HomeContext, home_scales, inject_day, magnitude


def run_home(h, path, split_days, seeds, log=print):
    """Every (family, size, variant, seed) cell of one home: paired clean / injected test days."""
    df, _ = load_events(path)
    sd = split_days[split_days.home == h]
    tr = sorted(pd.to_datetime(sd.loc[sd.split == "train", "day"]))
    te = sorted(pd.to_datetime(sd.loc[sd.split == "test", "day"]))
    byday = by_day(df, tr + te)
    del df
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


def summarise(cells: pd.DataFrame):
    """Mean over seeds per home, then median over homes; gate on medium, count-matched cells."""
    cols = ["floor_auc", "floor_auc_insample_best", "reference_auc", "mean_count_change"]
    per_home = cells.groupby(["home", "family", "magnitude", "variant"], as_index=False)[cols].mean()
    S = per_home.groupby(["family", "magnitude", "variant"], as_index=False)[cols].median()
    S["circular"] = S.floor_auc >= CIRCULAR_AUC
    S["ref_minus_floor"] = S.reference_auc - S.floor_auc
    fo = {f: i for i, f in enumerate(FAMILIES)}; mo = {m: i for i, m in enumerate(MAG_NAMES)}
    S = S.sort_values(["family", "variant", "magnitude"],
                      key=lambda c: c.map(fo) if c.name == "family" else c.map(mo) if c.name == "magnitude" else c)
    med = S[(S.magnitude == "medium") & (S.variant == "count_matched") & (S.family != "drift")]
    ok = med[(med.floor_auc < CIRCULAR_AUC) & (med.ref_minus_floor >= GATE_MARGIN)]
    gate = {"go": bool(len(ok) >= GATE_MIN_FAMILIES), "families_passing": ok.family.tolist(),
            "rule": f"medium, count_matched: held-out floor AUC < {CIRCULAR_AUC} and reference >= floor + "
                    f"{GATE_MARGIN} in >= {GATE_MIN_FAMILIES} of 5 one-day families (median over homes)"}
    return per_home, S, gate
