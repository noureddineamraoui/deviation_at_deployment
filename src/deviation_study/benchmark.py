"""Phase 3 benchmark: detectors on injected validation and test days, scored against the trivial floor.

For one home and one cell (family x size x variant), each seed injects deviations into the VALIDATION and
the TEST days separately (5 % of days; drift: one 14-day ramp per split). Detectors are fitted on clean
TRAIN days only. Every alarm threshold is a quantile of the detector's validation scores (no labels):
budget "week" = 1 alarm per 7 days, "month" = 1 per 30 days. The floor detector picks its one trivial feature
on validation labels (the only use of labels outside the metrics) and is then applied to test.

Seeds are pooled per (home, cell): AUPRC, AUROC and recall at the budgets are computed over the test days
of all seeds together, so each home-cell rests on ~(seeds x 5 % x test days) injected days.
"""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

from .casas import by_day, load_events
from .config import COUNT_PRESERVING, FAMILIES, MAG_NAMES, PREVALENCE
from .features import TRIVIAL, Scorer, features
from .injections import HomeContext, home_scales, inject_split, magnitude

DETECTORS = ["floor", "maxz", "iforest", "window_shift"]
BUDGETS = {"week": 7, "month": 30}
WINDOW_DAYS = 7


# ---------------------------------------------------------------- detectors (fitted on train only)
class Detectors:
    def __init__(self, Ftr, seed=0):
        self.sc = Scorer(Ftr)
        self.fill = np.nanmedian(Ftr, 0)
        Z = self._zs(Ftr)
        self.iforest = IsolationForest(n_estimators=200, random_state=seed).fit(Z)

    def _zs(self, F):
        """Signed robust z, NaN -> 0 (the train median)."""
        F = np.where(np.isnan(F), self.fill, F)
        return (F - self.sc.med) / self.sc.scale

    def score(self, F_seq):
        """Scores for a chronological sequence of days (rows of F_seq). Returns {detector: scores}."""
        Z = self._zs(F_seq)
        win = np.vstack([Z[max(0, i - WINDOW_DAYS + 1):i + 1].mean(0) for i in range(len(Z))])
        return {"trivial": np.abs(Z[:, :len(TRIVIAL)]),                 # floor picks one column on val
                "maxz": np.abs(Z).max(1),
                "iforest": -self.iforest.score_samples(Z),
                "window_shift": np.sqrt((win ** 2).mean(1))}


# ---------------------------------------------------------------- metrics
def _metrics(y, s, thr):
    y = np.asarray(y); s = np.asarray(s, float)
    out = {"auprc": average_precision_score(y, s) if 0 < y.sum() < len(y) else np.nan,
           "auroc": roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan,
           "prevalence": y.mean()}
    for b, t in thr.items():
        flag = s >= t
        out[f"recall_{b}"] = flag[y == 1].mean() if y.sum() else np.nan
        out[f"alarms_per_week_clean_{b}"] = flag[y == 0].mean() * 7
    return out


def run_home(h, path, split_days, seeds, log=print):
    """All cells of one home. Returns (rows: one per cell x detector, home info)."""
    df, _ = load_events(path)
    sd = split_days[split_days.home == h]
    get = lambda s: sorted(pd.to_datetime(sd.loc[sd.split == s, "day"]))  # noqa: E731
    tr, va, te = get("train"), get("val"), get("test")
    byday = by_day(df, tr + va + te)
    del df
    tr, va, te = [[d for d in x if d in byday] for x in (tr, va, te)]
    ctx = HomeContext({d: byday[d] for d in tr})
    scales = home_scales({d: byday[d] for d in tr}, ctx)
    rooms = ctx.rooms
    Ftr = np.vstack([features(byday[d], rooms) for d in tr])
    F0 = {d: features(byday[d], rooms) for d in va + te}
    det = Detectors(Ftr)
    log(f"   {h}: train {len(tr)} / val {len(va)} / test {len(te)} d, rooms {len(rooms)}, "
        f"scales (min) {', '.join(f'{k} {v:.0f}' for k, v in scales.items())}")
    rows = []
    for fam in FAMILIES:
        for mi in range(3):
            mag = magnitude(fam, mi, scales)
            for var in ("raw", "count_matched"):
                if fam in COUNT_PRESERVING and var == "count_matched":
                    continue
                pooled = {"val": {"y": [], "s": []}, "test": {"y": [], "s": []}}
                for seed in seeds:
                    for split, days in (("val", va), ("test", te)):
                        rng = np.random.default_rng([seed, FAMILIES.index(fam), mi, var == "raw",
                                                     zlib.crc32(f"{h}{split}".encode())])
                        new, lab = inject_split({d: byday[d] for d in days}, days, fam, mag, var, rng, ctx,
                                                prevalence=PREVALENCE)
                        F = np.vstack([features(new[d], rooms) if lab[d] else F0[d] for d in days])
                        pooled[split]["y"].append(lab.loc[days].to_numpy())
                        pooled[split]["s"].append(det.score(F))
                yv = np.concatenate(pooled["val"]["y"]); yt = np.concatenate(pooled["test"]["y"])
                if yt.sum() == 0 or yv.sum() == 0:
                    continue
                cat = lambda split, k: np.concatenate([x[k] for x in pooled[split]["s"]])  # noqa: E731
                # floor: the trivial feature with the best validation AUPRC
                Tv, Tt = cat("val", "trivial"), cat("test", "trivial")
                ap = [average_precision_score(yv, Tv[:, j]) for j in range(Tv.shape[1])]
                j = int(np.nanargmax(ap))
                scores = {"floor": (Tv[:, j], Tt[:, j])}
                for k in ("maxz", "iforest", "window_shift"):
                    scores[k] = (cat("val", k), cat("test", k))
                for k, (sv, st) in scores.items():
                    thr = {b: np.quantile(sv, 1 - 1 / n) for b, n in BUDGETS.items()}
                    rows.append({"home": h, "family": fam, "magnitude": MAG_NAMES[mi], "mag_value": round(float(mag), 3),
                                 "variant": var, "detector": k, "seeds": len(seeds),
                                 "test_injected": int(yt.sum()), "test_days": len(yt),
                                 "floor_feature": TRIVIAL[j], **_metrics(yt, st, thr)})
    out = pd.DataFrame(rows)
    cp = out[out.family.isin(COUNT_PRESERVING)].copy(); cp["variant"] = "count_matched"
    return pd.concat([out, cp], ignore_index=True), {"home": h, **scales, "target_room": ctx.target_room,
                                                       "train_days": len(tr), "val_days": len(va), "test_days": len(te)}


# ---------------------------------------------------------------- summary across homes
def summarise(cells: pd.DataFrame):
    """Median over homes per cell and detector, and each detector's AUPRC above the floor (paired by home)."""
    from scipy.stats import wilcoxon
    key = ["family", "magnitude", "variant"]
    med = cells.groupby(key + ["detector"], as_index=False)[["auprc", "auroc", "recall_week", "recall_month",
                                                             "alarms_per_week_clean_week", "prevalence"]].median()
    fl = cells[cells.detector == "floor"][["home"] + key + ["auprc"]].rename(columns={"auprc": "floor_auprc"})
    ex = cells[cells.detector != "floor"].merge(fl, on=["home"] + key)
    ex["excess"] = ex.auprc - ex.floor_auprc
    tests = []
    for (f, m, v, d), g in ex.groupby(key + ["detector"]):
        x = g.excess.dropna()
        p = wilcoxon(x, alternative="greater").pvalue if len(x) >= 5 and (x != 0).any() else np.nan
        tests.append({"family": f, "magnitude": m, "variant": v, "detector": d, "homes": len(x),
                      "median_excess_auprc": x.median(), "share_homes_above_floor": (x > 0).mean(), "p_greater": p})
    T = pd.DataFrame(tests)
    # Holm over the detectors x families of the decision cells (medium, count-matched)
    dec = (T.magnitude == "medium") & (T.variant == "count_matched") & T.p_greater.notna()
    order = T[dec].sort_values("p_greater").index
    m_ = len(order); T["p_holm"] = np.nan; run = 0.0
    for i, ix in enumerate(order):
        run = max(run, min(1.0, (m_ - i) * T.at[ix, "p_greater"])); T.at[ix, "p_holm"] = run
    return med, T
