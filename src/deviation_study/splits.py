"""Frozen splits: chronological train / validation / test inside each home's study window, with an
embargo after each cut, plus cross-home folds. Chosen once (scripts/build_cohort.py), committed in
splits/, never changed afterwards.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


def home_split(dq_home: pd.DataFrame, win_start, win_end, fr=C.SPLIT_FRACTIONS, embargo=C.EMBARGO_DAYS):
    """Label every day of the window: train / val / test / embargo / masked (invalid)."""
    d = dq_home[(dq_home.day >= pd.Timestamp(win_start)) & (dq_home.day <= pd.Timestamp(win_end))].sort_values("day")
    vdays = d.loc[d.valid, "day"].tolist(); n = len(vdays)
    c1 = vdays[int(round(n * fr[0]))]; c2 = vdays[int(round(n * (fr[0] + fr[1])))]
    E = pd.Timedelta(days=embargo)

    def lab(day, valid):
        if not valid:
            return "masked"
        if day < c1:
            return "train"
        if day < c1 + E:
            return "embargo"
        if day < c2:
            return "val"
        if day < c2 + E:
            return "embargo"
        return "test"
    return pd.DataFrame({"day": d.day.dt.date.values, "split": [lab(x, v) for x, v in zip(d.day, d.valid)]})


def family(home: str) -> str:
    f = pd.Series([home]).str.extract(r"^([a-z]+)")[0].iloc[0]
    return {"aruba": "other", "navan": "other", "mn": "other"}.get(f, f)


def xhome_folds(homes: list, k: int = C.N_XHOME_FOLDS, seed: int = C.SPLIT_SEED) -> dict:
    """Homes shuffled with a fixed seed, sorted by family (stable) and dealt round-robin."""
    K = pd.DataFrame({"home": sorted(homes)})
    K["family"] = K.home.map(family)
    order = K.sample(frac=1, random_state=seed).sort_values("family", kind="stable")
    return {h: i % k for i, h in enumerate(order.home)}


def make(cohort: pd.DataFrame, DQ: pd.DataFrame):
    """cohort: rows with in_cohort True (from cohort.select). Returns (split_days, split_summary)."""
    K = cohort[cohort.in_cohort].sort_values("home").reset_index(drop=True)
    days, summ = [], []
    for _, r in K.iterrows():
        sd = home_split(DQ[DQ.home == r.home], r.win_start, r.win_end)
        sd.insert(0, "home", r.home); days.append(sd)
        cnt = sd.split.value_counts(); dd = pd.to_datetime(sd.day)
        part = lambda s: dd[sd.split == s]  # noqa: E731
        summ.append({"home": r.home, "window_start": r.win_start, "window_end": r.win_end,
                     **{f"{k}_days": int(cnt.get(k, 0)) for k in ["train", "val", "test", "embargo", "masked"]},
                     "train_end": part("train").max().date(), "val_start": part("val").min().date(),
                     "val_end": part("val").max().date(), "test_start": part("test").min().date(),
                     "test_end": part("test").max().date()})
    folds = xhome_folds(K.home.tolist())
    info = K.assign(family=K.home.map(family), tier=np.where(K.has_labeled_file, "A", "B"),
                    xhome_fold=K.home.map(folds))
    info = info[["home", "family", "tier", "xhome_fold", "has_floorplan", "room_name_collapse", "layout_breaks",
                 "used_in_saydirasulov2026", "used_in_cejudo2025_assumed"]]
    return pd.concat(days, ignore_index=True), info.merge(pd.DataFrame(summ), on="home")


def protocol(n_homes: int) -> dict:
    return {"frozen": "2026-12-11",
            "source_audit": f"cohort audit of 189 homes (min_events_day={C.MIN_EVENTS_DAY}, "
                            f"min_active_hours={C.MIN_ACTIVE_HOURS}, max_iso_frac={C.MAX_ISO_FRAC})",
            "residents": "single-resident per Zenodo 15708568 home table", "duplicate_ids_dropped": C.DUPLICATE_IDS,
            "window": f"longest stretch with no sensor-layout change, valid days with gaps of at most "
                      f"{C.WINDOW_MAX_GAP_DAYS} invalid days (masked)",
            "min_window_valid_days": C.MIN_WINDOW_VALID_DAYS, "split_fractions_of_valid_days": list(C.SPLIT_FRACTIONS),
            "embargo_calendar_days": C.EMBARGO_DAYS,
            "xhome_folds": f"{C.N_XHOME_FOLDS} folds, homes dealt round-robin within family after a shuffle with seed "
                           f"{C.SPLIT_SEED}", "n_homes": n_homes}


def load(splits_dir) -> pd.DataFrame:
    """split_days.csv with `day` as Timestamp."""
    d = pd.read_csv(Path(splits_dir) / "split_days.csv")
    d["day"] = pd.to_datetime(d["day"])
    return d


def save(split_days, split_summary, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    split_days.to_csv(out / "split_days.csv", index=False)
    split_summary.to_csv(out / "split_summary.csv", index=False)
    (out / "cohort_homes.txt").write_text("\n".join(split_summary.home) + "\n")
    (out / "split_protocol.json").write_text(json.dumps(protocol(len(split_summary)), indent=1))
