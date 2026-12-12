"""From the Phase 1 audit tables to the study cohort: residents, duplicate IDs, study windows.

Inputs are the audit outputs (home_summary.csv, day_quality.csv, sensor_inventory.csv) and
homes/residents.csv (number of residents per home, copied from the Zenodo record's table).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def load_residents(path) -> dict:
    r = pd.read_csv(path, dtype=str)
    return dict(zip(r["home"].str.lower(), r["residents"].str.strip()))


def duplicate_pairs(dq: pd.DataFrame, min_shared_days: int = 20, min_identical: float = 0.5) -> pd.DataFrame:
    """Pairs of homes whose daily event counts are identical on most shared active days: the same
    resident released under two IDs."""
    piv = dq.pivot_table(index="day", columns="home", values="n_events")
    homes = list(piv.columns); rows = []
    X = piv.to_numpy()
    for i in range(len(homes)):
        for j in range(i + 1, len(homes)):
            a, b = X[:, i], X[:, j]
            m = ~np.isnan(a) & ~np.isnan(b) & (a > 0) & (b > 0)
            if m.sum() >= min_shared_days:
                same = float((a[m] == b[m]).mean())
                if same > min_identical:
                    rows.append((homes[i], homes[j], int(m.sum()), round(same, 3)))
    return pd.DataFrame(rows, columns=["home_a", "home_b", "shared_days", "identical_share"])


def layout_breaks(inv_home: pd.DataFrame, days: int = C.LAYOUT_CHANGE_DAYS) -> list:
    """Dates where the sensor set changes: a sensor first seen > `days` after the start, or last seen
    > `days` before the end (the day after its last event)."""
    late = inv_home.loc[inv_home.appears_late_days > days, "first_seen"].dt.normalize()
    gone = inv_home.loc[inv_home.disappears_early_days > days, "last_seen"].dt.normalize() + pd.Timedelta(days=1)
    return sorted(set(list(late) + list(gone)))


def study_window(dq_home: pd.DataFrame, inv_home: pd.DataFrame, max_gap: int = C.WINDOW_MAX_GAP_DAYS) -> dict:
    """Longest stretch with no layout change whose valid days are separated by at most `max_gap`
    invalid days (those are masked). Measured in valid days."""
    d = dq_home.sort_values("day").reset_index(drop=True)
    bps = layout_breaks(inv_home)
    seg = np.searchsorted(np.array(bps, dtype="datetime64[ns]"), d.day.values, side="right")
    best = None
    for _, dd in d.groupby(seg):
        v = dd.valid.values; days = dd.day.values; i = 0
        while i < len(v):
            if not v[i]:
                i += 1; continue
            j = i; last = i
            while j + 1 < len(v):
                if v[j + 1]:
                    last = j + 1; j += 1
                elif (j + 1 - last) <= max_gap:
                    j += 1
                else:
                    break
            nvalid = int(v[i:last + 1].sum())
            if best is None or nvalid > best[0]:
                best = (nvalid, days[i], days[last], last - i + 1)
            i = last + 1
    if best is None:
        return {"layout_breaks": len(bps), "win_valid_days": 0, "win_start": None, "win_end": None, "win_span_days": 0}
    return {"layout_breaks": len(bps), "win_valid_days": best[0], "win_start": pd.Timestamp(best[1]).date(),
            "win_end": pd.Timestamp(best[2]).date(), "win_span_days": best[3]}


def select(H: pd.DataFrame, DQ: pd.DataFrame, INV: pd.DataFrame, residents: dict,
           duplicates: dict = C.DUPLICATE_IDS, min_window: int = C.MIN_WINDOW_VALID_DAYS) -> pd.DataFrame:
    """One row per candidate (single resident, eligible, not a dropped duplicate) with its window and
    `in_cohort`."""
    single = {h for h, r in residents.items() if r == "1"}
    C_ = H[H.home.str.lower().isin(single) & H.eligible & ~H.home.isin(duplicates)].copy()
    C_["room_name_collapse"] = C_.repeated_same_state / C_.rows > 0.05   # several sensors under one name
    W = pd.DataFrame([study_window(DQ[DQ.home == h], INV[INV.home == h]) for h in C_.home], index=C_.index)
    C_ = pd.concat([C_, W], axis=1)
    C_["in_cohort"] = C_.win_valid_days >= min_window
    return C_.sort_values("home").reset_index(drop=True)
