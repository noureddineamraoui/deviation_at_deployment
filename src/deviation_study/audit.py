"""Phase 1 audit of one home: day quality, outages, clock problems, sensor layout, labels.

Functions take a parameter object `p` with the thresholds of config.py (AuditParams, or an argparse
namespace with the same names), so every threshold used is written next to the results.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from . import config as C
from .casas import load_events
from .config import BEHAVIOURAL_STATES, PRIOR_USE


@dataclass
class AuditParams:
    min_events_day: int = C.MIN_EVENTS_DAY
    min_active_hours: int = C.MIN_ACTIVE_HOURS
    max_iso_frac: float = C.MAX_ISO_FRAC
    pair_max_s: float = C.PAIR_MAX_S
    iso_quiet_s: float = C.ISO_QUIET_S
    gap_hours: float = C.GAP_HOURS
    min_valid_days: int = C.MIN_VALID_DAYS
    min_run_days: int = C.MIN_RUN_DAYS

    def as_dict(self):
        return asdict(self)


# ---------------------------------------------------------------- per-day quality
def day_quality(df, p):
    """One row per calendar day with behavioural-event density measures."""
    b = df[df["behavioural"]].copy()
    if b.empty:
        return pd.DataFrame()
    b = b.sort_values("ts", kind="stable").reset_index(drop=True)
    dt_prev = b["ts"].diff().dt.total_seconds()
    dt_next = -b["ts"].diff(-1).dt.total_seconds()
    # isolated ON->OFF pair: same sensor, OFF within pair_max s, quiet >= iso_quiet s around it
    is_pair_on = ((b["state"] == "ON") & (b["sensor"].shift(-1) == b["sensor"])
                  & (b["state"].shift(-1) == "OFF") & (dt_next <= p.pair_max_s))
    quiet_before = dt_prev.fillna(np.inf) >= p.iso_quiet_s
    quiet_after = dt_next.shift(-1).fillna(np.inf) >= p.iso_quiet_s
    iso_on = is_pair_on & quiet_before & quiet_after
    iso_event = iso_on | iso_on.shift(1, fill_value=False)

    b["day"] = b["ts"].dt.normalize()
    b["hour"] = b["ts"].dt.hour
    b["night"] = b["hour"] < 6
    b["iso"] = iso_event
    g = b.groupby("day")
    out = pd.DataFrame({
        "n_events": g.size(),
        "n_sensors": g["sensor"].nunique(),
        "active_hours": g["hour"].nunique(),
        "night_events_00_06": g["night"].sum(),
        "isolated_pair_frac": g["iso"].mean(),
    })
    full = pd.date_range(out.index.min(), out.index.max(), freq="D")
    out = out.reindex(full)
    out.index.name = "day"
    out[["n_events", "n_sensors", "active_hours", "night_events_00_06"]] = \
        out[["n_events", "n_sensors", "active_hours", "night_events_00_06"]].fillna(0).astype(int)
    out["isolated_pair_frac"] = out["isolated_pair_frac"].fillna(0.0)
    out["valid"] = ((out["n_events"] >= p.min_events_day)
                    & (out["active_hours"] >= p.min_active_hours)
                    & (out["isolated_pair_frac"] < p.max_iso_frac))
    out["reason"] = np.select(
        [out["n_events"] == 0, out["n_events"] < p.min_events_day,
         out["active_hours"] < p.min_active_hours, out["isolated_pair_frac"] >= p.max_iso_frac],
        ["no_events", "too_few_events", "too_few_active_hours", "isolated_pairs"], default="ok")
    return out.reset_index()


def longest_run(flags):
    best = cur = 0
    for v in flags:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


# ---------------------------------------------------------------- per-home checks
def us_dst_dates(years):
    """Second Sunday of March and first Sunday of November (US rule from 2007)."""
    out = {}
    for y in years:
        mar = pd.Timestamp(year=y, month=3, day=1)
        nov = pd.Timestamp(year=y, month=11, day=1)
        spring = mar + pd.Timedelta(days=(6 - mar.weekday()) % 7 + 7)
        fall = nov + pd.Timedelta(days=(6 - nov.weekday()) % 7)
        out[y] = (spring.normalize(), fall.normalize())
    return out


def home_checks(home, df, meta, dq, p):
    b = df[df["behavioural"]]
    ts = df["ts"]
    dt = ts.diff().dt.total_seconds()
    dst = us_dst_dates(sorted(set(ts.dt.year)))
    spring_hits = sum(int(((ts.dt.normalize() == s) & (ts.dt.hour == 2)).sum()) for s, _ in dst.values())
    gaps = dt[dt > p.gap_hours * 3600]
    valid = dq["valid"].to_numpy() if not dq.empty else np.array([], bool)
    states = sorted(df["state"].dropna().unique())
    nonbeh = sorted(set(states) - BEHAVIOURAL_STATES)
    row = {
        "home": home,
        "sep": meta["sep"],
        "rows": meta["rows_raw"],
        "rows_unparsed_ts": meta["rows_unparsed_ts"],
        "has_extra_column": meta["extra_column"] is not None,
        "first_day": ts.min().date() if len(ts) else None,
        "last_day": ts.max().date() if len(ts) else None,
        "span_days": int((ts.max() - ts.min()).days + 1) if len(ts) else 0,
        "days_with_any_event": int((dq["n_events"] > 0).sum()) if not dq.empty else 0,
        "valid_days": int(valid.sum()),
        "longest_valid_run": longest_run(valid),
        "median_events_valid_day": float(dq.loc[dq["valid"], "n_events"].median()) if valid.any() else 0.0,
        "n_sensor_names": int(b["sensor"].nunique()),
        "states": ",".join(states),
        "non_behavioural_states": ",".join(nonbeh[:10]) + ("..." if len(nonbeh) > 10 else ""),
        "non_monotonic_ts": int((dt < 0).sum()),
        "exact_duplicates": int(df.duplicated(["ts", "sensor", "state"]).sum()),
        "repeated_same_state": int(((b["sensor"] == b["sensor"].shift()) & (b["state"] == b["state"].shift())).sum()),
        "events_in_spring_forward_hour": spring_hits,
        "gaps_over_threshold": int(len(gaps)),
        "longest_gap_days": round(float(dt.max() / 86400), 2) if len(dt.dropna()) else 0.0,
    }
    for k, homes in PRIOR_USE.items():
        row[f"used_in_{k}"] = home.lower() in homes
    row["eligible"] = (row["valid_days"] >= p.min_valid_days) and (row["longest_valid_run"] >= p.min_run_days)
    gap_rows = pd.DataFrame({"home": home, "gap_start": ts.shift()[gaps.index].values,
                             "gap_end": ts[gaps.index].values, "gap_hours": (gaps / 3600).round(2).values})
    return row, gap_rows


def sensor_inventory(home, df):
    b = df[df["behavioural"]]
    if b.empty:
        return pd.DataFrame()
    g = b.groupby("sensor", observed=True)["ts"]
    inv = pd.DataFrame({"first_seen": g.min(), "last_seen": g.max(), "n_events": g.size()}).reset_index()
    inv.insert(0, "home", home)
    t0, t1 = b["ts"].min(), b["ts"].max()
    inv["appears_late_days"] = (inv["first_seen"] - t0).dt.days
    inv["disappears_early_days"] = (t1 - inv["last_seen"]).dt.days
    return inv


def label_summary(home, path):
    if path is None or not path.exists():
        return None
    df, meta = load_events(path)
    col = meta["extra_column"]
    if col is None:
        return {"home": home, "labeled_file": path.name, "label_column_found": False}
    lab = df[col].dropna()
    days = df.loc[df[col].notna(), "ts"].dt.normalize().nunique()
    return {"home": home, "labeled_file": path.name, "label_column_found": True,
            "labeled_rows": int(len(lab)), "labeled_days": int(days),
            "n_labels": int(lab.nunique()), "top_labels": ";".join(lab.value_counts().head(8).index)}


