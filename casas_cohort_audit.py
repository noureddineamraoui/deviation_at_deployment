#!/usr/bin/env python3
"""
CASAS free-living cohort audit (Phase 1 of the "Deviation at Deployment" benchmark).

Reads one event file per home (date, time, sensor, state[, extra columns]),
comma- or whitespace-separated, and writes per-home and per-day quality tables
that decide which homes and which days enter the benchmark.

Usage (Colab, after cloning the repo):
    python casas_cohort_audit.py \
        --data-dir /content/drive/MyDrive/<your path>/casas_free_living/data \
        --labeled-dir /content/drive/MyDrive/<your path>/casas_free_living/labeled_data \
        --floorplan-dir /content/drive/MyDrive/<your path>/casas_free_living/floorplans \
        --out /content/drive/MyDrive/<your path>/casas_audit_out

All thresholds are command-line options; defaults are first picks to be tuned
after looking at day_quality.csv, not established values.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BEHAVIOURAL_STATES = {"ON", "OFF", "OPEN", "CLOSE", "PRESENT", "ABSENT"}

# Homes used by earlier papers (see the research plan). Cejudo 2025 names users
# csh101-csh130 for 2012-2014 CASAS homes; we assume these map to hh101-hh130.
PRIOR_USE = {
    "saydirasulov2026": {f"hh{i}" for i in range(101, 111)},
    "cejudo2025_assumed": {f"hh{i}" for i in range(101, 131)},
}


# ---------------------------------------------------------------- loading
def sniff_sep(path):
    with open(path, "r", errors="replace") as f:
        for line in f:
            if line.strip():
                return "," if "," in line else r"\s+"
    return ","


def load_events(path):
    sep = sniff_sep(path)
    names = ["date", "time", "sensor", "state", "x1", "x2", "x3"]
    df = pd.read_csv(path, sep=sep, header=None, names=names, dtype=str,
                     engine="c" if sep == "," else "c", skip_blank_lines=True,
                     on_bad_lines="warn")
    n_raw = len(df)
    df["ts"] = pd.to_datetime(df["date"] + " " + df["time"], errors="coerce")
    n_unparsed = int(df["ts"].isna().sum())
    df = df.dropna(subset=["ts"])
    df["state"] = df["state"].str.strip().str.upper()
    df["behavioural"] = df["state"].isin(BEHAVIOURAL_STATES)
    label_col = None
    for c in ("x1", "x2", "x3"):
        if df[c].notna().any():
            label_col = c
            break
    meta = {"sep": "comma" if sep == "," else "whitespace", "rows_raw": n_raw,
            "rows_unparsed_ts": n_unparsed, "extra_column": label_col}
    return df, meta


# ---------------------------------------------------------------- per-day quality
def day_quality(df, a):
    """One row per calendar day with behavioural-event density measures."""
    b = df[df["behavioural"]].copy()
    if b.empty:
        return pd.DataFrame()
    b = b.sort_values("ts", kind="stable").reset_index(drop=True)
    dt_prev = b["ts"].diff().dt.total_seconds()
    dt_next = -b["ts"].diff(-1).dt.total_seconds()
    # isolated ON->OFF pair: same sensor, OFF within pair_max s, quiet >= iso_quiet s around it
    is_pair_on = ((b["state"] == "ON") & (b["sensor"].shift(-1) == b["sensor"])
                  & (b["state"].shift(-1) == "OFF") & (dt_next <= a.pair_max_s))
    quiet_before = dt_prev.fillna(np.inf) >= a.iso_quiet_s
    quiet_after = dt_next.shift(-1).fillna(np.inf) >= a.iso_quiet_s
    iso_on = is_pair_on & quiet_before & quiet_after
    iso_event = iso_on | iso_on.shift(1, fill_value=False)

    b["day"] = b["ts"].dt.normalize()
    b["hour"] = b["ts"].dt.hour
    b["iso"] = iso_event
    g = b.groupby("day")
    out = pd.DataFrame({
        "n_events": g.size(),
        "n_sensors": g["sensor"].nunique(),
        "active_hours": g["hour"].nunique(),
        "night_events_00_06": g["hour"].apply(lambda h: int((h < 6).sum())),
        "isolated_pair_frac": g["iso"].mean(),
    })
    full = pd.date_range(out.index.min(), out.index.max(), freq="D")
    out = out.reindex(full)
    out.index.name = "day"
    out[["n_events", "n_sensors", "active_hours", "night_events_00_06"]] = \
        out[["n_events", "n_sensors", "active_hours", "night_events_00_06"]].fillna(0).astype(int)
    out["isolated_pair_frac"] = out["isolated_pair_frac"].fillna(0.0)
    out["valid"] = ((out["n_events"] >= a.min_events_day)
                    & (out["active_hours"] >= a.min_active_hours)
                    & (out["isolated_pair_frac"] < a.max_iso_frac))
    out["reason"] = np.select(
        [out["n_events"] == 0, out["n_events"] < a.min_events_day,
         out["active_hours"] < a.min_active_hours, out["isolated_pair_frac"] >= a.max_iso_frac],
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


def home_checks(home, df, meta, dq, a):
    b = df[df["behavioural"]]
    ts = df["ts"]
    dt = ts.diff().dt.total_seconds()
    dst = us_dst_dates(sorted(set(ts.dt.year)))
    spring_hits = sum(int(((ts.dt.normalize() == s) & (ts.dt.hour == 2)).sum()) for s, _ in dst.values())
    gaps = dt[dt > a.gap_hours * 3600]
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
    row["eligible"] = (row["valid_days"] >= a.min_valid_days) and (row["longest_valid_run"] >= a.min_run_days)
    gap_rows = pd.DataFrame({"home": home, "gap_start": ts.shift()[gaps.index].values,
                             "gap_end": ts[gaps.index].values, "gap_hours": (gaps / 3600).round(2).values})
    return row, gap_rows


def sensor_inventory(home, df):
    b = df[df["behavioural"]]
    if b.empty:
        return pd.DataFrame()
    g = b.groupby("sensor")["ts"]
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


# ---------------------------------------------------------------- main
def home_id(path):
    return re.split(r"[._]", path.name)[0]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--labeled-dir", type=Path)
    p.add_argument("--floorplan-dir", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--homes", nargs="*", help="home ids to audit (default: every file in data-dir)")
    p.add_argument("--pattern", default="*", help="glob for event files (default: *)")
    p.add_argument("--min-events-day", type=int, default=50)
    p.add_argument("--min-active-hours", type=int, default=6)
    p.add_argument("--max-iso-frac", type=float, default=0.5)
    p.add_argument("--pair-max-s", type=float, default=1.5)
    p.add_argument("--iso-quiet-s", type=float, default=600)
    p.add_argument("--gap-hours", type=float, default=24)
    p.add_argument("--min-valid-days", type=int, default=56)
    p.add_argument("--min-run-days", type=int, default=28)
    a = p.parse_args(argv)

    a.out.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in a.data_dir.glob(a.pattern) if f.is_file() and not f.name.startswith("."))
    if a.homes:
        want = {h.lower() for h in a.homes}
        files = [f for f in files if home_id(f).lower() in want]
    if not files:
        sys.exit(f"No event files found in {a.data_dir} (pattern {a.pattern!r}).")

    floorplans = {}
    if a.floorplan_dir and a.floorplan_dir.exists():
        for f in a.floorplan_dir.rglob("*"):
            if f.is_file():
                floorplans.setdefault(home_id(f).lower(), []).append(f.name)
    labeled = {}
    if a.labeled_dir and a.labeled_dir.exists():
        for f in a.labeled_dir.rglob("*"):
            if f.is_file():
                labeled[home_id(f).lower()] = f

    homes, days, gaps, invs, labs, errors = [], [], [], [], [], []
    for i, f in enumerate(files, 1):
        h = home_id(f)
        print(f"[{i}/{len(files)}] {h}", flush=True)
        try:
            df, meta = load_events(f)
            dq = day_quality(df, a)
            row, gap_rows = home_checks(h, df, meta, dq, a)
            row["has_floorplan"] = h.lower() in floorplans
            row["has_labeled_file"] = h.lower() in labeled
            homes.append(row)
            if not dq.empty:
                dq.insert(0, "home", h)
                days.append(dq)
            gaps.append(gap_rows)
            invs.append(sensor_inventory(h, df))
            ls = label_summary(h, labeled.get(h.lower()))
            if ls:
                labs.append(ls)
        except Exception as e:  # keep going; report at the end
            errors.append({"home": h, "file": f.name, "error": repr(e)})
            print(f"   ERROR {e!r}", flush=True)

    H = pd.DataFrame(homes).sort_values(["eligible", "valid_days"], ascending=[False, False])
    H.to_csv(a.out / "home_summary.csv", index=False)
    if days:
        pd.concat(days).to_csv(a.out / "day_quality.csv", index=False)
    pd.concat(gaps).to_csv(a.out / "gaps.csv", index=False)
    pd.concat([x for x in invs if not x.empty]).to_csv(a.out / "sensor_inventory.csv", index=False)
    if labs:
        pd.DataFrame(labs).to_csv(a.out / "label_summary.csv", index=False)
    if errors:
        pd.DataFrame(errors).to_csv(a.out / "errors.csv", index=False)
    with open(a.out / "audit_settings.json", "w") as f:
        json.dump({k: str(v) for k, v in vars(a).items()}, f, indent=2)

    print("\n=== summary ===")
    print(f"homes audited: {len(H)}  errors: {len(errors)}  eligible: {int(H['eligible'].sum())}")
    cols = ["home", "span_days", "days_with_any_event", "valid_days", "longest_valid_run",
            "median_events_valid_day", "n_sensor_names", "has_floorplan", "has_labeled_file", "eligible"]
    print(H[cols].to_string(index=False))
    print(f"\nTables written to {a.out}")


if __name__ == "__main__":
    main()
