#!/usr/bin/env python3
"""
CASAS free-living cohort audit (Phase 1 of the "Deviation at Deployment" benchmark).

Reads one event file per home (date, time, sensor, state[, extra columns]),
comma- or whitespace-separated, and writes per-home and per-day quality tables
that decide which homes and which days enter the benchmark.

Usage (Colab): copy the data from Drive to the local disk first (see the
notebook), then
    python scripts/casas_cohort_audit.py \
        --data-dir /content/casas/data --labeled-dir /content/casas/labeled_data \
        --floorplan-dir /content/casas/floorplans --out /content/audit_out

Each home is saved under --out/per_home/ as soon as it is done. Running the same
command again skips finished homes (use --redo to recompute), so a run that was
cut short resumes where it stopped. If the file system stops answering
(Colab's "Transport endpoint is not connected"), the script stops at once with
exit code 2 instead of marking every remaining home as an error.
--homes-file limits the run to the ids listed in a text file, one per line.

All thresholds are command-line options; defaults are first picks to be tuned
after looking at day_quality.csv, not established values.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import os
import gc

import numpy as np
import pandas as pd
from pandas.api.types import union_categoricals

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


def rss_mb():
    """Current resident memory of this process, in MB (Linux only; 0 elsewhere)."""
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6
    except Exception:
        return 0.0


def _compact(chunk):
    """Turn one chunk of raw string columns into compact columns (~12 bytes a row)."""
    ts = pd.to_datetime(chunk["date"] + " " + chunk["time"], errors="coerce", format="ISO8601")
    out = pd.DataFrame({
        "ts": ts,
        "sensor": chunk["sensor"].astype("category"),
        "state": chunk["state"].str.strip().str.upper().astype("category"),
        "label": chunk["label"].astype("category"),
    })
    return out


def _concat_cat(frames, col):
    return union_categoricals([f[col].values for f in frames], ignore_order=True)


def load_events(path, chunksize=1_000_000):
    """Read an event file in chunks so peak memory stays bounded whatever its size.

    Only the first four fields and the first extra field (a label, if any) are kept.
    """
    sep = sniff_sep(path)
    names = ["date", "time", "sensor", "state", "label", "x2", "x3", "x4"]
    reader = pd.read_csv(path, sep=sep, header=None, names=names,
                         dtype=str, engine="c", skip_blank_lines=True,
                         on_bad_lines="skip", chunksize=chunksize)
    frames, n_raw = [], 0
    for chunk in reader:
        n_raw += len(chunk)
        frames.append(_compact(chunk))
        del chunk
    if not frames:
        df = pd.DataFrame({"ts": pd.Series([], dtype="datetime64[ns]"), "sensor": [], "state": [], "label": []})
    else:
        df = pd.DataFrame({
            "ts": pd.concat([f["ts"] for f in frames], ignore_index=True),
            "sensor": _concat_cat(frames, "sensor"),
            "state": _concat_cat(frames, "state"),
            "label": _concat_cat(frames, "label"),
        })
    del frames
    n_unparsed = int(df["ts"].isna().sum())
    df = df.dropna(subset=["ts"]).reset_index(drop=True)
    df["behavioural"] = df["state"].isin(BEHAVIOURAL_STATES)
    has_label = bool(df["label"].notna().any())
    if not has_label:
        df = df.drop(columns=["label"])
    meta = {"sep": "comma" if sep == "," else "whitespace", "rows_raw": n_raw,
            "rows_unparsed_ts": n_unparsed, "extra_column": "label" if has_label else None}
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


# ---------------------------------------------------------------- main
def home_id(path):
    return re.split(r"[._]", path.name)[0]


class MountLost(RuntimeError):
    pass


def is_mount_error(e):
    # ENOTCONN (107): Colab's Drive FUSE mount dropped; ESTALE (116), EIO (5) are its cousins.
    return isinstance(e, OSError) and e.errno in (5, 107, 116)


def audit_one(h, f, a, floorplans, labeled, per_home):
    df, meta = load_events(f)
    dq = day_quality(df, a)
    row, gap_rows = home_checks(h, df, meta, dq, a)
    row["has_floorplan"] = h.lower() in floorplans
    row["has_labeled_file"] = h.lower() in labeled
    if not dq.empty:
        dq.insert(0, "home", h)
    ls = label_summary(h, labeled.get(h.lower()))
    inv = sensor_inventory(h, df)
    n_rows = len(df)
    del df
    gc.collect()
    # write the parts first, the summary last: a home counts as done only once its summary exists
    dq.to_csv(per_home / f"{h}.days.csv", index=False)
    gap_rows.to_csv(per_home / f"{h}.gaps.csv", index=False)
    inv.to_csv(per_home / f"{h}.sensors.csv", index=False)
    if ls:
        pd.DataFrame([ls]).to_csv(per_home / f"{h}.labels.csv", index=False)
    pd.DataFrame([row]).to_csv(per_home / f"{h}.summary.csv.tmp", index=False)
    (per_home / f"{h}.summary.csv.tmp").replace(per_home / f"{h}.summary.csv")
    return row


def combine(per_home, out, kind, name):
    parts = sorted(per_home.glob(f"*.{kind}.csv"))
    frames = []
    for x in parts:
        try:
            d = pd.read_csv(x)
        except pd.errors.EmptyDataError:
            continue
        if not d.empty:
            frames.append(d)
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(out / name, index=False)
        return pd.concat(frames, ignore_index=True)
    return pd.DataFrame()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--labeled-dir", type=Path)
    p.add_argument("--floorplan-dir", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--homes", nargs="*", help="home ids to audit (default: every file in data-dir)")
    p.add_argument("--homes-file", type=Path, help="text file with one home id per line")
    p.add_argument("--pattern", default="*", help="glob for event files (default: *)")
    p.add_argument("--redo", action="store_true", help="re-audit homes already done in --out")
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
    per_home = a.out / "per_home"
    per_home.mkdir(exist_ok=True)

    files = sorted(f for f in a.data_dir.glob(a.pattern) if f.is_file() and not f.name.startswith("."))
    want = {h.lower() for h in (a.homes or [])}
    if a.homes_file:
        want |= {ln.strip().lower() for ln in a.homes_file.read_text().splitlines()
                 if ln.strip() and not ln.startswith("#")}
    if want:
        files = [f for f in files if home_id(f).lower() in want]
        missing = want - {home_id(f).lower() for f in files}
        if missing:
            print(f"WARNING: no event file for {len(missing)} requested homes: {sorted(missing)}")
    if not files:
        sys.exit(f"No event files found in {a.data_dir} (pattern {a.pattern!r}).")

    floorplans, labeled = {}, {}
    if a.floorplan_dir and a.floorplan_dir.exists():
        for f in a.floorplan_dir.rglob("*"):
            if f.is_file():
                floorplans.setdefault(home_id(f).lower(), []).append(f.name)
    if a.labeled_dir and a.labeled_dir.exists():
        for f in a.labeled_dir.rglob("*"):
            if f.is_file():
                labeled[home_id(f).lower()] = f

    errors, n_done, n_skip = [], 0, 0
    try:
        for i, f in enumerate(files, 1):
            h = home_id(f)
            if not a.redo and (per_home / f"{h}.summary.csv").exists():
                n_skip += 1
                continue
            mb = f.stat().st_size / 1e6
            print(f"[{i}/{len(files)}] {h} ({mb:.1f} MB)", flush=True)
            try:
                audit_one(h, f, a, floorplans, labeled, per_home)
                n_done += 1
                print(f"   done; memory now {rss_mb():.0f} MB", flush=True)
            except Exception as e:
                if is_mount_error(e):
                    raise MountLost(f"{h}: {e!r}") from e
                errors.append({"home": h, "file": f.name, "error": repr(e)})
                print(f"   ERROR {e!r}", flush=True)
    except MountLost as e:
        print(f"\nSTOPPED: the file system under --data-dir or --out stopped answering ({e}).\n"
              f"Homes finished so far are kept in {per_home}. Remount Drive (or copy the data to local "
              f"disk) and run the same command again: finished homes are skipped.", flush=True)
        if errors:
            pd.DataFrame(errors).to_csv(a.out / "errors.csv", index=False)
        sys.exit(2)

    H = combine(per_home, a.out, "summary", "home_summary.csv")
    combine(per_home, a.out, "days", "day_quality.csv")
    combine(per_home, a.out, "gaps", "gaps.csv")
    combine(per_home, a.out, "sensors", "sensor_inventory.csv")
    combine(per_home, a.out, "labels", "label_summary.csv")
    if errors:
        pd.DataFrame(errors).to_csv(a.out / "errors.csv", index=False)
    with open(a.out / "audit_settings.json", "w") as f:
        json.dump({k: str(v) for k, v in vars(a).items()}, f, indent=2)

    if not H.empty:
        H = H.sort_values(["eligible", "valid_days"], ascending=[False, False])
        H.to_csv(a.out / "home_summary.csv", index=False)
    print("\n=== summary ===")
    print(f"audited now: {n_done}  skipped (already done): {n_skip}  errors: {len(errors)}  "
          f"homes in table: {len(H)}  eligible: {int(H['eligible'].sum()) if len(H) else 0}")
    if len(H):
        cols = ["home", "span_days", "days_with_any_event", "valid_days", "longest_valid_run",
                "median_events_valid_day", "n_sensor_names", "has_floorplan", "has_labeled_file", "eligible"]
        print(H[cols].head(60).to_string(index=False))
    print(f"\nTables written to {a.out}")


if __name__ == "__main__":
    main()
