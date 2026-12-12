#!/usr/bin/env python
"""Phase 1: audit every home of the CASAS free-living release (Zenodo 15708568).

    python scripts/audit_cohort.py --data-dir $LOCAL/data --labeled-dir $LOCAL/labeled_data \
        --floorplan-dir $LOCAL/floorplans --out $OUT/audit

Copy the data from Drive to the Colab disk first (notebook 01): reading thousands of files through the
Drive mount can drop it. Each home is saved in <out>/per_home/ as soon as it is done; running the same
command again skips finished homes (--redo recomputes), so a cut-short run resumes. If the file system
stops answering ("Transport endpoint is not connected"), the run stops with exit code 2.

Writes home_summary.csv, day_quality.csv, gaps.csv, sensor_inventory.csv, label_summary.csv,
audit_settings.json.
"""
import argparse
import gc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from deviation_study import config as C  # noqa: E402
from deviation_study.audit import day_quality, home_checks, label_summary, sensor_inventory  # noqa: E402
from deviation_study.casas import home_id, load_events, rss_mb  # noqa: E402

import pandas as pd  # noqa: E402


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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--labeled-dir", type=Path)
    ap.add_argument("--floorplan-dir", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--homes", nargs="*", help="home ids to audit (default: every file in data-dir)")
    ap.add_argument("--homes-file", type=Path, help="text file with one home id per line")
    ap.add_argument("--pattern", default="*", help="glob for event files (default: *)")
    ap.add_argument("--redo", action="store_true", help="re-audit homes already done in --out")
    ap.add_argument("--min-events-day", type=int, default=C.MIN_EVENTS_DAY)
    ap.add_argument("--min-active-hours", type=int, default=C.MIN_ACTIVE_HOURS)
    ap.add_argument("--max-iso-frac", type=float, default=C.MAX_ISO_FRAC)
    ap.add_argument("--pair-max-s", type=float, default=C.PAIR_MAX_S)
    ap.add_argument("--iso-quiet-s", type=float, default=C.ISO_QUIET_S)
    ap.add_argument("--gap-hours", type=float, default=C.GAP_HOURS)
    ap.add_argument("--min-valid-days", type=int, default=C.MIN_VALID_DAYS)
    ap.add_argument("--min-run-days", type=int, default=C.MIN_RUN_DAYS)
    a = ap.parse_args(argv)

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
