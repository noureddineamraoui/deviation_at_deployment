"""End-to-end test on mock data (no real data, no network): audit, cohort and splits, Phase 2 pilot,
plus unit checks of the injections. Run: pytest -q"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def sh(*args):
    r = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return r.stdout


def test_end_to_end(tmp_path):
    mock, out = tmp_path / "mock", tmp_path / "out"
    sh("tools/make_mock_casas.py", "--out", mock)
    sh("scripts/audit_cohort.py", "--data-dir", mock / "data", "--out", out / "audit")
    log = sh("scripts/audit_cohort.py", "--data-dir", mock / "data", "--out", out / "audit")   # resume
    assert "skipped (already done): 3" in log
    H = pd.read_csv(out / "audit" / "home_summary.csv").set_index("home")
    assert H.loc["mock01", "eligible"] and not H.loc["mock03", "eligible"]
    sh("scripts/build_cohort.py", "--audit", out / "audit", "--residents", mock / "residents.csv",
       "--out", out / "splits")
    dup = pd.read_csv(out / "splits" / "duplicate_pairs.csv")
    assert {("mock01", "mock02")} <= set(zip(dup.home_a, dup.home_b))          # duplicate release found
    sd = pd.read_csv(out / "splits" / "split_days.csv", parse_dates=["day"])
    one = sd[sd.home == "mock01"]
    for a, b in [("train", "val"), ("val", "test")]:                            # chronological, embargoed
        gap = (one[one.split == b].day.min() - one[one.split == a].day.max()).days
        assert gap > 7, (a, b, gap)
    sh("scripts/run_pilot.py", "--data-dir", mock / "data", "--splits-dir", out / "splits",
       "--homes", "mock01", "--seeds", 1, "--out", out / "pilot")
    S = pd.read_csv(out / "pilot" / "summary.csv")
    assert set(S.family) == {"timing_shift", "duration", "omission", "night", "spatial", "drift"}
    assert S.floor_auc.between(0, 1).all() and S.reference_auc.between(0, 1).all()
    assert (S[S.variant == "count_matched"].mean_count_change.abs() < 5).all()   # count matching holds
    sh("scripts/run_benchmark.py", "--data-dir", mock / "data", "--splits-dir", out / "splits",
       "--homes", "mock01", "--seeds", 2, "--out", out / "bench")
    B = pd.read_csv(out / "bench" / "cells_all.csv")
    assert set(B.detector) == {"floor", "maxz", "iforest", "window_shift"}
    assert B.auprc.dropna().between(0, 1).all() and (out / "bench" / "decision.json").exists()


def test_count_matched_keeps_daily_total():
    from deviation_study.injections import HomeContext, inject_day
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 86000, 2000))
    sens = rng.choice(["KitchenASink", "LivingRoomAChair", "BathroomAToilet", "BedroomABed"], 2000)
    day = pd.DataFrame({"ts": pd.Timestamp("2020-01-01") + pd.to_timedelta(t, unit="s"), "sensor": sens,
                        "state": np.where(np.arange(2000) % 2, "OFF", "ON")})
    ctx = HomeContext({0: day})
    for fam, mag in [("duration", 30), ("omission", 0.5), ("night", 20)]:
        new, ok = inject_day(day, fam, mag, "count_matched", np.random.default_rng(1), ctx)
        assert ok and len(new) == len(day), fam
        raw, _ = inject_day(day, fam, mag, "raw", np.random.default_rng(1), ctx)
        assert len(raw) != len(day), fam


def test_morning_onset_and_rooms():
    from deviation_study.injections import morning_onset
    from deviation_study.rooms import sensor_room
    s = np.array([1 * 3600, 1.1 * 3600, 3.5 * 3600, 7 * 3600, 7.01 * 3600, 9 * 3600])
    assert morning_onset(s) == 7 * 3600                 # after the longest quiet gap ending 03-12 h
    assert sensor_room("KitchenASink") == "KitchenA"
    assert sensor_room("LivingRoomAChair") == "LivingRoomA"
    assert sensor_room("Bedroom") == "Bedroom"
