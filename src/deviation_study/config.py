"""Constants for the Deviation-at-Deployment study: audit thresholds, cohort rule, split protocol,
injection magnitudes and the Phase 2 gate.

Every value marked OURS is a choice of this study (no published standard); it is recorded in the
outputs that depend on it, so a reader can see which choices are ours.
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Data: CASAS free-living release, sensors mapped to room names
# (Zenodo 10.5281/zenodo.15708568, data/, labeled_data/, floorplans/).
# ---------------------------------------------------------------------------
ZENODO_RECORD = "15708568"
BEHAVIOURAL_STATES = {"ON", "OFF", "OPEN", "CLOSE", "PRESENT", "ABSENT"}

# ---------------------------------------------------------------------------
# Phase 1: day quality (OURS)
# ---------------------------------------------------------------------------
MIN_EVENTS_DAY = 50          # a valid day has at least this many behavioural events ...
MIN_ACTIVE_HOURS = 6         # ... in at least this many distinct clock hours ...
MAX_ISO_FRAC = 0.5           # ... and fewer than half its events in isolated ON->OFF pairs
PAIR_MAX_S = 1.5             # isolated pair: OFF within 1.5 s of ON, same sensor ...
ISO_QUIET_S = 600            # ... with >= 10 min of silence before and after
GAP_HOURS = 24               # gaps longer than this are listed as outages
MIN_VALID_DAYS = 56          # home eligible: >= 56 valid days ...
MIN_RUN_DAYS = 28            # ... and a run of >= 28 consecutive valid days
LAYOUT_CHANGE_DAYS = 30      # a sensor that appears / disappears > 30 d from the ends = layout change

# Homes used by earlier papers. Cejudo 2025 names users csh101-csh130; we ASSUME they are hh101-hh130.
PRIOR_USE = {
    "saydirasulov2026": {f"hh{i}" for i in range(101, 111)},
    "cejudo2025_assumed": {f"hh{i}" for i in range(101, 131)},
}

# ---------------------------------------------------------------------------
# Cohort (OURS): single resident (homes/residents.csv, from the Zenodo record), eligible, one ID per
# resident, and a study window with >= MIN_WINDOW_VALID_DAYS valid days.
# ---------------------------------------------------------------------------
# Same resident released under two IDs (identical daily event counts; found in the Phase 1 audit).
# dropped ID -> kept ID: rw copies have labels and floor plans; ihs84/85 are longer than tm001/002.
DUPLICATE_IDS = {"ihs107": "rw101", "ihs108": "rw106", "ihs114": "rw105", "tm001": "ihs84", "tm002": "ihs85"}
WINDOW_MAX_GAP_DAYS = 3      # invalid days allowed inside a study window (masked, never used)
MIN_WINDOW_VALID_DAYS = 84   # 12 weeks: leaves a few test weeks for a per-week alarm budget

# ---------------------------------------------------------------------------
# Splits (OURS): within each home's window, valid days in date order
# ---------------------------------------------------------------------------
SPLIT_FRACTIONS = (0.6, 0.2, 0.2)   # train, validation, test (shares of valid days)
EMBARGO_DAYS = 7                     # calendar days after each cut that no split uses
N_XHOME_FOLDS = 5
SPLIT_SEED = 20261211

# ---------------------------------------------------------------------------
# Phase 2: injections (OURS)
# ---------------------------------------------------------------------------
FAMILIES = ["timing_shift", "duration", "omission", "night", "spatial", "drift"]
MAG_NAMES = ["small", "medium", "large"]
MULT = [1, 2, 3]                     # timing, duration, night, drift: 1/2/3 x the home's own spread
SHARE_MAGS = {"omission": [1 / 3, 2 / 3, 1.0],   # share of the target room's events removed
              "spatial": [0.10, 0.20, 0.40]}     # share of the day's events moved to other rooms
SCALE_CLIP = {"timing": (15, 180), "duration": (10, 180), "night": (5, 120)}   # minutes
COUNT_PRESERVING = {"timing_shift", "spatial", "drift"}
DRIFT_RAMP_DAYS = 14
PREVALENCE = 0.05                    # share of a split's days injected in the benchmark (Phase 3 on)

# Phase 2 gate (fixed before the v1 run; unchanged since)
CIRCULAR_AUC = 0.80                  # trivial-floor AUC at or above this = circular cell
GATE_MARGIN = 0.05                   # reference must beat the floor by this
GATE_MIN_FAMILIES = 3                # of the 5 one-day families, at medium size, count-matched
DEV_HOMES = ["hh104", "rw107", "tm008"]
CONFIRM_HOMES = ["hh118", "rw103", "tm019"]

# ---------------------------------------------------------------------------
# Phase 3: benchmark (OURS)
# ---------------------------------------------------------------------------
BENCH_SEEDS = 10                     # injected copies of val and test per cell, pooled per home
# Go on from the first fold (10 homes) to all 48 if, at medium size, count-matched, for at least one of
# these families some non-floor detector beats the floor's AUPRC on a majority of homes with Holm-adjusted
# one-sided Wilcoxon p < 0.05 (fixed before the first Phase 3 run).
CONTINUE_FAMILIES = ["spatial", "omission", "drift"]
CONTINUE_ALPHA = 0.05
