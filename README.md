# Deviation at Deployment

Code for the study **"Deviation at Deployment: A Leakage-Aware, Multi-Home Benchmark for Behavioural Deviation and
Change Detection in Smart Homes"** (N. Amraoui, LIAM, University of M'Sila; in preparation).

Smart homes promise early warning of health decline by spotting when a resident's routine departs from their own
norm. The evidence rests on a handful of homes, injected anomalies that a daily event count already gives away, and
splits that let test information shape the model. This repository audits the public CASAS free-living release,
freezes a single-resident cohort with chronological, embargoed splits, and measures every injected deviation against
a trivial-detector floor before any model is credited with finding it.

## Phases

| Phase | What | Status |
| --- | --- | --- |
| 1 | Audit of all 189 homes; cohort (48 single-resident homes) and frozen splits | done (`notebooks/01_phase1_audit_and_splits.ipynb`, `splits/`) |
| 2 | Injection engine; trivial floor and reference; go/no-go gate | done: NO-GO on the confirmation homes (see below) |
| 3 | Benchmark: detectors against the trivial floor; first fold of 10 homes, then all 48 | running (`notebooks/03_phase3_benchmark.ipynb`) |
| 4 | Leakage ablation and real-drift test (layout changes) | planned |

**Phase 2 outcome.** The gate (medium size, count-matched: trivial floor < 0.80 and reference >= floor + 0.05 in >= 3
of 5 one-day families) failed in v1 and v2 for measurement reasons documented in `archive/README.md`, and in v3 on
three homes not used before (omission and spatial pass). Phase 3 therefore reports every detector per family next to
the trivial floor, with circular cells marked, and credits only what a detector achieves above the floor.

## Repository layout

```
src/deviation_study/   library code
  config.py              every threshold and rule of the study (each choice of ours is commented)
  casas.py               read one home of the mapped-name release, in chunks (~12 bytes per event)
  audit.py               Phase 1 checks: day quality, outages, clock problems, sensor layout, labels
  cohort.py              residents, duplicate IDs, study windows, cohort rule
  splits.py              chronological 60/20/20 with 7-day embargo, cross-home folds; frozen in splits/
  rooms.py               room of a mapped sensor name
  injections.py          six deviation families x three sizes x raw / count-matched
  features.py            label-free day features; trivial floor and reference scores
  pilot.py               Phase 2 pilot (paired design) and gate
  benchmark.py           Phase 3: injected val/test days, detectors, thresholds from validation, excess over the floor
scripts/
  audit_cohort.py        Phase 1 audit of every home (resumable; stops cleanly if the Drive mount drops)
  build_cohort.py        cohort + splits from the audit; --check compares with the committed splits/
  run_pilot.py           Phase 2 pilot on chosen homes
  run_benchmark.py       Phase 3 benchmark on a fold, a list of homes or all homes (resumable)
  env_report.py          record package and GPU versions
homes/residents.csv    residents per home, copied from the Zenodo record's table (192 rows)
splits/                frozen cohort and splits (commit once, never change)
notebooks/             Colab notebooks, in order
archive/               Phase 2 v1 and v2 code exactly as run (for the record)
tools/make_mock_casas.py   a small fake release (with a duplicate home and a broken one) for tests
tests/                 end-to-end test on mock data (pytest -q)
```

## Installation

```bash
git clone https://github.com/noureddineamraoui/deviation_at_deployment.git
cd deviation_at_deployment
pip install -r requirements.txt
export PYTHONPATH=$PWD/src
pytest -q            # mock data: checks audit, cohort, splits and pilot in about 10 s
```

## Data

The CASAS data are not redistributed here. The study uses the free-living release with sensors mapped to room
names, [10.5281/zenodo.15708568](https://doi.org/10.5281/zenodo.15708568) (`data/`, `labeled_data/`,
`floorplans/`, CC BY 4.0): it is the only release with the many single-resident homes a multi-home benchmark needs.
Two other CASAS records are not used for the core results:

- [10.5281/zenodo.16343844](https://doi.org/10.5281/zenodo.16343844): 49 homes with raw sensor IDs and
  `translatefiles.zip`. Its home list is not given on the record; once checked against the cohort it can give the
  sensor-level graph (in the mapped release several sensors of a room share one name in the older homes).
- [10.5281/zenodo.17180309](https://doi.org/10.5281/zenodo.17180309): annotated Aruba, Cairo, Milan, Tulum. Only
  Aruba is single-resident, and activity labels are not needed by the activity-free benchmark.

## Findings of the Phase 1 audit that shape the design

- **One resident, two IDs.** ihs107 = rw101, ihs108 = rw106, ihs114 = rw105 (identical daily counts on every day),
  ihs84 ~ tm001, ihs85 ~ tm002. Kept once (`config.DUPLICATE_IDS`); otherwise cross-home folds leak.
- **One name, several sensors** in the hh, kyoto, shib, aruba, milan, laval homes (10-29 % of events repeat the
  previous state of the same name): rooms, not sensors, are the graph nodes in this release.
- **Layout changes** (sensors added or removed > 30 days from the ends) in 82 eligible homes: study windows stop at
  them, and they are the real-drift markers of Phase 4.
- The Zenodo synthetic test sets of the earlier CASAS anomaly work are separable by night-time event counts alone
  (ROC AUC 0.98-1.00).

## Choices that no standard fixes

All in `config.py` and written next to the outputs that depend on them: valid-day thresholds (>= 50 events,
>= 6 active hours, < 50 % isolated pairs), eligibility (>= 56 valid days, a run of >= 28), the 84-valid-day window,
60/20/20 with a 7-day embargo, the injection sizes (1/2/3 x each home's own spread) and the gate. Cejudo et al. 2025's
users csh101-csh130 are assumed to be hh101-hh130.

## AI assistance

Parts of this code and of the study design were developed with the assistance of Claude Opus 5.5 (Anthropic). The
author reviews the design and the code, runs the experiments and checks the results.

## Contact

Noureddine Amraoui, Laboratory of Informatics and Its Applications (LIAM), University of M'Sila, Algeria.
