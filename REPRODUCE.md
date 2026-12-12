# Reproducing the study

All steps run on Google Colab (`notebooks/`, in order) with outputs on Google Drive. Data are copied from Drive to
the Colab disk first; every long step resumes where it stopped.

## Phase 1: audit, cohort, splits (`notebooks/01_phase1_audit_and_splits.ipynb`)

| Step | Command | Output | Runtime |
| --- | --- | --- | --- |
| Copy | `rsync -a <Drive>/casas-free-living/ /content/casas/` | local copy of `data/`, `labeled_data/`, `floorplans/` | minutes |
| Audit | `audit_cohort.py --data-dir ... --labeled-dir ... --floorplan-dir ... --out <OUT>/audit` | `home_summary.csv`, `day_quality.csv`, `gaps.csv`, `sensor_inventory.csv`, `label_summary.csv`, `per_home/` | CPU, under an hour |
| Check | `build_cohort.py --audit <OUT>/audit --check` | must print *rebuilt splits match the committed ones* | seconds |
| Candidates | `build_cohort.py --audit <OUT>/audit --out <OUT>/cohort` | `cohort_candidates.csv`, `duplicate_pairs.csv` and a copy of the splits | seconds |

Expected: 189 homes audited, 154 eligible; 77 single-resident eligible, 72 after merging duplicate IDs, 48 with a
window of >= 84 valid days (35 Tier A with labels, 13 Tier B); 16,582 train + validation + test home-days.

## Phase 2: injection pilot (`notebooks/02_phase2_injection_pilot.ipynb`)

| Run | Homes | Command | Result |
| --- | --- | --- | --- |
| v1 | hh104 rw107 tm008 | `archive/phase2_v1/phase2_trivial_floor.py` | NO-GO; floors at chance level (few positives, best-of-6 feature chosen with the labels) |
| v2 | hh104 rw107 tm008 | `archive/phase2_v2/phase2_pilot_v2.py` | NO-GO (omission, spatial pass); timing sizes collapsed to 15 min, reference diluted |
| v3 | hh118 rw103 tm019 | `run_pilot.py --homes hh118 rw103 tm019 --seeds 5` | NO-GO (omission, spatial pass): the reported result |

v3 medium, count-matched, median over homes (floor / reference AUC): spatial 0.50 / 0.64, omission 0.50 / 0.71,
drift 0.65 / 0.77, timing shift 0.82 / 0.95 (circular), night 0.73 / 0.70, duration 0.61 / 0.53.

## Phase 3: benchmark (`notebooks/03_phase3_benchmark.ipynb`)

`run_benchmark.py --fold 0` (10 homes, 10 seeds) first; `decision.json` applies the rule fixed in `config.py`
(`CONTINUE_*`) before the run. Detectors: floor (one trivial feature chosen on validation labels), maxz,
Isolation Forest (200 trees), window_shift (7-day mean of signed robust z). Thresholds: quantiles of validation
scores (1 alarm per 7 / 30 days). Outputs per home and pooled: AUPRC, AUROC, recall at each budget, realised
alarms per clean week; `excess_over_floor.csv` gives the paired Wilcoxon test per family and detector (Holm over
the medium, count-matched cells).

## Known sources of variation

- **Room of a sensor** comes from its mapped name (`rooms.py`); names that match no known room word are their own
  room. Check `home_scales.csv` (`target_room`) for each home.
- **Cohort membership** depends on the resident counts copied from the Zenodo record (`homes/residents.csv`); the
  record lists `mv101`, the data has `mv001` (left out as unknown).
- **pandas versions**: the audit was run with pandas 2.x on Colab; `build_cohort.py --check` detects any change in
  the splits.
