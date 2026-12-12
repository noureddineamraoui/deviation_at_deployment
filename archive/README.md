# Phase 2 code as run, v1 and v2

Kept so the two NO-GO runs reported in the paper can be reproduced exactly. Each folder runs on its own:

    python archive/phase2_v1/phase2_trivial_floor.py --data-dir ... --splits splits/split_days.csv --homes hh104 rw107 tm008 --out ...
    python archive/phase2_v2/phase2_pilot_v2.py      --data-dir ... --splits splits/split_days.csv --homes hh104 rw107 tm008 --out ...

| Version | Design | Why it could not answer the question |
| --- | --- | --- |
| v1 | 5 % of test days injected; fixed sizes in minutes; floor = best of 6 features picked with the labels | 2-14 injected days per home: on random labels the best-of-6 AUC is already 0.63-0.78, the observed floors were 0.69-0.79 |
| v2 | paired clean / injected days; held-out floor; kNN reference; sizes x each home's spread | "first event after 04:00" fell at 04:00-05:00 almost every day in hh104 and tm008: timing sizes collapsed to 15 / 30 / 45 min and the shift never moved the feature; the kNN reference diluted a one-feature change across ~100 |
| v3 | morning onset; max-|z| reference; gate unchanged; new homes | (current code, `scripts/run_pilot.py`) |
