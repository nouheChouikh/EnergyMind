# EnergyMind

EnergyMind is a detection system for a neighbourhood's smart-meter readings. Every hour it checks each home's reading, tells a grid event (an outage, a voltage sag) from a problem at one home (a broken meter, energy theft), and gives its verdict with a confidence and a plain explanation. It compares every home with its neighbours, with its own usual behaviour, and with the meter at the transformer.

## Status

| Stage | Folder | What | Status |
|---|---|---|---|
| 1. Dataset | `dataset/` | a simulated street built from real smart-meter data, with documented injected problems | done |
| 2. Detection | `detection/` | rules, an energy balance, an Isolation Forest, explanations and diagnosis | in progress: the rules, the energy balance and the Isolation Forest are built, and the model has learned from 2018; explanations and diagnosis are next (see [`detection/README.md`](detection/README.md)) |
| 3. Operator app | `operator_app/` (created when the work starts) | an Angular app where operators follow incidents and give their decisions | later |

## Repository map

```
dataset/                  stage 1: the dataset
├── README.md             guide to this stage: how to rebuild it, what each step does
├── builder/              the code that builds data/ (config.py holds every setting and every file path)
├── data/                 the dataset itself; its README.md is the data card
│   ├── system_inputs/    what a utility would send: the only files the detection system reads
│   ├── grading/          answer key and problem-free copies: for scoring only
│   └── sources/          what the dataset is built from
└── exploration/          the exploration notebook and its charts
detection/                stage 2: the detection system
├── README.md             guide to this stage: what each part does, how to run it
├── detection_plan.md     the design to build from
├── detector/             the detection system itself: used by evaluation now, by the operator app later
├── evaluation/           runs the detector on the dataset: learning, practice, final test
├── outputs/              what evaluation generates: the saved model and the reports
└── tests/                automatic checks of the code
```

## The dataset
- Real hourly consumption of Spanish homes (GoiEner smart meter data), cleaned and assembled into one simulated low-voltage street of 75 homes.
- Simulated voltage, current and a meter at the transformer, computed with simple, stated physics.
- Temperature, weekends and holidays for every hour.
- 2018 is normal, for learning. Problems are injected into 2019, each listed in an answer key so detection can be measured: grid events (outages, voltage sags and surges), missing, broken or drifting readings, theft, real changes in use that must not raise alarms (a holiday away, a new air conditioner), and one type held back for the final test, to test unseen problems.

Numbers, formulas and limits are generated with the data: see the data card [`dataset/data/README.md`](dataset/data/README.md), the recipes `dataset/data/grading/problem_recipes.md` and the checks `dataset/data/dataset_checks_report.txt`.

**Grading files:** `dataset/data/grading/` holds the answer key and the same street without problems. These files are only for grading; the detection system never reads them.

## How detection works
- **Rules** catch what has a clear definition: missing, stuck or impossible readings, outages, a broken transformer meter.
- **An energy balance** on each phase compares what the transformer sent with what the homes' meters recorded, after the expected cable losses.
- **An Isolation Forest** learns from a normal year what ordinary hours look like, and flags a home's hour that doesn't fit, including problems nobody wrote a rule for.
- **Explanations and diagnosis** (next) will say why each flag was raised and what it probably is, grouped into incidents with a confidence.

The design and its reasons: [`detection/detection_plan.md`](detection/detection_plan.md).

## Reproduce the dataset
Tested with Python 3.12.10 and the exact library versions pinned in `dataset/builder/requirements.txt`. From the repository root:

```
pip install -r dataset/builder/requirements.txt
python dataset/builder/build_dataset.py
```

This rebuilds the dataset and runs the checks and the notebook; the same seed gives the same dataset. To redo the cleaning from the original archive, put `imp-pre.tzst` and `metadata.csv` from Zenodo record 7362094 in `dataset/data/sources/goiener_download/` and run `python dataset/builder/build_dataset.py --from-raw`. Details in [`dataset/README.md`](dataset/README.md).

## Run the detection
After the set-up in [`detection/README.md`](detection/README.md), from the repository root:

```
python detection/evaluation/run_learning.py    learns from 2018 and saves the trained model (about 30 minutes)
python -m pytest detection/tests               the automatic checks
```

The trained model is committed in `detection/outputs/saved_model/`, so learning only needs running again after a change.

Every pull request into `main` runs two checks on GitHub ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)): it rebuilds the dataset and checks that it matches the committed files, and it runs the detection tests.

## Licences and credit
- Code: MIT (`LICENSE`).
- Data derived from GoiEner smart meters data (University of Deusto and GoiEner, doi:10.5281/zenodo.7362094), shared under CC BY-SA 4.0.
- Temperatures: Open-Meteo, CC BY 4.0.
