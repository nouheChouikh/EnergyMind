# EnergyMind

**Hourly anomaly detection for a low-voltage street: electricity theft, faulty meters and grid events, from smart-meter data.**

A home using less electricity than usual may be away, stealing, or behind a broken meter; a voltage drop may come from the grid or from one faulty meter. EnergyMind tells these apart by reading every home, every hour, against three references: its own usual behaviour, its neighbours on the same cable and phase, and the transformer meter, which measures what the whole phase received. Fixed rules handle everything with an exact definition, an Isolation Forest trained on a normal year flags what doesn't fit, and SHAP explanations turn each flag into a verdict. Every alarm says what probably happened, where, and how often that kind of claim was right in practice.

> **Status: proof of concept.** The detection library, its training pipeline and a complete evaluation are built and tested. The evaluation runs on a simulated street built from real household consumption, so the results describe the method under stated assumptions, not field performance. The operator application (stage 3) has not been started.

## Highlights

- **Hybrid pipeline:** deterministic rules, an unsupervised Isolation Forest and a SHAP-based diagnosis, each used where it is strongest.
- **Features grounded in the grid's physics:** a per-phase energy balance with a fitted cable-loss model, and voltages compared with neighbours that share the same cable and phase.
- **One code path for training and live use:** `check_hour` judges one new hour against a memory the caller keeps; training replays a full year through the same rule and feature functions, so features are computed the same way in training and in use.
- **Held-out evaluation:** tuning on practice months only, final-test months never examined, one problem type withheld until the final test, and a final-test script that refuses to run twice.
- **Per-claim confidence:** measured in practice, checked on the final test, and reported where it held and where it did not.
- **Tested and reproducible:** 241 automated tests (a warning fails them), pinned versions, and CI that rebuilds the dataset and requires it to match the committed files.

**Stack:** Python 3.12 · pandas · NumPy · scikit-learn · SHAP · PyArrow / Parquet · joblib · pytest · Jupyter · matplotlib · GitHub Actions

## How it works

```mermaid
flowchart LR
    IN["Hourly readings<br/>75 home meters + transformer meter"] --> RULES["Rules<br/>broken readings · outages<br/>transformer faults · sags, surges"]
    RULES -->|rows the rules passed| FEAT["Five features<br/>vs own usual · vs neighbours<br/>phase energy balance"]
    MEM[("Memory<br/>last 28 days, trusted hours")] --> FEAT
    FEAT --> FOREST["Isolation Forest<br/>score below T: flagged"]
    FOREST --> DIAG["Diagnosis<br/>two main SHAP reasons → verdict"]
    DIAG --> NAME["Suspected homes<br/>24-hour drop matching"]
    RULES --> OUT["Alarms<br/>verdict · how unusual · confidence"]
    NAME --> OUT
    OUT -->|alarms stay untrusted| MEM
```

**Learning, once, on a normal year (2018).** Each phase's cable losses are fitted as `a + b × energy²` by linear regression, on hours no rule flagged. The year is then replayed hour by hour through the same rule and feature code as live; with no forest yet, an hour is trusted when no rule caught it. The forest trains on the 606,450 trusted home-hours; it doubles from 100 trees until 95% of its flags stay the same (1,600 trees), and the threshold T is set where 0.1% of training rows score below it. The trained model and its first memory are committed in `detection/outputs/saved_model/`.

**Every hour** ([`hourly_check.py`](detection/detector/hourly_check.py)):

1. **Rules** catch missing, stuck and impossible readings, outages and transformer-meter faults; those rows never reach the forest. Voltage sags and surges are a rule too, with limits learned from 2018.
2. **Five features** describe each home: its consumption against its usual (log₂ of the ratio), its voltage gap with its neighbours against its usual gap, its phase's unexplained energy (%), its phase's transformer voltage against its usual, and the hour. A usual is the median of the same hour on the same type of day over the last 28 days.
3. **The Isolation Forest** scores each home-hour; a score below T flags it.
4. **The diagnosis** matches the flag's two main SHAP reasons to a verdict through a short [pattern table](detection/detector/diagnosis/verdict_patterns.py): energy missing on the phase (theft suspected), meter voltage drift, real change in use (logged, no alarm), or unknown (a person decides).
5. **Suspected homes:** when energy is missing, the homes whose drop over the last 24 hours matches it within 30%.
6. **Scores:** each alarm carries how unusual it is (the share of training rows that were less strange) and its claim's confidence.
7. **Trust:** alarms are marked untrusted, so they never feed the usuals.

## Design decisions

- **Rules before machine learning.** What has an exact definition is cheaper, more precise and easier to explain as a rule, and keeping broken readings out of the model protects its inputs. In both evaluation runs the rules named all 34 of their problems right with no false alarms; all but the stuck meters were caught in their first hour (a stuck meter takes 2 hours, because an honest meter can repeat a reading up to 3 times in a row).
- **Unsupervised, trained on normal data.** Labelled theft examples are scarce and only cover known patterns. An Isolation Forest needs no labels, so it can flag problems nobody described; the final test checks this with a withheld problem type.
- **Relative features.** Raw kWh and volts move with the season, the hour and the position on the cable. Reading each home against its own usual, its neighbours (who share the grid's swings) and the transformer meter (which sees the whole phase) leaves mostly what is specific to that home. Consumption is a log₂ ratio, so halving and doubling sit equally far from normal.
- **A memory that protects itself.** Usuals come from trusted hours only. Hours caught by a rule or an alarm are left out, so a problem cannot become the baseline while it is being reported.
- **SHAP as decision input.** The two main reasons feed a short, documented pattern table instead of being shown as decoration. A home using far less while every kWh is accounted for is a real change in use; the same drop with energy missing on its phase is suspected theft.
- **Confidence per claim.** Each claim's confidence is (right + 1) / (alarms + 2), counted in practice. "Energy is missing on this phase" and "the thief is among these homes" are scored separately, because the first can be right while the second is wrong.

## Evaluation

**Data** ([data card](dataset/data/README.md)). The street is built from the real hourly consumption of 75 Spanish homes (GoiEner smart-meter data, 2018–2019), placed on 3 cables and 3 phases. Voltages, currents, cable losses and the transformer meter are simulated with stated physics. 2018 is left normal for learning. 2019 holds 125 problems of 13 types planted from written recipes: thefts, meter faults, missing data, outages, voltage sags and surges, and real changes in use (holidays, new air conditioners) that must not raise alarms. An answer key lists them; the detector never reads it.

| Period | Months | Problems | Role |
|---|---|---|---|
| Learning | 2018 | none | training |
| Practice | odd months of 2019 | 57 | every tuning decision |
| Final test | even months of 2019 | 68, including 9 over-reporting meters: a type absent from practice, with no rule or pattern written for it | run once, at the end |

The final test ran a second time after a fix to the scoring code, which had counted an alarm on the withheld problem as a wrong verdict. The detector was unchanged and produced the same 730 alarms.

**What practice changed.** Each fix came from evidence in a practice report:

| Evidence | Change | Effect in practice |
|---|---|---|
| The forest scored a −3 V and a −45 V transformer-voltage move alike; its 44 sag and surge alarms were all wrong | sags and surges became a rule, with limits learned from 2018 | all 6 named right in their first hour |
| Cold evenings shift a healthy meter's voltage gap: 73 false drift alarms in November | a drift must also show at night | drift alarms: 117 (102 false) → 15 (5 false) |
| Honest phases are slightly off: 43 false energy-missing alarms, at 0.65–1.44% | energy counts as missing only above 1.04%, 2018's 99.9th percentile | 43 → 7 false; one theft's first alarm came after 103 hours instead of 6 |

Over the practice runs, false alarms fell from 179 of 783 alarms (1.0 a day) to 13 of 603 (0.1 a day).

## Results

From [`practice_report.txt`](detection/outputs/practice_results/practice_report.txt) and [`final_test_report.txt`](detection/outputs/final_test_results/final_test_report.txt), drawn as charts in [`practice_results_3.ipynb`](detection/evaluation/practice_results_3.ipynb) and [`final_test_results.ipynb`](detection/evaluation/final_test_results.ipynb).

| | Practice (184 days) | Final test (181 days) |
|---|---|---|
| Problems named right | 51 of 57 | 56 of 68 |
| Rule-type problems named right¹ | 34 of 34 | 34 of 34 |
| Thefts: energy missing reported | 8 of 9 | 8 of 9 |
| Thefts: thief among the suspected homes | 4 of 9 | 4 of 9 |
| Meter voltage drifts named | 4 of 6 | 6 of 6 |
| Real changes in use left alone | 5 of 8 | 7 of 10 |
| Withheld problem caught | not in practice | 1 of 9 |
| False alarms² | 13 (0.1 a day) | 113 (0.6 a day) |

¹ Outages, missing data, impossible values, stuck meters, sags and surges. ² Alarms that fell on no fault; an alarm about a phase counts as falling on any problem of that phase. *Named right:* an alarm on the problem gave the expected verdict; a real change in use counts when no alarm fell on it, the withheld problem when any did.

| Claim | Confidence from practice | Right in the final test |
|---|---|---|
| Energy is missing on the phase | 96% | 94% (134 of 142) |
| The meter's voltage reading drifts | 76% | 100% (63 of 63) |
| The thief is among the suspected homes | 75% | 58% (40 of 69) |

What the final test shows:

- **The forest reacts to the unknown, but points at the wrong home.** No rule or pattern describes over-reporting, yet during all 9 cases the forest raised "unknown" alarms on the faulty meter's phase: 108 alarms, when "unknown" appeared only once elsewhere in 181 days and never in practice. The anomaly sat in the phase's energy balance, which every home on the phase shares, so 107 of those alarms named a neighbour. By the strict count only 1 of 9 was caught, and these alarms make up 107 of the 113 false alarms.
- **Naming the thief is the weak point:** the thief was among the suspects for 4 of 9 thefts and for none of the 6 subtle thefts across both runs, and the suspects' confidence fell from 75% to 58%.
- **Slow problems are caught late:** the drifts' median first alarm came 2 to 6 days after they began.

## Limitations

- **Simulated physics.** The consumption is real, but the homes were never neighbours, and voltages, currents, losses and the transformer meter follow simple formulas; problems follow clean recipes. Results are best read as an upper bound.
- **Small thefts are caught late,** since energy counts as missing only above 1.04% of the phase's energy.
- **A drift visible in one feature only can be missed:** the forest's score stops dropping once a single feature is far off. Two drifting meters in practice were never flagged. A night-gap rule would have caught them, but it fired on 34 nights of healthy homes for 47 nights of drifting ones, so it was not added.
- **Not built:** grouping hourly alarms into incidents, explanation cards, operator feedback, and the operator application. The detector is a library; nothing runs live yet.

The full list, with the numbers behind each limit, is in [`detection_plan.md`](detection/detection_plan.md) under "Known limits of the MVP". The plan's next steps include 24-hour averages for small, slow problems, naming homes by the hour-by-hour shape of the missing energy, and new forest features, each validated in a new test.

## Repository

```
dataset/                   stage 1: the dataset
├── builder/               seeded build script; every setting in config.py
└── data/                  system inputs, answer key (grading only), data card
detection/                 stage 2: the detection system
├── detector/              the library: preparation, rules, features, forest, diagnosis, confidence, hourly check
├── evaluation/            learning, practice and final-test scripts, and the results notebooks
├── outputs/               the committed trained model and reports
├── tests/                 241 automated tests on small synthetic data
└── detection_plan.md      the design, its reasons and its known limits
.github/workflows/ci.yml   on every pull request: dataset reproducibility check and detection tests
```

[`detection/README.md`](detection/README.md) is the detailed build guide: the code layout, the rules the code follows, and each part's checks on real data.

## Run it

Python 3.12.10, with pinned versions. From the repository root:

```bash
pip install -r detection/requirements.txt
pip install -e detection
python -m pytest detection/tests
```

The trained model, the reports and the notebooks (with their charts) are committed, so the results can be read without running anything. To run the pipeline again:

```bash
python detection/evaluation/run_learning.py     # learns from 2018 (about 30 minutes)
python detection/evaluation/run_practice.py     # replays 2019 and judges the practice months
python detection/evaluation/run_final_test.py   # judges the final-test months; refuses to run if its results exist
```

Rebuilding the dataset: `pip install -r dataset/builder/requirements.txt`, then `python dataset/builder/build_dataset.py` (see [`dataset/README.md`](dataset/README.md)).

## Licence and credit

- Code: MIT ([`LICENSE`](LICENSE)).
- Data derived from GoiEner smart meters data (University of Deusto and GoiEner, [doi:10.5281/zenodo.7362094](https://doi.org/10.5281/zenodo.7362094)), shared under CC BY-SA 4.0.
- Temperatures: Open-Meteo, CC BY 4.0.
