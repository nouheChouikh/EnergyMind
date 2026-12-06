# Stage 2: the detection system

This folder builds EnergyMind's detection system and measures how right it is on the stage 1 dataset. It hands two things to the operator app (stage 3): the detector's functions and the saved model. It never runs live itself: the operator app's backend will call it once per hour.

The design (what the system does and why) is in [`detection_plan.md`](detection_plan.md).

## What's here

| Folder or file | Content |
|---|---|
| `detector/` | the detection system: a library used by evaluation now, and by the operator app's backend later. It never opens data files: callers pass tables in and get results back |
| `evaluation/` | the three scripts that run the detector on the dataset (learning on 2018, practice and final test on 2019), the code they share in `shared/`, and the notebooks that show each run's results in charts |
| `outputs/` | what the scripts generate: the saved model and the two reports. Never edited by hand (see [`outputs/README.md`](outputs/README.md)) |
| `tests/` | automatic checks of the code, on small made-up data |
| `detection_plan.md` | the design |
| `requirements.txt` | the exact library versions used |
| `pyproject.toml` | makes `detector/` installable as a library |

## Layout

```
detection/
├── detector/                       the detection system
│   ├── __init__.py                 front door: the functions callers use
│   ├── settings.py                 every value chosen by people
│   ├── data_formats.py             what goes in (one hour of readings) and what comes out
│   ├── trained_model.py            what learning produced, plus what is stored with it; save and load
│   ├── learning.py                 learn(): normal history → trained model, with the first memory
│   ├── hourly_check.py             check_hour(): the new hour + the memory the caller keeps → results
│   ├── trust.py                    which home and phase rows may feed "usual"
│   ├── preparation/                tables.py, input_checks.py
│   ├── rules/                      home_rules.py, street_rules.py, findings.py (all rules, in order)
│   ├── features/                   losses_regression.py, usual.py, voltage_gap_with_neighbours.py, forest_table.py
│   ├── forest/                     forest_training.py, forest_scoring.py
│   ├── diagnosis/                  shap_reasons.py, verdict_patterns.py, home_naming.py
│   └── incidents/                  confidence.py
├── evaluation/
│   ├── run_learning.py             learns from 2018 → outputs/saved_model/
│   ├── run_practice.py             practice months → outputs/practice_results/
│   ├── run_final_test.py           final-test months → outputs/final_test_results/ (once)
│   ├── practice_results_1.ipynb    the charts of the first practice run (outputs/practice_results_1/)
│   ├── practice_results_2.ipynb    of the second (outputs/practice_results_2/)
│   ├── practice_results_3.ipynb    of the last (outputs/practice_results/)
│   ├── final_test_results.ipynb    the charts of the final test (outputs/final_test_results/)
│   └── shared/                     paths, dataset_files, replay, answer_matching, measures,
│                                   report_writing
├── outputs/                        generated: saved_model/, practice_results/ (the latest practice run),
│                                   practice_results_1/ and _2/ (the first two), final_test_results/
└── tests/                          conftest.py (shared test data), test_boundaries.py, and one test file
                                    per part of the code
```

## Where each plan step lives

| Plan step | Where |
|---|---|
| 1. Prepare the data | `detector/preparation/` |
| 2. Rules for definitions | `detector/rules/` |
| 3. The losses regression | `detector/features/losses_regression.py` |
| 4. The five features | `detector/features/`; the trust rule in `detector/trust.py` |
| 5. Train the Isolation Forest | `detector/forest/` |
| 6. Explain and diagnose each flag | `detector/diagnosis/` |
| 7. Incidents, scores, explanation card | the confidence: `detector/incidents/confidence.py`; incidents, the unusualness and the card are not built |
| 8. Operators and feedback | not built |
| 9. The hourly loop | `detector/hourly_check.py` handles one hour; the loop over hours, which keeps the memory, is `evaluation/shared/replay.py` now, the operator app's backend later |
| 10. Learning, practice, final test | `detector/learning.py` and the three `evaluation/run_*.py` scripts |
| 11. Later improvements | not built yet |

## Rules

1. The detector never opens a data file. Only `detector/trained_model.py` writes and reads files: the saved model, in a folder the caller chooses.
2. The detector never sees the grading files (answer key, problem-free copies) and never uses the `period` column, which STEG doesn't send. `evaluation/shared/dataset_files.py` removes that column before feeding the detector.
3. Only `evaluation/` reads `dataset/data/`. The answer key is read by `dataset_files.py` and used only by `answer_matching.py`.
4. Values chosen by people live in `detector/settings.py`; values learned from data live in the saved model.
5. Evaluation uses the detector, never the other way round.
6. Generated files live in `outputs/`, never next to the code.
7. The final test runs once and changes nothing, not even the confidence: `run_final_test.py` refuses to run if `outputs/final_test_results/` already exists.

`tests/test_boundaries.py` checks rules 1, 2 and 5 automatically.

## Set up (once)

From the repository root, with `.venv` active:

```
pip install -r detection/requirements.txt    the exact library versions
pip install -e detection                     makes `import detector` work; code edits apply immediately
```

## Run

```
python detection/evaluation/run_learning.py      learns from 2018 → outputs/saved_model/
python detection/evaluation/run_practice.py      practice months → outputs/practice_results/ (as often as needed)
python detection/evaluation/run_final_test.py    final-test months → outputs/final_test_results/ (once, at the very end)
python -m pytest detection/tests                 the automatic checks
```

Every pull request into `main` also runs these tests on GitHub (the "Detection tests" job in `.github/workflows/ci.yml`).

## Status

Two words, used the same way everywhere: a **step** is one of the 11 steps of `detection_plan.md` (what the system does); a **part** is one row of the build order below (what gets built, in which order). One part can cover several steps.

| Part | What is built | Plan steps | Where | Status |
|---|---|---|---|---|
| 1 | preparation and rules | 1, 2 | `detector/preparation/`, `detector/rules/` | **built** |
| 2 | losses, trust, usual, the five features | 3, 4 | `detector/features/`, `detector/trust.py` | **built** |
| 3 | the replay of the learning year: 2018 hour by hour, giving each hour's forest table rows and trust states; then the remaining real-data checks on 2018 | 10 (learning) | `detector/learning.py` | **built** |
| 4 | the forest and the trained model: train the forest on the replay's rows, choose the number of trees, set T, score rows; save the trained model with the first memory (the last 28 days of 2018 and the last usuals) | 5, 10 (learning) | `detector/forest/`, `detector/trained_model.py`, `evaluation/run_learning.py` | **built** |
| 5 | diagnosis | 6 | `detector/diagnosis/` | **built** |
| 6 | incidents, confidence, cards | 7 | `detector/incidents/` | confidence **built**; incidents and cards not built |
| 7 | the hourly check | 9 | `detector/hourly_check.py` | **built** |
| 8 | practice | 10 (practice) | `evaluation/run_practice.py` | **built** |
| 9 | feedback | 8 | none | not built |
| 10 | the final test, at the very end | 10 (final test) | `evaluation/run_final_test.py` | **built and run** (see Results) |

Part 1 is built and tested: the homes and phases tables, the input checks, and the definition rules, combined by `rules/findings.py` into one table of findings per hour. Every rule is built for live use: it judges the new hour from the new hour plus the memory. The `evaluation/` scripts start working with part 4, which built `run_learning.py`.

Part 2 is built and tested: the losses fit, the usuals (a home's first usual also counts its unchecked hours), each home's voltage gap with its neighbours, the five features and the forest table (`features/`), and the trust states during learning (`trust.py`). Checked on the real 2018:
- the losses fit, expected losses = a + b × energy², fitted per phase: b is above 0 on every phase, so the cables' losses grow with the load;
- `phase_unexplained_energy` = (energy the transformer sent − energy the homes' meters recorded − expected losses) ÷ energy sent × 100. That is the formula's error (real losses − expected losses) as a share of the energy sent. On honest hours it stays within about ±0.75% for 98 hours out of 100, and every month's middle value is near 0%.

Part 3 is built and tested: `learning.py` runs the rules on every hour of the learning year (each hour with the 28 days before it as its memory), then replays the year hour by hour through the same functions as live (except trust, decided by the learning rule since there's no forest yet), carrying the memory and the last usuals from one hour to the next. It returns every hour's home rows with their gap and trust, every hour's phase rows with their trust, the forest table lined up row by row with the home rows, and the last usuals; the last 28 days and the last usuals are the first memory used by "2019 practice". Checked on the real 2018 (about 25 minutes):
- the forest will train on 606,450 complete rows (trusted, measured, from 29 January);
- the 0.05 kWh minimum under the consumption usual replaced the usual on 3.25% of them, mostly at night, and the year's biggest ratios are real big uses, not tiny usuals (the justification is in `detection_plan.md`, with the five features);
- each feature sits around its "as usual" value: consumption 0.99, the two voltage features 0 V, the unexplained energy 0% (as in part 2's check);
- 1.6% of the home rows are unchecked: the first 6 days of January (no usual yet) and 3 rows at the October clock change; none is untrusted.

Part 4 is built and tested: the forest (`forest/`: picking the training rows, growing the forest until doubling barely changes its flags, T, scoring), the trained model (`trained_model.py`: everything learning produced, saved one file per item and loaded back), and `learn()`, which runs the whole learning year in one call. `consumption_vs_usual` is now the log (base 2) of the ratio, so a drop gets as much room as a rise (half → −1, double → +1); the reasons are in `detection_plan.md`, with the forest. `evaluation/run_learning.py` learned from the real 2018 in 31 minutes and saved the trained model in `outputs/saved_model/` (11 files, about 31 MB):
- It read 2018 only: 657,000 home readings (75 homes × 8,760 hours), 8,760 transformer readings and 8,760 hours of context. The 2019 rows of the transformer readings and the context were cut off before learning.
- The forest trained on 606,450 rows: every trusted, measured row from 29 January, as part 3's check predicted.
- The losses fit came out as in part 2's check. b = 0.000779 (A), 0.000708 (B), 0.000821 (C): the losses grow with the load on every phase. a = 0.0001, 0.0011 and −0.0008 kWh: close to 0. Phase C's negative a puts its curve below 0 only under 0.97 kWh; phase C's quietest hour of 2018 sent 1.88 kWh, and expected losses are never below 0 anyway.
- The number of trees: learning doubled the forest from 100 trees until at least 95% of the bigger forest's flagged rows had already been flagged by the smaller one: 82.9% at 200 trees, 90.0% at 400, 91.9% at 800, then 95.2% at 1,600, the first to reach 95%. It kept those 1,600 trees, which is also the most allowed.
- T = −0.6459: 0.1% of the training rows (607 rows, the strangest of 2018) score below it. They were isolated in about 6.5 cuts or fewer, on average over the 1,600 trees (a row scoring −0.5 needs 10.2).
- The first memory: the last 28 days of 2018 (4 to 31 December: 50,400 home rows and 2,016 phase rows) and 7,344 last usuals.

Checked on the saved model:
- It loads back exactly: the loaded forest gives every training row the same score as at learning, and T comes out the same.
- Normal rows are not cut off fast: half the training rows need more than 12.2 cuts on average over the 1,600 trees (an ordinary row in a tree of 256 rows needs 10.2), 88% need 10 or more, and only 1.35% fewer than 8.
- The 607 flagged rows are the false alarms a normal year raises (learning treats 2018 as normal): about 1.8 a day. Every one has at least one clearly unusual value: a big drop or rise in use (a quarter of the usual or less, or 4 times or more), or another feature outside the middle 98% of training rows. Why the forest flagged each one needs the diagnosis's SHAP reasons. They fall on 56 of the 75 homes, but one home, H004, raises 168 of them: a case for the diagnosis, and to watch in practice.

## Results

Every number here comes from the two reports: `outputs/practice_results/practice_report.txt` (the last practice run, on the odd months of 2019: 184 days) and `outputs/final_test_results/final_test_report.txt` (the even months: 181 days). `evaluation/practice_results_3.ipynb` and `evaluation/final_test_results.ipynb` draw them as charts.

The final test ran on 5 December 2026. It ran a second time on 6 December, with the detector unchanged, after one fix to how alarms are judged: an alarm on the hidden problem now counts as right alarm by alarm too, as it already did when judging the problem. The detector gave the same 730 alarms; only the verdict of that one alarm (H006, 18 February 12:00) changed, from wrong to right.

| | Practice | Final test |
|---|---|---|
| problems named right | 51 of 57 | 56 of 68 |
| thefts: energy missing named | 8 of 9 | 8 of 9 |
| thefts: the thief among the suspected homes | 4 of 9 | 4 of 9 |
| meter voltage drifts named | 4 of 6 | 6 of 6 |
| holidays and new air conditioners left alone (no alarm) | 5 of 8 | 7 of 10 |
| hidden over-reporting caught | none in practice | 1 of 9 |
| false alarms | 13 (0.1 a day) | 113 (0.6 a day), 107 of them "unknown" alarms on neighbours of the faulty meters |

Each claim's confidence, from practice, next to how often it was right in the final test:

| Claim | Confidence (practice) | Right in the final test |
|---|---|---|
| energy is missing on the phase (`under_reporting`) | 96% | 94% (134 of 142) |
| the meter's voltage reading drifts (`meter_voltage_drift`) | 76% | 100% (63 of 63) |
| the thief is among the suspected homes | 75% | 58% (40 of 69) |

**Why the forest.** A rule or a pattern only catches a problem someone described in advance. The final test hid one problem nobody described: over-reporting, a meter that counts more than its home uses. No rule and no pattern reacted to it. The forest did: during all 9 over-reporting problems, it raised "unknown" alarms on the faulty meter's phase, 108 in all.

"Unknown" is rare, and that is what makes it useful. Outside the hidden problems, the forest gave it once in the final test's 181 days, and never in the 184 days of practice. So an "unknown" alarm says that something nobody described is happening, even though it doesn't point at the right home: the strange number belonged to the whole phase, so 107 of the 108 alarms named a neighbour, and by the strict count only 1 of the 9 problems was caught.

In an operator app that groups alarms by phase, these alarms would gather on one phase: several homes in the same hour in 4 of the 9 problems, one or two alarms in the others. Because "unknown" almost never happens, the operator would wonder what is going on in that phase, and experts would look into it.

This project is a proof of concept. A future improvement is to give the forest more features and test each one in a new test: more features could let it notice more kinds of problems, but a feature that adds nothing wastes some of the forest's random cuts, so each one has to earn its place.

What the system can't do yet, with the numbers behind each limit, is in [`detection_plan.md`](detection_plan.md), under "Known limits of the MVP".
