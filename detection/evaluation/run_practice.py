"""Replays 2019 through the detector and measures it on the practice months (the odd months).

Run from the repository root, with .venv active, as often as needed:
    python detection/evaluation/run_practice.py

What it does (about 30 minutes):
  1. loads the trained model from detection/outputs/saved_model/;
  2. reads 2019's inputs, and builds the homes table and the phases table with the street wiring the model learned on;
  3. replays every hour of 2019 in order, as live (shared/replay.py). Each hour needs the 28 days before it, so the
     final-test months are replayed too, but their alarms are dropped unread at step 4;
  4. keeps the practice months' alarms, and matches them with the practice problems of the answer key;
  5. writes the report and its two tables into detection/outputs/practice_results/;
  6. counts how often each claim of the forest's alarms was right (each verdict, and the suspected homes), and saves
     that confidence table into the saved model, where the final test and the operator app will read it.

Used to judge the system, and to try one improvement at a time if the results are bad.
"""

import time  # time.time(): the clock, in seconds, to measure how long practice takes

from detector import load_model  # the trained model, read back from its folder
from detector.incidents.confidence import confidence_table_from_alarms  # how often each claim was right
from detector.preparation.tables import build_homes_table, build_phases_table  # the two tables the hourly check reads
from detector.trained_model import save_confidence_table  # writes the confidence table into the saved model
from shared import paths  # where the saved model and the results go
from shared.answer_matching import FOUND_BY_FOREST, all_alarms, match_alarms_with_problems
from shared.dataset_files import PRACTICE_MONTHS, read_answer_key, read_practice_and_final_test_year
from shared.replay import replay_hours  # every hour of 2019, in order, as live
from shared.report_writing import write_report


def main():
    """Replays 2019, judges the practice months, writes the report, and saves the confidence table."""
    started_at = time.time()

    # 1. The trained model, as learning saved it.
    trained_model = load_model(paths.SAVED_MODEL_FOLDER)

    # 2. 2019's inputs, and the two tables the hourly check reads. The wiring is the trained model's: the model only
    #    fits the street it learned on.
    home_readings, transformer_readings, hourly_context = read_practice_and_final_test_year()
    homes_table = build_homes_table(home_readings, trained_model.street_wiring, hourly_context)
    phases_table = build_phases_table(homes_table, transformer_readings)
    print(f"Read 2019: {len(homes_table):,} home rows and {len(phases_table):,} phase rows, "
          f"from {homes_table['timestamp'].min()} to {homes_table['timestamp'].max()}")

    # 3. Every hour of 2019, in order, as live. (flush=True: show this line now, not when the script ends.)
    print("Replaying 2019 (about 30 minutes)...", flush=True)
    rule_findings, diagnoses = replay_hours(homes_table, phases_table, trained_model)

    # 4. The practice months' alarms, matched with the practice problems. (isin: is the month one of these?)
    alarms = all_alarms(rule_findings, diagnoses)
    practice_alarms = alarms[alarms["timestamp"].dt.month.isin(PRACTICE_MONTHS)]
    practice_problems = read_answer_key("practice")
    problems_with_results, alarms_with_results = match_alarms_with_problems(practice_alarms, practice_problems)
    print(f"Practice: {len(practice_problems)} problems; {len(practice_alarms):,} alarms "
          "(one per hour: a problem lasting 10 hours can give 10)")

    # 5. The report. The days judged: the different days of the practice months (184).
    is_practice_hour = homes_table["timestamp"].dt.month.isin(PRACTICE_MONTHS)
    number_of_practice_days = homes_table.loc[is_practice_hour, "timestamp"].dt.date.nunique()  # how many different days
    report_file = write_report(paths.PRACTICE_RESULTS_FOLDER, "practice", "the odd months of 2019",
                               problems_with_results, alarms_with_results, number_of_practice_days,
                               trained_model.threshold)
    print(f"Report: {report_file}")

    # 6. The confidence table, from the forest's alarms only: the rules' findings carry no confidence. One row per
    #    claim: each verdict (judged by is_alarm_verdict_right), and the suspected homes (is_thief_among_suspects).
    forest_alarms = alarms_with_results[alarms_with_results["found_by"] == FOUND_BY_FOREST]
    confidence_table = confidence_table_from_alarms(
        forest_alarms["verdict"], forest_alarms["is_alarm_verdict_right"], forest_alarms["is_thief_among_suspects"]
    )
    save_confidence_table(confidence_table, paths.SAVED_MODEL_FOLDER)
    print("Confidence table, saved into the saved model:")
    print(confidence_table.to_string(index=False))  # to_string(index=False): the table, without row numbers
    print(f"Took {(time.time() - started_at) / 60:.0f} minutes.")


# Run main() when this file is run as a script (python run_practice.py), not when another file imports it.
if __name__ == "__main__":
    main()
