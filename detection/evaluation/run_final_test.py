"""Replays 2019 through the detector and measures it on the final-test months (the even months).

Run from the repository root, with .venv active, once, at the very end:
    python detection/evaluation/run_final_test.py

What it does (about 30 minutes):
  1. stops if detection/outputs/final_test_results/ already exists: the final test runs once;
  2. loads the trained model from detection/outputs/saved_model/, with the confidence table practice saved in it;
  3. reads 2019's inputs, and builds the homes table and the phases table with the street wiring the model learned on;
  4. replays every hour of 2019 in order, as live (shared/replay.py). Each hour needs the 28 days before it, so the
     practice months are replayed too, but their alarms are dropped at step 5;
  5. keeps the final-test months' alarms, and matches them with the final-test problems of the answer key (the
     held-out over-reporting included: no rule or pattern was written for it, so any alarm on it counts);
  6. writes the report and its two tables into detection/outputs/final_test_results/;
  7. checks that each claim's confidence holds up: next to practice's confidence, how often the claim was right here.
     Written into confidence_check.csv, in the same folder.

Nothing is tuned or changed here, not even the confidence table: it stays as practice saved it.
"""

import time  # time.time(): the clock, in seconds, to measure how long the final test takes

from detector import load_model  # the trained model, read back from its folder
from detector.incidents.confidence import confidence_table_from_alarms  # how often each claim was right
from detector.preparation.tables import build_homes_table, build_phases_table  # the two tables the hourly check reads
from shared import paths  # where the saved model and the results go
from shared.answer_matching import FOUND_BY_FOREST, all_alarms, match_alarms_with_problems
from shared.dataset_files import FINAL_TEST_MONTHS, read_answer_key, read_practice_and_final_test_year
from shared.replay import replay_hours  # every hour of 2019, in order, as live
from shared.report_writing import write_report


def main():
    """Replays 2019 once, judges the final-test months, writes the report, and checks practice's confidences."""
    # 1. The final test runs once: its results folder must not exist yet.
    if paths.FINAL_TEST_RESULTS_FOLDER.exists():
        raise SystemExit(f"The final test already ran: {paths.FINAL_TEST_RESULTS_FOLDER} exists. It runs once.")
    started_at = time.time()

    # 2. The trained model, as learning saved it, with practice's confidence table.
    trained_model = load_model(paths.SAVED_MODEL_FOLDER)

    # 3. 2019's inputs, and the two tables the hourly check reads. The wiring is the trained model's: the model only
    #    fits the street it learned on.
    home_readings, transformer_readings, hourly_context = read_practice_and_final_test_year()
    homes_table = build_homes_table(home_readings, trained_model.street_wiring, hourly_context)
    phases_table = build_phases_table(homes_table, transformer_readings)
    print(f"Read 2019: {len(homes_table):,} home rows and {len(phases_table):,} phase rows, "
          f"from {homes_table['timestamp'].min()} to {homes_table['timestamp'].max()}")

    # 4. Every hour of 2019, in order, as live. (flush=True: show this line now, not when the script ends.)
    print("Replaying 2019 (about 30 minutes)...", flush=True)
    rule_findings, diagnoses = replay_hours(homes_table, phases_table, trained_model)

    # 5. The final-test months' alarms, matched with the final-test problems. (isin: is the month one of these?)
    alarms = all_alarms(rule_findings, diagnoses)
    final_test_alarms = alarms[alarms["timestamp"].dt.month.isin(FINAL_TEST_MONTHS)]
    final_test_problems = read_answer_key("final_test")
    problems_with_results, alarms_with_results = match_alarms_with_problems(final_test_alarms, final_test_problems)
    print(f"Final test: {len(final_test_problems)} problems; {len(final_test_alarms):,} alarms "
          "(one per hour: a problem lasting 10 hours can give 10)")

    # 6. The report. The days judged: the different days of the final-test months.
    is_final_test_hour = homes_table["timestamp"].dt.month.isin(FINAL_TEST_MONTHS)
    number_of_final_test_days = homes_table.loc[is_final_test_hour, "timestamp"].dt.date.nunique()
    report_file = write_report(paths.FINAL_TEST_RESULTS_FOLDER, "final_test", "the even months of 2019",
                               problems_with_results, alarms_with_results, number_of_final_test_days,
                               trained_model.threshold)
    print(f"Report: {report_file}")

    # 7. Does each claim's confidence hold up? The final test's own counts, worked out the same way as practice's
    #    (from the forest's alarms only), put next to practice's confidence. Nothing is saved into the model.
    #    merge(how="outer"): every claim of either table, with an empty value where the other table has none.
    forest_alarms = alarms_with_results[alarms_with_results["found_by"] == FOUND_BY_FOREST]
    final_test_counts = confidence_table_from_alarms(
        forest_alarms["verdict"], forest_alarms["is_alarm_verdict_right"], forest_alarms["is_thief_among_suspects"]
    )
    practice_confidences = trained_model.confidence_table[["claim", "confidence"]].rename(
        columns={"confidence": "practice_confidence"}
    )
    confidence_check = practice_confidences.merge(
        final_test_counts[["claim", "number_of_alarms", "number_right"]], on="claim", how="outer"
    )
    confidence_check["final_test_share_right"] = confidence_check["number_right"] / confidence_check["number_of_alarms"]
    confidence_check.to_csv(paths.FINAL_TEST_RESULTS_FOLDER / "confidence_check.csv", index=False)
    print("Each claim's confidence from practice, next to how often it was right in the final test:")
    print(confidence_check.to_string(index=False))  # to_string(index=False): the table, without row numbers
    print(f"Took {(time.time() - started_at) / 60:.0f} minutes.")


# Run main() when this file is run as a script (python run_final_test.py), not when another file imports it.
if __name__ == "__main__":
    main()
