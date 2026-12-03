"""Feeds hours to the detector one at a time, in order, like live: the job the operator app's backend will do.

What it does:
  - replay_hours: every hour of the tables given, oldest first, through check_hour, carrying the memory and the last
    usuals from one hour to the next. Returns every hour's rule findings and every hour's diagnoses.

Why it exists: practice and the final test must run the system exactly as it will run live. Each hour needs the 28
days before it in its memory, so the replay goes through every hour in order (all of 2019, the practice months and
the final-test months alike); practice and the final test then each read only their own months' results.

Choices:
  - It starts from the first memory stored in the trained model: the last 28 days of 2018, where learning ended.
  - SHAP's explainer is made once, at the start (about 12 seconds), then used for every hour.
  - The tables are split by hour once, at the start: picking each hour's rows out of the whole table, hour after
    hour, would be slow.
  - It is the same loop as learning's replay (learning.replay_learning_year), with check_hour in place of the
    learning check.
"""

import pandas as pd  # tables

from detector.data_formats import DIAGNOSES_COLUMNS, RULE_FINDINGS_COLUMNS  # the two result tables' columns
from detector.diagnosis.shap_reasons import make_explainer  # SHAP's explainer, made once
from detector.hourly_check import check_hour  # one hour, start to finish
from detector.learning import rows_in_memory_window  # which past rows the memory holds at the new hour


def replay_hours(homes_table, phases_table, trained_model):
    """Every hour of the two tables, oldest first, through check_hour, as the operator app will live.

    homes_table, phases_table: the homes table and the phases table of the hours to replay (built by the detector's
        preparation from the dataset's inputs).
    trained_model: the trained model, as load_model returns it. Its first memory is where the replay starts.
    Returns (rule_findings, diagnoses): every hour's rule findings, and every hour's diagnoses, stacked, oldest first.
    """
    explainer = make_explainer(trained_model.forest)  # once per run

    # The memory where learning ended: the last 28 days of 2018, and the last usuals.
    homes_memory = trained_model.homes_memory
    phases_memory = trained_model.phases_memory
    last_usuals = trained_model.last_usuals

    # Each hour's rows, found at once: groupby splits a table by hour; dict() keeps {hour: that hour's rows}.
    homes_of_each_hour = dict(tuple(homes_table.groupby("timestamp")))
    phases_of_each_hour = dict(tuple(phases_table.groupby("timestamp")))

    # What each hour gives, stacked at the end.
    rule_findings_of_each_hour = []
    diagnoses_of_each_hour = []

    for new_hour in sorted(homes_of_each_hour):  # every hour, oldest first
        if new_hour.day == 1 and new_hour.hour == 0:
            print(f"  replaying {new_hour:%B %Y}...", flush=True)  # one line per month, to show the progress

        # 1. Forget the memory's rows older than 28 days.
        homes_memory = rows_in_memory_window(homes_memory, new_hour)
        phases_memory = rows_in_memory_window(phases_memory, new_hour)

        # 2. Check the hour.
        result = check_hour(
            homes_of_each_hour[new_hour],
            phases_of_each_hour[new_hour],
            homes_memory,
            phases_memory,
            last_usuals,
            trained_model,
            explainer,
        )

        # 3. Add the hour's rows to the memory, and keep the updated last usuals, for the next hours.
        homes_memory = pd.concat([homes_memory, result.new_hour_homes_with_gap_and_trust])
        phases_memory = pd.concat([phases_memory, result.new_hour_phases_with_trust])
        last_usuals = result.updated_last_usuals

        # 4. Keep the hour's findings and diagnoses (most hours have none).
        if not result.rule_findings.empty:
            rule_findings_of_each_hour.append(result.rule_findings)
        if not result.diagnoses.empty:
            diagnoses_of_each_hour.append(result.diagnoses)

    return stacked(rule_findings_of_each_hour, RULE_FINDINGS_COLUMNS), stacked(diagnoses_of_each_hour, DIAGNOSES_COLUMNS)


def stacked(tables, columns):
    """The tables stacked into one, rows numbered 0, 1, 2... again; an empty table with these columns if there are
    none."""
    if not tables:
        return pd.DataFrame(columns=columns)
    return pd.concat(tables, ignore_index=True)
