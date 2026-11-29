"""Learning: the replay of the learning year, hour by hour (plan step 10, learning).

What it does: learning plays the operator app's part over the whole learning year (2018). For each hour, oldest
first, it hands the detector the hour's rows plus the memory (the rows of the 28 days before), exactly as the app
will do live, so every hour is judged in learning the same way it will be judged live.

Built so far, in the order learning runs them:
  - find_rule_findings_for_every_hour: the rules on every hour → the year's findings. It runs first because the
    losses fit needs every hour's findings (it learns only from phase rows no rule touched).
  - rows_in_memory_window: which past rows the memory holds at the new hour.
To be built with the forest: learn() (prepare the year, run the replay, train the forest, set T) and the trained
model with the first memory.

Choices:
  - The memory window is the usual's own (settings.USUAL_WINDOW_DAYS): from exactly 28 days before the new hour up
    to the hour before. The memory holds what the usual needs, no more, and never the new hour or a later one.
  - The rules get the full 28 days, as live, although today's rules look back only 3 hours (the two stuck checks):
    a rule added later that looks further back then gives the same answers in learning as live.
"""

import pandas as pd  # tables

from detector import settings  # the 28 days of the usual's window
from detector.rules.findings import find_rule_findings  # every rule on one hour, in order


# =============================================================================
# THE MEMORY WINDOW
# =============================================================================
def rows_in_memory_window(rows, new_hour):
    """The rows the memory holds at new_hour: from exactly 28 days before it up to the hour before it.

    rows: home rows or phase rows of any hours, with a "timestamp" column.
    new_hour: the hour being checked.
    Returns those rows, in the same order and with the same columns.
    """
    # E.g. new_hour = 1 March 18:00 → window_start = 1 February 18:00 (28 days earlier).
    window_start = new_hour - pd.Timedelta(days=settings.USUAL_WINDOW_DAYS)
    # ">=": the row from exactly 28 days before is kept (the usual counts it too).
    # "<":  the new hour itself is not kept: the memory only holds hours already checked.
    is_in_window = (rows["timestamp"] >= window_start) & (rows["timestamp"] < new_hour)
    return rows[is_in_window]


# =============================================================================
# THE RULES ON EVERY HOUR (learning's first pass)
# =============================================================================
def find_rule_findings_for_every_hour(homes_table, phases_table):
    """Every rule finding of the learning year: the rules judge each hour, oldest first, as they will live.

    homes_table: the homes table of the learning year (one row per home and hour).
    phases_table: the phases table of the learning year (one row per phase and hour).
    Returns the findings table (RULE_FINDINGS_COLUMNS): one row per finding, oldest hour first; empty if no rule fired.
    """
    findings_of_each_hour = []  # one findings table per hour, stacked at the end
    every_hour = homes_table["timestamp"].drop_duplicates().sort_values()  # each hour once, oldest first
    for new_hour in every_hour:
        # The hour's rows, as the app sends them.
        new_hour_homes = homes_table[homes_table["timestamp"] == new_hour]
        new_hour_phases = phases_table[phases_table["timestamp"] == new_hour]
        # The memory: the rows of the 28 days before, as the app keeps them.
        homes_memory = rows_in_memory_window(homes_table, new_hour)
        phases_memory = rows_in_memory_window(phases_table, new_hour)
        # Every rule on that hour.
        findings_of_each_hour.append(find_rule_findings(new_hour_homes, new_hour_phases, homes_memory, phases_memory))
    return pd.concat(findings_of_each_hour, ignore_index=True)  # ignore_index: number the rows 0, 1, 2... again
