"""Tests for learning.py: the replay of the learning year, hour by hour.

Learning plays the operator app's part over 2018: for each hour, oldest first, it hands the detector the hour's rows
plus the memory (the rows of the 28 days before), exactly as the app will do live.

Two made-up streets are used:
  - conftest.py's street (6 homes, 48 hours, every value from a formula) for the rules over every hour;
  - small tables written by hand inside each test, where only a few rows matter (the memory window).
"""

import pandas as pd  # tables

from detector.data_formats import RULE_FINDINGS_COLUMNS  # the findings table's columns
from detector.learning import find_rule_findings_for_every_hour, rows_in_memory_window  # the code being tested
from detector.preparation.tables import build_phases_table  # turns the homes table into the phases table

# The three values of a home's reading (written out here, not imported, so the test doesn't reuse the rules' code).
READING_VALUES = ["kwh", "voltage_v", "current_a"]


# =============================================================================
# THE MEMORY WINDOW: which past rows the memory holds at the new hour
# =============================================================================
def test_memory_window_keeps_the_28_days_before_the_new_hour():
    """The memory at the new hour holds the rows from exactly 28 days before up to the hour before; never the new
    hour itself, nor later hours. The same edges as the usual's: the row from exactly 28 days before counts."""
    # Prepare: one home's rows at 5 hand-picked times around the new hour, Thursday 1 March 2018 at 18:00.
    # February 2018 has 28 days, so "28 days before" is Thursday 1 February 2018 at 18:00.
    new_hour = pd.Timestamp("2018-03-01 18:00")
    rows = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2018-02-01 17:00",  # 28 days and 1 hour before: too old, dropped
            "2018-02-01 18:00",  # exactly 28 days before: kept
            "2018-03-01 17:00",  # the hour before: kept
            "2018-03-01 18:00",  # the new hour itself: dropped (the memory only holds the past)
            "2018-03-01 19:00",  # after the new hour: dropped (the future is never known)
        ]),
        "home_id": "H1",
    })

    # Run.
    rows_in_memory = rows_in_memory_window(rows, new_hour)

    # Check: exactly the two rows inside the window, with the same columns as before.
    assert list(rows_in_memory["timestamp"]) == [pd.Timestamp("2018-02-01 18:00"), pd.Timestamp("2018-03-01 17:00")]
    assert list(rows_in_memory.columns) == ["timestamp", "home_id"]


# =============================================================================
# THE RULES OVER EVERY HOUR: the first pass of learning
# =============================================================================
def test_rules_over_every_hour_find_a_planted_stuck_meter_once(homes_table, transformer_readings):
    """A stuck meter is caught only by looking at the hours before the new one: if each hour gets its memory, the
    planted stuck meter gives exactly one finding, at its 4th identical reading, and the other 47 hours none."""
    # Prepare: H3's whole reading at Friday 10:00 is repeated at 11:00, 12:00 and 13:00, as a stuck meter would.
    # H3's reading at 10:00 (conftest's formulas, H3 is home number 2):
    #   kWh     = 0.2 + 0.05 x 2 + 0.15 x (1 + sin(-30°)) = 0.375
    #   voltage = 230.0 - 0.5 x 2 + 0.1 x 0             = 229.0 V
    #   current = 0.375 x 1000 / (230 x 0.95)            = 1.72 A
    is_h3 = homes_table["home_id"] == "H3"
    is_friday_10 = homes_table["timestamp"] == pd.Timestamp("2019-01-04 10:00")
    reading_at_10 = homes_table.loc[is_h3 & is_friday_10, READING_VALUES].iloc[0]
    assert list(reading_at_10) == [0.375, 229.0, 1.72]  # the formulas above, so the planted reading is known
    for hour in ["11:00", "12:00", "13:00"]:
        is_friday_at_hour = homes_table["timestamp"] == pd.Timestamp(f"2019-01-04 {hour}")
        homes_table.loc[is_h3 & is_friday_at_hour, READING_VALUES] = reading_at_10.to_numpy()
    # The phases table is built from the changed homes table, as learning would (the transformer is unchanged).
    phases_table = build_phases_table(homes_table, transformer_readings)

    # Run: the rules over all 48 hours, each hour with the 28 days before it as its memory.
    rule_findings = find_rule_findings_for_every_hour(homes_table, phases_table)

    # Check: one finding only. At 11:00 the reading is repeated 2 times, at 12:00 3 times (honest meters repeat up
    # to 3 times, so no finding yet), and at 13:00 4 times: stuck.
    assert list(rule_findings.columns) == RULE_FINDINGS_COLUMNS
    assert len(rule_findings) == 1
    finding = rule_findings.iloc[0]
    assert finding["timestamp"] == pd.Timestamp("2019-01-04 13:00")
    assert finding["scope"] == "home"
    assert finding["phase"] == "B"
    assert finding["home_id"] == "H3"
    assert finding["verdict"] == "stuck_meter"
