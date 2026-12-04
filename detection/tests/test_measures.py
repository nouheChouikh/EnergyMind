"""Tests for evaluation/shared/measures.py: the numbers of the practice and final-test reports.

What it does: checks, on small hand-made tables of problems and alarms (as the matching returns them), the three
measures:
  - results_per_problem_type: for each problem type and level, how many problems, how many noticed, how many named
    right, and the median hours until the first alarm;
  - results_per_alarm_verdict: for each verdict the alarms gave (and who found them), how many alarms, how many false,
    and how many with the verdict right;
  - false_alarms_per_day: the false alarms ÷ the days judged.

Why it exists: these numbers are the report. A wrong count would make the system look better or worse than it is.

Choices:
  - evaluation/ isn't installed as a library like detector/, so this file adds evaluation/ to the folders Python
    searches, then imports shared.measures (as test_answer_matching.py does).
  - The tables hold only the columns the measures read.
  - A helper that builds test data starts with make_.
"""

import sys  # sys.path: the folders Python searches for code to import
from pathlib import Path  # file paths

import numpy as np  # np.nan: an empty value
import pandas as pd  # tables
import pytest  # pytest.approx: equal, give or take the computer's tiny rounding

from detector import settings  # the verdict names

# evaluation/ sits next to tests/: parents[1] is the detection/ folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from shared.measures import (  # noqa: E402 (after the path)
    false_alarms_per_day,
    results_per_alarm_verdict,
    results_per_problem_type,
)


# =============================================================================
# HELPERS
# =============================================================================
def make_problems_with_results(rows):
    """A problems table, as the matching returns it, with only the columns the measures read."""
    columns = ["type", "level", "is_problem_noticed", "is_problem_named_right", "hours_until_first_alarm"]
    return pd.DataFrame(rows, columns=columns)


def make_alarms_with_results(rows):
    """An alarms table, as the matching returns it, with only the columns the measures read."""
    columns = ["found_by", "verdict", "is_alarm_false", "is_alarm_verdict_right"]
    return pd.DataFrame(rows, columns=columns)


# =============================================================================
# TESTS
# =============================================================================
def test_results_per_problem_type_counts_each_type_and_level():
    """Three obvious thefts, one subtle theft and one stuck meter: each type and level gets its own row and counts."""
    problems_with_results = make_problems_with_results([
        # type,         level,     noticed, named right, hours until first alarm
        ("theft",       "obvious", True,    True,        2.0),     # noticed after 2 hours, the thief named
        ("theft",       "obvious", True,    False,       6.0),     # noticed after 6 hours, nobody named
        ("theft",       "obvious", False,   False,       np.nan),  # never noticed: no first alarm
        ("theft",       "subtle",  False,   False,       np.nan),  # never noticed
        ("stuck_meter", "obvious", True,    True,        1.0),
    ])

    results = results_per_problem_type(problems_with_results)

    assert len(results) == 3  # obvious thefts, subtle thefts, stuck meters

    obvious_thefts = results[(results["type"] == "theft") & (results["level"] == "obvious")].iloc[0]
    assert obvious_thefts["number_of_problems"] == 3
    assert obvious_thefts["number_noticed"] == 2
    assert obvious_thefts["number_named_right"] == 1
    # The middle of 2 and 6 hours: the theft never noticed has no first alarm, so it doesn't count.
    assert obvious_thefts["median_hours_until_first_alarm"] == 4.0

    subtle_thefts = results[(results["type"] == "theft") & (results["level"] == "subtle")].iloc[0]
    assert subtle_thefts["number_of_problems"] == 1
    assert subtle_thefts["number_noticed"] == 0
    assert np.isnan(subtle_thefts["median_hours_until_first_alarm"])  # no alarm at all: empty

    stuck_meters = results[results["type"] == "stuck_meter"].iloc[0]
    assert stuck_meters["number_of_problems"] == 1
    assert stuck_meters["number_named_right"] == 1


def test_results_per_alarm_verdict_counts_false_and_right_alarms():
    """Three theft suspicions from the forest (one on no problem) and two stuck-meter findings from the rules."""
    alarms_with_results = make_alarms_with_results([
        # found by, verdict,                         false, verdict right
        ("forest",  settings.VERDICT_UNDER_REPORTING, False, True),   # on a theft, naming the thief
        ("forest",  settings.VERDICT_UNDER_REPORTING, False, True),   # the same theft, an hour later
        ("forest",  settings.VERDICT_UNDER_REPORTING, True,  False),  # on no problem: a false theft suspicion
        ("rules",   settings.VERDICT_STUCK,           False, True),
        ("rules",   settings.VERDICT_STUCK,           False, True),
    ])

    results = results_per_alarm_verdict(alarms_with_results)

    theft_suspicions = results[results["verdict"] == settings.VERDICT_UNDER_REPORTING].iloc[0]
    assert theft_suspicions["found_by"] == "forest"
    assert theft_suspicions["number_of_alarms"] == 3
    assert theft_suspicions["number_false"] == 1
    assert theft_suspicions["number_verdict_right"] == 2

    stuck_meter_findings = results[results["verdict"] == settings.VERDICT_STUCK].iloc[0]
    assert stuck_meter_findings["found_by"] == "rules"
    assert stuck_meter_findings["number_of_alarms"] == 2
    assert stuck_meter_findings["number_false"] == 0
    assert stuck_meter_findings["number_verdict_right"] == 2


def test_false_alarms_per_day_divides_by_the_days():
    """3 false alarms (out of 4) over 2 days: 3 ÷ 2 = 1.5 false alarms a day on the street."""
    alarms_with_results = make_alarms_with_results([
        ("forest", settings.VERDICT_UNDER_REPORTING, True,  False),
        ("forest", settings.VERDICT_UNKNOWN,         True,  False),
        ("rules",  settings.VERDICT_STUCK,           True,  False),
        ("rules",  settings.VERDICT_STUCK,           False, True),   # on a stuck meter: not false
    ])

    assert false_alarms_per_day(alarms_with_results, number_of_days=2) == pytest.approx(1.5)
