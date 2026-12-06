"""Tests for evaluation/shared/measures.py: the numbers of the practice and final-test reports.

What it does: checks, on small hand-made tables of problems and alarms (as the matching returns them), the five
measures:
  - results_per_problem_type: for each problem type and level, how many problems, how many noticed, how many named
    right, and the median hours until the first alarm;
  - thieves_found_per_theft_level: for each theft level, how many thefts, and in how many the thief was found;
  - results_per_alarm_verdict: for each verdict the alarms gave (and who found them), how many alarms, how many false,
    and how many with the verdict right;
  - results_of_alarms_with_suspected_homes: how many alarms had suspected homes, in how many the thief was among
    them, and in how many only innocent homes were;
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
    results_of_alarms_with_suspected_homes,
    results_per_alarm_verdict,
    results_per_problem_type,
    thieves_found_per_theft_level,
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


def make_problems_with_thief_results(rows):
    """A problems table, as the matching returns it, with only the columns thieves_found_per_theft_level reads."""
    return pd.DataFrame(rows, columns=["level", "is_thief_found"])


def make_alarms_with_suspected_homes_results(answers):
    """An alarms table, as the matching returns it, with only the column results_of_alarms_with_suspected_homes reads:
    one is_thief_among_suspects answer per alarm (True, False, or None for an alarm with no suspected homes)."""
    return pd.DataFrame({"is_thief_among_suspects": answers})


# =============================================================================
# TESTS
# =============================================================================
def test_results_per_problem_type_counts_each_type_and_level():
    """Three obvious thefts, one subtle theft and one stuck meter: each type and level gets its own row and counts."""
    problems_with_results = make_problems_with_results([
        # type,         level,     noticed, named right, hours until first alarm
        ("theft",       "obvious", True,    True,        2.0),     # noticed after 2 hours, by under_reporting
        ("theft",       "obvious", True,    False,       6.0),     # noticed after 6 hours, by unknown alarms only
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


def test_thieves_found_per_theft_level_counts_only_the_thefts():
    """Three obvious thefts (the thief found in two), one subtle theft (not found), and a stuck meter, which isn't a
    theft: its answer is empty, and it is left out. The thefts are the answer key's real thefts: one that no alarm
    fell on still counts, as a theft whose thief wasn't found."""
    problems_with_results = make_problems_with_thief_results([
        # level,    thief found
        ("obvious", True),   # an under_reporting alarm on it suspected the thief
        ("obvious", True),
        ("obvious", False),  # alarms fell on it, but none suspected the thief
        ("subtle",  False),  # no alarm at all: still a theft, its thief not found
        ("obvious", None),   # the stuck meter: not a theft, so no answer (empty)
    ])

    results = thieves_found_per_theft_level(problems_with_results)

    # One row per theft level; the stuck meter isn't counted (3 obvious thefts, not 4).
    assert list(results["level"]) == ["obvious", "subtle"]
    assert list(results["number_of_thefts"]) == [3, 1]
    assert list(results["number_thief_found"]) == [2, 0]


def test_results_per_alarm_verdict_counts_false_and_right_alarms():
    """Three under_reporting alarms from the forest (one on no problem) and two stuck-meter findings from the rules."""
    alarms_with_results = make_alarms_with_results([
        # found by, verdict,                         false, verdict right
        ("forest",  settings.VERDICT_UNDER_REPORTING, False, True),   # on a theft: energy really missing
        ("forest",  settings.VERDICT_UNDER_REPORTING, False, True),   # the same theft, an hour later
        ("forest",  settings.VERDICT_UNDER_REPORTING, True,  False),  # on no problem: energy said missing wrongly
        ("rules",   settings.VERDICT_STUCK,           False, True),
        ("rules",   settings.VERDICT_STUCK,           False, True),
    ])

    results = results_per_alarm_verdict(alarms_with_results)

    under_reporting_alarms = results[results["verdict"] == settings.VERDICT_UNDER_REPORTING].iloc[0]
    assert under_reporting_alarms["found_by"] == "forest"
    assert under_reporting_alarms["number_of_alarms"] == 3
    assert under_reporting_alarms["number_false"] == 1
    assert under_reporting_alarms["number_verdict_right"] == 2

    stuck_meter_findings = results[results["verdict"] == settings.VERDICT_STUCK].iloc[0]
    assert stuck_meter_findings["found_by"] == "rules"
    assert stuck_meter_findings["number_of_alarms"] == 2
    assert stuck_meter_findings["number_false"] == 0
    assert stuck_meter_findings["number_verdict_right"] == 2


def test_results_of_alarms_with_suspected_homes_counts_only_the_alarms_with_suspected_homes():
    """Five alarms: two with the thief among their suspected homes, one with only innocent homes, and two with no
    suspected homes, which are left out."""
    alarms_with_results = make_alarms_with_suspected_homes_results([
        True,   # the thief among its suspected homes
        True,
        False,  # only innocent homes suspected
        None,   # no suspected homes: no answer (empty)
        None,
    ])

    results = results_of_alarms_with_suspected_homes(alarms_with_results)

    # 3 alarms with suspected homes (not 5), and the empty answers don't count as "only innocent homes" (1, not 3).
    assert results == {
        "number_of_alarms": 3,
        "number_thief_among_suspects": 2,
        "number_only_innocent_homes": 1,
    }


def test_false_alarms_per_day_divides_by_the_days():
    """3 false alarms (out of 4) over 2 days: 3 ÷ 2 = 1.5 false alarms a day on the street."""
    alarms_with_results = make_alarms_with_results([
        ("forest", settings.VERDICT_UNDER_REPORTING, True,  False),
        ("forest", settings.VERDICT_UNKNOWN,         True,  False),
        ("rules",  settings.VERDICT_STUCK,           True,  False),
        ("rules",  settings.VERDICT_STUCK,           False, True),   # on a stuck meter: not false
    ])

    assert false_alarms_per_day(alarms_with_results, number_of_days=2) == pytest.approx(1.5)
