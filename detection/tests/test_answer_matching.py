"""Tests for evaluation/shared/answer_matching.py: which alarms fall on which problem of the answer key.

What it does: checks, on small hand-made alarms and problems, the two functions practice and the final test use:
  - all_alarms: every rule finding, and every diagnosis that raises an alarm, in one table;
  - match_alarms_with_problems: for each problem, is_problem_noticed, is_problem_named_right, is_thief_found,
    hours_until_first_alarm and verdicts_given_by_alarms; for each alarm, is_alarm_false, is_alarm_verdict_right and
    is_thief_among_suspects.

Why it exists: the matching decides every number in the practice and final-test reports. A wrong rule here would make
the system look better or worse than it is.

The rules being tested:
  - An alarm falls on a problem when its hour is between the problem's first and last hour (both included), and its
    place fits: for a home problem, that home, or an alarm about its phase; for a phase problem, that phase or any home
    on it; for a street problem, anything.
  - A problem is noticed when at least one alarm falls on it, whatever it said. It is named right when one of those
    alarms has the expected verdict (for a theft: under_reporting, whoever it suspects). A real change in use is named
    right when nothing falls on it, and a held-out problem when anything does. A theft's thief is found when one of
    its alarms has the thief among its suspected homes; a problem that isn't a theft gets no answer (empty).
  - An alarm is false when it falls on no fault (an alarm on a real change in use is false). Its verdict is right when
    it names a problem it falls on right (on a held-out problem, whatever it says). The thief is among its suspects
    when its suspected homes include the thief of a theft it falls on; no suspected homes: no answer (empty); suspected
    homes but no theft under it: no.

Choices:
  - evaluation/ isn't installed as a library like detector/, so this file adds evaluation/ to the folders Python
    searches, then imports shared.answer_matching.
  - The test problems have every column of PROBLEMS_COLUMNS, like the real ones.
  - A helper that builds test data starts with make_.
"""

import sys  # sys.path: the folders Python searches for code to import
from pathlib import Path  # file paths

import numpy as np  # np.nan: an empty value
import pandas as pd  # tables

from detector import settings  # the verdict and scope names
from detector.data_formats import DIAGNOSES_COLUMNS, RULE_FINDINGS_COLUMNS  # the two result tables' columns

# evaluation/ sits next to tests/: parents[1] is the detection/ folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from shared.answer_matching import (  # noqa: E402 (after the path)
    ALARMS_COLUMNS,
    ANY_ALERT_VERDICT,
    PROBLEMS_COLUMNS,
    all_alarms,
    match_alarms_with_problems,
)


# =============================================================================
# HELPERS
# =============================================================================
def make_problem(problem_type, scope, phase, affected_homes, start, end, expected_verdict, is_fault=True,
                 event_id="E001", level="obvious"):
    """One problem, with every column of PROBLEMS_COLUMNS (start and end: its first and last hour)."""
    return {
        "event_id": event_id,
        "type": problem_type,
        "level": level,
        "is_fault": is_fault,  # True: a fault; False: a real change in use, which must not raise an alarm
        "expected_verdict": expected_verdict,
        "scope": scope,
        "phase": phase,  # "B", or "ABC" for the whole street
        "affected_homes": affected_homes,  # e.g. "H073", or "H003;H008;..." for a phase
        "start": pd.Timestamp(start),
        "end": pd.Timestamp(end),
    }


def make_alarm(timestamp, scope, phase, home_id, verdict, found_by="forest", suspected_homes=None):
    """One alarm, with every column of ALARMS_COLUMNS."""
    return {
        "timestamp": pd.Timestamp(timestamp),
        "found_by": found_by,
        "scope": scope,
        "phase": phase,
        "home_id": home_id,
        "verdict": verdict,
        "suspected_homes": suspected_homes,
    }


def make_problems(problems):
    """A problems table from a list of make_problem rows, in the columns of PROBLEMS_COLUMNS."""
    return pd.DataFrame(problems, columns=PROBLEMS_COLUMNS)


def make_alarms(alarms):
    """An alarms table from a list of make_alarm rows, in the columns of ALARMS_COLUMNS."""
    return pd.DataFrame(alarms, columns=ALARMS_COLUMNS)


# The theft every theft test uses: H073, on phase B, from 10 March 2019 14:00 to 12 March 08:00.
THEFT_AT_H073 = make_problem(
    "theft", settings.SCOPE_HOME, "B", "H073", "2019-03-10 14:00", "2019-03-12 08:00", settings.VERDICT_UNDER_REPORTING
)


# =============================================================================
# EVERY ALARM (all_alarms)
# =============================================================================
def test_all_alarms_keeps_every_rule_finding_and_only_the_diagnoses_that_raise_an_alarm():
    """Every rule finding is an alarm; a diagnosis is one only if it raises an alarm (a real change in use doesn't)."""
    # Prepare: one rule finding (H1, impossible), and two diagnoses: H2 meter drift (an alarm), H3 real change (none).
    hour = pd.Timestamp("2019-03-11 03:00")
    rule_findings = pd.DataFrame(
        [{"timestamp": hour, "scope": "home", "phase": "A", "home_id": "H1", "verdict": settings.VERDICT_IMPOSSIBLE}],
        columns=RULE_FINDINGS_COLUMNS,
    )
    diagnoses = pd.DataFrame(
        [
            {"timestamp": hour, "scope": "home", "phase": "A", "home_id": "H2",
             "verdict": settings.VERDICT_METER_VOLTAGE_DRIFT, "is_alarm": True},
            {"timestamp": hour, "scope": "home", "phase": "B", "home_id": "H3",
             "verdict": settings.VERDICT_REAL_CHANGE, "is_alarm": False},
        ],
        columns=DIAGNOSES_COLUMNS,
    )

    # Run.
    alarms = all_alarms(rule_findings, diagnoses)

    # Check: two alarms, H1 found by the rules and H2 by the forest, in the declared columns.
    assert list(alarms.columns) == ALARMS_COLUMNS
    assert list(alarms["home_id"]) == ["H1", "H2"]
    assert list(alarms["found_by"]) == ["rules", "forest"]


# =============================================================================
# MATCHING (match_alarms_with_problems)
# =============================================================================
def test_match_on_the_theft_example():
    """The theft at H073 and four alarms: two fall on it, one comes after its last hour, one is on the wrong home."""
    # Prepare: the theft, and four alarms.
    problems = make_problems([THEFT_AT_H073])
    alarms = make_alarms([
        # 10 March 20:00, about phase B: under_reporting, with no suspected homes. Right phase, inside the hours.
        make_alarm("2019-03-10 20:00", settings.SCOPE_PHASE, "B", None, settings.VERDICT_UNDER_REPORTING),
        # 11 March 03:00, about phase B: under_reporting, suspecting H073 first. Right phase, inside the hours.
        make_alarm("2019-03-11 03:00", settings.SCOPE_PHASE, "B", None, settings.VERDICT_UNDER_REPORTING,
                   suspected_homes="H073;H021"),
        # 13 March 10:00, on H073: after the theft's last hour (12 March 08:00).
        make_alarm("2019-03-13 10:00", settings.SCOPE_HOME, "B", "H073", settings.VERDICT_UNKNOWN),
        # 11 March 03:00, on H021, a home of phase A: the wrong place.
        make_alarm("2019-03-11 03:00", settings.SCOPE_HOME, "A", "H021", settings.VERDICT_METER_VOLTAGE_DRIFT),
    ])

    # Run.
    problems_with_results, alarms_with_results = match_alarms_with_problems(alarms, problems)

    # Check the theft: noticed, named right (under_reporting fell on it), its thief found (the second alarm suspects
    # H073), first alarm 6 hours after its first hour (14:00 to 20:00), and the one verdict the alarms on it gave.
    theft = problems_with_results.iloc[0]
    assert theft["is_problem_noticed"]
    assert theft["is_problem_named_right"]
    assert list(problems_with_results["is_thief_found"]) == [True]
    assert theft["hours_until_first_alarm"] == 6
    assert theft["verdicts_given_by_alarms"] == "under_reporting"
    # Check the alarms: the first two fall on the theft with a right verdict; the last two are false. Only the second
    # has suspected homes, and the thief is among them; the others have none, so they get no answer (empty).
    assert list(alarms_with_results["is_alarm_false"]) == [False, False, True, True]
    assert list(alarms_with_results["is_alarm_verdict_right"]) == [True, True, False, False]
    assert list(alarms_with_results["is_thief_among_suspects"]) == [None, True, None, None]


def test_match_alarm_at_the_last_hour_falls_on_the_problem():
    """The last hour is included: an alarm at the theft's last hour (12 March 08:00) falls on it; one an hour later
    doesn't, and is false."""
    # Prepare: the theft, an alarm on H073 at its last hour, and one an hour after.
    problems = make_problems([THEFT_AT_H073])
    alarms = make_alarms([
        make_alarm("2019-03-12 08:00", settings.SCOPE_HOME, "B", "H073", settings.VERDICT_UNKNOWN),
        make_alarm("2019-03-12 09:00", settings.SCOPE_HOME, "B", "H073", settings.VERDICT_UNKNOWN),
    ])

    # Run.
    problems_with_results, alarms_with_results = match_alarms_with_problems(alarms, problems)

    # Check: noticed (by the first alarm), first alarm 42 hours after its first hour (10 March 14:00 to 12 March
    # 08:00); the second alarm is false.
    assert problems_with_results.iloc[0]["is_problem_noticed"]
    assert problems_with_results.iloc[0]["hours_until_first_alarm"] == 42
    assert list(alarms_with_results["is_alarm_false"]) == [False, True]


def test_match_theft_named_with_the_wrong_home():
    """under_reporting on the right phase, but suspecting only another home. The verdict is right (energy really is
    missing on the phase), so the theft is named right; but its thief isn't found, and the thief isn't among the
    alarm's suspects (an innocent home was suspected)."""
    # Prepare: the theft at H073, and one alarm on phase B suspecting H021 only.
    problems = make_problems([THEFT_AT_H073])
    alarms = make_alarms([
        make_alarm("2019-03-11 03:00", settings.SCOPE_PHASE, "B", None, settings.VERDICT_UNDER_REPORTING,
                   suspected_homes="H021"),
    ])

    # Run.
    problems_with_results, alarms_with_results = match_alarms_with_problems(alarms, problems)

    # Check the theft: noticed and named right, but its thief not found.
    assert problems_with_results.iloc[0]["is_problem_noticed"]
    assert problems_with_results.iloc[0]["is_problem_named_right"]
    assert list(problems_with_results["is_thief_found"]) == [False]
    # Check the alarm: not false (it fell on the theft), its verdict right, but the thief not among its suspects.
    assert list(alarms_with_results["is_alarm_false"]) == [False]
    assert list(alarms_with_results["is_alarm_verdict_right"]) == [True]
    assert list(alarms_with_results["is_thief_among_suspects"]) == [False]


def test_match_theft_with_no_suspected_homes():
    """under_reporting on the right phase, with no suspected homes (no home's drop matched). The theft is named right,
    but its thief isn't found; the alarm suspected nobody, so it gets no answer about suspects (empty)."""
    # Prepare: the theft at H073, and one alarm on phase B with no suspected homes.
    problems = make_problems([THEFT_AT_H073])
    alarms = make_alarms([
        make_alarm("2019-03-11 03:00", settings.SCOPE_PHASE, "B", None, settings.VERDICT_UNDER_REPORTING),
    ])

    # Run.
    problems_with_results, alarms_with_results = match_alarms_with_problems(alarms, problems)

    # Check the theft: named right; its thief not found (no, not empty: it is a theft, and nobody suspected the thief).
    assert problems_with_results.iloc[0]["is_problem_named_right"]
    assert list(problems_with_results["is_thief_found"]) == [False]
    # Check the alarm: its verdict right; no suspected homes, so no answer about them (empty, not no).
    assert list(alarms_with_results["is_alarm_verdict_right"]) == [True]
    assert list(alarms_with_results["is_thief_among_suspects"]) == [None]


def test_match_suspected_homes_on_a_problem_that_is_not_a_theft():
    """under_reporting suspecting H003 during a sag on phase B, with no theft. The alarm isn't false (it fell on a
    fault), but its verdict isn't right, and the thief isn't among its suspects (there was no thief). The sag isn't a
    theft, so it gets no answer about a thief (empty)."""
    # Prepare: the sag on phase B (H003 is one of its homes), and an alarm about phase B suspecting H003 during it.
    problems = make_problems([
        make_problem("voltage_sag", settings.SCOPE_PHASE, "B", "H003;H008;H015", "2019-03-20 18:00",
                     "2019-03-20 20:00", settings.VERDICT_VOLTAGE_SAG),
    ])
    alarms = make_alarms([
        make_alarm("2019-03-20 19:00", settings.SCOPE_PHASE, "B", None, settings.VERDICT_UNDER_REPORTING,
                   suspected_homes="H003"),
    ])

    # Run.
    problems_with_results, alarms_with_results = match_alarms_with_problems(alarms, problems)

    # Check the sag: not a theft, so no answer about a thief (empty).
    assert list(problems_with_results["is_thief_found"]) == [None]
    # Check the alarm: not false, its verdict not right, and the thief not among its suspects (no, not empty: it did
    # suspect a home, and H003 being one of the sag's homes doesn't make it a thief).
    assert list(alarms_with_results["is_alarm_false"]) == [False]
    assert list(alarms_with_results["is_alarm_verdict_right"]) == [False]
    assert list(alarms_with_results["is_thief_among_suspects"]) == [False]


def test_match_real_changes_should_be_left_alone():
    """A real change in use must not raise an alarm: one with an alarm on it is noticed and not named right, and that
    alarm is false (it fell on no fault). One left alone is named right."""
    # Prepare: a holiday absence at H039 (phase A) with an alarm on it, and a new air conditioner at H043 (phase B)
    # with none.
    problems = make_problems([
        make_problem("holiday_absence", settings.SCOPE_HOME, "A", "H039", "2019-03-04 00:00", "2019-03-08 23:00",
                     settings.VERDICT_REAL_CHANGE, is_fault=False, event_id="E001"),
        make_problem("new_ac", settings.SCOPE_HOME, "B", "H043", "2019-03-04 00:00", "2019-03-08 23:00",
                     settings.VERDICT_REAL_CHANGE, is_fault=False, event_id="E002"),
    ])
    alarms = make_alarms([
        make_alarm("2019-03-05 12:00", settings.SCOPE_HOME, "A", "H039", settings.VERDICT_UNKNOWN),
    ])

    # Run.
    problems_with_results, alarms_with_results = match_alarms_with_problems(alarms, problems)

    # Check: the holiday is noticed and not named right; the new air conditioner is left alone, so named right.
    assert list(problems_with_results["is_problem_noticed"]) == [True, False]
    assert list(problems_with_results["is_problem_named_right"]) == [False, True]
    assert np.isnan(problems_with_results.iloc[1]["hours_until_first_alarm"])  # not noticed: no first alarm
    # The alarm on the holiday is false: it fell on no fault.
    assert list(alarms_with_results["is_alarm_false"]) == [True]


def test_match_held_out_problem_is_named_right_by_any_alarm():
    """A held-out problem (no rule or pattern was written for it; only the final test has them) is named right by any
    alarm on its home, whatever it says: here unknown, on H050."""
    # Prepare: a held-out problem at H050 (phase C), and an alarm on H050 during it.
    problems = make_problems([
        make_problem("over_reporting", settings.SCOPE_HOME, "C", "H050", "2019-03-02 00:00", "2019-03-05 23:00",
                     ANY_ALERT_VERDICT),
    ])
    alarms = make_alarms([
        make_alarm("2019-03-03 12:00", settings.SCOPE_HOME, "C", "H050", settings.VERDICT_UNKNOWN),
    ])

    # Run.
    problems_with_results, alarms_with_results = match_alarms_with_problems(alarms, problems)

    # Check: noticed and named right; the alarm isn't false (it fell on a fault).
    assert problems_with_results.iloc[0]["is_problem_noticed"]
    assert problems_with_results.iloc[0]["is_problem_named_right"]
    assert list(alarms_with_results["is_alarm_false"]) == [False]


def test_match_alarm_on_held_out_problem_has_its_verdict_right():
    """Judged alarm by alarm, an alarm on a held-out problem has its verdict right too, whatever it says: the problem
    judge and the alarm judge must agree. (Without this, the final test's one unknown alarm on the faulty meter was
    counted "on a problem, wrong verdict", while its problem counted as caught.)"""
    # Prepare: the same held-out problem at H050 (phase C), and the same unknown alarm on H050 during it.
    problems = make_problems([
        make_problem("over_reporting", settings.SCOPE_HOME, "C", "H050", "2019-03-02 00:00", "2019-03-05 23:00",
                     ANY_ALERT_VERDICT),
    ])
    alarms = make_alarms([
        make_alarm("2019-03-03 12:00", settings.SCOPE_HOME, "C", "H050", settings.VERDICT_UNKNOWN),
    ])

    # Run.
    _, alarms_with_results = match_alarms_with_problems(alarms, problems)  # _: the problems' results aren't needed

    # Check: the alarm's verdict is right.
    assert list(alarms_with_results["is_alarm_verdict_right"]) == [True]


def test_match_phase_problem_noticed_through_one_of_its_homes():
    """A sag on phase B, and an alarm on H003, a home of phase B, saying meter_voltage_drift: the sag is noticed but
    not named right; the alarm isn't false, but its verdict isn't right."""
    # Prepare: the sag, and the alarm on H003 during it.
    problems = make_problems([
        make_problem("voltage_sag", settings.SCOPE_PHASE, "B", "H003;H008;H015", "2019-03-20 18:00",
                     "2019-03-20 20:00", settings.VERDICT_VOLTAGE_SAG),
    ])
    alarms = make_alarms([
        make_alarm("2019-03-20 19:00", settings.SCOPE_HOME, "B", "H003", settings.VERDICT_METER_VOLTAGE_DRIFT),
    ])

    # Run.
    problems_with_results, alarms_with_results = match_alarms_with_problems(alarms, problems)

    # Check.
    assert problems_with_results.iloc[0]["is_problem_noticed"]
    assert not problems_with_results.iloc[0]["is_problem_named_right"]
    assert list(alarms_with_results["is_alarm_false"]) == [False]
    assert list(alarms_with_results["is_alarm_verdict_right"]) == [False]


def test_match_street_problem_noticed_by_a_street_finding():
    """A street outage, and the rules' finding for the whole street saying outage_street: noticed and named right."""
    # Prepare: the outage (the whole street: phase "ABC"), and the rules' street finding (no phase, no home).
    problems = make_problems([
        make_problem("outage_street", settings.SCOPE_STREET, "ABC", "H001;H002;H003", "2019-03-25 02:00",
                     "2019-03-25 05:00", settings.VERDICT_OUTAGE_STREET),
    ])
    alarms = make_alarms([
        make_alarm("2019-03-25 02:00", settings.SCOPE_STREET, None, None, settings.VERDICT_OUTAGE_STREET,
                   found_by="rules"),
    ])

    # Run.
    problems_with_results, alarms_with_results = match_alarms_with_problems(alarms, problems)

    # Check: noticed, named right, at once (0 hours), and the alarm's verdict is right.
    assert problems_with_results.iloc[0]["is_problem_noticed"]
    assert problems_with_results.iloc[0]["is_problem_named_right"]
    assert problems_with_results.iloc[0]["hours_until_first_alarm"] == 0
    assert list(alarms_with_results["is_alarm_verdict_right"]) == [True]
