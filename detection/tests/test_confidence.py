"""Tests for incidents/confidence.py: how often each kind of verdict was right in practice.

What it does: checks the three functions on small hand-written numbers where the right answer is easy to work out by
hand:
  - confidence_from_counts: the formula, (right + 1) / (total + 2);
  - confidence_table_from_alarms: practice's alarms and their yes/no from the answer key -> one row per verdict;
  - confidence_of: each alarm's confidence, looked up in that table.

Why it exists: the confidence is the number a person reads to decide how far to trust an alarm. A wrong formula, or a
lookup that gives one verdict another's confidence, would mislead every decision.

What the confidence table looks like (made-up numbers): one row per kind of verdict.
    verdict                  number_of_alarms   number_right   confidence
    under_reporting                 10                8        (8 + 1) / (10 + 2) = 0.75
    meter_voltage_drift              4                1        (1 + 1) / (4 + 2)  = 0.33
The confidence answers "when the system said this, how often was it right?". The problems it missed are another
number, "caught per type", in the practice report.
"""

import pandas as pd  # tables
import pytest  # the test tool; pytest.approx: equal up to tiny rounding errors

from detector import settings  # the verdict names
from detector.data_formats import CONFIDENCE_TABLE_COLUMNS  # the confidence table's columns
from detector.incidents.confidence import (  # the code being tested
    confidence_from_counts,
    confidence_of,
    confidence_table_from_alarms,
)


@pytest.mark.parametrize(
    "number_right, number_of_alarms, expected_confidence",
    [
        (8, 10, 0.75),  # (8 + 1) / (10 + 2) = 9 / 12
        (6, 6, 0.875),  # (6 + 1) / (6 + 2) = 7 / 8: not 100%, because 6 cases are few
        (0, 0, 0.5),  # (0 + 1) / (0 + 2) = 1 / 2: no case at all says nothing either way
    ],
    ids=["8 right out of 10", "6 right out of 6", "no case at all"],
)
def test_confidence_from_counts_adds_one_right_and_two_alarms(number_right, number_of_alarms, expected_confidence):
    """The formula: (right + 1) / (total + 2)."""
    assert confidence_from_counts(number_right, number_of_alarms) == pytest.approx(expected_confidence)


def test_confidence_table_from_alarms_counts_each_verdict():
    """One row per verdict type, with its counts and its confidence. "unknown" gets no row: it isn't a claim."""
    # Prepare: 7 practice alarms, each with its yes/no from the answer key:
    #   verdicts:  theft  theft  theft  theft  drift  drift  unknown
    #   is_right:  yes    yes    yes    no     no     no     yes
    verdicts = pd.Series(
        [settings.VERDICT_UNDER_REPORTING] * 4 + [settings.VERDICT_METER_VOLTAGE_DRIFT] * 2 + [settings.VERDICT_UNKNOWN]
    )
    is_right = pd.Series([True, True, True, False, False, False, True])

    # Run.
    confidence_table = confidence_table_from_alarms(verdicts, is_right)

    # Check: the agreed columns, and exactly two rows (none for unknown).
    assert list(confidence_table.columns) == CONFIDENCE_TABLE_COLUMNS
    rows = confidence_table.set_index("verdict")  # set_index: rows findable by their verdict
    assert sorted(rows.index) == sorted([settings.VERDICT_UNDER_REPORTING, settings.VERDICT_METER_VOLTAGE_DRIFT])
    # Theft suspected: 4 alarms, 3 right, (3 + 1) / (4 + 2) = 4 / 6, about 0.67.
    assert rows.loc[settings.VERDICT_UNDER_REPORTING, "number_of_alarms"] == 4
    assert rows.loc[settings.VERDICT_UNDER_REPORTING, "number_right"] == 3
    assert rows.loc[settings.VERDICT_UNDER_REPORTING, "confidence"] == pytest.approx(4 / 6)
    # Meter voltage drift: 2 alarms, 0 right, (0 + 1) / (2 + 2) = 0.25.
    assert rows.loc[settings.VERDICT_METER_VOLTAGE_DRIFT, "number_of_alarms"] == 2
    assert rows.loc[settings.VERDICT_METER_VOLTAGE_DRIFT, "number_right"] == 0
    assert rows.loc[settings.VERDICT_METER_VOLTAGE_DRIFT, "confidence"] == pytest.approx(0.25)


def test_confidence_of_looks_up_each_verdict():
    """Each verdict gets its own confidence from the table. A verdict the table doesn't have (not measured yet) and
    "unknown" get an empty one, and so does every verdict before practice, when the table is still empty."""
    # Prepare: a table that only knows "theft suspected" (0.75), and this hour's three alarms.
    confidence_table = pd.DataFrame(
        [{"verdict": settings.VERDICT_UNDER_REPORTING, "number_of_alarms": 10, "number_right": 8, "confidence": 0.75}],
        columns=CONFIDENCE_TABLE_COLUMNS,
    )
    verdicts = pd.Series(
        [settings.VERDICT_UNDER_REPORTING, settings.VERDICT_VOLTAGE_SAG, settings.VERDICT_UNKNOWN], index=[4, 5, 6]
    )

    # Run.
    confidences = confidence_of(verdicts, confidence_table)

    # Check: 0.75 for theft suspected, empty for the other two (isna: "is it empty?"), under each alarm's own label.
    assert list(confidences.index) == [4, 5, 6]
    assert confidences.loc[4] == 0.75
    assert confidences.loc[[5, 6]].isna().all()
    # Before practice the table is empty: every confidence is empty.
    empty_table = pd.DataFrame(columns=CONFIDENCE_TABLE_COLUMNS)
    assert confidence_of(verdicts, empty_table).isna().all()
