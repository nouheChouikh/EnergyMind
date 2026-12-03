"""Confidence: how often each kind of verdict was right in practice.

What it does:
  - confidence_from_counts: the formula, (right flagged + 1) / (total flagged + 2).
  - confidence_table_from_alarms: practice's alarms, each with a yes/no from the answer key, turned into one row per
    kind of verdict (the confidence table, saved with the trained model).
  - confidence_of: each alarm's confidence, looked up in that table (the hourly check uses it every hour).

Why it exists: a verdict alone doesn't say how far to trust it. "Theft suspected · 75% (10 practice cases)" tells the
operator that, in practice, this kind of alarm was right 75% of the time. Practice fills the table, because it has the
answers. The final test checks the numbers hold on months it never saw, and never changes them.

How the pieces fit together:
  practice run -> every alarm + its yes/no from the answer key -> confidence_table_from_alarms -> the table (saved)
  every hour (final test, live) -> this hour's alarms -> confidence_of(alarms, the table) -> "theft suspected · 75%"

The formula, (right + 1) / (total + 2) (Laplace's rule of succession): the +1 and +2 keep small counts honest.
  8 right out of 10 -> 9 / 12 = 75%;  6 out of 6 -> 7 / 8 = 87.5%, not 100%;  no case at all -> 1 / 2 = 50%.
  The effect fades as cases pile up: 90 out of 90 -> 91 / 92 = 99%.

Choices:
  - The detector never reads the answer key: practice (in evaluation/) decides each alarm's yes/no and passes it in.
  - Counted per alarm, one per flagged hour (there are no incidents yet): of all the hours an alarm said "theft
    suspected", how many were really a theft.
  - "unknown" never gets a confidence: it isn't a claim, just "a person decides".
  - The confidence answers "when the system said this, how often was it right?". The problems the system missed are
    a different number, "caught per type", in the practice report.
"""

import pandas as pd  # tables

from detector import settings  # the verdict names
from detector.data_formats import CONFIDENCE_TABLE_COLUMNS  # the confidence table's columns


def confidence_from_counts(number_right, number_of_alarms):
    """The confidence of one kind of verdict: (right + 1) / (total + 2), from 0 to 1.
    Example: 8 right out of 10 alarms gives 9 / 12 = 0.75. Works on single numbers or on whole columns."""
    return (number_right + 1) / (number_of_alarms + 2)


def confidence_table_from_alarms(verdicts, is_right):
    """The confidence table: one row per kind of verdict, with its number of alarms, how many were right, and its
    confidence. "unknown" gets no row.

    verdicts: what each practice alarm said, one entry per alarm.
    is_right: yes or no for each alarm, in the same order: did the answer key agree?
    Returns a table with the columns of CONFIDENCE_TABLE_COLUMNS.
    """
    alarms = pd.DataFrame({"verdict": verdicts.to_numpy(), "is_right": is_right.to_numpy()})
    alarms = alarms[alarms["verdict"] != settings.VERDICT_UNKNOWN]  # unknown isn't a claim: no confidence
    # groupby("verdict"): one group per kind of verdict. For each group: size = how many alarms; sum of the yes/no
    # answers = how many yes (a yes counts 1, a no counts 0).
    counts = alarms.groupby("verdict")["is_right"].agg(number_of_alarms="size", number_right="sum").reset_index()
    counts["confidence"] = confidence_from_counts(counts["number_right"], counts["number_of_alarms"])
    return counts[CONFIDENCE_TABLE_COLUMNS]


def confidence_of(verdicts, confidence_table):
    """Each verdict's confidence, looked up in the confidence table. Empty when the table has no row for that verdict:
    before practice (the table is empty), or for "unknown".

    verdicts: the verdicts of this hour's alarms.
    confidence_table: as confidence_table_from_alarms made it (kept in the trained model).
    Returns one confidence per verdict, with the verdicts' own labels.
    """
    confidence_by_verdict = confidence_table.set_index("verdict")["confidence"]  # a lookup: verdict -> confidence
    # map: replaces each verdict by its confidence in the lookup; a verdict the lookup doesn't have becomes empty.
    return verdicts.map(confidence_by_verdict).astype(float)
