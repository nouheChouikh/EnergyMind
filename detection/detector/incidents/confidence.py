"""Confidence: how often each claim the system makes was right in practice.

A claim is something an alarm says that can be right or wrong: its verdict ("energy is missing on phase B", "meter
voltage drift"...), or its suspected homes ("the thief is among H073 and H021").

What it does:
  - confidence_from_counts: the formula, (right flagged + 1) / (total flagged + 2).
  - confidence_table_from_alarms: practice's alarms, each with a yes/no from the answer key, turned into one row per
    claim: one per kind of verdict, plus one for the suspected homes (the confidence table, saved with the trained
    model).
  - confidence_of: each alarm's confidence for one claim, looked up in that table (the hourly check uses it every
    hour, twice: for each alarm's verdict, and for its suspected homes).

Why it exists: a claim alone doesn't say how far to trust it. "Theft suspected · 75% (10 practice cases)" tells the
operator that, in practice, this kind of alarm was right 75% of the time. Practice fills the table, because it has the
answers. The final test checks the numbers hold on months it never saw, and never changes them.

How the pieces fit together:
  practice run -> every alarm + its yes/no from the answer key -> confidence_table_from_alarms -> the table (saved)
  every hour (final test, live) -> this hour's alarms -> confidence_of(their claims, the table) -> "theft suspected · 75%"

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
  - An under_reporting alarm makes two claims, and each gets its own confidence: its verdict, "energy is missing on
    this phase", and, when it has suspected homes, "the thief is among them". A wrong suspect doesn't lower the
    first, and a right verdict doesn't hide a wrong suspect.
"""

import pandas as pd  # tables

from detector import settings  # the verdict names, and the suspected homes' claim
from detector.data_formats import CONFIDENCE_TABLE_COLUMNS  # the confidence table's columns


def confidence_from_counts(number_right, number_of_alarms):
    """The confidence of one claim: (right + 1) / (total + 2), from 0 to 1.
    Example: 8 right out of 10 alarms gives 9 / 12 = 0.75. Works on single numbers or on whole columns."""
    return (number_right + 1) / (number_of_alarms + 2)


def confidence_table_from_alarms(verdicts, is_right, is_thief_among_suspects):
    """The confidence table: how often each claim was right in practice.

    Called by: practice (run_practice.py), once, at the end of its run, with the forest's alarms and the judge's
        yes/no for each of them.
    Why: the detector never sees the answer key; practice does. So practice measures how often each claim was right,
        and saves the table in the trained model, where the hourly check reads it every hour (confidence_of).
    Takes:
        verdicts: what each practice alarm said, one entry per alarm.
        is_right: yes or no for each alarm, in the same order: did the answer key agree with its verdict?
        is_thief_among_suspects: for each alarm, in the same order: yes or no if it had suspected homes (was the thief
            among them?), empty if it had none.
    Returns: a table with the columns of CONFIDENCE_TABLE_COLUMNS, one row per claim: one per kind of verdict
        ("unknown" gets none), plus one for the suspected homes (settings.CLAIM_SUSPECTED_HOMES), each with its number
        of alarms, how many were right, and its confidence.

    Example: 4 under_reporting alarms, all on a theft; 2 had suspected homes, the thief among them in 1.
        under_reporting   4 alarms, 4 right
        suspected_homes   2 alarms, 1 right
    """
    # 1. One claim per alarm: its verdict, right or not.
    claims = pd.DataFrame({"claim": verdicts.to_numpy(), "is_right": is_right.to_numpy()})
    # 2. One more claim per alarm that had suspected homes: "the thief is among them", right or not. Added only when
    #    there are some: stacking an empty table onto a full one is something pandas warns about.
    has_suspected_homes = is_thief_among_suspects.notna().to_numpy()  # notna: "is it filled in?"
    if has_suspected_homes.any():
        suspected_homes_claims = pd.DataFrame({
            "claim": settings.CLAIM_SUSPECTED_HOMES,
            "is_right": is_thief_among_suspects.to_numpy()[has_suspected_homes],
        })
        claims = pd.concat([claims, suspected_homes_claims], ignore_index=True)
    claims["is_right"] = claims["is_right"].astype(bool)  # yes/no, so they add up as 1 and 0 below
    claims = claims[claims["claim"] != settings.VERDICT_UNKNOWN]  # unknown isn't a claim: no confidence
    # 3. groupby("claim"): one group per claim. For each group: size = how many alarms made it; sum of the yes/no
    #    answers = how many were right (a yes counts 1, a no counts 0).
    counts = claims.groupby("claim")["is_right"].agg(number_of_alarms="size", number_right="sum").reset_index()
    counts["confidence"] = confidence_from_counts(counts["number_right"], counts["number_of_alarms"])
    return counts[CONFIDENCE_TABLE_COLUMNS]


def confidence_of(claims, confidence_table):
    """Each alarm's confidence for one claim, looked up in the confidence table.

    Called by: the hourly check (check_hour, step 7), every hour, twice: with each alarm's verdict (how far to trust
        "energy is missing", "meter voltage drift"...), then with "suspected_homes" for each alarm that has suspected
        homes (how far to trust "the thief is among these homes").
    Takes:
        claims: one claim per alarm: its verdict, or "suspected_homes", or nothing (None) for no confidence.
        confidence_table: as confidence_table_from_alarms made it (kept in the trained model).
    Returns: one confidence per alarm, on the alarm's own row. Empty when the table has no row for the claim: before
        practice (the table is empty), for "unknown", and for an alarm given no claim (None).
    Where it goes: the alarm's verdict_confidence and suspected_homes_confidence columns, which the operator reads.
    """
    confidence_by_claim = confidence_table.set_index("claim")["confidence"]  # a lookup: claim -> confidence
    # map: replaces each claim by its confidence in the lookup; a claim the lookup doesn't have becomes empty.
    return claims.map(confidence_by_claim).astype(float)
