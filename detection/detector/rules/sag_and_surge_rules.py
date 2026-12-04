"""Sags and surges: the grid's voltage dropping or rising, seen on the transformer's voltage (a rule).

What it does:
  - sag_and_surge_limits_from_learning_year: the two limits, worked out from the learning year's rows (kept in the
    trained model): SAG_AND_SURGE_LIMIT_MULTIPLIER times the transformer's largest moves away from its usual.
  - sag_and_surge_findings: at the new hour, one finding for each phase whose transformer voltage moved past a limit:
    voltage_sag_upstream below its usual, voltage_surge_upstream above.

Why it exists: a sag or a surge comes from the grid, upstream of every home, so it shows on the transformer's
voltage. The forest can't tell a move just past what it learned from a far bigger one (it gave -3 V and -45 V the
same score), so in practice it named none of the 6 real sags and surges. A fixed limit can.

Choices:
  - It runs after the usuals, not with the other rules (findings.py): it needs the transformer's usual, which only
    exists once the forest table is built. check_hour calls it right after, and adds its findings to the rules'.
  - It reads the transformer's move from the forest table (transformer_voltage_vs_usual), where every home row carries
    its own phase's value: the same number the forest sees, so the two can't disagree.
  - A phase with no value gets no finding: either a rule already caught its transformer reading (an outage reads 0 V,
    and the outage is already reported), or it has no usual yet.
  - The limits come from the training rows the trained model already keeps (the rows the forest learned from), so
    the trained model needs no new item.
  - A finding is about the phase (scope phase, no home), like an outage: a grid event touches every home on it.
"""

import pandas as pd  # tables

from detector import settings  # the multiplier, the verdict and scope names
from detector.data_formats import RULE_FINDINGS_COLUMNS  # the findings table's columns


def sag_and_surge_limits_from_learning_year(training_rows_with_scores):
    """The sag limit and the surge limit: how far, in volts, the transformer's voltage must move away from its usual
    to count as a sag (below) or a surge (above).

    training_rows_with_scores: the rows the forest learned from (trained_model.training_rows_with_scores); only their
        transformer_voltage_vs_usual column is read.
    Returns (sag_limit_vs_usual_v, surge_limit_vs_usual_v): SAG_AND_SURGE_LIMIT_MULTIPLIER times the lowest move, and
    times the highest move. Learning year 2018: lowest -1.70 V and highest +1.45 V, so -5.10 V and +4.35 V.
    """
    transformer_moves = training_rows_with_scores["transformer_voltage_vs_usual"]  # one move per learning row
    # float(): a plain decimal number (pandas gives its own kind of number).
    sag_limit_vs_usual_v = float(settings.SAG_AND_SURGE_LIMIT_MULTIPLIER * transformer_moves.min())
    surge_limit_vs_usual_v = float(settings.SAG_AND_SURGE_LIMIT_MULTIPLIER * transformer_moves.max())
    return sag_limit_vs_usual_v, surge_limit_vs_usual_v


def sag_and_surge_findings(forest_table, new_hour_homes, sag_limit_vs_usual_v, surge_limit_vs_usual_v):
    """The new hour's sags and surges: one finding per phase whose transformer voltage moved past a limit.

    forest_table: the new hour's forest table (one row per home); its timestamp and transformer_voltage_vs_usual are
        read.
    new_hour_homes: the homes table's rows for the new hour (the same row labels as forest_table); they say which
        phase each home is on.
    sag_limit_vs_usual_v, surge_limit_vs_usual_v: as sag_and_surge_limits_from_learning_year returns them.
    Returns a findings table (RULE_FINDINGS_COLUMNS): one row per phase with a sag or a surge, about the phase (no
    home); empty, with the same columns, if there is none.
    """
    # 1. Each phase's transformer move. Every home row carries its own phase's value, so the home rows are grouped by
    #    phase: groupby(...) puts together the rows of each phase (matched by row label); first() keeps the first
    #    filled-in value of each phase (empty if the phase has none). The phases come out in order: A, B, C.
    move_of_each_phase = forest_table["transformer_voltage_vs_usual"].groupby(new_hour_homes["phase"]).first()

    # 2. Phase by phase: a finding if its move is past a limit.
    new_hour = forest_table["timestamp"].iloc[0]  # the hour being checked (the same on every row)
    findings = []  # one dictionary per finding
    for phase, move in move_of_each_phase.items():  # items(): each phase with its move, e.g. ("A", -45.3)
        if pd.isna(move):
            continue  # no value: a rule already caught its transformer reading, or it has no usual yet
        if move < sag_limit_vs_usual_v:
            verdict = settings.VERDICT_VOLTAGE_SAG  # further below its usual than the sag limit
        elif move > surge_limit_vs_usual_v:
            verdict = settings.VERDICT_VOLTAGE_SURGE  # further above its usual than the surge limit
        else:
            continue  # within the limits: nothing to report
        findings.append({
            "timestamp": new_hour,
            "scope": settings.SCOPE_PHASE,
            "phase": phase,
            "home_id": None,  # about the whole phase, not one home
            "verdict": verdict,
        })

    # 3. The findings as a table, with the findings table's columns even when there's none.
    return pd.DataFrame(findings, columns=RULE_FINDINGS_COLUMNS)
