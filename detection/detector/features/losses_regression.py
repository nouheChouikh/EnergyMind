"""Expected cable losses on each phase (plan step 3).

What it does:
  - fit_losses_regression: once, at learning, finds a and b of expected losses = a + b x E² for each phase.
    E is the transformer's energy on the phase; the losses are E minus the sum of the phase's homes' kWh.
  - expected_losses: live, every hour, gives each phase's expected losses at the new hour.

Why it exists: phase_unexplained_energy (plan step 4) must know how much energy the cables normally lose. In it
(energy sent − energy the homes recorded − expected losses), losses are the only part nobody measures, and they
grow with the square of the load, so a fixed allowance can't fit both quiet and busy hours.

Choices:
  - The fit learns only from usable phase rows: one phase at one hour where the transformer measured energy, every
    home on the phase sent its kWh, and no rule finding touches that phase at that hour (a home's or the
    transformer's finding touches its phase; a street finding touches all three). One broken reading can outweigh
    weeks of real losses, and a least-squares line is pulled hardest by the biggest errors.
  - It's a linear regression on E² (scikit-learn's LinearRegression): a straight line drawn against E² instead of
    E. Only its two numbers, a and b, are kept, so the saved model stays plain numbers.
  - The fit stops with an error naming the phase when b isn't positive (losses that don't grow with the load
    aren't physical) or when a phase has no usable phase row (e.g. one of its homes' meters never reported).
  - No energy sent, nothing lost: expected losses are 0 when E is 0. An empty or negative E is a broken reading
    (the transformer rule catches it), so it has no expected losses: the answer is empty.
  - Expected losses are never below 0. a is the curve's height at 0 kWh, where no learning hour sits, so the fit
    can give an a slightly below 0; the curve then dips below 0 at small loads, where a loss can't be. There the
    answer is 0. The fit itself isn't changed: forcing a to 0 would tilt the whole curve and make it worse at the
    hours it learned from.
"""

import numpy as np  # np.select: picks one answer per row from a list of cases; np.nan: an empty value
import pandas as pd  # tables
from sklearn.linear_model import LinearRegression  # draws the best straight line through points (least squares)

from detector import settings  # the three phases
from detector.data_formats import LOSSES_FIT_COLUMNS  # the fit's columns: phase, a, b


# =============================================================================
# THE FIT (once, at learning)
# =============================================================================
def fit_losses_regression(phases_table, rule_findings):
    """a and b of expected losses = a + b x E², for each phase, learned from the usable phase rows only.

    phases_table: the phases table's rows for the learning hours (one row per phase and hour).
    rule_findings: the rules' findings for those same hours (the table rules/findings.py writes).
    Returns a table with the columns of LOSSES_FIT_COLUMNS: one row per phase, A then B then C.
    Raises ValueError, naming the phase, if a phase has no usable phase row or its b isn't positive.
    """
    # Every phase's usable rows, before they're split by phase below.
    all_usable_phase_rows = usable_phase_rows(phases_table, rule_findings)
    fit_rows = []  # one row (a dictionary) per phase, turned into a table at the end
    for phase in settings.PHASES:
        one_phase = all_usable_phase_rows[all_usable_phase_rows["phase"] == phase]  # this phase's usable rows
        if one_phase.empty:
            raise ValueError(
                f"phase {phase} has no usable phase row to fit its losses (no complete hour that no rule caught): "
                "a home's meter on it may never have reported"
            )
        energy = one_phase["transformer_kwh"]  # E: what the transformer sent on this phase, each hour
        losses = energy - one_phase["homes_kwh"]  # what the homes' meters didn't record: lost in the cables
        # scikit-learn wants its input as a table, one column per input: here a single column, E².
        energy_squared = (energy**2).to_frame()
        # The straight line through the points (E², losses): losses = a + b x E².
        line = LinearRegression().fit(energy_squared, losses)
        a = float(line.intercept_)  # where the line starts (at E² = 0): the fixed part
        b = float(line.coef_[0])  # the line's slope: how fast the losses grow with E²
        if b <= 0:
            raise ValueError(f"phase {phase}: its losses don't grow with the load (b = {b:.3g}), which isn't physical")
        fit_rows.append({"phase": phase, "a": a, "b": b})
    return pd.DataFrame(fit_rows, columns=LOSSES_FIT_COLUMNS)


# =============================================================================
# WHICH PHASE ROWS THE FIT LEARNS FROM
# =============================================================================
def usable_phase_rows(phases_table, rule_findings):
    """The phases table's rows the fit may learn from: complete hours that no rule finding touches."""
    # Complete: the transformer measured energy, and every home on the phase sent its kWh.
    is_energy_measured = phases_table["transformer_kwh"] > 0  # an empty value fails "> 0" too
    has_every_home_reported = phases_table["nb_homes_reporting"] == phases_table["nb_homes_on_phase"]
    is_complete = is_energy_measured & has_every_home_reported

    # Touched: go through the findings one at a time, and mark the rows each one concerns.
    is_touched = pd.Series(False, index=phases_table.index)  # nothing marked yet
    for finding in rule_findings.itertuples():  # one finding at a time: finding.timestamp, finding.phase...
        is_same_hour = phases_table["timestamp"] == finding.timestamp
        if pd.isna(finding.phase):
            # A street finding has no phase: it concerns all three phases at its hour.
            is_touched = is_touched | is_same_hour
        else:
            # A home's, the transformer's or an outage's finding concerns only its own phase.
            is_touched = is_touched | (is_same_hour & (phases_table["phase"] == finding.phase))

    return phases_table[is_complete & ~is_touched]  # "~" means "not": complete and not touched


# =============================================================================
# EXPECTED LOSSES (live, every hour)
# =============================================================================
def expected_losses(new_hour_phases, losses_fit):
    """Each phase's expected cable losses at the new hour, in kWh (never below 0): one value per row of
    new_hour_phases, in order.

    new_hour_phases: the phases table's rows for the hour being checked (one row per phase).
    losses_fit: the fit's table (one row per phase: phase, a, b), as learning returned it.
    """
    energy = new_hour_phases["transformer_kwh"]  # E, for each phase row
    # Each row's own a and b, looked up in the fit by the row's phase.
    fit_by_phase = losses_fit.set_index("phase")  # the fit, findable by phase
    a = new_hour_phases["phase"].map(fit_by_phase["a"])
    b = new_hour_phases["phase"].map(fit_by_phase["b"])
    # One answer per row, by case:
    #   energy sent (E above 0)   ->  the formula, a + b x E², but never below 0
    #   no energy sent (E is 0)   ->  0: nothing was lost
    #   empty or negative E       ->  empty: a broken reading has no expected losses
    # clip(lower=0.0): a value below 0 becomes 0 (a loss can't be negative); every other value stays as it is.
    losses_from_formula = (a + b * energy**2).clip(lower=0.0)
    answers = np.select([energy > 0, energy == 0], [losses_from_formula, 0.0], default=np.nan)
    return pd.Series(answers, index=new_hour_phases.index)
