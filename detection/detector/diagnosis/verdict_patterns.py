"""What kind of problem a flagged row is: its two main reasons, matched to a pattern.

What it does:
  - verdicts_from_reasons: gives each flagged row a verdict, from its two main reasons (shap_reasons.py) and the
    signs of its values.
  - is_alarm: says which verdicts raise an alarm (all of them, except a real change in use).

Why it exists: the forest only says whether a row is strange. The diagnosis says what kind of strange, so that a real
change in use (a holiday, a new air conditioner) is set aside instead of raising an alarm, and every alarm comes with
a name a person can act on.

The pattern table. It is read from top to bottom, and the first line that fits gives the verdict:

  main reason              second reason            also needs        verdict                      alarm?
  -----------------------  -----------------------  ----------------  ---------------------------  ------
  transformer voltage      anything                 below its usual   voltage sag upstream         yes
  transformer voltage      anything                 above its usual   voltage surge upstream       yes
  unexplained energy       anything                 energy missing    under-reporting (*)          yes
  anything                 unexplained energy       energy missing    under-reporting (*)          yes
  voltage gap              not consumption                            meter voltage drift          yes
  consumption              not unexplained energy                     real change in use           no
  not unexplained energy   consumption                                real change in use           no
  anything else                                                       unknown: a person decides    yes

  "unexplained energy" is the phase's unexplained energy; "energy missing" means it is above 0 (the transformer sent
  more than the homes recorded, after the expected losses).
  (*) theft suspected: home_naming.py then looks for the home whose drop matches the missing energy. If no home
  matches, the verdict becomes energy missing, unattributed.

Choices:
  - The transformer's voltage needs no other check: it is one value for the whole phase, measured upstream of every
    home, and no single home can move it.
  - Under-reporting and real change are mirror images: the home's use changed and energy is missing -> theft
    suspected; the home's use changed and every kWh is accounted for -> real change. The energy balance tells them
    apart.
  - Meter drift and real change look at whether consumption is one of the two reasons, because a home's voltage moves
    with its own use (less current through its cable, higher voltage at its meter): a big change in use pushes through
    both the consumption and the voltage gap, and either one can come first.
  - Energy appearing (the homes recorded more than the transformer sent) has no line: it ends up unknown. That keeps
    the held-out over-reporting a fair test of the whole system.
  - The hour has no line of its own: when it is one of the two reasons, the other reason decides.
"""

import pandas as pd  # tables

from detector import settings  # the verdict names


def verdicts_from_reasons(flagged_rows, reasons):
    """Each flagged row's verdict, from the pattern table at the top of this file, read from top to bottom.

    flagged_rows: forest-table rows that scored below T (they hold the five features).
    reasons: the same rows' two main reasons, as two_main_reasons (shap_reasons.py) returns them.
    Returns one verdict name per flagged row, with flagged_rows' row labels.
    """
    verdicts = []
    for row_label, row in flagged_rows.iterrows():  # one flagged row at a time: its label, then its values
        main_reason = reasons.loc[row_label, "main_reason"]
        two_reasons = {main_reason, reasons.loc[row_label, "second_reason"]}  # a set, to ask "is X one of the two?"
        is_energy_missing = row["phase_unexplained_energy"] > 0  # the transformer sent more than the homes recorded

        if main_reason == "transformer_voltage_vs_usual":
            # The transformer's voltage moved, upstream of every home: below its usual, a sag; above, a surge.
            if row["transformer_voltage_vs_usual"] < 0:
                verdict = settings.VERDICT_VOLTAGE_SAG
            else:
                verdict = settings.VERDICT_VOLTAGE_SURGE
        elif "phase_unexplained_energy" in two_reasons and is_energy_missing:
            # Energy is missing on the phase: theft suspected.
            verdict = settings.VERDICT_UNDER_REPORTING
        elif main_reason == "voltage_gap_with_neighbours_vs_usual" and "consumption_vs_usual" not in two_reasons:
            # The home's voltage is off while its use isn't: its meter's voltage reading drifted.
            verdict = settings.VERDICT_METER_VOLTAGE_DRIFT
        elif "consumption_vs_usual" in two_reasons and "phase_unexplained_energy" not in two_reasons:
            # The home's use changed, and every kWh is accounted for: a real change in use.
            verdict = settings.VERDICT_REAL_CHANGE
        else:
            # No line of the table fits: a person decides.
            verdict = settings.VERDICT_UNKNOWN
        verdicts.append(verdict)
    return pd.Series(verdicts, index=flagged_rows.index, dtype=object)


def is_alarm(verdicts):
    """Yes/no for each verdict: does it raise an alarm? Every verdict does, except a real change in use, which is only
    logged."""
    return verdicts != settings.VERDICT_REAL_CHANGE
