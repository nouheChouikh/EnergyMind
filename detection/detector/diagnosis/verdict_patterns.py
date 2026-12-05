"""What kind of problem a flagged row is: its two main reasons, matched to a pattern.

What it does:
  - verdicts_from_reasons: gives each flagged row a verdict, from its two main reasons (shap_reasons.py), the signs
    of its values and, for a meter drift, whether its home's gap was normal last night (night_gap_check.py).
  - is_alarm: says which verdicts raise an alarm (all of them, except a real change in use).

Why it exists: the forest only says whether a row is strange. The diagnosis says what kind of strange, so that a real
change in use (a holiday, a new air conditioner) is set aside instead of raising an alarm, and every alarm comes with
a name a person can act on.

The pattern table. It is read from top to bottom, and the first line that fits gives the verdict:

  main reason              second reason            also needs           verdict                      alarm?
  -----------------------  -----------------------  -------------------  ---------------------------  ------
  unexplained energy       anything                 energy missing       under-reporting (*)          yes
  anything                 unexplained energy       energy missing       under-reporting (*)          yes
  transformer voltage      anything                                      real change in use           no
  voltage gap              not consumption          gap off last night   meter voltage drift          yes
  voltage gap              not consumption                               real change in use (**)      no
  consumption              not unexplained energy                        real change in use           no
  not unexplained energy   consumption                                   real change in use           no
  anything else                                                          unknown: a person decides    yes

  "unexplained energy" is the phase's unexplained energy; "energy missing" means it is above 0 (the transformer sent
  more than the homes recorded, after the expected losses).
  (*) energy is missing on the phase. home_naming.py then looks for the homes whose drop matches it: the suspected
  homes. If none matches, the verdict stays under-reporting, with no suspected homes.
  (**) the home's gap was normal last night, or there was no night value to check (night_gap_check.py).

Choices:
  - A meter drift needs the night too. On cold evenings, heavy use further down the cable lowers the voltage along
    it, so a home's gap moves while its meter is fine: in November 2019, 73 meter drift alarms were false that way. At
    night that tilt disappears and a drifted meter's error stays, so the gap must have been off last night as well.
  - The transformer's voltage as main reason is a real change in use. A big move (a real sag or surge) goes past the
    sag and surge rule's limits (sag_and_surge_rules.py), which raises that alarm itself. A small move comes from the
    street's own use: when the whole street uses more, the transformer's voltage dips a little. In November 2019 the
    forest's 25 false sags dipped 0.8 to 1.4 V on cold evenings, and in practice none of its 44 sag and surge alarms
    was right. The theft lines come first, so missing energy still wins.
  - The transformer's voltage stays one of the forest's five numbers for now: besides false flags, it also helped
    flag the hours that caught real meter drifts in November (E102 and E105, transformer about 0.9 V below its
    usual). Taking it out needs a new forest and a practice run to judge, so it's left for later.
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


def verdicts_from_reasons(flagged_rows, reasons, is_home_voltage_gap_normal_last_night):
    """Each flagged row's verdict, from the pattern table at the top of this file, read from top to bottom.

    flagged_rows: forest-table rows that scored below T (they hold the five features).
    reasons: the same rows' two main reasons, as two_main_reasons (shap_reasons.py) returns them.
    is_home_voltage_gap_normal_last_night: the same rows' yes/no, as night_gap_check.py returns it (only the meter
      drift line reads it).
    Returns one verdict name per flagged row, with flagged_rows' row labels.
    """
    verdicts = []
    for row_label, row in flagged_rows.iterrows():  # one flagged row at a time: its label, then its values
        main_reason = reasons.loc[row_label, "main_reason"]
        two_reasons = {main_reason, reasons.loc[row_label, "second_reason"]}  # a set, to ask "is X one of the two?"
        is_energy_missing = row["phase_unexplained_energy"] > 0  # the transformer sent more than the homes recorded

        if "phase_unexplained_energy" in two_reasons and is_energy_missing:
            # Energy is missing on the phase: theft suspected.
            verdict = settings.VERDICT_UNDER_REPORTING
        elif main_reason == "transformer_voltage_vs_usual":
            # The transformer's voltage moved a little: the street's own use moved it (a big move, a real sag or
            # surge, is the sag and surge rule's job: sag_and_surge_rules.py).
            verdict = settings.VERDICT_REAL_CHANGE
        elif main_reason == "voltage_gap_with_neighbours_vs_usual" and "consumption_vs_usual" not in two_reasons:
            if is_home_voltage_gap_normal_last_night[row_label]:
                # Its gap was normal last night (or there was no night value to check): the street's own use moved
                # its gap this evening, a real change in use.
                verdict = settings.VERDICT_REAL_CHANGE
            else:
                # Its gap was off last night too, while its use isn't off: its meter's voltage reading drifted.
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
