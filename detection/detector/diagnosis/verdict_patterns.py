"""What kind of problem a flagged row is: its two main reasons, matched to a pattern.

What it does:
  - verdicts_from_reasons: gives each flagged row a verdict, from its two main reasons (shap_reasons.py), the signs
    of its values and, for a meter drift, whether its home's gap was normal last night (night_gap_check.py).
  - normal_phase_unexplained_energy: how far a phase's unexplained energy strays from 0 in honest hours, worked out
    from the learning year (2018: 1.04%). Energy counts as missing only beyond it.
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
  unexplained energy       anything                 energy adding up     real change in use           no
  anything                 unexplained energy       energy adding up     real change in use           no
  anything else                                                          unknown: a person decides    yes

  "unexplained energy" is the phase's unexplained energy. "Energy missing" means it is above the normal limit: the
  transformer sent more than the homes recorded, after the expected losses, and by more than in 99.9% of the learning
  year's hours (2018: 1.04%). "Energy adding up" means it is within the limit, either way: off by no more than in
  honest hours.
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
  - Energy counts as missing only beyond the normal limit, not just above 0. A phase is a little off even in honest
    hours, and the forest finds 0.9% off very strange, because the learning year almost never went that far. With
    "above 0", 43 of practice's energy-missing alarms were false: their phases were 0.65% to 1.44% off (0.86% in the
    middle), against 1.94% for the 208 right ones. A row whose phase is within the limit has nothing missing beyond
    normal, so when the unexplained energy is one of its two reasons, it's a real change in use (without that line,
    it would end up unknown, still an alarm).
  - Meter drift and real change look at whether consumption is one of the two reasons, because a home's voltage moves
    with its own use (less current through its cable, higher voltage at its meter): a big change in use pushes through
    both the consumption and the voltage gap, and either one can come first.
  - Energy appearing beyond the normal limit (the homes recorded more than the transformer sent) has no line: it ends
    up unknown. That keeps the held-out over-reporting a fair test of the whole system.
  - The hour has no line of its own: when it is one of the two reasons, the other reason decides.
"""

import pandas as pd  # tables

from detector import settings  # the verdict names


def normal_phase_unexplained_energy(training_rows_with_scores):
    """How far a phase's unexplained energy normally strays from 0, in % (2018: 1.04%).

    Returns one number: the NORMAL_UNEXPLAINED_ENERGY_PERCENTILE-th percentile of the learning year's unexplained
    energies' distances from 0, either way (missing or appearing). With 99.9: in 99.9% of the learning year's rows,
    the phase was at most this far off.
    Takes training_rows_with_scores: the learning year's rows, as the trained model keeps them (with their five
    features; each home row carries its phase's value).
    Called by check_hour (its step 4), every hour, like the night limit; the result goes to verdicts_from_reasons,
    where energy counts as missing only above it.
    Why: a phase is a little off even in honest hours, and "above 0" called those hours theft (in practice, 43 false
    energy-missing alarms).
    """
    distances_from_0 = training_rows_with_scores["phase_unexplained_energy"].abs()  # -0.8% and +0.8%: both 0.8% off
    return float(distances_from_0.quantile(settings.NORMAL_UNEXPLAINED_ENERGY_PERCENTILE / 100))  # 99.9 -> 0.999


def verdicts_from_reasons(flagged_rows, reasons, is_home_voltage_gap_normal_last_night,
                          normal_phase_unexplained_energy_percent):
    """Each flagged row's verdict, from the pattern table at the top of this file, read from top to bottom.

    flagged_rows: forest-table rows that scored below T (they hold the five features).
    reasons: the same rows' two main reasons, as two_main_reasons (shap_reasons.py) returns them.
    is_home_voltage_gap_normal_last_night: the same rows' yes/no, as night_gap_check.py returns it (only the meter
      drift line reads it).
    normal_phase_unexplained_energy_percent: the normal limit, as normal_phase_unexplained_energy returns it: energy
      counts as missing only above it, and adds up within it, either way.
    Returns one verdict name per flagged row, with flagged_rows' row labels.
    """
    verdicts = []
    for row_label, row in flagged_rows.iterrows():  # one flagged row at a time: its label, then its values
        main_reason = reasons.loc[row_label, "main_reason"]
        two_reasons = {main_reason, reasons.loc[row_label, "second_reason"]}  # a set, to ask "is X one of the two?"
        unexplained_energy = row["phase_unexplained_energy"]
        # More missing than in honest hours: the transformer sent more than the homes recorded, beyond the limit.
        is_energy_missing = unexplained_energy > normal_phase_unexplained_energy_percent
        # Off by no more than in honest hours, either way (abs: -0.8% and +0.8% are both 0.8% off).
        is_energy_adding_up = abs(unexplained_energy) <= normal_phase_unexplained_energy_percent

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
        elif "phase_unexplained_energy" in two_reasons and is_energy_adding_up:
            # The phase is off by no more than in honest hours: nothing is missing beyond normal, so every kWh is
            # accounted for. A real change in use.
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
