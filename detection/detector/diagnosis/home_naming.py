"""Which home explains missing energy on a phase: the home whose drop below its usual matches it.

What it does:
  - suspected_homes: for a phase where the diagnosis found missing energy, the homes whose drop below their usual
    over the newest 24 hours matches the energy missing on the phase over the same hours, closest match first.

Why it exists: when a home hides energy from its meter, the same kWh show up twice. The phase loses them (the
transformer measures them, the homes' meters don't), and the thief's own records drop by them. So, added up over the
same hours, the thief's drop below its usual is about the energy missing on the phase. An honest home's drop creates
no missing energy, because the transformer sends less as well.

How it works, in six steps, with one example (a thief hides 0.4 kWh an hour for 10 hours):
  1. take the newest 24 hours (the new hour and the 23 before it). If any of them is incomplete (a home's reading
     missing, or no energy measured), stop and name nobody: every total must cover the same full day;
  2. add up the energy missing on the phase, hour by hour: what the transformer sent - what the homes recorded - the
     expected cable losses (example: 10 x 0.4 = 4.0 kWh);
  3. if that is not more than 1% of what the phase received over the same hours, stop and name nobody: it could be
     noise;
  4. add up each home's drop, hour by hour: its usual - what it recorded (example: the thief 4.0; honest homes their
     own ups and downs, such as 0.8 or -0.5);
  5. keep the homes whose drop is within 30% of the missing energy (example: from 2.8 to 5.2 kWh);
  6. list them, closest first. If none is kept, nobody is named: the suspected homes stay empty, and the verdict
     stays under_reporting (energy is missing on the phase either way).

Choices:
  - It never needs to know when the theft started: both totals cover the same 24 hours, so whatever part of the
    theft falls inside them shows up in both.
  - A new theft is flagged at once (by the forest), but named only once enough energy has gone missing (step 3):
    in one hour, an honest home's ups and downs look just like a theft.
  - A named home is a suspect, never proof: an honest home whose real drop happens to be about the same size is
    listed too. If no home matches (a thief can hide a brand-new appliance behind a bypass, so their records don't
    drop), nobody is named rather than the closest home, which would accuse an innocent one.
  - Every total covers the same full 24 hours. An incomplete hour stops the naming (the alarm itself is still raised):
    a total over fewer hours would leave the homes' honest ups and downs too little time to cancel out. Every home
    always has a usual: learning leaves one for every hour of the day and type of day (a new home would mean a new
    street, and learning again).
"""

import pandas as pd  # tables

from detector import settings  # the naming settings, and the name of the consumption usual
from detector.features.losses_regression import expected_losses  # the cable losses expected at each hour


def suspected_homes(phase, homes_rows, phases_rows, last_usuals, losses_fit):
    """The homes on this phase whose drop below their usual matches the energy missing on the phase over the newest
    24 hours, closest match first. An empty list when one of the 24 hours is incomplete, when too little energy is
    missing, or when no home matches.

    phase: the phase where the diagnosis found missing energy (A, B or C).
    homes_rows, phases_rows: the new hour's home rows and phase rows, together with the memory's. Only the newest
        24 hours are used.
    last_usuals: the last usuals, already updated with the new hour (columns: see LAST_USUALS_COLUMNS).
    losses_fit: the losses fit (one row per phase: phase, a, b).
    """
    # 1. This phase's newest 24 hours: the newest hour and the 23 before it.
    newest_hour = phases_rows["timestamp"].max()
    first_hour = newest_hour - pd.Timedelta(hours=settings.NAMING_WINDOW_HOURS - 1)
    is_in_window = phases_rows["timestamp"].between(first_hour, newest_hour)  # between(): both ends included
    window_phase_rows = phases_rows[is_in_window & (phases_rows["phase"] == phase)]
    #    Every total must cover the same full day, so all 24 hours must be complete: the transformer measured energy,
    #    and every home on the phase sent its reading. Otherwise nobody is named (the alarm itself is still raised).
    is_complete = (window_phase_rows["transformer_kwh"] > 0) & (
        window_phase_rows["nb_homes_reporting"] == window_phase_rows["nb_homes_on_phase"]
    )
    if len(window_phase_rows) < settings.NAMING_WINDOW_HOURS or not is_complete.all():
        return []

    # 2. The energy missing on the phase, added up: sent - recorded - expected losses, hour by hour.
    missing_kwh_each_hour = (
        window_phase_rows["transformer_kwh"]
        - window_phase_rows["homes_kwh"]
        - expected_losses(window_phase_rows, losses_fit)
    )
    missing_kwh = missing_kwh_each_hour.sum()

    # 3. Not more than 1% of what the phase received: too little to tell from noise, so nobody is named.
    received_kwh = window_phase_rows["transformer_kwh"].sum()
    if missing_kwh <= settings.NAMING_MINIMUM_MISSING_SHARE * received_kwh:
        return []

    # 4. Each home's drop below its usual, added up over the same hours.
    is_on_phase_in_window = (homes_rows["phase"] == phase) & homes_rows["timestamp"].isin(window_phase_rows["timestamp"])
    window_home_rows = homes_rows[is_on_phase_in_window]
    #    Each home row gets its usual: the last usual of its home, at its hour of day, on its type of day (every home
    #    always has one: learning leaves one for every hour of the day and type of day).
    consumption_usuals = last_usuals[last_usuals["usual_of"] == settings.USUAL_OF_CONSUMPTION]
    consumption_usuals = consumption_usuals.rename(columns={"home_or_phase": "home_id"})
    rows_with_usual = window_home_rows.assign(hour_of_day=window_home_rows["timestamp"].dt.hour).merge(
        consumption_usuals[["home_id", "hour_of_day", "day_type", "usual"]],
        on=["home_id", "hour_of_day", "day_type"],  # merge: each home row gets the usual with the same three values
    )
    drop_kwh_each_hour = rows_with_usual["usual"] - rows_with_usual["kwh"]  # above 0: recorded less than usual
    #    One total per home: groupby gathers each home's 24 hours, sum() adds them up.
    drop_kwh_of_each_home = drop_kwh_each_hour.groupby(rows_with_usual["home_id"]).sum()

    # 5. The homes whose drop is within 30% of the missing energy, either way.
    distance_from_missing = (drop_kwh_of_each_home - missing_kwh).abs()  # abs(): the distance, whatever the sign
    is_close_enough = distance_from_missing <= settings.NAMING_MATCH_TOLERANCE * missing_kwh

    # 6. Those homes, closest first.
    return list(distance_from_missing[is_close_enough].sort_values().index)
