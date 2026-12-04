"""The night check: was a home's voltage gap with its neighbours normal last night? (before calling a meter drift)

What it does:
  - normal_voltage_gap_with_neighbours_at_night: how far a home's gap normally strays from its usual gap at night,
    worked out from the learning year (2018: 1.10 V).
  - is_home_voltage_gap_normal_last_night: for each flagged row, yes when its home's gap stayed within that distance
    of its usual over its last night.

Why it exists: the pattern table (verdict_patterns.py) calls a home's voltage reading drifted when the voltage gap is
the main reason and the home's own use isn't one of the two reasons. On cold evenings that misfires: heavy use further
down the cable lowers the voltage along it, so a home's gap moves while its meter is fine. In November 2019 (a
practice month), 73 such alarms were false. At night almost nobody uses power: the cable carries little current and
that tilt disappears, while a drifted meter's error stays. Example from November: H055, meter fine, was 2.70 V off
its usual gap in the evening but only 0.25 V at night; H070, a real drift, was 6.03 V off in the evening and 5.93 V
at night.

Choices:
  - Last night = the home's newest 5 night hours (01:00 to 05:00, settings.NIGHT_HOURS): one whole night. The median
    of the 5, not the average: one odd hour doesn't decide.
  - It reads only the memory, the hours before the new one: a check at 03:00 looks at 03:00 to 05:00 the night before
    and 01:00 to 02:00 tonight.
  - Each night hour's gap is compared with the usual it was compared with that night: the last usual remembered for
    its home, hour of day and type of day. Each of those night hours is the newest of its kind, so no later hour has
    overwritten its usual. That's why check_hour passes the last usuals as the previous hour left them: at Wednesday
    03:00, the new hour's own usuals would overwrite Tuesday 03:00's.
  - Empty night values (no reading, or no usual yet) are skipped. A home with no night value at all counts as normal:
    its voltage reading is only called drifted when its night shows it. The price: a drift on a home whose night can't
    be checked raises no alarm.
  - The limit comes from the learning year's rows kept in the trained model, like the sag and surge limits: a
    percentile (settings.NORMAL_NIGHT_VOLTAGE_GAP_PERCENTILE) of their night hours' distances from the usual gap.
"""

from detector import settings  # the night hours, the percentile, the usual gap's name


def normal_voltage_gap_with_neighbours_at_night(training_rows_with_scores):
    """How far a home's voltage gap normally strays from its usual gap at night, in volts (2018: 1.10 V).

    training_rows_with_scores: the learning year's rows, as the trained model keeps them (with their five features).
    Returns one number: the NORMAL_NIGHT_VOLTAGE_GAP_PERCENTILE-th percentile of the night hours' distances from the
    usual gap, either way. With 99: in 99% of the learning year's night hours, the gap was at most this far from its
    usual.
    """
    is_night_hour = training_rows_with_scores["hour"].isin(settings.NIGHT_HOURS)  # 01:00 to 05:00
    night_gaps_vs_usual = training_rows_with_scores.loc[is_night_hour, "voltage_gap_with_neighbours_vs_usual"]
    distances_from_usual = night_gaps_vs_usual.abs()  # abs(): -0.8 V and +0.8 V are both 0.8 V away from the usual
    return float(distances_from_usual.quantile(settings.NORMAL_NIGHT_VOLTAGE_GAP_PERCENTILE / 100))  # 99 -> 0.99


def is_home_voltage_gap_normal_last_night(
    flagged_rows, homes_memory, last_usuals, normal_voltage_gap_with_neighbours_at_night_v
):
    """Yes/no for each flagged row: was its home's voltage gap normal last night?

    flagged_rows: the forest-table rows that scored below T (their home_id says whose night to look at).
    homes_memory: the memory's past home rows, with each hour's gap (HOMES_MEMORY_COLUMNS).
    last_usuals: the last usuals table as the previous hour left it (LAST_USUALS_COLUMNS).
    normal_voltage_gap_with_neighbours_at_night_v: the limit, from normal_voltage_gap_with_neighbours_at_night.
    Returns one yes/no per flagged row, with flagged_rows' row labels: yes when the median of its home's last night's
    gaps, each minus its usual, is within the limit either way, or when there's no night value to check.
    """
    # 1. The memory's night rows (01:00 to 05:00) of the flagged homes, oldest first.
    is_night_row = homes_memory["timestamp"].dt.hour.isin(settings.NIGHT_HOURS)
    is_flagged_home = homes_memory["home_id"].isin(flagged_rows["home_id"])
    night_rows = homes_memory[is_night_row & is_flagged_home].sort_values("timestamp")

    # 2. Each home's last night: its newest 5 night hours (tail: the last 5 rows of each home).
    last_night_rows = night_rows.groupby("home_id").tail(len(settings.NIGHT_HOURS))

    # 3. The usual gap each of those hours was compared with: the last usual remembered for its home, hour of day and
    #    type of day. merge: each night row gets the usual whose home, hour of day and type of day match its own
    #    (empty if none is remembered).
    gap_usuals = last_usuals[last_usuals["usual_of"] == settings.USUAL_OF_VOLTAGE_GAP_WITH_NEIGHBOURS]
    gap_usuals = gap_usuals.rename(columns={"home_or_phase": "home_id"})[["home_id", "hour_of_day", "day_type", "usual"]]
    last_night_rows = last_night_rows.assign(hour_of_day=last_night_rows["timestamp"].dt.hour)
    last_night_rows = last_night_rows.merge(gap_usuals, on=["home_id", "hour_of_day", "day_type"], how="left")

    # 4. How far each hour's gap was from its usual, then each home's median over its last night (empty values are
    #    skipped).
    last_night_rows["gap_vs_usual"] = last_night_rows["voltage_gap_with_neighbours"] - last_night_rows["usual"]
    median_gap_vs_usual_of_each_home = last_night_rows.groupby("home_id")["gap_vs_usual"].median()

    # 5. Each flagged row: normal when its home's median is within the limit either way, or when it has none.
    median_of_each_flagged_row = flagged_rows["home_id"].map(median_gap_vs_usual_of_each_home)
    is_within_limit = median_of_each_flagged_row.abs() <= normal_voltage_gap_with_neighbours_at_night_v
    has_no_night_value = median_of_each_flagged_row.isna()  # isna: "is it empty?"
    return is_within_limit | has_no_night_value  # "|" means "or"
