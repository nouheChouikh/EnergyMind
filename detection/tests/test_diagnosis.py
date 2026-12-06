"""Tests for detector/diagnosis/: from a flagged row to a verdict.

What it does: checks each diagnosis module on small made-up data where the right answer is known in advance. One
section per module, in the order they're built: the reasons (shap_reasons.py), then the verdicts
(verdict_patterns.py), then naming the home (home_naming.py), then the night check before a meter voltage drift
(night_gap_check.py).

Why it exists: the diagnosis decides whether a flagged row raises an alarm, and what the alarm is called. A reason in
the wrong order, or a pattern that misfires, would quietly raise false alarms or hide a real problem.

Choices:
  - A helper that builds test data starts with make_, so it never shares a name with the real data it imitates.
  - Test names start with the function they test (test_two_main_reasons_..., test_pushes_toward_strange_...), so the
    test report reads function by function.
  - The reasons' tests use a small forest (100 trees) trained on made-up ordinary rows: SHAP reads it in about a
    second, instead of the 12 seconds our real 1,600-tree forest takes.
"""

import numpy as np  # np.random.default_rng: made-up random values that are the same at every run
import pandas as pd  # tables
import pytest  # the test tool; @pytest.mark.parametrize runs one test once per case in a list

from detector import settings  # the verdict names
from detector.data_formats import (  # the tables' columns
    FOREST_FEATURES,
    FOREST_TABLE_COLUMNS,
    LAST_USUALS_COLUMNS,
    LOSSES_FIT_COLUMNS,
)
from detector.diagnosis.home_naming import suspected_homes  # the code being tested
from detector.diagnosis.night_gap_check import (  # the code being tested
    is_home_voltage_gap_normal_last_night,
    normal_voltage_gap_with_neighbours_at_night,
)
from detector.diagnosis.shap_reasons import (  # the code being tested
    make_explainer,
    pushes_toward_strange,
    two_main_reasons,
)
from detector.diagnosis.verdict_patterns import (  # the code being tested
    is_alarm,
    normal_phase_unexplained_energy,
    verdicts_from_reasons,
)
from detector.forest.forest_training import train_forest  # grows the small forest the tests explain


# =============================================================================
# THE REASONS (shap_reasons.py): helpers
# =============================================================================
def make_forest_trained_on_ordinary_rows():
    """A small forest (100 trees) trained on 2,000 made-up ordinary rows: each feature wobbles a little around
    "as usual" (0), and the hour goes 0, 1, ..., 23, then starts again (the same recipe as test_forest.py's rows).

    The random generator starts from a fixed number (0), so it makes the same rows, and the same forest, at every run.
    normal(0, size, n): n random values around 0, most of them within about 2 x size of it.
    """
    random_generator = np.random.default_rng(0)
    timestamps = pd.date_range("2019-07-01 00:00", periods=2000, freq="h")  # one row per hour
    ordinary_rows = pd.DataFrame({
        "timestamp": timestamps,
        "home_id": "H1",
        "consumption_vs_usual": random_generator.normal(0.0, 0.3, 2000),
        "voltage_gap_with_neighbours_vs_usual": random_generator.normal(0.0, 0.5, 2000),
        "phase_unexplained_energy": random_generator.normal(0.0, 0.3, 2000),
        "transformer_voltage_vs_usual": random_generator.normal(0.0, 0.4, 2000),
        "hour": timestamps.hour,
    })
    return train_forest(ordinary_rows, number_of_trees=100)


def make_row_to_explain(home_id, **strange_values):
    """One forest-table row at 12:00 where every feature is "as usual" (0), except the strange values given,
    e.g. make_row_to_explain("H2", consumption_vs_usual=5.0)."""
    row = {
        "timestamp": pd.Timestamp(2019, 7, 1, 12),
        "home_id": home_id,
        "consumption_vs_usual": 0.0,
        "voltage_gap_with_neighbours_vs_usual": 0.0,
        "phase_unexplained_energy": 0.0,
        "transformer_voltage_vs_usual": 0.0,
        "hour": 12,
    }
    row.update(strange_values)  # the strange values replace the "as usual" ones
    return row


# =============================================================================
# THE REASONS (shap_reasons.py)
# =============================================================================
def test_two_main_reasons_are_the_two_biggest_pushes():
    """Each row's main reason is its feature with the biggest push, and its second reason the next biggest."""
    # Prepare: two rows of pushes written by hand (cuts taken away), in the order of FOREST_FEATURES:
    #          consumption, voltage gap, unexplained energy, transformer voltage, hour.
    pushes = pd.DataFrame(
        [
            [0.5, 2.0, 0.1, 1.0, 0.2],  # row 10: the voltage gap pushed most (2.0), then the transformer voltage (1.0)
            [3.0, 0.4, 0.2, 0.1, 1.5],  # row 11: consumption pushed most (3.0), then the hour (1.5)
        ],
        index=[10, 11],
        columns=FOREST_FEATURES,
    )

    # Run.
    reasons = two_main_reasons(pushes)

    # Check: each row's two biggest pushes, biggest first, under the row's own label.
    assert list(reasons.index) == [10, 11]
    assert list(reasons["main_reason"]) == ["voltage_gap_with_neighbours_vs_usual", "consumption_vs_usual"]
    assert list(reasons["second_reason"]) == ["transformer_voltage_vs_usual", "hour"]


def test_pushes_toward_strange_are_biggest_on_the_strange_value():
    """SHAP's biggest push lands on the value that makes the row strange, as a positive number (cuts taken away),
    whichever feature it is."""
    # Prepare: a small forest that learned ordinary rows, and two rows to explain, each strange in one value only.
    # H2 uses 32 times its usual (consumption_vs_usual = 5, since 2 to the power 5 is 32); H3's transformer voltage
    # is 6 V below its usual. The ordinary rows wobble by about 0.3 and 0.4: both values are far outside that.
    explainer = make_explainer(make_forest_trained_on_ordinary_rows())
    rows_to_explain = pd.DataFrame(
        [
            make_row_to_explain("H2", consumption_vs_usual=5.0),
            make_row_to_explain("H3", transformer_voltage_vs_usual=-6.0),
        ],
        index=[20, 21],
        columns=FOREST_TABLE_COLUMNS,
    )

    # Run.
    pushes = pushes_toward_strange(explainer, rows_to_explain)

    # Check: one row of five pushes per row explained, under its own label and in the features' order...
    assert list(pushes.index) == [20, 21]
    assert list(pushes.columns) == FOREST_FEATURES
    # ...and in each row, the strange value has the biggest push, and it is above 0.
    assert pushes.loc[20].idxmax() == "consumption_vs_usual"  # idxmax(): the column holding the row's biggest value
    assert pushes.loc[20, "consumption_vs_usual"] > 0
    assert pushes.loc[21].idxmax() == "transformer_voltage_vs_usual"
    assert pushes.loc[21, "transformer_voltage_vs_usual"] > 0


def test_pushes_toward_strange_on_an_hour_with_no_flagged_row():
    """An hour with no flagged row gives empty tables with the right columns, not an error."""
    # Prepare: no row to explain (an empty forest table).
    explainer = make_explainer(make_forest_trained_on_ordinary_rows())
    no_rows = pd.DataFrame(columns=FOREST_TABLE_COLUMNS)

    # Run.
    pushes = pushes_toward_strange(explainer, no_rows)
    reasons = two_main_reasons(pushes)

    # Check: both tables are empty, with the five features as the pushes' columns and the two reasons as the
    # reasons' columns.
    assert pushes.empty
    assert list(pushes.columns) == FOREST_FEATURES
    assert reasons.empty
    assert list(reasons.columns) == ["main_reason", "second_reason"]


# =============================================================================
# THE VERDICTS (verdict_patterns.py)
# =============================================================================
# Each case: a flagged row's main reason, its second reason, the values that matter (every other value is "as
# usual", 0), and the verdict the table must give. The reasons are written by hand, so no forest is needed.
# In every case, energy counts as missing only above 1.0% (the normal limit; 2018's is 1.04%): a phase within 1.0%
# either way is off by no more than honest hours are.
@pytest.mark.parametrize(
    "main_reason, second_reason, values, expected_verdict",
    [
        # The transformer's voltage is the main reason, 1.1 V below its usual (the size of November's cold evenings):
        # the street's own use lowered it, a real change in use. A real sag goes past the sag and surge rule's limits
        # (sag_and_surge_rules.py), so it's that rule's job, not the forest's.
        ("transformer_voltage_vs_usual", "hour", {"transformer_voltage_vs_usual": -1.1},
         settings.VERDICT_REAL_CHANGE),
        # The same, 1.3 V above its usual: a real change in use too.
        ("transformer_voltage_vs_usual", "voltage_gap_with_neighbours_vs_usual", {"transformer_voltage_vs_usual": 1.3},
         settings.VERDICT_REAL_CHANGE),
        # The transformer's voltage first, missing energy second (2.0% missing): the theft lines are read first, so
        # it's theft suspected, not a real change.
        ("transformer_voltage_vs_usual", "phase_unexplained_energy", {"transformer_voltage_vs_usual": -1.1, "phase_unexplained_energy": 2.0},
         settings.VERDICT_UNDER_REPORTING),
        # Consumption first, missing energy second (2.5% of the phase's energy missing): theft suspected. The
        # real-change row doesn't fit, because the unexplained energy is one of the two reasons.
        ("consumption_vs_usual", "phase_unexplained_energy", {"consumption_vs_usual": -3.0, "phase_unexplained_energy": 2.5},
         settings.VERDICT_UNDER_REPORTING),
        # Missing energy first (2.0% missing): theft suspected.
        ("phase_unexplained_energy", "voltage_gap_with_neighbours_vs_usual", {"phase_unexplained_energy": 2.0},
         settings.VERDICT_UNDER_REPORTING),
        # Energy appearing (-2.0%: the homes recorded more than the transformer sent): no pattern is written for it,
        # so a person decides. Calling it theft would be wrong.
        ("consumption_vs_usual", "phase_unexplained_energy", {"consumption_vs_usual": 3.0, "phase_unexplained_energy": -2.0},
         settings.VERDICT_UNKNOWN),
        # Consumption first (8 times its usual), a little missing energy second (0.8%, within the 1.0% limit): no
        # more is missing than in honest hours, so the energy adds up. The home's use changed: a real change in use.
        ("consumption_vs_usual", "phase_unexplained_energy", {"consumption_vs_usual": 3.0, "phase_unexplained_energy": 0.8},
         settings.VERDICT_REAL_CHANGE),
        # A little missing energy first (0.8%): the same, a real change in use.
        ("phase_unexplained_energy", "voltage_gap_with_neighbours_vs_usual", {"phase_unexplained_energy": 0.8},
         settings.VERDICT_REAL_CHANGE),
        # A little energy appearing (-0.5%, within the limit the other way): the energy adds up too.
        ("consumption_vs_usual", "phase_unexplained_energy", {"consumption_vs_usual": 3.0, "phase_unexplained_energy": -0.5},
         settings.VERDICT_REAL_CHANGE),
        # The voltage gap first (3.0 V off), a little missing energy second (0.8%): not a theft, so the meter drift
        # line reads it (the gap was off last night in every case here).
        ("voltage_gap_with_neighbours_vs_usual", "phase_unexplained_energy", {"voltage_gap_with_neighbours_vs_usual": 3.0, "phase_unexplained_energy": 0.8},
         settings.VERDICT_METER_VOLTAGE_DRIFT),
        # The voltage gap first, and consumption not among the two reasons: the home's own voltage reading is off.
        ("voltage_gap_with_neighbours_vs_usual", "transformer_voltage_vs_usual", {"voltage_gap_with_neighbours_vs_usual": 3.0},
         settings.VERDICT_METER_VOLTAGE_DRIFT),
        # The voltage gap first, consumption second (like H062's real 2018 drop): the home's voltage moved with its
        # own use, so it's a real change in use, not a meter drift.
        ("voltage_gap_with_neighbours_vs_usual", "consumption_vs_usual", {"voltage_gap_with_neighbours_vs_usual": 2.0, "consumption_vs_usual": -3.0},
         settings.VERDICT_REAL_CHANGE),
        # Consumption first, nothing missing: a real change in use.
        ("consumption_vs_usual", "hour", {"consumption_vs_usual": 4.0},
         settings.VERDICT_REAL_CHANGE),
        # No row of the table fits (the hour first, the transformer's voltage second): a person decides.
        ("hour", "transformer_voltage_vs_usual", {"hour": 3},
         settings.VERDICT_UNKNOWN),
    ],
    ids=[
        "transformer below usual", "transformer above usual", "theft checked before transformer",
        "theft, consumption first", "theft, missing energy first",
        "energy appearing", "a little missing, consumption first", "a little missing, missing energy first",
        "a little appearing", "a little missing, voltage gap first",
        "meter drift", "real drop, voltage gap first", "real change, consumption first",
        "no pattern fits",
    ],
)
def test_verdicts_from_reasons_follow_the_table(main_reason, second_reason, values, expected_verdict):
    """Each flagged row gets the verdict of the first row of the table that fits its two reasons."""
    # Prepare: one flagged row with the values that matter, and its two reasons, under the same row label (30).
    flagged_rows = pd.DataFrame([make_row_to_explain("H4", **values)], index=[30], columns=FOREST_TABLE_COLUMNS)
    reasons = pd.DataFrame({"main_reason": [main_reason], "second_reason": [second_reason]}, index=[30])

    # Run and check: one verdict, under the row's label. In every case, H4's voltage gap was off last night (False):
    # only the meter drift line reads it, and the next test covers a normal night.
    verdicts = verdicts_from_reasons(
        flagged_rows,
        reasons,
        is_home_voltage_gap_normal_last_night=pd.Series([False], index=[30]),
        normal_phase_unexplained_energy_percent=1.0,
    )
    assert verdicts.to_dict() == {30: expected_verdict}  # to_dict(): {row label: verdict}


def test_verdicts_from_reasons_voltage_gap_normal_last_night_is_a_real_change():
    """The meter drift pattern (the voltage gap first, consumption not among the two reasons), but the home's gap was
    normal last night: the street's own use moved its gap this evening. A real change in use, not a meter drift."""
    # Prepare: the same row as the "meter drift" case above: H4's gap is 3.0 V off its usual, and its two reasons are
    # the voltage gap, then the transformer's voltage.
    flagged_rows = pd.DataFrame(
        [make_row_to_explain("H4", voltage_gap_with_neighbours_vs_usual=3.0)], index=[30], columns=FOREST_TABLE_COLUMNS
    )
    reasons = pd.DataFrame(
        {"main_reason": ["voltage_gap_with_neighbours_vs_usual"], "second_reason": ["transformer_voltage_vs_usual"]},
        index=[30],
    )

    # Run and check: H4's gap was normal last night (True), so a real change in use.
    verdicts = verdicts_from_reasons(
        flagged_rows,
        reasons,
        is_home_voltage_gap_normal_last_night=pd.Series([True], index=[30]),
        normal_phase_unexplained_energy_percent=1.0,
    )
    assert verdicts.to_dict() == {30: settings.VERDICT_REAL_CHANGE}


def test_normal_phase_unexplained_energy_is_the_99_9th_percentile_of_distances_from_0():
    """The normal limit of the energy missing: the 99.9th percentile of the learning year's unexplained energies'
    distances from 0 (everything adds up), whichever side of 0 they were on (missing or appearing)."""
    # Prepare: 1,001 rows, 0.000, 0.001, ..., 1.000% away from 0; the ones more than 0.500% away are energy appearing
    # (negative).
    distances = [thousandths / 1000 for thousandths in range(1001)]  # 0.000, 0.001, ..., 1.000
    unexplained_energies = [distance if distance <= 0.5 else -distance for distance in distances]
    training_rows = pd.DataFrame({"phase_unexplained_energy": unexplained_energies})

    # Run and check: 99.9% of the 1,001 distances are at or below 0.999%. Keeping the signs would give 0.499%.
    assert normal_phase_unexplained_energy(training_rows) == pytest.approx(0.999)


def test_is_alarm_for_every_verdict_but_a_real_change():
    """A real change in use is only logged; every other verdict raises an alarm."""
    # Prepare: three verdicts.
    verdicts = pd.Series([settings.VERDICT_REAL_CHANGE, settings.VERDICT_UNDER_REPORTING, settings.VERDICT_UNKNOWN])

    # Run and check: no alarm for the real change, an alarm for the other two.
    assert list(is_alarm(verdicts)) == [False, True, True]


# =============================================================================
# NAMING THE HOME (home_naming.py): helpers
# =============================================================================
# The idea being tested: when a home hides energy from its meter, the same kWh show up twice. The phase loses them
# (the transformer measures them, the homes' meters don't), and the thief's own records drop by them. So, added up
# over the same 24 hours, the thief's drop below its usual is about the energy missing on the phase. Honest homes go
# up and down too, but an honest drop creates no missing energy (the transformer sends less as well).
#
# Phase B's three homes over 40 hours: Monday 4 March 2019 00:00 to Tuesday 5 March 15:00, all weekdays.
# Hour number 0 is Monday 00:00 and hour number 39 is Tuesday 15:00. The newest 24 hours are hour numbers 16 to 39
# (Monday 16:00 to Tuesday 15:00). Every home usually uses 0.5 kWh at every hour.
PHASE_B_HOMES = ["H1", "H2", "H3"]
NAMING_HOURS = pd.date_range("2019-03-04 00:00", periods=40, freq="h")


def make_kwh(*changes):
    """40 hourly kWh values, 0.5 (as usual) except where a change says otherwise.

    Each change is (first hour number, last hour number, kWh). Example: make_kwh((30, 39, 0.1)) is 0.5 everywhere,
    except 0.1 in the last 10 hours. make_kwh() with no change is 0.5 everywhere. A kWh of None means the meter sent
    no reading that hour.
    """
    kwh = [0.5] * 40
    for first_hour_number, last_hour_number, new_kwh in changes:
        for hour_number in range(first_hour_number, last_hour_number + 1):
            kwh[hour_number] = new_kwh
    return kwh


def make_phase_b_rows(recorded_kwh, really_used_kwh):
    """The home rows and the phase rows of phase B over NAMING_HOURS (only the columns suspected_homes reads).

    recorded_kwh: {home: 40 hourly values}, for all three homes: what each home's meter recorded.
    really_used_kwh: {home: 40 hourly values}, for all three homes: what each home really used. The transformer
    measures the real use, so energy goes missing when a home really uses more than its meter records.
    """
    home_rows = []
    phase_rows = []
    for hour_number, hour in enumerate(NAMING_HOURS):  # hour_number: 0, 1, ..., 39
        readings_sent = []  # the readings that arrived this hour (None: no reading)
        for home in PHASE_B_HOMES:
            kwh = recorded_kwh[home][hour_number]
            home_rows.append({
                "timestamp": hour, "home_id": home, "phase": "B", "day_type": "weekday",
                "kwh": np.nan if kwh is None else kwh,  # np.nan: an empty value, for a reading that never arrived
            })
            if kwh is not None:
                readings_sent.append(kwh)
        phase_rows.append({
            "timestamp": hour, "phase": "B", "day_type": "weekday",
            "transformer_kwh": sum(really_used_kwh[home][hour_number] for home in PHASE_B_HOMES),
            "homes_kwh": sum(readings_sent),
            "nb_homes_reporting": len(readings_sent),  # 3 when every home's reading arrived: a complete hour
            "nb_homes_on_phase": 3,
        })
    return pd.DataFrame(home_rows), pd.DataFrame(phase_rows)


def make_last_usuals_of_half_a_kwh():
    """Last usuals saying that H1, H2 and H3 each usually use 0.5 kWh at every hour of a weekday."""
    rows = []
    for home in PHASE_B_HOMES:
        for hour_of_day in range(24):
            rows.append({
                "usual_of": settings.USUAL_OF_CONSUMPTION, "home_or_phase": home,
                "hour_of_day": hour_of_day, "day_type": "weekday", "usual": 0.5,
            })
    return pd.DataFrame(rows, columns=LAST_USUALS_COLUMNS)


def run_suspected_homes(recorded_kwh, really_used_kwh):
    """suspected_homes for phase B on these hours, with every usual at 0.5 kWh and no cable losses (a = b = 0), so the
    missing energy is simply what the transformer sent minus what the homes recorded."""
    homes_rows, phases_rows = make_phase_b_rows(recorded_kwh, really_used_kwh)
    no_losses_fit = pd.DataFrame([{"phase": "B", "a": 0.0, "b": 0.0}], columns=LOSSES_FIT_COLUMNS)
    return suspected_homes("B", homes_rows, phases_rows, make_last_usuals_of_half_a_kwh(), no_losses_fit)


# =============================================================================
# NAMING THE HOME (home_naming.py)
# =============================================================================
def test_suspected_homes_names_the_thief_among_honest_ups_and_downs():
    """Only the home whose drop matches the missing energy is named, while honest homes go up and down. A drop older
    than the newest 24 hours doesn't count."""
    # Prepare:
    #   H1, honest: away on Monday morning (hour numbers 0 to 9, more than 24 hours ago) using 0.1, and out for
    #       4 evening hours (20 to 23) using 0.3. Real changes: its meter records what it uses.
    #   H2, the thief: a quiet hour (18) using 0.2, then for the last 10 hours (30 to 39) its meter records 0.1
    #       while it really uses 0.5, hiding 0.4 kWh each hour.
    #   H3, honest: guests for an hour (19), using 1.0.
    recorded_kwh = {
        "H1": make_kwh((0, 9, 0.1), (20, 23, 0.3)),
        "H2": make_kwh((18, 18, 0.2), (30, 39, 0.1)),
        "H3": make_kwh((19, 19, 1.0)),
    }
    really_used_kwh = {
        "H1": make_kwh((0, 9, 0.1), (20, 23, 0.3)),
        "H2": make_kwh((18, 18, 0.2)),
        "H3": make_kwh((19, 19, 1.0)),
    }

    # Run and check. Over the newest 24 hours: missing 10 x 0.4 = 4.0 kWh. Drops: H1 4 x 0.2 = 0.8; H2 0.3 + 4.0 = 4.3;
    # H3 -0.5. Within 30% of 4.0 (2.8 to 5.2): only H2. If the old Monday hours were counted, H1's drop would be
    # 4.0 + 0.8 = 4.8, and H1 would be named too.
    assert run_suspected_homes(recorded_kwh, really_used_kwh) == ["H2"]


def test_suspected_homes_lists_every_match_closest_first():
    """A thief and an honest home whose real drop is about the same size: both are listed, the closest first."""
    # Prepare: H2 hides 0.4 kWh each hour for the last 10 hours. H3 really uses 0.35 kWh less for the same hours (a
    # real change). H1 is out for 4 evening hours.
    recorded_kwh = {"H1": make_kwh((20, 23, 0.3)), "H2": make_kwh((30, 39, 0.1)), "H3": make_kwh((30, 39, 0.15))}
    really_used_kwh = {"H1": make_kwh((20, 23, 0.3)), "H2": make_kwh(), "H3": make_kwh((30, 39, 0.15))}

    # Run and check. Missing 4.0 kWh. Drops: H1 0.8 (too far); H2 4.0 (0 away); H3 3.5 (0.5 away, inside 2.8 to 5.2).
    # H2 first, then H3.
    assert run_suspected_homes(recorded_kwh, really_used_kwh) == ["H2", "H3"]


def test_suspected_homes_names_nobody_when_no_drop_matches():
    """Energy goes missing but no home's drop matches it (a thief hiding a new appliance behind a bypass: its records
    don't drop): nobody is named, rather than the closest home."""
    # Prepare: H2's meter records its usual 0.5, but H2 really uses 0.9 for the last 10 hours. H1 is out for 4 evening
    # hours; H3 has guests for an hour.
    recorded_kwh = {"H1": make_kwh((20, 23, 0.3)), "H2": make_kwh(), "H3": make_kwh((19, 19, 1.0))}
    really_used_kwh = {"H1": make_kwh((20, 23, 0.3)), "H2": make_kwh((30, 39, 0.9)), "H3": make_kwh((19, 19, 1.0))}

    # Run and check. Missing 4.0 kWh. Drops: H1 0.8, H2 0, H3 -0.5: none inside 2.8 to 5.2, so nobody.
    assert run_suspected_homes(recorded_kwh, really_used_kwh) == []


def test_suspected_homes_names_nobody_yet_when_a_theft_just_started():
    """A theft that just started: a little energy is missing, less than 1% of what the phase received over the 24
    hours. That's too small to tell from noise, so nobody is named yet (the alarm itself is still raised)."""
    # Prepare: H2 starts hiding 0.15 kWh in each of the last 2 hours (it records 0.35 while using 0.5). H1, honest,
    # uses 0.2 instead of 0.5 for one evening hour (20).
    recorded_kwh = {"H1": make_kwh((20, 20, 0.2)), "H2": make_kwh((38, 39, 0.35)), "H3": make_kwh()}
    really_used_kwh = {"H1": make_kwh((20, 20, 0.2)), "H2": make_kwh(), "H3": make_kwh()}

    # Run and check. Missing 2 x 0.15 = 0.3 kWh. The phase received 24 x 1.5 = 36 kWh, minus H1's 0.3 = 35.7 kWh,
    # and 1% of that is 0.357: 0.3 is below it, so nobody yet. Without that rule, H1 (drop 0.3) and H2 (drop 0.3)
    # would both match 0.3 exactly, and honest H1 would be named.
    assert run_suspected_homes(recorded_kwh, really_used_kwh) == []


def test_suspected_homes_names_nobody_when_an_hour_is_incomplete():
    """H2 hides energy as in the first test, but H3's reading is missing for one of the 24 hours: the totals can't
    cover a full day, so nobody is named (the alarm itself is still raised)."""
    # Prepare: H2 hides 0.4 kWh each hour for the last 10 hours. H3's meter sends nothing at hour number 25
    # (Tuesday 01:00), inside the newest 24 hours.
    recorded_kwh = {"H1": make_kwh(), "H2": make_kwh((30, 39, 0.1)), "H3": make_kwh((25, 25, None))}
    really_used_kwh = {"H1": make_kwh(), "H2": make_kwh(), "H3": make_kwh()}

    # Run and check: one of the 24 hours is incomplete, so nobody is named. (Without that rule, H2 would be named
    # from the 23 complete hours.)
    assert run_suspected_homes(recorded_kwh, really_used_kwh) == []


# =============================================================================
# THE NIGHT CHECK (night_gap_check.py): helpers
# =============================================================================
# The idea being tested: on a cold evening, heavy use further down the cable lowers the voltage along it, so a home's
# voltage gap with its neighbours moves even though its meter is fine. At night almost nobody uses power and that
# tilt disappears, while a drifted meter's error stays. So before calling a meter drift, the diagnosis looks at the
# home's last night (01:00 to 05:00): was its gap far from its usual gap then too?
#
# The memory: Tuesday 5 March 2019 00:00 to Wednesday 6 March 18:00 (both weekdays). It holds two nights: Tuesday's
# 01:00 to 05:00 (the night before last) and Wednesday's (last night). The hour being checked is Wednesday 19:00.
NIGHT_CHECK_MEMORY_HOURS = pd.date_range("2019-03-05 00:00", "2019-03-06 18:00", freq="h")


def make_homes_memory_with_gaps(gaps_of_each_home):
    """The memory's home rows over NIGHT_CHECK_MEMORY_HOURS (only the columns the night check reads).

    gaps_of_each_home: {home: (daytime gap, gap the night before last, gap last night)}, in volts. A home's gap is its
    daytime gap at every hour, except from 01:00 to 05:00: the night before last on Tuesday, last night on Wednesday.
    Example: {"H1": (-1.0, -1.0, -4.0)}: H1's gap is -1.0 V at every hour, except -4.0 V last night.
    """
    rows = []
    for home, (daytime_gap, night_before_last_gap, last_night_gap) in gaps_of_each_home.items():
        for hour in NIGHT_CHECK_MEMORY_HOURS:
            gap = daytime_gap
            if 1 <= hour.hour <= 5 and hour.day == 5:  # Tuesday 01:00 to 05:00
                gap = night_before_last_gap
            if 1 <= hour.hour <= 5 and hour.day == 6:  # Wednesday 01:00 to 05:00
                gap = last_night_gap
            rows.append({"timestamp": hour, "home_id": home, "day_type": "weekday", "voltage_gap_with_neighbours": gap})
    return pd.DataFrame(rows)


def make_last_usual_gaps(usual_gap_of_each_home):
    """Last usuals saying each home's usual voltage gap at every hour of a weekday, e.g. {"H1": -1.0}."""
    rows = []
    for home, usual_gap in usual_gap_of_each_home.items():
        for hour_of_day in range(24):
            rows.append({
                "usual_of": settings.USUAL_OF_VOLTAGE_GAP_WITH_NEIGHBOURS, "home_or_phase": home,
                "hour_of_day": hour_of_day, "day_type": "weekday", "usual": usual_gap,
            })
    return pd.DataFrame(rows, columns=LAST_USUALS_COLUMNS)


# =============================================================================
# THE NIGHT CHECK (night_gap_check.py)
# =============================================================================
def test_normal_voltage_gap_with_neighbours_at_night_is_the_99th_percentile_of_night_distances():
    """The night limit: the 99th percentile of the learning year's night hours' distances from the usual gap (01:00 to
    05:00 only), whichever side of the usual they were on."""
    # Prepare: 101 night rows (at 03:00), 0.00, 0.01, ..., 1.00 V away from their usual gap; the ones more than 0.50 V
    # away are below the usual (negative). And 20 daytime rows (at 19:00), 9 V above their usual.
    distances = [hundredths / 100 for hundredths in range(101)]  # 0.00, 0.01, ..., 1.00
    night_gaps_vs_usual = [distance if distance <= 0.5 else -distance for distance in distances]
    training_rows = pd.DataFrame({
        "hour": [3] * 101 + [19] * 20,
        "voltage_gap_with_neighbours_vs_usual": night_gaps_vs_usual + [9.0] * 20,
    })

    # Run and check: 99% of the 101 night distances are at or below 0.99 V. Counting the daytime rows would give 9 V;
    # keeping the signs would give 0.49 V.
    assert normal_voltage_gap_with_neighbours_at_night(training_rows) == pytest.approx(0.99)


def test_is_home_voltage_gap_normal_last_night_compares_last_nights_gap_with_its_usual():
    """Normal when the median of the home's last night's gaps (its newest 5 night hours), each minus its usual, is
    within the limit, either way. Daytime hours and older nights don't count. A home with no night value to check
    counts as normal: its voltage reading is only called drifted when its night shows it."""
    # Prepare (the limit is 1.10 V):
    #   H1: usual gap -1.0 V; last night -4.0 V, 3.0 V below its usual: not normal (a drifted meter).
    #   H2: usual gap -4.0 V (far down its cable); last night -4.3 V, only 0.3 V from its usual: normal. Its daytime
    #       gap, -1.0 V, is 3.0 V above its usual: the daytime doesn't count.
    #   H3: usual gap 0.0 V; the night before last 3.0 V above it, last night 0.2 V: normal. Only last night counts.
    #   H4: no usual gap remembered, so no night value to check: counts as normal.
    homes_memory = make_homes_memory_with_gaps({
        "H1": (-1.0, -1.0, -4.0),
        "H2": (-1.0, -4.0, -4.3),
        "H3": (0.0, 3.0, 0.2),
        "H4": (0.0, 0.0, 3.0),
    })
    last_usuals = make_last_usual_gaps({"H1": -1.0, "H2": -4.0, "H3": 0.0})
    flagged_rows = pd.DataFrame({"home_id": ["H1", "H2", "H3", "H4"]}, index=[40, 41, 42, 43])

    # Run and check: one yes/no per flagged row, under its own label.
    answers = is_home_voltage_gap_normal_last_night(flagged_rows, homes_memory, last_usuals, 1.10)
    assert answers.to_dict() == {40: False, 41: True, 42: True, 43: True}
