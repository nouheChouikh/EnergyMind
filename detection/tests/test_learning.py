"""Tests for learning.py: the replay of the learning year, hour by hour, and learn(), the whole of learning.

Learning plays the operator app's part over 2018: for each hour, oldest first, it hands the detector the hour's rows
plus the memory (the rows of the 28 days before), exactly as the app will do live.

Four kinds of made-up data are used, each for its own tests:
  1. conftest.py's street (6 homes, 48 hours, every value from a formula): for the rules over every hour.
  2. Small tables written by hand inside a test, where only a few rows matter: for the memory window.
  3. The one-week street: the six homes (on one cable, two per phase), one hour a day for one week, with the same
     energy every day. For checking one hour, and the replay. (In conftest's street every home is alone on its cable
     and phase, so no home has a neighbour.)
  4. The five-week street: the same six homes, one hour a day for five weeks, with a different energy on each day of
     the week. For learn(), which needs more than 28 days, and days with different energies (see its section).
"""

import numpy as np  # np.nan (an empty value), np.isnan (is this value empty?)
import pandas as pd  # tables
import pytest  # pytest.fixture (data prepared once, shared by tests), pytest.raises, pytest.approx

from detector.data_formats import (  # the columns of each table
    FOREST_TABLE_COLUMNS,
    HOMES_MEMORY_COLUMNS,
    LAST_USUALS_COLUMNS,
    PHASES_MEMORY_COLUMNS,
    RULE_FINDINGS_COLUMNS,
)
from detector.forest.forest_scoring import score_rows  # to check learn()'s kept scores
from detector.forest.forest_training import find_threshold  # to check learn()'s T
from detector.learning import (  # the code being tested
    check_hour_during_learning,
    find_rule_findings_for_every_hour,
    learn,
    replay_learning_year,
    rows_in_memory_window,
)
from detector.preparation.tables import build_homes_table, build_phases_table  # the real preparation step
from detector.trained_model import current_library_versions, current_settings  # to check what learn() stores

# The three values of a home's reading (written out here, not imported, so the test doesn't reuse the rules' code).
READING_VALUES = ["kwh", "voltage_v", "current_a"]


# =============================================================================
# THE MEMORY WINDOW: which past rows the memory holds at the new hour
# =============================================================================
def test_memory_window_keeps_the_28_days_before_the_new_hour():
    """The memory at the new hour holds the rows from exactly 28 days before up to the hour before; never the new
    hour itself, nor later hours. The same edges as the usual's: the row from exactly 28 days before counts."""
    # Prepare: one home's rows at 5 hand-picked times around the new hour, Thursday 1 March 2018 at 18:00.
    # February 2018 has 28 days, so "28 days before" is Thursday 1 February 2018 at 18:00.
    new_hour = pd.Timestamp("2018-03-01 18:00")
    rows = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2018-02-01 17:00",  # 28 days and 1 hour before: too old, dropped
            "2018-02-01 18:00",  # exactly 28 days before: kept
            "2018-03-01 17:00",  # the hour before: kept
            "2018-03-01 18:00",  # the new hour itself: dropped (the memory only holds the past)
            "2018-03-01 19:00",  # after the new hour: dropped (the future is never known)
        ]),
        "home_id": "H1",
    })

    # Run.
    rows_in_memory = rows_in_memory_window(rows, new_hour)

    # Check: exactly the two rows inside the window, with the same columns as before.
    assert list(rows_in_memory["timestamp"]) == [pd.Timestamp("2018-02-01 18:00"), pd.Timestamp("2018-03-01 17:00")]
    assert list(rows_in_memory.columns) == ["timestamp", "home_id"]


# =============================================================================
# THE RULES OVER EVERY HOUR: the first pass of learning
# =============================================================================
def test_rules_over_every_hour_find_a_planted_stuck_meter_once(homes_table, transformer_readings):
    """A stuck meter is caught only by looking at the hours before the new one: if each hour gets its memory, the
    planted stuck meter gives exactly one finding, at its 4th identical reading, and the other 47 hours none."""
    # Prepare: H3's whole reading at Friday 10:00 is repeated at 11:00, 12:00 and 13:00, as a stuck meter would.
    # H3's reading at 10:00 (conftest's formulas, H3 is home number 2):
    #   kWh     = 0.2 + 0.05 x 2 + 0.15 x (1 + sin(-30°)) = 0.375
    #   voltage = 230.0 - 0.5 x 2 + 0.1 x 0             = 229.0 V
    #   current = 0.375 x 1000 / (230 x 0.95)            = 1.72 A
    is_h3 = homes_table["home_id"] == "H3"
    is_friday_10 = homes_table["timestamp"] == pd.Timestamp("2019-01-04 10:00")
    reading_at_10 = homes_table.loc[is_h3 & is_friday_10, READING_VALUES].iloc[0]
    assert list(reading_at_10) == [0.375, 229.0, 1.72]  # the formulas above, so the planted reading is known
    for hour in ["11:00", "12:00", "13:00"]:
        is_friday_at_hour = homes_table["timestamp"] == pd.Timestamp(f"2019-01-04 {hour}")
        homes_table.loc[is_h3 & is_friday_at_hour, READING_VALUES] = reading_at_10.to_numpy()
    # The phases table is built from the changed homes table, as learning would (the transformer is unchanged).
    phases_table = build_phases_table(homes_table, transformer_readings)

    # Run: the rules over all 48 hours, each hour with the 28 days before it as its memory.
    rule_findings = find_rule_findings_for_every_hour(homes_table, phases_table)

    # Check: one finding only. At 11:00 the reading is repeated 2 times, at 12:00 3 times (honest meters repeat up
    # to 3 times, so no finding yet), and at 13:00 4 times: stuck.
    assert list(rule_findings.columns) == RULE_FINDINGS_COLUMNS
    assert len(rule_findings) == 1
    finding = rule_findings.iloc[0]
    assert finding["timestamp"] == pd.Timestamp("2019-01-04 13:00")
    assert finding["scope"] == "home"
    assert finding["phase"] == "B"
    assert finding["home_id"] == "H3"
    assert finding["verdict"] == "stuck_meter"


# =============================================================================
# THE SIX HOMES: the homes and wiring of both streets below (the one-week street and the five-week street)
# =============================================================================
#   cable 1 ──┬── phase A:  H1 (229 V)   H2 (231 V)
#             ├── phase B:  H3 (229 V)   H4 (231 V)
#             └── phase C:  H5 (229 V)   H6 (231 V)
#   transformer: 231 V on each phase
# Each home has exactly one neighbour (the other home of its phase), so its gap is ±2 V: H1 229 - 231 = -2 V,
# H2 231 - 229 = +2 V.
SIX_HOMES_VOLTAGES = {"H1": 229.0, "H2": 231.0, "H3": 229.0, "H4": 231.0, "H5": 229.0, "H6": 231.0}


def make_six_homes_wiring():
    """The six homes' wiring: all on cable 1, two per phase, each with a 3.3 kW contract."""
    return pd.DataFrame({
        "home_id": ["H1", "H2", "H3", "H4", "H5", "H6"],
        "cable": 1,  # every home on cable 1
        "phase": ["A", "A", "B", "B", "C", "C"],
        "contracted_kw": 3.3,
    })


# =============================================================================
# THE ONE-WEEK STREET: used to check one hour, and the replay
# =============================================================================
# The six homes, one hour a day (18:00), for one week: Monday 8 to Saturday 13 January 2018 (5 weekdays, then a
# Saturday). A usual compares the same hour on the same type of day, so one hour a day is enough to watch the usuals
# form. The Saturday is compared with weekend days only: there are none before it, so it never gets a usual.
# The energy is the same every day: the transformer sends 2.0 kWh on each phase, and every home uses 0.95 kWh, so
# each phase's two homes use 1.90 kWh of the 2.0 kWh sent.
ONE_WEEK_STREET_HOURS = pd.date_range("2018-01-08 18:00", periods=6, freq="D")
MONDAY = ONE_WEEK_STREET_HOURS[0]  # the very first hour: nothing in the memory yet
THURSDAY = ONE_WEEK_STREET_HOURS[3]  # the 4th weekday: Monday to Wednesday give each usual its 3 values


def make_one_week_street_home_readings():
    """One row per home and hour: 0.95 kWh, its voltage (229 or 231 V), 4.35 A, measured (not estimated).

    The current comes from the power, as in conftest.py: 0.95 kWh in one hour = 0.95 kW, / (230 V x 0.95) = 4.35 A.
    """
    rows = []
    for hour in ONE_WEEK_STREET_HOURS:
        for home_id, voltage in SIX_HOMES_VOLTAGES.items():
            rows.append({"home_id": home_id, "timestamp": hour, "kwh": 0.95, "voltage_v": voltage,
                         "current_a": 4.35, "estimated": 0})
    return pd.DataFrame(rows)


def make_one_week_street_transformer_readings():
    """One row per hour: 2.0 kWh at 231 V on each phase."""
    return pd.DataFrame({
        "timestamp": ONE_WEEK_STREET_HOURS,
        "energy_kwh_A": 2.0, "energy_kwh_B": 2.0, "energy_kwh_C": 2.0,
        "voltage_v_A": 231.0, "voltage_v_B": 231.0, "voltage_v_C": 231.0,
    })


def make_one_week_street_tables(home_readings, transformer_readings):
    """The one-week street's homes table and phases table, built by the real preparation step."""
    hourly_context = pd.DataFrame({
        "timestamp": ONE_WEEK_STREET_HOURS,
        "is_weekend": (ONE_WEEK_STREET_HOURS.dayofweek == 5).astype(int),  # dayofweek: Monday = 0, Saturday = 5
        "is_holiday": 0,
    })
    homes_table = build_homes_table(home_readings, make_six_homes_wiring(), hourly_context)
    phases_table = build_phases_table(homes_table, transformer_readings)
    return homes_table, phases_table


def make_one_week_street_losses_fit():
    """A losses fit written by hand: a = 0.02 and b = 0.02 on each phase.

    At 2.0 kWh the expected losses are 0.02 + 0.02 x 2.0² = 0.10 kWh, so the unexplained energy is
    (2.0 - 0.95 - 0.95 - 0.10) / 2.0 x 100 = 0%. (A real fit needs hours with different loads: these are all alike.)
    """
    return pd.DataFrame({"phase": ["A", "B", "C"], "a": 0.02, "b": 0.02})


def make_finding(hour, scope, verdict, phase=None, home_id=None):
    """One rule finding, as a row of the findings table, written out so a test can plant exactly the finding it needs.

    phase: for a home, the home's phase; for the transformer, the broken phase.
    """
    return {"timestamp": hour, "scope": scope, "phase": phase, "home_id": home_id, "verdict": verdict}


def make_findings_table(findings):
    """A findings table holding the findings in this list; make_findings_table([]) means no rule fired."""
    return pd.DataFrame(findings, columns=RULE_FINDINGS_COLUMNS)


def make_empty_memories(homes_table, phases_table):
    """The memory at the very first hour: no rows yet, but the memory's columns, each with its type.

    The types matter even with no rows: the usual reads each past row's hour with timestamp.dt.hour, which only
    works on a column of dates. iloc[:0] keeps a table's columns and their types, and none of its rows.
    """
    homes_memory = homes_table.iloc[:0].assign(voltage_gap_with_neighbours=np.nan, trust="")
    phases_memory = phases_table.iloc[:0].assign(trust="")
    return homes_memory[HOMES_MEMORY_COLUMNS], phases_memory[PHASES_MEMORY_COLUMNS]


def make_memories_of_monday_to_wednesday(homes_table, phases_table):
    """The memory at Thursday 18:00, as the replay leaves it: Monday to Wednesday's rows, each with its gap and its
    trust state. Every row is unchecked: no usual existed yet on those days, so no feature could be computed."""
    homes_memory = homes_table[homes_table["timestamp"] < THURSDAY].copy()
    homes_memory["voltage_gap_with_neighbours"] = homes_memory["home_id"].map(
        {"H1": -2.0, "H2": 2.0, "H3": -2.0, "H4": 2.0, "H5": -2.0, "H6": 2.0}  # 229 - 231 or 231 - 229
    )
    homes_memory["trust"] = "unchecked"
    phases_memory = phases_table[phases_table["timestamp"] < THURSDAY].copy()
    phases_memory["trust"] = "unchecked"
    return homes_memory[HOMES_MEMORY_COLUMNS], phases_memory[PHASES_MEMORY_COLUMNS]


def run_check_hour_during_learning(new_hour, homes_table, phases_table, homes_memory, phases_memory, findings):
    """Runs the code being tested on one hour of the one-week street, with no last usual remembered yet.

    Returns its four results: the hour's home rows and phase rows with gap and trust, the forest table, and the
    updated last usuals.
    """
    return check_hour_during_learning(
        new_hour_homes=homes_table[homes_table["timestamp"] == new_hour],
        new_hour_phases=phases_table[phases_table["timestamp"] == new_hour],
        rule_findings_at_new_hour=make_findings_table(findings),
        homes_memory=homes_memory,
        phases_memory=phases_memory,
        last_usuals=pd.DataFrame(columns=LAST_USUALS_COLUMNS),  # nothing remembered yet
        losses_fit=make_one_week_street_losses_fit(),
    )


def values_by_home(table, column):
    """One column of a table with one row per home, as {home id: value}, e.g. {"H1": -2.0, "H2": 2.0, ...}."""
    return dict(zip(table["home_id"], table[column]))


def values_by_phase(table, column):
    """One column of a table with one row per phase, as {phase: value}, e.g. {"A": "unchecked", ...}."""
    return dict(zip(table["phase"], table[column]))


def usuals_of(last_usuals, usual_of):
    """One usual's remembered values, as {home or phase: usual}, e.g. {"H1": 0.95, ...} for consumption."""
    rows = last_usuals[last_usuals["usual_of"] == usual_of]
    return dict(zip(rows["home_or_phase"], rows["usual"]))


# =============================================================================
# ONE HOUR DURING LEARNING: check_hour_during_learning
# =============================================================================
def test_first_hour_with_empty_memory_writes_gaps_and_leaves_everything_unchecked():
    """At the very first hour nothing is remembered: each home gets its gap, but no usual exists yet, so the three
    features compared with a usual are empty and every row is unchecked."""
    # Prepare: the honest one-week street at Monday 18:00, with an empty memory and no finding.
    homes_table, phases_table = make_one_week_street_tables(
        make_one_week_street_home_readings(), make_one_week_street_transformer_readings()
    )
    homes_memory, phases_memory = make_empty_memories(homes_table, phases_table)

    # Run.
    homes_rows, phases_rows, forest_table, last_usuals = run_check_hour_during_learning(
        MONDAY, homes_table, phases_table, homes_memory, phases_memory, findings=[]
    )

    # Check: the rows come back ready for the memory, and the forest table has one row per home, in the same order.
    assert list(homes_rows.columns) == HOMES_MEMORY_COLUMNS
    assert list(phases_rows.columns) == PHASES_MEMORY_COLUMNS
    assert list(forest_table.columns) == FOREST_TABLE_COLUMNS
    assert list(forest_table["home_id"]) == list(homes_rows["home_id"])
    # Each gap: the home's voltage - its one neighbour's (229 - 231 = -2 V, 231 - 229 = +2 V).
    assert values_by_home(homes_rows, "voltage_gap_with_neighbours") == {
        "H1": -2.0, "H2": 2.0, "H3": -2.0, "H4": 2.0, "H5": -2.0, "H6": 2.0,
    }
    # No usual yet, so the three features compared with a usual are empty.
    assert forest_table["consumption_vs_usual"].isna().all()
    assert forest_table["voltage_gap_with_neighbours_vs_usual"].isna().all()
    assert forest_table["transformer_voltage_vs_usual"].isna().all()
    # The unexplained energy needs no usual: (2.0 - 0.95 - 0.95 - 0.10) / 2.0 x 100 = 0% (to within rounding).
    assert (forest_table["phase_unexplained_energy"].abs() < 1e-9).all()
    assert (forest_table["hour"] == 18).all()
    # Every row has an empty feature, so nobody could check it.
    assert (homes_rows["trust"] == "unchecked").all()
    assert (phases_rows["trust"] == "unchecked").all()
    # No usual could be computed, so nothing is remembered.
    assert len(last_usuals) == 0


def test_home_caught_by_rules_gets_no_gap_and_empties_its_phase():
    """The hour's findings reach every stage. H1 sent -0.95 kWh (impossible): H1 is untrusted and gets no gap; H2
    loses its only neighbour, so it gets no gap either; and phase A's unexplained energy, which adds up H1's kWh,
    can't be computed. A home's finding never untrusts its phase row."""
    # Prepare: H1's Monday reading is impossible, and the findings say so, as the rules would.
    home_readings = make_one_week_street_home_readings()
    is_h1_on_monday = (home_readings["home_id"] == "H1") & (home_readings["timestamp"] == MONDAY)
    home_readings.loc[is_h1_on_monday, "kwh"] = -0.95  # negative energy: impossible
    homes_table, phases_table = make_one_week_street_tables(home_readings, make_one_week_street_transformer_readings())
    homes_memory, phases_memory = make_empty_memories(homes_table, phases_table)
    h1_impossible = make_finding(MONDAY, "home", "impossible_value", phase="A", home_id="H1")

    # Run.
    homes_rows, phases_rows, forest_table, _last_usuals = run_check_hour_during_learning(
        MONDAY, homes_table, phases_table, homes_memory, phases_memory, findings=[h1_impossible]
    )

    # Check: H1 untrusted; the others unchecked, as at any first hour.
    assert values_by_home(homes_rows, "trust") == {
        "H1": "untrusted", "H2": "unchecked", "H3": "unchecked", "H4": "unchecked", "H5": "unchecked",
        "H6": "unchecked",
    }
    # H1 and H2 get no gap; phases B and C keep theirs.
    gaps = values_by_home(homes_rows, "voltage_gap_with_neighbours")
    assert np.isnan(gaps["H1"]) and np.isnan(gaps["H2"])
    assert [gaps["H3"], gaps["H4"], gaps["H5"], gaps["H6"]] == [-2.0, 2.0, -2.0, 2.0]
    # Phase A's unexplained energy is empty on its two homes' rows; phases B and C still add up (0%).
    unexplained_energy = values_by_home(forest_table, "phase_unexplained_energy")
    assert np.isnan(unexplained_energy["H1"]) and np.isnan(unexplained_energy["H2"])
    assert all(abs(unexplained_energy[home_id]) < 1e-9 for home_id in ["H3", "H4", "H5", "H6"])
    # Phase A's row is unchecked like the others: H1's own meter is wrong, not the transformer's.
    assert values_by_phase(phases_rows, "trust") == {"A": "unchecked", "B": "unchecked", "C": "unchecked"}


def test_transformer_caught_by_rules_untrusts_only_its_phase_row():
    """The hour's findings reach the phase side too. Phase C's transformer reads 2.0 kWh at 0 V (energy can't flow
    without voltage): phase C's row is untrusted and its unexplained energy can't be computed. Its homes' own
    readings are fine, so H5 and H6 keep their gaps."""
    # Prepare: phase C's transformer voltage reads 0 V on Monday, and the findings say so, as the rules would.
    transformer_readings = make_one_week_street_transformer_readings()
    transformer_readings.loc[transformer_readings["timestamp"] == MONDAY, "voltage_v_C"] = 0.0
    homes_table, phases_table = make_one_week_street_tables(make_one_week_street_home_readings(), transformer_readings)
    homes_memory, phases_memory = make_empty_memories(homes_table, phases_table)
    phase_c_broken = make_finding(MONDAY, "transformer", "transformer_meter_problem", phase="C")

    # Run.
    homes_rows, phases_rows, forest_table, _last_usuals = run_check_hour_during_learning(
        MONDAY, homes_table, phases_table, homes_memory, phases_memory, findings=[phase_c_broken]
    )

    # Check: phase C's row untrusted; A and B unchecked, as at any first hour.
    assert values_by_phase(phases_rows, "trust") == {"A": "unchecked", "B": "unchecked", "C": "untrusted"}
    # The homes aren't untrusted, and H5 and H6 keep their gaps.
    assert (homes_rows["trust"] == "unchecked").all()
    gaps = values_by_home(homes_rows, "voltage_gap_with_neighbours")
    assert [gaps["H5"], gaps["H6"]] == [-2.0, 2.0]
    # Phase C's unexplained energy is empty on its homes' rows; phases A and B still add up (0%).
    unexplained_energy = values_by_home(forest_table, "phase_unexplained_energy")
    assert np.isnan(unexplained_energy["H5"]) and np.isnan(unexplained_energy["H6"])
    assert all(abs(unexplained_energy[home_id]) < 1e-9 for home_id in ["H1", "H2", "H3", "H4"])


def test_normal_hour_with_three_days_in_memory_fills_every_feature_and_trusts_every_row():
    """The normal case, the rows the forest learns from: at Thursday 18:00 the memory holds Monday to Wednesday, so
    each usual has its 3 values, every feature is filled in, and every row is trusted."""
    # Prepare: the honest one-week street at Thursday 18:00, with Monday to Wednesday in the memory (all unchecked: they
    # still count, because nothing is remembered yet, the first-usual exception).
    homes_table, phases_table = make_one_week_street_tables(
        make_one_week_street_home_readings(), make_one_week_street_transformer_readings()
    )
    homes_memory, phases_memory = make_memories_of_monday_to_wednesday(homes_table, phases_table)

    # Run.
    homes_rows, phases_rows, forest_table, last_usuals = run_check_hour_during_learning(
        THURSDAY, homes_table, phases_table, homes_memory, phases_memory, findings=[]
    )

    # Check: each usual is the median of its 3 equal values: 0.95 kWh, the home's gap (-2 or +2 V), 231 V.
    assert usuals_of(last_usuals, "consumption") == {
        "H1": 0.95, "H2": 0.95, "H3": 0.95, "H4": 0.95, "H5": 0.95, "H6": 0.95,
    }
    assert usuals_of(last_usuals, "voltage_gap_with_neighbours") == {
        "H1": -2.0, "H2": 2.0, "H3": -2.0, "H4": 2.0, "H5": -2.0, "H6": 2.0,
    }
    assert usuals_of(last_usuals, "transformer_voltage") == {"A": 231.0, "B": 231.0, "C": 231.0}
    assert len(last_usuals) == 15  # 6 + 6 + 3, nothing else
    # Every feature is filled in, and each says "as usual":
    #   consumption: the log of 0.95 / 0.95 = 1 is 0; gap -2 - (-2) = 0 V; unexplained energy 0%;
    #   voltage 231 - 231 = 0 V; hour 18.
    assert (forest_table["consumption_vs_usual"] == 0.0).all()
    assert (forest_table["voltage_gap_with_neighbours_vs_usual"] == 0.0).all()
    assert (forest_table["phase_unexplained_energy"].abs() < 1e-9).all()
    assert (forest_table["transformer_voltage_vs_usual"] == 0.0).all()
    assert (forest_table["hour"] == 18).all()
    # Every row could be scored, so the learning rule trusts it.
    assert (homes_rows["trust"] == "trusted").all()
    assert (phases_rows["trust"] == "trusted").all()


# =============================================================================
# THE WHOLE LEARNING YEAR: replay_learning_year (here, the one-week street)
# =============================================================================
def trust_states_by_day(rows):
    """The trust states found on each day's rows, as {day: set of states}, e.g. {"Monday": {"unchecked"}, ...}."""
    states_by_day = {}
    for day, trust_state in zip(rows["timestamp"].dt.day_name(), rows["trust"]):
        if day not in states_by_day:
            states_by_day[day] = set()  # the first row of that day: start its set
        states_by_day[day].add(trust_state)
    return states_by_day


def rows_on(table, day):
    """A table's rows on one day of the one-week street, e.g. rows_on(forest_table, "Thursday")."""
    return table[table["timestamp"].dt.day_name() == day]


def test_replay_of_an_honest_week_trusts_rows_once_their_usuals_exist():
    """The memory fills up hour after hour, so the usuals form by themselves: Monday to Wednesday have fewer than 3
    earlier values (unchecked), Thursday and Friday have their usuals (trusted), and Saturday, compared with weekend
    days only, has none yet (unchecked). Without the memory filling up, Thursday would have no usual."""
    # Prepare: the honest one-week street over the whole week, and no finding.
    homes_table, phases_table = make_one_week_street_tables(
        make_one_week_street_home_readings(), make_one_week_street_transformer_readings()
    )

    # Run.
    homes_table_with_gap_and_trust, phases_table_with_trust, forest_table_of_every_hour, _last_usuals = (
        replay_learning_year(homes_table, phases_table, make_findings_table([]), make_one_week_street_losses_fit())
    )

    # Check: the trust states, day by day, the same for the homes and the phases.
    expected_trust_states_by_day = {
        "Monday": {"unchecked"},  # 0 earlier values at 18:00 on a weekday
        "Tuesday": {"unchecked"},  # 1
        "Wednesday": {"unchecked"},  # 2
        "Thursday": {"trusted"},  # 3: the first usuals form (the unchecked days count toward a first usual)
        "Friday": {"trusted"},  # Thursday's usuals, remembered (only Thursday is trusted: 1 value, too few for new ones)
        "Saturday": {"unchecked"},  # a weekend day: no weekend day before it, so no usual
    }
    assert trust_states_by_day(homes_table_with_gap_and_trust) == expected_trust_states_by_day
    assert trust_states_by_day(phases_table_with_trust) == expected_trust_states_by_day
    # The features. Thursday and Friday: each one says "as usual" (the log of 0.95 / 0.95 = 1 is 0; -2 - (-2) = 0 V;
    # 231 - 231 = 0 V).
    for day in ["Thursday", "Friday"]:
        forest_rows = rows_on(forest_table_of_every_hour, day)
        assert (forest_rows["consumption_vs_usual"] == 0.0).all()
        assert (forest_rows["voltage_gap_with_neighbours_vs_usual"] == 0.0).all()
        assert (forest_rows["transformer_voltage_vs_usual"] == 0.0).all()
    # The other days: no usual, so the three features compared with a usual are empty.
    for day in ["Monday", "Tuesday", "Wednesday", "Saturday"]:
        forest_rows = rows_on(forest_table_of_every_hour, day)
        assert forest_rows["consumption_vs_usual"].isna().all()
        assert forest_rows["voltage_gap_with_neighbours_vs_usual"].isna().all()
        assert forest_rows["transformer_voltage_vs_usual"].isna().all()
    # The unexplained energy needs no usual: 0% every day.
    assert (forest_table_of_every_hour["phase_unexplained_energy"].abs() < 1e-9).all()


def test_replay_returns_every_hour_lined_up_and_the_last_usuals_carried_to_the_end():
    """The replay stacks every hour's rows. The forest table lines up with the home rows, row by row (the forest
    will train on the forest rows whose home row is trusted). The last usuals are handed from hour to hour: Saturday
    computes none, so the 15 Thursday computed are still there at the end; if they weren't handed on, there'd be 0."""
    # Prepare: the honest one-week street over the whole week, and no finding.
    homes_table, phases_table = make_one_week_street_tables(
        make_one_week_street_home_readings(), make_one_week_street_transformer_readings()
    )

    # Run.
    homes_table_with_gap_and_trust, phases_table_with_trust, forest_table_of_every_hour, last_usuals = (
        replay_learning_year(homes_table, phases_table, make_findings_table([]), make_one_week_street_losses_fit())
    )

    # Check: every hour's rows, with the memory's columns: 6 homes x 6 days, and 3 phases x 6 days.
    assert len(homes_table_with_gap_and_trust) == 36
    assert len(phases_table_with_trust) == 18
    assert len(forest_table_of_every_hour) == 36
    assert list(homes_table_with_gap_and_trust.columns) == HOMES_MEMORY_COLUMNS
    assert list(phases_table_with_trust.columns) == PHASES_MEMORY_COLUMNS
    assert list(forest_table_of_every_hour.columns) == FOREST_TABLE_COLUMNS
    # Row by row, each forest row is the same home at the same hour as the home row at the same position, and has
    # the same row label (so a yes/no per home row can pick forest rows directly).
    assert list(forest_table_of_every_hour["home_id"]) == list(homes_table_with_gap_and_trust["home_id"])
    assert list(forest_table_of_every_hour["timestamp"]) == list(homes_table_with_gap_and_trust["timestamp"])
    assert list(forest_table_of_every_hour.index) == list(homes_table_with_gap_and_trust.index)
    # The last usuals at the end: the 15 Thursday computed, at 18:00 on weekdays (Friday had too few trusted values
    # for new ones, and Saturday is a weekend day).
    assert len(last_usuals) == 15
    assert usuals_of(last_usuals, "consumption") == {
        "H1": 0.95, "H2": 0.95, "H3": 0.95, "H4": 0.95, "H5": 0.95, "H6": 0.95,
    }
    assert usuals_of(last_usuals, "voltage_gap_with_neighbours") == {
        "H1": -2.0, "H2": 2.0, "H3": -2.0, "H4": 2.0, "H5": -2.0, "H6": 2.0,
    }
    assert usuals_of(last_usuals, "transformer_voltage") == {"A": 231.0, "B": 231.0, "C": 231.0}
    assert set(last_usuals["day_type"]) == {"weekday"}


def test_replay_untrusts_a_missing_reading_only_at_its_own_hour():
    """Each hour gets only its own findings. H1's reading never arrives on Thursday: the real rules find it, and H1 is
    untrusted on Thursday only. If every hour got the whole week's findings, H1 would be untrusted every day."""
    # Prepare: H1's Thursday reading never arrives (its row is left out of the readings).
    home_readings = make_one_week_street_home_readings()
    is_h1_on_thursday = (home_readings["home_id"] == "H1") & (home_readings["timestamp"] == THURSDAY)
    home_readings = home_readings[~is_h1_on_thursday]  # "~" means "not": every reading except that one
    homes_table, phases_table = make_one_week_street_tables(home_readings, make_one_week_street_transformer_readings())
    # The real rules over the week: exactly one finding, H1 missing on Thursday (nothing else fires on this street).
    rule_findings = find_rule_findings_for_every_hour(homes_table, phases_table)
    assert len(rule_findings) == 1
    assert rule_findings.iloc[0]["home_id"] == "H1"
    assert rule_findings.iloc[0]["timestamp"] == THURSDAY

    # Run.
    homes_table_with_gap_and_trust, _phases_table_with_trust, _forest_table_of_every_hour, _last_usuals = (
        replay_learning_year(homes_table, phases_table, rule_findings, make_one_week_street_losses_fit())
    )

    # Check: H1's trust state, day by day.
    h1_rows = homes_table_with_gap_and_trust[homes_table_with_gap_and_trust["home_id"] == "H1"]
    assert trust_states_by_day(h1_rows) == {
        "Monday": {"unchecked"},
        "Tuesday": {"unchecked"},
        "Wednesday": {"unchecked"},
        "Thursday": {"untrusted"},  # its own finding
        "Friday": {"trusted"},  # back to normal: Thursday's finding stays on Thursday
        "Saturday": {"unchecked"},
    }
    # On Thursday: H2 loses its only neighbour (no gap) and phase A's unexplained energy can't be computed, so H2 is
    # unchecked; the other four homes are trusted.
    assert values_by_home(rows_on(homes_table_with_gap_and_trust, "Thursday"), "trust") == {
        "H1": "untrusted", "H2": "unchecked", "H3": "trusted", "H4": "trusted", "H5": "trusted", "H6": "trusted",
    }


# =============================================================================
# THE FIVE-WEEK STREET: used to check learn()
# =============================================================================
# The six homes, one hour a day (18:00), for five weeks: Monday 8 January to Sunday 11 February 2018 (35 days).
# learn() needs two things the one-week street doesn't have:
#   1. More than 28 days. The forest trains only from the 29th day, when every usual has 28 days behind it.
#      Days 29 to 35 (Monday 5 to Sunday 11 February) give 7 days x 6 homes = 42 training rows.
#   2. Days with different energies. The losses fit learns how the cables' losses grow with the energy sent, so it
#      needs different energies: with the same energy every day, it can't.
#      The transformer sends 1.2 kWh on every Monday, 1.4 on every Tuesday, and so on up to 2.4 on every Sunday.
# Where the energy goes, on each phase, every day: the cables lose 0.02 + 0.02 x E² (E = the energy sent), and the
# phase's two homes share the rest equally:
#   Monday:  E = 1.2 kWh, losses 0.02 + 0.02 x 1.2² = 0.0488 kWh, each home (1.2 - 0.0488) / 2 = 0.5756 kWh
#   Sunday:  E = 2.4 kWh, losses 0.02 + 0.02 x 2.4² = 0.1352 kWh, each home (2.4 - 0.1352) / 2 = 1.1324 kWh
# The street is honest: no rule fires, and the losses are exactly 0.02 + 0.02 x E², so learn()'s losses fit should
# find a = b = 0.02 on each phase.
FIVE_WEEK_STREET_HOURS = pd.date_range("2018-01-08 18:00", periods=35, freq="D")


def energy_sent_on_five_week_street(hour):
    """E: the energy (kWh) the transformer sends on each phase at that hour: 1.2 on Mondays, 1.4 on Tuesdays, ...,
    2.4 on Sundays (1.2 + 0.2 x the day's number, where Monday is 0 and Sunday is 6)."""
    return 1.2 + 0.2 * hour.dayofweek


def cable_losses(energy_sent):
    """What the cables lose (kWh) on a phase when the transformer sends energy_sent on it: 0.02 + 0.02 x E².
    (The one-week street's hand-written losses fit has the same a = 0.02 and b = 0.02.)"""
    return 0.02 + 0.02 * energy_sent**2


def make_five_week_street_inputs():
    """learn()'s four inputs for the five-week street: the home readings, the transformer readings, the wiring and
    the hourly context."""
    home_readings_rows = []
    transformer_readings_rows = []
    for hour in FIVE_WEEK_STREET_HOURS:
        energy_sent = energy_sent_on_five_week_street(hour)
        # The phase's two homes share equally what the cables don't lose.
        home_kwh = (energy_sent - cable_losses(energy_sent)) / 2
        # The current comes from the power, as in conftest.py: kWh in one hour = kW, divided by (230 V x 0.95).
        home_current = round(home_kwh * 1000 / (230 * 0.95), 2)
        for home_id, voltage in SIX_HOMES_VOLTAGES.items():
            home_readings_rows.append({
                "home_id": home_id, "timestamp": hour, "kwh": home_kwh, "voltage_v": voltage,
                "current_a": home_current, "estimated": 0,
            })
        transformer_readings_rows.append({
            "timestamp": hour,
            "energy_kwh_A": energy_sent, "energy_kwh_B": energy_sent, "energy_kwh_C": energy_sent,
            "voltage_v_A": 231.0, "voltage_v_B": 231.0, "voltage_v_C": 231.0,
        })
    hourly_context = pd.DataFrame({
        "timestamp": FIVE_WEEK_STREET_HOURS,
        "is_weekend": (FIVE_WEEK_STREET_HOURS.dayofweek >= 5).astype(int),  # Saturday (5) and Sunday (6)
        "is_holiday": 0,
    })
    return (
        pd.DataFrame(home_readings_rows),
        pd.DataFrame(transformer_readings_rows),
        make_six_homes_wiring(),
        hourly_context,
    )


def run_learn_on_five_week_street():
    """learn() on the five-week street's four inputs, the way run_learning.py will call it on 2018."""
    home_readings, transformer_readings, street_wiring, hourly_context = make_five_week_street_inputs()
    return learn(home_readings, transformer_readings, street_wiring, hourly_context)


def test_learn_connects_the_pieces_right():
    """learn() hands each stage's result to the next one and fills each item of the box with the right thing. Each
    piece is tested on its own elsewhere; this checks how they are connected."""
    # Run: learn() on the five-week street.
    trained_model = run_learn_on_five_week_street()
    training_rows = trained_model.training_rows_with_scores

    # Check: the 42 training rows (6 homes x days 29 to 35), from Monday 5 February at 18:00.
    assert len(training_rows) == 42
    assert training_rows["timestamp"].min() == pd.Timestamp("2018-02-05 18:00")
    # The forest has the number of trees the doubling chose: the last row of tree_doubling_results
    # (estimators_: scikit-learn's name for the forest's list of trees).
    assert len(trained_model.forest.estimators_) == trained_model.tree_doubling_results["number_of_trees"].iloc[-1]
    # The kept scores are this forest's scores on the training rows, and T comes from these scores.
    assert list(training_rows["score"]) == list(score_rows(trained_model.forest, training_rows))
    assert trained_model.threshold == find_threshold(training_rows["score"])
    # The losses fit found the street's real losses: a = b = 0.02 on each phase (pytest.approx: equal, apart from the
    # tiny rounding of computer arithmetic).
    assert list(trained_model.losses_fit["phase"]) == ["A", "B", "C"]
    assert list(trained_model.losses_fit["a"]) == pytest.approx([0.02, 0.02, 0.02])
    assert list(trained_model.losses_fit["b"]) == pytest.approx([0.02, 0.02, 0.02])
    # Stored with it: the wiring it learned on, the settings in use, and the library versions.
    pd.testing.assert_frame_equal(trained_model.street_wiring, make_six_homes_wiring())
    assert trained_model.settings_used == current_settings()
    assert trained_model.library_versions == current_library_versions()
    # The confidence table is still empty: practice, which has the answers, fills it.
    assert trained_model.confidence_table.empty


def test_learn_keeps_the_last_28_days_as_the_first_memory():
    """The first memory is what the first hour after learning needs: the 28 days before it. The street's last hour is
    Sunday 11 February at 18:00, so the first hour after learning is 19:00, and the memory holds the rows from
    15 January to 11 February at 18:00 (28 days), the last hour included."""
    # Run: learn() on the five-week street.
    trained_model = run_learn_on_five_week_street()
    homes_memory = trained_model.homes_memory
    phases_memory = trained_model.phases_memory

    # Check: 28 days x 6 homes = 168 home rows, and 28 days x 3 phases = 84 phase rows.
    assert len(homes_memory) == 168
    assert len(phases_memory) == 84
    # From 15 January to 11 February, at 18:00: the last hour of learning is in the memory.
    for memory in [homes_memory, phases_memory]:
        assert memory["timestamp"].min() == pd.Timestamp("2018-01-15 18:00")
        assert memory["timestamp"].max() == pd.Timestamp("2018-02-11 18:00")
    # Each memory row keeps its gap and trust (the memory's columns).
    assert list(homes_memory.columns) == HOMES_MEMORY_COLUMNS
    assert list(phases_memory.columns) == PHASES_MEMORY_COLUMNS
    # And the last usuals: one per home (or phase) and type of day, for each of the three usuals:
    #   consumption 6 homes x 2 + voltage gap 6 homes x 2 + transformer voltage 3 phases x 2 = 12 + 12 + 6 = 30.
    assert len(trained_model.last_usuals) == 30


def test_learn_stops_when_the_voltages_arent_in_volts():
    """learn() runs the input checks before learning anything. Voltages sent in kilovolts (0.229 instead of 229)
    wouldn't crash anything: they would quietly make every hour look strange, and the forest would learn from bad
    data. So it stops at once, saying why."""
    # Prepare: the five-week street, with every home's voltage in kilovolts.
    home_readings, transformer_readings, street_wiring, hourly_context = make_five_week_street_inputs()
    home_readings["voltage_v"] = home_readings["voltage_v"] / 1000

    # Run and check: it stops with an error asking whether the voltages are in volts.
    with pytest.raises(ValueError, match="volts"):
        learn(home_readings, transformer_readings, street_wiring, hourly_context)
