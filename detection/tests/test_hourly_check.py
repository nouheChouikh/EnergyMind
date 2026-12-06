"""Tests for hourly_check.py: one new hour, start to finish, with the trained model and the memory.

What it does: learns the five-week street (the street test_learning.py uses for learn(): six homes, one hour a day at
18:00, from Monday 8 January to Sunday 11 February 2018), then checks one more hour, day 36 (Monday 12 February,
18:00), with one situation planted in it per test: nothing, a home a rule catches, a theft, a voltage sag.

Why it exists: each piece check_hour calls is tested on its own elsewhere (the rules, the features, the forest, the
diagnosis, the scores, the trust rule). These tests check that check_hour connects them right: that a planted problem
comes out as the right finding or diagnosis, and that each row leaves with the right trust state.

Choices:
  - The forest never sees homes, phases or readings, only five numbers per home row (the five features). check_hour
    turns the hour's readings into those five numbers, using the street's memory (its usuals and losses fit); the
    forest then judges the numbers. So the tests take each part from where it works:
      the street: the five-week street (defined once, in test_learning.py; its builders are imported from there),
        with its learned memory, last usuals and losses fit, as they are;
      the forest: one trained on 2,000 made-up home rows where all five features move (the same recipe as
        test_forest.py), with its own T. A forest learned from the five-week street itself can't flag anything: its
        homes use exactly the same amounts every week, so three features never moved in training (a forest can't cut
        between 0 and 0), and it learned from 42 home rows only.
  - That trained model and SHAP's explainer are made once (functools.cache) and reused by every test: check_hour
    changes neither.
  - Each planted problem goes to the part of the system its test is about: H1's -1 kWh is negative, so a rule catches
    it; H3's 0.1 kWh looks like an ordinary value, so no rule catches it and it reaches the forest. (The street has one
    hour a day, so the "stuck meter" rule, which compares with the hours just before, can't fire.)
  - The street has one hour a day, so the newest 24 hours never hold a full day: naming the home always finds nobody
    here ("energy missing, no home named"). Naming itself is tested in test_diagnosis.py, with 40 hours of data.
  - A voltage sag is planted too: the sag and surge rule finds it with a fixed limit, so the result doesn't depend on
    the forest. Its pieces are also tested where they live: the rule in test_rules.py, and "a sag untrusts its whole
    phase" in test_trust.py.
  - A real change in use can't be planted reliably on this street: each home has a single neighbour, so one home's
    change moves its neighbour's voltage gap too. The trust rule's "a real change stays trusted" is tested directly in
    test_trust.py.
"""

import dataclasses  # dataclasses.replace: a copy of a labelled box with some items swapped
import functools  # functools.cache: a function that computes its answer once, then gives the same answer every time

import numpy as np  # np.random.default_rng: made-up random values that are the same at every run
import pandas as pd  # tables

from detector import settings  # the verdict, scope and trust names
from detector.data_formats import DIAGNOSES_COLUMNS, HOMES_MEMORY_COLUMNS, PHASES_MEMORY_COLUMNS
from detector.diagnosis.shap_reasons import make_explainer  # SHAP's explainer for the forest
from detector.forest.forest_scoring import score_rows  # the made-up rows' scores
from detector.forest.forest_training import find_threshold, train_forest  # the tests' forest and its T
from detector.hourly_check import check_hour  # the code being tested
from detector.preparation.tables import build_homes_table, build_phases_table  # the new hour's two tables
from test_learning import (  # the five-week street, defined once in test_learning.py
    FIVE_WEEK_STREET_HOURS,
    SIX_HOMES_VOLTAGES,
    cable_losses,
    energy_sent_on_five_week_street,
    make_six_homes_wiring,
    run_learn_on_five_week_street,
)

# The hour every test checks: day 36, the day after the five-week street ends (Monday 12 February 2018, 18:00).
NEW_HOUR = FIVE_WEEK_STREET_HOURS[-1] + pd.Timedelta(days=1)


# =============================================================================
# HELPERS
# =============================================================================
def make_varied_training_rows():
    """2,000 made-up home rows where all five features move: each wobbles a little around "as usual" (0), and the
    hour goes 0, 1, ..., 23, then starts again (the same recipe as test_forest.py's rows). A crowd in the middle and
    rare values at the edges, like real data.

    The random generator starts from a fixed number (0), so it makes the same rows at every run.
    normal(0, size, n): n random values around 0, most of them within about 2 x size of it.
    """
    random_generator = np.random.default_rng(0)
    timestamps = pd.date_range("2019-07-01 00:00", periods=2000, freq="h")  # one row per hour
    return pd.DataFrame({
        "timestamp": timestamps,
        "home_id": "H1",
        "consumption_vs_usual": random_generator.normal(0.0, 0.3, 2000),
        "voltage_gap_with_neighbours_vs_usual": random_generator.normal(0.0, 0.5, 2000),
        "phase_unexplained_energy": random_generator.normal(0.0, 0.3, 2000),
        "transformer_voltage_vs_usual": random_generator.normal(0.0, 0.4, 2000),
        "hour": timestamps.hour,
    })


@functools.cache
def trained_model_for_these_tests():
    """The trained model day 36 is checked with: learn() on the five-week street (its first memory, days 8 to 35, its
    last usuals and its losses fit), with its forest swapped for one trained on make_varied_training_rows(), and that
    forest's own T and training scores (the top of this file says why)."""
    learned_model = run_learn_on_five_week_street()
    varied_rows = make_varied_training_rows()
    varied_forest = train_forest(varied_rows, number_of_trees=100)
    varied_scores = score_rows(varied_forest, varied_rows)
    # dataclasses.replace: a copy of the box with these three items swapped; everything else stays as learned.
    return dataclasses.replace(
        learned_model,
        forest=varied_forest,
        threshold=find_threshold(varied_scores),
        training_rows_with_scores=varied_rows.assign(score=varied_scores),
    )


@functools.cache
def explainer_for_these_tests():
    """SHAP's explainer for that trained model's forest, made once (as a real run makes it once)."""
    return make_explainer(trained_model_for_these_tests().forest)


def make_new_hour_tables(home_changes=None, transformer_changes=None):
    """The homes table's and the phases table's rows for NEW_HOUR, built by the detector's own builders from readings
    like every Monday of the five-week street, with the changes given.

    home_changes: {home: {column: value}}, e.g. {"H1": {"kwh": -1.0}}.
    transformer_changes: {column: value}, e.g. {"voltage_v_B": 220.0}.
    """
    # An ordinary Monday: the transformer sends 1.2 kWh on each phase, the cables lose 0.02 + 0.02 x 1.2² kWh, and
    # each phase's two homes share the rest (0.5756 kWh each).
    energy_sent = energy_sent_on_five_week_street(NEW_HOUR)
    home_kwh = (energy_sent - cable_losses(energy_sent)) / 2
    home_current = round(home_kwh * 1000 / (230 * 0.95), 2)  # as in test_learning.py: kW / (230 V x 0.95)
    home_readings = pd.DataFrame([
        {
            "home_id": home_id, "timestamp": NEW_HOUR, "kwh": home_kwh, "voltage_v": voltage,
            "current_a": home_current, "estimated": 0,
        }
        for home_id, voltage in SIX_HOMES_VOLTAGES.items()
    ])
    transformer_readings = pd.DataFrame([{
        "timestamp": NEW_HOUR,
        "energy_kwh_A": energy_sent, "energy_kwh_B": energy_sent, "energy_kwh_C": energy_sent,
        "voltage_v_A": 231.0, "voltage_v_B": 231.0, "voltage_v_C": 231.0,
    }])
    # The changes planted by the test.
    for home_id, changes in (home_changes or {}).items():
        for column, value in changes.items():
            home_readings.loc[home_readings["home_id"] == home_id, column] = value
    for column, value in (transformer_changes or {}).items():
        transformer_readings[column] = value
    # The two tables, built as the operator app's backend would build them.
    hourly_context = pd.DataFrame({"timestamp": [NEW_HOUR], "is_weekend": [0], "is_holiday": [0]})
    new_hour_homes = build_homes_table(home_readings, make_six_homes_wiring(), hourly_context)
    new_hour_phases = build_phases_table(new_hour_homes, transformer_readings)
    return new_hour_homes, new_hour_phases


def run_check_hour(home_changes=None, transformer_changes=None):
    """check_hour on NEW_HOUR, with the changes given, the tests' trained model and the five-week street's first
    memory."""
    trained_model = trained_model_for_these_tests()
    new_hour_homes, new_hour_phases = make_new_hour_tables(home_changes, transformer_changes)
    return check_hour(
        new_hour_homes,
        new_hour_phases,
        trained_model.homes_memory,
        trained_model.phases_memory,
        trained_model.last_usuals,
        trained_model,
        explainer_for_these_tests(),
    )


def trust_of_each_home(result):
    """{home: trust state} for the hour's home rows, e.g. {"H1": "trusted", ...}."""
    home_rows = result.new_hour_homes_with_gap_and_trust
    return dict(zip(home_rows["home_id"], home_rows["trust"]))


def trust_of_each_phase(result):
    """{phase: trust state} for the hour's phase rows, e.g. {"A": "trusted", ...}."""
    phase_rows = result.new_hour_phases_with_trust
    return dict(zip(phase_rows["phase"], phase_rows["trust"]))


# =============================================================================
# TESTS
# =============================================================================
def test_check_hour_on_a_normal_hour_finds_nothing_and_trusts_every_row():
    """An ordinary Monday, like the four before it: no finding, no diagnosis, every row trusted, and the hour's rows
    ready for the memory."""
    # Run: nothing planted.
    result = run_check_hour()

    # Check: nothing found, nothing flagged.
    assert result.rule_findings.empty
    assert result.diagnoses.empty
    assert list(result.diagnoses.columns) == DIAGNOSES_COLUMNS
    # Every row trusted.
    assert set(trust_of_each_home(result).values()) == {"trusted"}
    assert set(trust_of_each_phase(result).values()) == {"trusted"}
    # The hour's rows, ready for the memory: 6 home rows and 3 phase rows, in the memory's columns.
    assert list(result.new_hour_homes_with_gap_and_trust.columns) == HOMES_MEMORY_COLUMNS
    assert len(result.new_hour_homes_with_gap_and_trust) == 6
    assert list(result.new_hour_phases_with_trust.columns) == PHASES_MEMORY_COLUMNS
    assert len(result.new_hour_phases_with_trust) == 3


def test_check_hour_when_a_rule_catches_a_home():
    """H1 sends -1 kWh: the rule finds it; H1 is untrusted and not scored. H2, its only neighbour, can't be checked
    (its phase's energy balance can't be computed without H1), so it's unchecked. The other phases are untouched."""
    # Run: H1's reading is impossible.
    result = run_check_hour(home_changes={"H1": {"kwh": -1.0}})

    # Check: one finding, on H1, an impossible value; no diagnosis (nothing scored on phase A, the rest is ordinary).
    assert list(result.rule_findings["home_id"]) == ["H1"]
    assert list(result.rule_findings["verdict"]) == [settings.VERDICT_IMPOSSIBLE]
    assert result.diagnoses.empty
    assert trust_of_each_home(result) == {
        "H1": "untrusted", "H2": "unchecked", "H3": "trusted", "H4": "trusted", "H5": "trusted", "H6": "trusted",
    }


def test_check_hour_on_a_theft():
    """H3's meter records 0.1 kWh (and the matching current) while H3 really uses its usual 0.5756 kWh: energy goes
    missing on phase B. H3 has two strange values (much less use, energy missing on its phase), so it's flagged: one
    diagnosis for phase B, under_reporting (energy missing) with no suspected homes (one hour a day: never a full 24
    hours), an alarm. H3 is untrusted. H4's only strange value is its phase's missing energy, so whether it's flagged
    is left open."""
    # Run: H3's meter records much less than H3 uses; the transformer still sends its 1.2 kWh on phase B.
    result = run_check_hour(home_changes={"H3": {"kwh": 0.1, "current_a": 0.46}})

    # Check: no rule finding, one diagnosis, about phase B.
    assert result.rule_findings.empty
    assert len(result.diagnoses) == 1
    diagnosis = result.diagnoses.iloc[0]  # iloc[0]: the first (and only) row
    assert diagnosis["scope"] == settings.SCOPE_PHASE
    assert diagnosis["phase"] == "B"
    # Energy is missing on phase B, and no home's drop matches it (never a full 24 hours here): under_reporting, with
    # no suspected homes, so no suspected homes' confidence either.
    assert diagnosis["verdict"] == settings.VERDICT_UNDER_REPORTING
    assert pd.isna(diagnosis["suspected_homes"])
    assert pd.isna(diagnosis["suspected_homes_confidence"])
    # The test model never went through practice: its confidence table is empty, so the verdict's confidence is too.
    assert pd.isna(diagnosis["verdict_confidence"])
    assert diagnosis["is_alarm"]
    # H3 untrusted; the homes of phases A and C trusted (H4, on phase B, is left open).
    trust = trust_of_each_home(result)
    assert trust["H3"] == "untrusted"
    assert [trust["H1"], trust["H2"], trust["H5"], trust["H6"]] == ["trusted", "trusted", "trusted", "trusted"]


def test_check_hour_on_a_sag_finds_it_by_rule_and_untrusts_its_phase():
    """Phase B's transformer reads 211 V, 20 V below its usual 231 V. The tests' learning rows moved between -1.35 V
    and +1.25 V away from their usual, so the sag limit is 3 x -1.35 = -4.05 V: the sag and surge rule finds a sag on
    phase B, whatever the forest does. Phase B's row and its two homes (H3, H4) are untrusted; phases A and C, and
    their homes, stay trusted. If the forest flags a phase B home, its main reason is the transformer, so its verdict
    is a real change in use: no second alarm for the same sag."""
    # Run: phase B's transformer voltage drops; the homes' readings stay ordinary.
    result = run_check_hour(transformer_changes={"voltage_v_B": 211.0})

    # Check: one rule finding, a sag about phase B (no home).
    assert len(result.rule_findings) == 1
    finding = result.rule_findings.iloc[0]  # iloc[0]: the first (and only) row
    assert finding["scope"] == settings.SCOPE_PHASE
    assert finding["phase"] == "B"
    assert pd.isna(finding["home_id"])  # isna: "is it empty?"
    assert finding["verdict"] == settings.VERDICT_VOLTAGE_SAG
    # Phase B and its homes untrusted; everything else trusted.
    assert trust_of_each_phase(result) == {"A": "trusted", "B": "untrusted", "C": "trusted"}
    assert trust_of_each_home(result) == {
        "H1": "trusted", "H2": "trusted", "H3": "untrusted", "H4": "untrusted", "H5": "trusted", "H6": "trusted",
    }
    # No diagnosis raises an alarm.
    assert not result.diagnoses["is_alarm"].any()
