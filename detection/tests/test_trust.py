"""Tests for detector/trust.py: which home rows and phase rows may feed "usual" (plan step 4, the trust rule).

What it does: checks trust.py's three parts:
  - the rules' answers, on the made-up street of conftest.py: which homes and which phases the rules make untrusted
    at the new hour, for each kind of finding and for several findings at once;
  - which home rows the forest can score, and the trust states during learning, on small hand-written tables.

Why it exists: trust decides what the usuals learn from. If a caught reading slipped through as trusted, it would
feed a usual, and every later hour would be compared with a polluted "normal".

Choices:
  - Findings are planted by hand (with make_finding() below), so each test holds exactly the finding it needs.
    Trust reads only the findings, so the street's readings stay honest.
  - make_finding() and make_findings_table() are copied from test_features.py (the losses tests use them too):
    about ten lines, simpler than a shared helper file. A helper that builds test data starts with make_.
  - The scorable rows and the trust states read only a few columns, so their tests write small tables by hand: each
    row holds exactly the case it tests.
  - The expected trust states are written out ("trusted", "untrusted", "unchecked") rather than imported, so a
    change to the agreed names is noticed.
  - Test names start with what they test (test_untrusted_by_rules_..., test_is_home_row_scorable_...,
    test_home_trust_states_during_learning_..., test_phase_trust_states_during_learning_...), so the test report
    reads in order.
  - Names say what a value holds: a yes/no for each row starts with is_; a set of names is named after what's in it
    (untrusted_homes). An answer keeps the full name of the function that gives it (is_home_untrusted_by_rules): the
    function is called through its file (trust.is_home_untrusted_by_rules), so the two names never clash.
"""

import numpy as np  # np.nan: an empty value
import pandas as pd  # tables
import pytest  # the test tool; @pytest.mark.parametrize runs one test once per case in a list

from detector import settings  # the scope and verdict names a finding is written with
from detector import trust  # the code being tested, called through its file (e.g. trust.is_home_untrusted_by_rules)
from detector.data_formats import (  # the tables' columns
    FOREST_TABLE_COLUMNS,
    HOMES_TABLE_COLUMNS,
    PHASES_TABLE_COLUMNS,
    RULE_FINDINGS_COLUMNS,
)
from detector.preparation.tables import build_phases_table  # builds the phases table from the made-up street


# =============================================================================
# HELPERS
# =============================================================================
# The tests use the made-up street of conftest.py at Friday 12:00 (H1 and H2 on phase A, H3 and H4 on B, H5 and H6
# on C), with findings planted by hand. Trust reads only the findings, so the readings themselves stay honest.
TRUST_HOUR = pd.Timestamp(2019, 1, 4, 12)  # the new hour every test in this file checks: Friday 12:00
ALL_HOMES = {"H1", "H2", "H3", "H4", "H5", "H6"}  # every home of the made-up street
ALL_PHASES = {"A", "B", "C"}


def make_finding(hour, scope, verdict, phase=None, home_id=None):
    """One rule finding, as a row of the findings table.

    Written out here rather than produced by the rules, so a test can plant exactly the finding it needs.
    phase: for a home, the home's phase; for the transformer, the broken phase; empty (None) for the whole street.
    """
    return {"timestamp": hour, "scope": scope, "phase": phase, "home_id": home_id, "verdict": verdict}


def make_findings_table(findings):
    """A findings table holding the findings in this list; make_findings_table([]) means no rule fired."""
    return pd.DataFrame(findings, columns=RULE_FINDINGS_COLUMNS)


def make_street_at_trust_hour(homes_table, transformer_readings):
    """The made-up street at TRUST_HOUR, as the live system sees a new hour: its home rows and its phase rows."""
    phases_table = build_phases_table(homes_table, transformer_readings)  # the phases table, built the real way
    new_hour_homes = homes_table[homes_table["timestamp"] == TRUST_HOUR]
    new_hour_phases = phases_table[phases_table["timestamp"] == TRUST_HOUR]
    return new_hour_homes, new_hour_phases


def names_untrusted_by_rules(homes_table, transformer_readings, findings):
    """The homes and the phases the rules make untrusted at TRUST_HOUR, given these findings.

    Returns two sets of names, e.g. ({"H3"}, set()) when only H3 is untrusted.
    """
    new_hour_homes, new_hour_phases = make_street_at_trust_hour(homes_table, transformer_readings)
    rule_findings = make_findings_table(findings)
    # The code being tested answers True or False for each row.
    is_home_untrusted_by_rules = trust.is_home_untrusted_by_rules(new_hour_homes, rule_findings)
    is_phase_untrusted_by_rules = trust.is_phase_untrusted_by_rules(new_hour_phases, rule_findings)
    # Keep the names of the rows answered True.
    untrusted_homes = set(new_hour_homes.loc[is_home_untrusted_by_rules, "home_id"])
    untrusted_phases = set(new_hour_phases.loc[is_phase_untrusted_by_rules, "phase"])
    return untrusted_homes, untrusted_phases


# =============================================================================
# WHAT THE RULES MAKE UNTRUSTED AT THE NEW HOUR
# =============================================================================
# ----------------------------------------------------------------------------- no finding
def test_untrusted_by_rules_nothing_without_findings(homes_table, transformer_readings):
    """When no rule fired, the rules untrust nothing: one answer per row, and every answer is False."""
    # Prepare: the street at Friday 12:00, and an empty findings table.
    new_hour_homes, new_hour_phases = make_street_at_trust_hour(homes_table, transformer_readings)
    no_findings = make_findings_table([])
    # Run: both functions.
    is_home_untrusted_by_rules = trust.is_home_untrusted_by_rules(new_hour_homes, no_findings)
    is_phase_untrusted_by_rules = trust.is_phase_untrusted_by_rules(new_hour_phases, no_findings)
    # Check: 6 answers for the 6 homes and 3 for the 3 phases, every one False.
    assert list(is_home_untrusted_by_rules) == [False] * 6
    assert list(is_phase_untrusted_by_rules) == [False] * 3


# ----------------------------------------------------------------------------- one finding at a time
def test_untrusted_by_rules_home_finding_untrusts_only_that_home(homes_table, transformer_readings):
    """A home problem untrusts only that home: its phase row stays, since the transformer's reading is fine."""
    # Prepare: H3, a home on phase B, is caught stuck.
    stuck = make_finding(TRUST_HOUR, settings.SCOPE_HOME, settings.VERDICT_STUCK, phase="B", home_id="H3")
    # Run and check: only H3 is untrusted; no phase row is.
    assert names_untrusted_by_rules(homes_table, transformer_readings, [stuck]) == ({"H3"}, set())


def test_untrusted_by_rules_transformer_problem_untrusts_only_its_phase_row(homes_table, transformer_readings):
    """A broken transformer reading untrusts its phase row only: the homes' own readings are fine."""
    # Prepare: the transformer's reading on phase A is broken.
    broken = make_finding(TRUST_HOUR, settings.SCOPE_TRANSFORMER, settings.VERDICT_TRANSFORMER_METER, phase="A")
    # Run and check: no home is untrusted; only phase A's row is.
    assert names_untrusted_by_rules(homes_table, transformer_readings, [broken]) == (set(), {"A"})


def test_untrusted_by_rules_phase_outage_untrusts_its_homes_and_phase_row(homes_table, transformer_readings):
    """An outage untrusts everything it touches: every home on the phase, and the phase row.

    The covered homes have no finding row of their own (findings.py writes one row for the whole outage), so this
    also checks that the outage's phase is read.
    """
    # Prepare: phase C is out.
    outage = make_finding(TRUST_HOUR, settings.SCOPE_PHASE, settings.VERDICT_OUTAGE_PHASE, phase="C")
    # Run and check: H5 and H6 (the homes on C) and phase C's row are untrusted.
    assert names_untrusted_by_rules(homes_table, transformer_readings, [outage]) == ({"H5", "H6"}, {"C"})


def test_untrusted_by_rules_street_outage_untrusts_everything(homes_table, transformer_readings):
    """A street outage touches the whole street: every home and every phase row is untrusted."""
    # Prepare: all three phases are out (one street finding, with no phase).
    outage = make_finding(TRUST_HOUR, settings.SCOPE_STREET, settings.VERDICT_OUTAGE_STREET)
    # Run and check: every home and every phase row is untrusted.
    assert names_untrusted_by_rules(homes_table, transformer_readings, [outage]) == (ALL_HOMES, ALL_PHASES)


def test_untrusted_by_rules_all_meters_missing_untrusts_homes_not_phases(homes_table, transformer_readings):
    """All meters missing untrusts every home, but no phase row: the data link failed, not the transformer.

    Readings that slip through a failing collection system can't be trusted, but the transformer's reading arrived.
    """
    # Prepare: the street's meters went silent (one street finding, with no phase).
    silent = make_finding(TRUST_HOUR, settings.SCOPE_STREET, settings.VERDICT_MISSING_ALL)
    # Run and check: every home is untrusted; no phase row is.
    assert names_untrusted_by_rules(homes_table, transformer_readings, [silent]) == (ALL_HOMES, set())


# ----------------------------------------------------------------------------- several findings at once
def test_untrusted_by_rules_findings_add_up(homes_table, transformer_readings):
    """Several findings in the same hour add up: each one untrusts what it touches."""
    # Prepare: phase C is out and H3 (on phase B) is stuck, written in the order findings.py writes them.
    outage = make_finding(TRUST_HOUR, settings.SCOPE_PHASE, settings.VERDICT_OUTAGE_PHASE, phase="C")
    stuck = make_finding(TRUST_HOUR, settings.SCOPE_HOME, settings.VERDICT_STUCK, phase="B", home_id="H3")
    # Run and check: H3 for its own finding, H5 and H6 for the outage; only phase C's row.
    assert names_untrusted_by_rules(homes_table, transformer_readings, [outage, stuck]) == ({"H3", "H5", "H6"}, {"C"})


# =============================================================================
# WHICH HOME ROWS THE FOREST CAN SCORE, AND THE TRUST STATES: helpers
# =============================================================================
# These tests write their tables by hand, at TRUST_HOUR. pd.DataFrame(rows, columns=...) makes a table holding the
# rows given, with exactly the columns named.
def make_home_row(home_id, phase, estimated=0):
    """One home row of the new hour. Only the home, its phase and its estimated flag (1 = the utility filled the
    value in itself) matter here; the other columns hold ordinary values."""
    return {
        "timestamp": TRUST_HOUR,
        "home_id": home_id,
        "phase": phase,
        "cable": 1,
        "contracted_kw": 3.3,
        "day_type": "weekday",
        "kwh": 0.5,
        "voltage_v": 230.0,
        "current_a": 1.0,
        "estimated": estimated,
    }


def make_phase_row(phase):
    """One phase row of the new hour. Only the phase matters here; the other columns hold ordinary values."""
    return {
        "timestamp": TRUST_HOUR,
        "phase": phase,
        "day_type": "weekday",
        "transformer_kwh": 40.0,
        "transformer_voltage_v": 231.0,
        "homes_kwh": 39.0,
        "nb_homes_reporting": 25,
        "nb_homes_on_phase": 25,
    }


def make_forest_table_row(home_id, consumption_vs_usual=0.0, voltage_gap_with_neighbours_vs_usual=0.0,
                     phase_unexplained_energy=0.0, transformer_voltage_vs_usual=0.0):
    """One row of the forest table at the new hour: every feature filled in with an ordinary value, unless given
    (np.nan: empty)."""
    return {
        "timestamp": TRUST_HOUR,
        "home_id": home_id,
        "consumption_vs_usual": consumption_vs_usual,
        "voltage_gap_with_neighbours_vs_usual": voltage_gap_with_neighbours_vs_usual,
        "phase_unexplained_energy": phase_unexplained_energy,
        "transformer_voltage_vs_usual": transformer_voltage_vs_usual,
        "hour": TRUST_HOUR.hour,  # 12
    }


# =============================================================================
# WHICH HOME ROWS THE FOREST CAN SCORE (is_home_row_scorable)
# =============================================================================
def test_is_home_row_scorable_leaves_out_caught_and_estimated_readings():
    """The forest can score a row the rules didn't untrust, that was measured, with all five features. A caught
    reading is broken, and an estimated one is the utility's guess: neither is scored."""
    # Prepare: the rules caught H1, H2's reading is estimated, H3 is neither; all three have every feature filled in.
    new_hour_homes = pd.DataFrame(
        [make_home_row("H1", "A"), make_home_row("H2", "A", estimated=1), make_home_row("H3", "A")],
        columns=HOMES_TABLE_COLUMNS,
    )
    forest_table = pd.DataFrame(
        [make_forest_table_row("H1"), make_forest_table_row("H2"), make_forest_table_row("H3")],
        columns=FOREST_TABLE_COLUMNS,
    )
    is_home_untrusted_by_rules = pd.Series([True, False, False])  # the rules untrusted H1 only
    # Run.
    is_home_row_scorable = trust.is_home_row_scorable(new_hour_homes, is_home_untrusted_by_rules, forest_table)
    # Check: no for H1 (caught), no for H2 (estimated), yes for H3.
    assert list(is_home_row_scorable) == [False, False, True]


# Each case empties one feature. The forest scores a whole row at once, so with any one feature empty there's
# nothing complete to score.
@pytest.mark.parametrize(
    "empty_feature",
    [
        "consumption_vs_usual",  # e.g. the home has no usual yet
        "voltage_gap_with_neighbours_vs_usual",  # e.g. none of its neighbours is usable
        "phase_unexplained_energy",  # e.g. a meter on its phase was caught, so it can't be computed
        "transformer_voltage_vs_usual",  # e.g. the transformer's reading on its phase is broken
    ],
)
def test_is_home_row_scorable_says_no_when_a_feature_is_empty(empty_feature):
    """A measured row the rules didn't untrust still can't be scored if any one of its features is empty."""
    # Prepare: H1, measured, with this one feature empty; the rules untrusted nobody.
    new_hour_homes = pd.DataFrame([make_home_row("H1", "A")], columns=HOMES_TABLE_COLUMNS)
    h1_forest_table_row = make_forest_table_row("H1")
    h1_forest_table_row[empty_feature] = np.nan  # this one feature couldn't be computed
    forest_table = pd.DataFrame([h1_forest_table_row], columns=FOREST_TABLE_COLUMNS)
    is_home_untrusted_by_rules = pd.Series([False])
    # Run.
    is_home_row_scorable = trust.is_home_row_scorable(new_hour_homes, is_home_untrusted_by_rules, forest_table)
    # Check: no.
    assert list(is_home_row_scorable) == [False]


# =============================================================================
# TRUST STATES DURING LEARNING (home_trust_states_during_learning, phase_trust_states_during_learning)
# =============================================================================
def test_home_trust_states_during_learning_follow_the_four_cases():
    """Each home row gets the trust state of the first case that holds: 1. the rules untrusted it: untrusted;
    2. its reading is estimated: trusted; 3. the forest can score it: trusted (the learning rule);
    otherwise (a feature is empty): unchecked."""
    # Prepare: five homes at the new hour.
    #   H1: the rules untrusted it, and its reading is estimated too (case 1 comes first)
    #   H2: estimated, with an empty feature (an estimated reading is trusted all the same)
    #   H3: measured, every feature filled in
    #   H4: measured, but its phase_unexplained_energy is empty (e.g. a meter on its phase was caught)
    #   H5: measured, but it has no usual yet, so consumption_vs_usual is empty
    new_hour_homes = pd.DataFrame(
        [
            make_home_row("H1", "A", estimated=1),
            make_home_row("H2", "A", estimated=1),
            make_home_row("H3", "B"),
            make_home_row("H4", "C"),
            make_home_row("H5", "C"),
        ],
        columns=HOMES_TABLE_COLUMNS,
    )
    forest_table = pd.DataFrame(
        [
            make_forest_table_row("H1"),
            make_forest_table_row("H2", consumption_vs_usual=np.nan),
            make_forest_table_row("H3"),
            make_forest_table_row("H4", phase_unexplained_energy=np.nan),
            make_forest_table_row("H5", consumption_vs_usual=np.nan),
        ],
        columns=FOREST_TABLE_COLUMNS,
    )
    is_home_untrusted_by_rules = pd.Series([True, False, False, False, False])  # the rules untrusted H1 only
    # Run.
    home_trust_states_during_learning = trust.home_trust_states_during_learning(
        new_hour_homes, is_home_untrusted_by_rules, forest_table
    )
    # Check, home by home: H1 untrusted (case 1), H2 trusted (case 2), H3 trusted (case 3), H4 and H5 unchecked.
    assert list(home_trust_states_during_learning) == ["untrusted", "trusted", "trusted", "unchecked", "unchecked"]


def test_phase_trust_states_during_learning_follow_the_three_cases():
    """Each phase row gets the trust state of the first case that holds: 1. the rules untrusted it: untrusted;
    2. its transformer voltage feature is empty (no usual voltage yet): unchecked; otherwise: trusted. Its
    unexplained energy plays no part: a phase row only feeds the transformer voltage usual."""
    # Prepare: three phases with one home each (each home row carries its phase's two phase features).
    #   A: the rules untrusted it (e.g. its transformer meter is broken), so both its phase features are empty
    #   B: it has no usual voltage yet (the first days), so its transformer voltage feature is empty
    #   C: its unexplained energy is empty (a meter on C was caught), but its transformer voltage feature is filled in
    new_hour_phases = pd.DataFrame(
        [make_phase_row("A"), make_phase_row("B"), make_phase_row("C")], columns=PHASES_TABLE_COLUMNS
    )
    new_hour_homes = pd.DataFrame(
        [make_home_row("H1", "A"), make_home_row("H2", "B"), make_home_row("H3", "C")], columns=HOMES_TABLE_COLUMNS
    )
    forest_table = pd.DataFrame(
        [
            make_forest_table_row("H1", phase_unexplained_energy=np.nan, transformer_voltage_vs_usual=np.nan),
            make_forest_table_row("H2", transformer_voltage_vs_usual=np.nan),
            make_forest_table_row("H3", phase_unexplained_energy=np.nan),
        ],
        columns=FOREST_TABLE_COLUMNS,
    )
    is_phase_untrusted_by_rules = pd.Series([True, False, False])  # the rules untrusted phase A only
    # Run.
    phase_trust_states_during_learning = trust.phase_trust_states_during_learning(
        new_hour_phases, new_hour_homes, is_phase_untrusted_by_rules, forest_table
    )
    # Check: A untrusted (case 1), B unchecked (case 2), C trusted (its empty unexplained energy plays no part).
    assert list(phase_trust_states_during_learning) == ["untrusted", "unchecked", "trusted"]


# =============================================================================
# TRUST STATES LIVE (home_trust_states_live, phase_trust_states_live)
# =============================================================================
def test_home_trust_states_live_follow_the_table():
    """Each home row gets the trust state of the first line that holds:
    1. the rules untrusted it: untrusted;  2. its phase has a voltage sag or surge: untrusted;
    3. its reading is estimated: trusted;  4. a feature is empty: unchecked;
    5. flagged, and its verdict raises an alarm: untrusted;  otherwise (a real change in use, or not flagged): trusted.
    """
    # Prepare: eight homes at the new hour; phase B has a voltage sag (found by the sag and surge rule).
    #   H1 (A): the rules untrusted it
    #   H2 (B): not flagged, but its phase has a voltage sag
    #   H3 (B): flagged, a real change in use (what the verdict table gives a flagged home during a sag), but its
    #           phase has a voltage sag
    #   H4 (C): its reading is estimated
    #   H5 (C): measured, but its consumption_vs_usual is empty (no usual yet)
    #   H6 (C): flagged, theft suspected (an alarm)
    #   H7 (C): flagged, a real change in use (no alarm)
    #   H8 (C): not flagged
    new_hour_homes = pd.DataFrame(
        [
            make_home_row("H1", "A"),
            make_home_row("H2", "B"),
            make_home_row("H3", "B"),
            make_home_row("H4", "C", estimated=1),
            make_home_row("H5", "C"),
            make_home_row("H6", "C"),
            make_home_row("H7", "C"),
            make_home_row("H8", "C"),
        ],
        columns=HOMES_TABLE_COLUMNS,
    )
    forest_table = pd.DataFrame(
        [
            make_forest_table_row("H1"),
            make_forest_table_row("H2"),
            make_forest_table_row("H3"),
            make_forest_table_row("H4"),
            make_forest_table_row("H5", consumption_vs_usual=np.nan),
            make_forest_table_row("H6"),
            make_forest_table_row("H7"),
            make_forest_table_row("H8"),
        ],
        columns=FOREST_TABLE_COLUMNS,
    )
    is_home_untrusted_by_rules = pd.Series([True, False, False, False, False, False, False, False])  # H1 only
    # Each home row's verdict (None: the row wasn't flagged).
    verdict_of_each_home_row = pd.Series([
        None, None, settings.VERDICT_REAL_CHANGE, None, None, settings.VERDICT_UNDER_REPORTING,
        settings.VERDICT_REAL_CHANGE, None,
    ])
    phases_with_a_sag_or_surge = ["B"]  # as the sag and surge rule's findings say

    # Run.
    home_trust_states_live = trust.home_trust_states_live(
        new_hour_homes, is_home_untrusted_by_rules, forest_table, verdict_of_each_home_row, phases_with_a_sag_or_surge
    )

    # Check, home by home.
    assert list(home_trust_states_live) == [
        "untrusted",  # H1: line 1
        "untrusted",  # H2: line 2 (its phase has a sag)
        "untrusted",  # H3: line 2 comes before "a real change in use stays trusted"
        "trusted",  # H4: line 3
        "unchecked",  # H5: line 4
        "untrusted",  # H6: line 5
        "trusted",  # H7: a real change in use becomes the new normal
        "trusted",  # H8: not flagged
    ]


def test_phase_trust_states_live_follow_the_table():
    """Each phase row gets the trust state of the first line that holds: 1. the rules untrusted it: untrusted;
    2. it has a voltage sag or surge: untrusted; 3. its transformer voltage feature is empty: unchecked;
    otherwise: trusted."""
    # Prepare: three phases with one home each.
    #   A: the rules untrusted it
    #   B: it has a voltage sag (found by the sag and surge rule)
    #   C: it has no usual voltage yet, so its transformer voltage feature is empty
    new_hour_phases = pd.DataFrame(
        [make_phase_row("A"), make_phase_row("B"), make_phase_row("C")], columns=PHASES_TABLE_COLUMNS
    )
    new_hour_homes = pd.DataFrame(
        [make_home_row("H1", "A"), make_home_row("H2", "B"), make_home_row("H3", "C")], columns=HOMES_TABLE_COLUMNS
    )
    forest_table = pd.DataFrame(
        [
            make_forest_table_row("H1"),
            make_forest_table_row("H2", transformer_voltage_vs_usual=-11.0),
            make_forest_table_row("H3", transformer_voltage_vs_usual=np.nan),
        ],
        columns=FOREST_TABLE_COLUMNS,
    )
    is_phase_untrusted_by_rules = pd.Series([True, False, False])  # phase A only
    phases_with_a_sag_or_surge = ["B"]  # as the sag and surge rule's findings say

    # Run.
    phase_trust_states_live = trust.phase_trust_states_live(
        new_hour_phases, new_hour_homes, is_phase_untrusted_by_rules, forest_table, phases_with_a_sag_or_surge
    )

    # Check: A untrusted (line 1), B untrusted (line 2), C unchecked (line 3).
    assert list(phase_trust_states_live) == ["untrusted", "untrusted", "unchecked"]
