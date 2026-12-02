"""The forest's five features, and the forest table that holds them (plan step 4).

What it does, for the new hour:
  - the five features, one value per home:
      consumption_vs_usual: the log (base 2) of the home's kWh ÷ its usual kWh (0 = as usual, +1 = double,
        -1 = half);
      voltage_gap_with_neighbours_vs_usual: the home's voltage gap with its neighbours − its usual gap (0 V = in
        line, as usual). The gap itself is read from the home's row, where the gap stage wrote it
        (voltage_gap_with_neighbours.py);
      phase_unexplained_energy: the % of its phase's energy that neither the phase's homes nor the expected cable
        losses explain (0% = everything adds up), only where is_unexplained_energy_computable says it can be trusted;
      transformer_voltage_vs_usual: its phase's transformer voltage − the usual voltage (0 V = as usual);
      hour: 0 to 23 (night and day differ).
  - build_forest_table: computes the three usuals and the five features, and puts them side by side in the forest
    table, one row per home. A home row gets its own phase's two phase features.

Why a model and not if-else rules: each feature alone is ambiguous. A home using less can be a family
on holiday or a theft; a home's voltage dropping can be the grid or a broken meter. Only the features
together tell them apart (less consumption + energy missing on the phase = suspicious; less consumption
+ energy adding up = normal life). The forest learns from a year of normal hours which combinations are
normal, including combinations nobody wrote a rule for. An if-else rule for every combination of five
features can't be written; the forest scores the whole row at once.

Choices:
  - A feature is empty (NaN) when one of its inputs is missing or untrusted by the rules. An empty feature makes
    the row unchecked (not scored), which is honest; a wrong value would look real to the forest.
  - Each feature function gets the new hour's rows plus values already computed elsewhere (the usuals, the expected
    losses, the rules' answers), so each one can be checked on its own with small made-up numbers.
  - Three forms, each suited to its value:
      consumption is the log of a ratio: a ratio because homes differ in size (0.3 kWh more is a lot for a small
        home, little for a big one), and its log so a drop gets as much room as a rise (half and double both sit
        1 away from 0; a plain ratio squeezes every drop between 0 and 1, while rises go far above 1);
      voltage is a difference: every home sits near 230 V, so volts already mean the same everywhere;
      the unexplained energy is a % of the phase's energy: the transformer meter's error is a % of what it
      measures, so the normal range stays the same at every load.
  - A home the rules caught empties its whole phase's unexplained energy: its kWh is part of the phase's sum, so the
    sum is wrong. An estimated reading does the same: it's the utility's guess, and a single hour can't average a
    guess out (the losses fit, over a whole year, can).
  - The gap is compared with the home's usual gap, never with 0. Comparing with the neighbours cancels what the
    whole cable shares (a sag from the grid lowers every home together); comparing with the usual gap cancels the
    home's place on the cable (a home far from the transformer always reads a few volts lower).
  - The forest table keeps a name tag (timestamp, home_id) next to the five features: the forest is given only the
    features (FOREST_FEATURES), but a flag must say which home and which hour it's about.
"""

import numpy as np  # np.nan: an empty value

from detector import settings  # the minimum under the consumption usual
from detector.data_formats import FOREST_TABLE_COLUMNS  # the forest table's columns, in order
from detector.features.losses_regression import expected_losses  # each phase's expected cable losses
from detector.features.usual import (  # the three usuals
    consumption_usuals,
    transformer_voltage_usuals,
    voltage_gap_with_neighbours_usuals,
)


# =============================================================================
# HOME FEATURES: one value per home row
# =============================================================================
def consumption_vs_usual(new_hour_homes, usual_consumption, is_home_untrusted_by_rules):
    """Each home's kWh at the new hour compared with its usual kWh: the log (base 2) of kWh ÷ usual.
    0 = as usual, +1 = double, -1 = half, -2 = a quarter: a drop gets as much room as a rise.

    new_hour_homes: the homes table's rows for the hour being checked (one row per home).
    usual_consumption: each home row's usual kWh, as consumption_usuals returns it (empty for a home with no usual yet).
    is_home_untrusted_by_rules: one yes/no per home row, as trust.is_home_untrusted_by_rules returns it.
    Returns one number per home row, in the same order. Empty when the home sent no kWh, has no usual yet, or was
    untrusted by the rules (its reading is broken, or an outage or a collection failure covers it).
    """
    # Before dividing, this hour's kWh and the usual are each raised to the minimum if they are below it:
    #   - a tiny usual can't make a rise look huge (0.1 kWh against a usual of 0.01 would read "10 times usual"),
    #     and a usual of 0 can't divide by zero;
    #   - a tiny reading can't make a drop look huge (the log blows up tiny numbers), and a reading of 0 can't reach
    #     the log of 0, which doesn't exist.
    # clip(lower=...) raises every value below the minimum up to it; the others, and the empty ones, stay as they are.
    kwh_used = new_hour_homes["kwh"].clip(lower=settings.CONSUMPTION_MINIMUM_KWH)
    usual_used = usual_consumption.clip(lower=settings.CONSUMPTION_MINIMUM_KWH)
    # Row by row: the log (base 2) of this hour's kWh ÷ the usual. Empty wherever either one is empty.
    feature_values = np.log2(kwh_used / usual_used)
    # A reading the rules untrusted gets no value: it's broken, and must never look real to the forest.
    feature_values.loc[is_home_untrusted_by_rules] = np.nan
    return feature_values


def voltage_gap_with_neighbours_vs_usual(new_hour_homes, usual_voltage_gap_with_neighbours):
    """Each home's voltage gap with its neighbours minus its usual gap, in volts: 0 = in line with them, as usual.

    A drifting voltage sensor moves its own home's gap only; a sag from the grid moves every home on the cable
    together, so their gaps stay as usual.
    new_hour_homes: the homes table's rows for the hour being checked, with each home's gap written in (column
        voltage_gap_with_neighbours, by the gap stage).
    usual_voltage_gap_with_neighbours: each home row's usual gap, as voltage_gap_with_neighbours_usuals returns it
        (empty if none yet).
    Returns one number per home row, in the same order. Empty when the home has no gap (a home the rules untrusted,
    or with no usable neighbour, has none) or no usual gap yet.
    """
    # Row by row: the gap now − the usual gap. Empty wherever either one is empty.
    return new_hour_homes["voltage_gap_with_neighbours"] - usual_voltage_gap_with_neighbours


# =============================================================================
# PHASE FEATURES: one value per phase row
# =============================================================================
def is_unexplained_energy_computable(new_hour_phases, new_hour_homes, is_home_untrusted_by_rules,
                                     is_phase_untrusted_by_rules):
    """For each phase row: can its unexplained energy be computed at the new hour? One yes/no per phase row.

    The unexplained energy compares what the transformer sent on the phase with what the phase's homes reported, so
    it only means something if every number in it is a real, trusted measurement. A phase says yes only when:
      1. the transformer measured energy on it (above 0: the unexplained energy is a % of that energy, so it divides
         by it);
      2. the rules didn't untrust its row (its transformer reading isn't broken, and it isn't out);
      3. the rules untrusted none of its homes (a caught reading is part of the phase's sum, so the sum is wrong;
         a missing reading is always caught by the missing rule, so this covers it too);
      4. none of its homes sent an estimated reading (the utility's guess, not a measurement).
    new_hour_phases / new_hour_homes: the phases table's and the homes table's rows for the hour being checked.
    is_home_untrusted_by_rules / is_phase_untrusted_by_rules: the rules' answers, as trust.py's two functions of the
    same names return them.
    """
    # 1. Energy measured. An empty reading isn't "above 0", so it counts as not measured.
    is_energy_measured = new_hour_phases["transformer_kwh"] > 0
    # 3 and 4. A home whose kWh can't go into its phase's sum: untrusted by the rules, or estimated.
    is_estimated = new_hour_homes["estimated"] == 1
    is_home_kwh_unusable = is_home_untrusted_by_rules | is_estimated  # "|" means "or"
    phases_with_unusable_kwh = new_hour_homes.loc[is_home_kwh_unusable, "phase"]  # e.g. ["B"]
    has_unusable_kwh = new_hour_phases["phase"].isin(phases_with_unusable_kwh)  # yes for each of those phases
    # All four must hold. "~" means "not": measured, and not untrusted (2), and no unusable kWh (3 and 4).
    return is_energy_measured & ~is_phase_untrusted_by_rules & ~has_unusable_kwh


def phase_unexplained_energy(new_hour_phases, expected_losses_kwh, is_unexplained_energy_computable):
    """The share of each phase's energy that neither its homes nor the expected cable losses explain, in %.

    (transformer energy − sum of its homes' kWh − expected losses) ÷ transformer energy × 100:
      0%: everything adds up;
      above 0: energy is missing (it left the transformer, but no meter recorded it: e.g. a theft);
      below 0: energy is appearing (the meters reported more than the transformer sent).
    new_hour_phases: the phases table's rows for the hour being checked (one row per phase).
    expected_losses_kwh: each phase row's expected cable losses, as expected_losses returns them.
    is_unexplained_energy_computable: one yes/no per phase row, as the function of the same name returns it.
    Returns one % per phase row, in the same order; empty where it can't be computed.
    """
    energy = new_hour_phases["transformer_kwh"]  # what the transformer sent on each phase
    # What's left once the homes' meters and the cables' expected losses are taken away.
    unexplained_kwh = energy - new_hour_phases["homes_kwh"] - expected_losses_kwh
    # As a % of what was sent, so the normal range is the same at every load.
    percentages = unexplained_kwh / energy * 100
    # Unexplained energy built on a wrong or missing number gets no value.
    percentages.loc[~is_unexplained_energy_computable] = np.nan
    return percentages


def transformer_voltage_vs_usual(new_hour_phases, usual_transformer_voltage, is_phase_untrusted_by_rules):
    """Each phase's transformer voltage at the new hour minus its usual voltage, in volts: 0 = as usual.

    A sag coming from the grid reads below 0, a surge above 0.
    new_hour_phases: the phases table's rows for the hour being checked (one row per phase).
    usual_transformer_voltage: each phase row's usual voltage, as transformer_voltage_usuals returns it
        (empty if none yet).
    is_phase_untrusted_by_rules: one yes/no per phase row, as trust.is_phase_untrusted_by_rules returns it.
    Returns one number per phase row, in the same order. Empty when the phase has no usual yet, or when the rules
    untrusted its row: its transformer reading is broken, or the phase is out (0 V would read as a huge fake sag).
    """
    # Row by row: this hour's voltage − the usual. Empty wherever the usual is empty.
    differences = new_hour_phases["transformer_voltage_v"] - usual_transformer_voltage
    # A reading the rules untrusted gets no value.
    differences.loc[is_phase_untrusted_by_rules] = np.nan
    return differences


# =============================================================================
# THE FOREST TABLE: the five features side by side, one row per home
# =============================================================================
def build_forest_table(new_hour_homes, new_hour_phases, homes_memory, phases_memory, last_usuals,
                       is_home_untrusted_by_rules, is_phase_untrusted_by_rules, losses_fit):
    """The forest table for the new hour: one row per home, its name tag and its five features.

    new_hour_homes: the homes table's rows for the hour being checked, with each home's voltage gap with its
        neighbours already written in (column voltage_gap_with_neighbours, by the gap stage).
    new_hour_phases: the phases table's rows for the hour being checked.
    homes_memory, phases_memory: the memory's past home rows and phase rows (HOMES_MEMORY_COLUMNS,
        PHASES_MEMORY_COLUMNS).
    last_usuals: the last usuals table (LAST_USUALS_COLUMNS), kept by the app; empty at the start.
    is_home_untrusted_by_rules, is_phase_untrusted_by_rules: the rules' answers, as trust.py's two functions of
        the same names return them.
    losses_fit: the losses fit (LOSSES_FIT_COLUMNS), learned once and kept in the trained model.
    Returns (forest_table, updated_last_usuals):
      forest_table: one row per home row of new_hour_homes, in the same order, with the columns of
        FOREST_TABLE_COLUMNS;
      updated_last_usuals: the last usuals with this hour's new medians of all three usuals written in, for the app
        to keep.
    """
    # 1. The three usuals. Each one writes its new medians into the last usuals and passes the table on to the next.
    usual_consumption, last_usuals = consumption_usuals(new_hour_homes, homes_memory, last_usuals)
    usual_voltage_gap_with_neighbours, last_usuals = voltage_gap_with_neighbours_usuals(
        new_hour_homes, homes_memory, last_usuals
    )
    usual_transformer_voltage, last_usuals = transformer_voltage_usuals(new_hour_phases, phases_memory, last_usuals)

    # 2. The two phase features, one value per phase row, collected in a small table with one row per phase.
    expected_losses_kwh = expected_losses(new_hour_phases, losses_fit)
    phase_features = new_hour_phases[["phase"]].copy()  # each phase's name, with its two features added next to it
    # The third argument is is_unexplained_energy_computable's answer, passed straight in: one yes/no per phase row.
    phase_features["phase_unexplained_energy"] = phase_unexplained_energy(
        new_hour_phases,
        expected_losses_kwh,
        is_unexplained_energy_computable(
            new_hour_phases, new_hour_homes, is_home_untrusted_by_rules, is_phase_untrusted_by_rules
        ),
    )
    phase_features["transformer_voltage_vs_usual"] = transformer_voltage_vs_usual(
        new_hour_phases, usual_transformer_voltage, is_phase_untrusted_by_rules
    )
    features_by_phase = phase_features.set_index("phase")  # findable by phase name ("A", "B" or "C")

    # 3. The forest table: each home's name tag, then its five features.
    forest_table = new_hour_homes[["timestamp", "home_id"]].copy()  # the name tag: whose row it is
    forest_table["consumption_vs_usual"] = consumption_vs_usual(
        new_hour_homes, usual_consumption, is_home_untrusted_by_rules
    )
    # No is_home_untrusted_by_rules here: the gap stage already left an untrusted home's gap empty, so its feature
    # comes out empty too.
    forest_table["voltage_gap_with_neighbours_vs_usual"] = voltage_gap_with_neighbours_vs_usual(
        new_hour_homes, usual_voltage_gap_with_neighbours
    )
    # Each home gets its own phase's two values: map looks up each home's phase in features_by_phase.
    phase_of_each_home = new_hour_homes["phase"]
    forest_table["phase_unexplained_energy"] = phase_of_each_home.map(features_by_phase["phase_unexplained_energy"])
    forest_table["transformer_voltage_vs_usual"] = phase_of_each_home.map(
        features_by_phase["transformer_voltage_vs_usual"]
    )
    forest_table["hour"] = new_hour_homes["timestamp"].dt.hour  # the hour of the day, 0 to 23
    return forest_table[FOREST_TABLE_COLUMNS], last_usuals
