"""Learning: the replay of the learning year, hour by hour (plan step 10, learning).

What it does: learning plays the operator app's part over the whole learning year (2018). For each hour, oldest
first, it hands the detector the hour's rows plus the memory (the rows of the 28 days before), exactly as the app
will do live, so every hour is judged in learning the same way it will be judged live.

In this file's order:
  - rows_in_memory_window: which past rows the memory holds at the new hour.
  - find_rule_findings_for_every_hour: the rules on every hour → the year's findings.
  - check_hour_during_learning: one hour, start to finish: the rules' answers, the gaps, the forest table, the trust
    states. It is the live hourly check without the forest (learning is what makes the forest), so the learning rule
    decides trust: a row the forest could score is trusted.
  - replay_learning_year: every hour, oldest first, through check_hour_during_learning, carrying the memory and the
    last usuals from one hour to the next, as the app will live. It returns every hour's rows (with gap and trust),
    every hour's forest table (lined up with the home rows), and the last usuals as the year ends.
  - learn: the whole of learning in one call. It calls the others in this order: the input checks and the two tables
    → the rules on every hour (first, because the losses fit needs every hour's findings: it learns only from phase
    rows no rule touched) → the losses fit → the replay → the forest (its training rows, the forest grown with enough
    trees, its scores, T) → the first memory (the last 28 days, cut with rows_in_memory_window). It returns them
    together in a TrainedModel.

Choices:
  - The memory window is the usual's own (settings.USUAL_WINDOW_DAYS): from exactly 28 days before the new hour up
    to the hour before. The memory holds what the usual needs, no more, and never the new hour or a later one.
  - The rules get the full 28 days, as live, although today's rules look back only 3 hours (the two stuck checks):
    a rule added later that looks further back then gives the same answers in learning as live.
"""

import numpy as np  # np.nan: an empty value
import pandas as pd  # tables

from detector import settings  # the 28 days of the usual's window
from detector import trust  # the rules' answers and the trust states, called as trust.<function>(...)
from detector.data_formats import (  # the columns of the inputs, the memory, the last usuals, the confidence table
    CONFIDENCE_TABLE_COLUMNS,
    HOME_READINGS_COLUMNS,
    HOMES_MEMORY_COLUMNS,
    HOURLY_CONTEXT_COLUMNS,
    LAST_USUALS_COLUMNS,
    PHASES_MEMORY_COLUMNS,
    STREET_WIRING_COLUMNS,
    TRANSFORMER_READINGS_COLUMNS,
)
from detector.features.forest_table import build_forest_table  # the usuals and the five features
from detector.features.losses_regression import fit_losses_regression  # the cables' losses: a and b of each phase
from detector.features.voltage_gap_with_neighbours import voltage_gap_with_neighbours  # each home's gap
from detector.forest.forest_scoring import score_rows  # each row's score
from detector.forest.forest_training import (  # the forest's rows, the forest grown with enough trees, T
    find_threshold,
    pick_training_rows,
    train_forest_with_enough_trees,
)
from detector.preparation import input_checks  # the input checks, called as input_checks.<check>(...)
from detector.preparation.tables import build_homes_table, build_phases_table  # the homes and phases tables
from detector.rules.findings import find_rule_findings  # every rule on one hour, in order
from detector.trained_model import TrainedModel, current_library_versions, current_settings  # the result's box


# =============================================================================
# THE MEMORY WINDOW
# =============================================================================
def rows_in_memory_window(rows, new_hour):
    """The rows the memory holds at new_hour: from exactly 28 days before it up to the hour before it.

    rows: home rows or phase rows of any hours, with a "timestamp" column.
    new_hour: the hour being checked.
    Returns those rows, in the same order and with the same columns.
    """
    # E.g. new_hour = 1 March 18:00 → window_start = 1 February 18:00 (28 days earlier).
    window_start = new_hour - pd.Timedelta(days=settings.USUAL_WINDOW_DAYS)
    # ">=": the row from exactly 28 days before is kept (the usual counts it too).
    # "<":  the new hour itself is not kept: the memory only holds hours already checked.
    is_in_window = (rows["timestamp"] >= window_start) & (rows["timestamp"] < new_hour)
    return rows[is_in_window]


# =============================================================================
# THE RULES ON EVERY HOUR (learning's first pass)
# =============================================================================
def find_rule_findings_for_every_hour(homes_table, phases_table):
    """Every rule finding of the learning year: the rules judge each hour, oldest first, as they will live.

    homes_table: the homes table of the learning year (one row per home and hour).
    phases_table: the phases table of the learning year (one row per phase and hour).
    Returns the findings table (RULE_FINDINGS_COLUMNS): one row per finding, oldest hour first; empty if no rule fired.
    """
    findings_of_each_hour = []  # one findings table per hour, stacked at the end
    every_hour = homes_table["timestamp"].drop_duplicates().sort_values()  # each hour once, oldest first
    for new_hour in every_hour:
        # The hour's rows, as the app sends them.
        new_hour_homes = homes_table[homes_table["timestamp"] == new_hour]
        new_hour_phases = phases_table[phases_table["timestamp"] == new_hour]
        # The memory: the rows of the 28 days before, as the app keeps them.
        homes_memory = rows_in_memory_window(homes_table, new_hour)
        phases_memory = rows_in_memory_window(phases_table, new_hour)
        # Every rule on that hour.
        findings_of_each_hour.append(find_rule_findings(new_hour_homes, new_hour_phases, homes_memory, phases_memory))
    return pd.concat(findings_of_each_hour, ignore_index=True)  # ignore_index: number the rows 0, 1, 2... again


# =============================================================================
# ONE HOUR DURING LEARNING
# =============================================================================
def check_hour_during_learning(new_hour_homes, new_hour_phases, rule_findings_at_new_hour, homes_memory,
                               phases_memory, last_usuals, losses_fit):
    """Judges one hour of the learning year: the live hourly check without the forest, which doesn't exist yet.

    new_hour_homes, new_hour_phases: the homes table's and the phases table's rows for the hour being checked.
    rule_findings_at_new_hour: that hour's findings only (the trust functions don't look at timestamps: a finding of
        another hour would be read as one of this hour).
    homes_memory, phases_memory: the rows of the 28 days before, with their gap and trust (HOMES_MEMORY_COLUMNS,
        PHASES_MEMORY_COLUMNS). Empty at the very first hour, but with those columns and their types.
    last_usuals: the last usuals table (LAST_USUALS_COLUMNS); empty at the start of learning.
    losses_fit: the losses fit (LOSSES_FIT_COLUMNS), learned from the whole year before the replay starts.
    Returns (new_hour_homes_with_gap_and_trust, new_hour_phases_with_trust, forest_table, updated_last_usuals):
      new_hour_homes_with_gap_and_trust: the hour's home rows with their gap and trust state (HOMES_MEMORY_COLUMNS),
        ready to be added to the memory;
      new_hour_phases_with_trust: the hour's phase rows with their trust state (PHASES_MEMORY_COLUMNS), same;
      forest_table: one row per home, in the same order (FOREST_TABLE_COLUMNS);
      updated_last_usuals: the last usuals with this hour's new medians written in.
    """
    # 1. The rules' answers: which homes and which phases the rules caught at this hour.
    is_home_untrusted_by_rules = trust.is_home_untrusted_by_rules(new_hour_homes, rule_findings_at_new_hour)
    is_phase_untrusted_by_rules = trust.is_phase_untrusted_by_rules(new_hour_phases, rule_findings_at_new_hour)

    # 2. Each home's voltage gap with its neighbours (leaving out the homes the rules caught), written into its row:
    #    the forest table reads it there, and the memory keeps it (the gap's usual is the median of past gaps).
    #    copy(): the caller's rows stay as they were.
    new_hour_homes_with_gap = new_hour_homes.copy()
    new_hour_homes_with_gap["voltage_gap_with_neighbours"] = voltage_gap_with_neighbours(
        new_hour_homes, is_home_untrusted_by_rules
    )

    # 3. The three usuals and the five features, side by side in the forest table; the last usuals updated.
    forest_table, updated_last_usuals = build_forest_table(
        new_hour_homes_with_gap,
        new_hour_phases,
        homes_memory,
        phases_memory,
        last_usuals,
        is_home_untrusted_by_rules,
        is_phase_untrusted_by_rules,
        losses_fit,
    )

    # 4. Each row's trust state, by the learning rule. It comes last because it needs the forest table: a row with
    #    an empty feature is unchecked.
    new_hour_homes_with_gap_and_trust = new_hour_homes_with_gap.copy()
    new_hour_homes_with_gap_and_trust["trust"] = trust.home_trust_states_during_learning(
        new_hour_homes_with_gap, is_home_untrusted_by_rules, forest_table
    )
    new_hour_phases_with_trust = new_hour_phases.copy()
    new_hour_phases_with_trust["trust"] = trust.phase_trust_states_during_learning(
        new_hour_phases, new_hour_homes_with_gap, is_phase_untrusted_by_rules, forest_table
    )

    # The rows in the memory's column order, so the caller can add them to the memory as they are.
    return (
        new_hour_homes_with_gap_and_trust[HOMES_MEMORY_COLUMNS],
        new_hour_phases_with_trust[PHASES_MEMORY_COLUMNS],
        forest_table,
        updated_last_usuals,
    )


# =============================================================================
# THE WHOLE LEARNING YEAR
# =============================================================================
def replay_learning_year(homes_table, phases_table, rule_findings, losses_fit):
    """Every hour of the learning year, oldest first, judged by check_hour_during_learning, as the app will live.

    Learning plays the app's part: it carries the memory (the rows of the last 28 days, with their gap and trust)
    and the last usuals from one hour to the next.
    homes_table, phases_table: the learning year's homes table and phases table.
    rule_findings: every finding of the year, as find_rule_findings_for_every_hour returns them.
    losses_fit: the losses fit, learned from the whole year before the replay starts.
    Returns (homes_table_with_gap_and_trust, phases_table_with_trust, forest_table_of_every_hour, last_usuals):
      homes_table_with_gap_and_trust: every hour's home rows with their gap and trust state (HOMES_MEMORY_COLUMNS),
        hour by hour; its trust column says which forest rows the forest may train on;
      phases_table_with_trust: every hour's phase rows with their trust state (PHASES_MEMORY_COLUMNS);
      forest_table_of_every_hour: every hour's forest table, stacked the same way: row n is the same home at the same
        hour as row n of homes_table_with_gap_and_trust, with the same row label;
      last_usuals: the last usuals as the year ends.
    The last 28 days of the two tables, with the last usuals, are the first memory: where the next year starts.
    """
    # The memory at the very first hour: no rows yet, but the memory's columns, each with its type. The types matter
    # even with no rows: the usual reads each past row's hour with timestamp.dt.hour, which only works on a column of
    # dates. iloc[:0] keeps a table's columns and their types and none of its rows; the gap is a number (np.nan) and
    # the trust state a text ("" never appears in a row: there are none).
    homes_memory = homes_table.iloc[:0].assign(voltage_gap_with_neighbours=np.nan, trust="")[HOMES_MEMORY_COLUMNS]
    phases_memory = phases_table.iloc[:0].assign(trust="")[PHASES_MEMORY_COLUMNS]
    last_usuals = pd.DataFrame(columns=LAST_USUALS_COLUMNS)  # nothing remembered yet

    # What each hour gives, stacked at the end.
    homes_rows_of_each_hour = []
    phases_rows_of_each_hour = []
    forest_table_of_each_hour = []

    every_hour = homes_table["timestamp"].drop_duplicates().sort_values()  # each hour once, oldest first
    for new_hour in every_hour:
        # 1. The hour's rows, and that hour's findings only (the trust functions don't look at timestamps).
        new_hour_homes = homes_table[homes_table["timestamp"] == new_hour]
        new_hour_phases = phases_table[phases_table["timestamp"] == new_hour]
        rule_findings_at_new_hour = rule_findings[rule_findings["timestamp"] == new_hour]

        # 2. Forget the memory's rows older than 28 days.
        homes_memory = rows_in_memory_window(homes_memory, new_hour)
        phases_memory = rows_in_memory_window(phases_memory, new_hour)

        # 3. Judge the hour. The updated last usuals replace the old ones, for the next hour.
        new_hour_homes_with_gap_and_trust, new_hour_phases_with_trust, forest_table, last_usuals = (
            check_hour_during_learning(
                new_hour_homes,
                new_hour_phases,
                rule_findings_at_new_hour,
                homes_memory,
                phases_memory,
                last_usuals,
                losses_fit,
            )
        )

        # 4. Add the hour's rows to the memory: the next hours compare themselves with them.
        homes_memory = pd.concat([homes_memory, new_hour_homes_with_gap_and_trust])
        phases_memory = pd.concat([phases_memory, new_hour_phases_with_trust])

        # 5. Keep the hour's rows and its forest table.
        homes_rows_of_each_hour.append(new_hour_homes_with_gap_and_trust)
        phases_rows_of_each_hour.append(new_hour_phases_with_trust)
        forest_table_of_each_hour.append(forest_table)

    # Stack every hour, oldest first. ignore_index numbers the rows 0, 1, 2... again; the home rows and the forest
    # table are stacked in the same order, so both get the same numbers.
    homes_table_with_gap_and_trust = pd.concat(homes_rows_of_each_hour, ignore_index=True)
    phases_table_with_trust = pd.concat(phases_rows_of_each_hour, ignore_index=True)
    forest_table_of_every_hour = pd.concat(forest_table_of_each_hour, ignore_index=True)
    return homes_table_with_gap_and_trust, phases_table_with_trust, forest_table_of_every_hour, last_usuals


# =============================================================================
# LEARN: the whole of learning, in one call
# =============================================================================
def learn(home_readings, transformer_readings, street_wiring, hourly_context):
    """Learns what a normal street looks like from a learning year of readings, and returns the trained model.

    home_readings, transformer_readings, street_wiring, hourly_context: the learning year's four input tables
      (HOME_READINGS_COLUMNS, TRANSFORMER_READINGS_COLUMNS, STREET_WIRING_COLUMNS, HOURLY_CONTEXT_COLUMNS).
    Returns a TrainedModel (trained_model.py): the forest, T, the losses fit, the training rows with their scores,
    each number of trees tried, the first memory (the last 28 days of home and phase rows, and the last usuals), and,
    stored with them, the wiring, the settings and the library versions.
    Stops with a clear error if the inputs aren't what the detector expects: a missing column, the wrong units, or the
    transformer and the homes labelling hours differently.
    """
    # 1. The input checks, before anything is learned. A missing column, a wrong unit or a one-hour shift wouldn't
    #    crash anything later: it would quietly make every hour look strange, and the forest would learn from bad data.
    input_checks.check_required_columns(home_readings, HOME_READINGS_COLUMNS, "home readings")
    input_checks.check_required_columns(transformer_readings, TRANSFORMER_READINGS_COLUMNS, "transformer readings")
    input_checks.check_required_columns(street_wiring, STREET_WIRING_COLUMNS, "street wiring")
    input_checks.check_required_columns(hourly_context, HOURLY_CONTEXT_COLUMNS, "hourly context")

    # 2. The homes table and the phases table, then the two checks that need them: the units, and the same hour.
    homes_table = build_homes_table(home_readings, street_wiring, hourly_context)
    phases_table = build_phases_table(homes_table, transformer_readings)
    input_checks.check_units(homes_table)
    input_checks.check_same_hour(phases_table)

    # 3. The rules on every hour. They come first: the losses fit learns only from phase rows no rule touched.
    rule_findings = find_rule_findings_for_every_hour(homes_table, phases_table)

    # 4. The losses fit (a and b of each phase), from the whole year.
    losses_fit = fit_losses_regression(phases_table, rule_findings)

    # 5. The replay: every hour judged as it will be live, giving each row's trust state and the forest table.
    homes_table_with_gap_and_trust, phases_table_with_trust, forest_table_of_every_hour, last_usuals = (
        replay_learning_year(homes_table, phases_table, rule_findings, losses_fit)
    )

    # 6. The forest: the rows it learns from; the forest itself, grown with enough trees (the doubling keeps the last
    #    forest it grew); its scores on the training rows; and T, from those scores.
    training_rows = pick_training_rows(homes_table_with_gap_and_trust, forest_table_of_every_hour)
    forest, tree_doubling_results = train_forest_with_enough_trees(training_rows)
    scores_of_training_rows = score_rows(forest, training_rows)
    threshold = find_threshold(scores_of_training_rows)

    # 7. The first memory: what the first hour after learning needs, the 28 days before it (the last hour included).
    first_hour_after_learning = homes_table["timestamp"].max() + pd.Timedelta(hours=1)
    homes_memory = rows_in_memory_window(homes_table_with_gap_and_trust, first_hour_after_learning)
    phases_memory = rows_in_memory_window(phases_table_with_trust, first_hour_after_learning)

    # 8. Everything in one box, with what's stored alongside: the wiring it learned on, the settings, the versions,
    #    and the confidence table, empty until practice (which has the answers) fills it.
    return TrainedModel(
        forest=forest,
        threshold=threshold,
        losses_fit=losses_fit,
        training_rows_with_scores=training_rows.assign(score=scores_of_training_rows),  # one more column: the score
        tree_doubling_results=tree_doubling_results,
        homes_memory=homes_memory,
        phases_memory=phases_memory,
        last_usuals=last_usuals,
        street_wiring=street_wiring,
        settings_used=current_settings(),
        library_versions=current_library_versions(),
        confidence_table=pd.DataFrame(columns=CONFIDENCE_TABLE_COLUMNS),  # empty: "not measured yet"
    )
