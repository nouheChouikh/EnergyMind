"""The hourly check: one new hour, start to finish.

What it does:
  - check_hour: takes one new hour (its home rows and phase rows), the memory and the trained model, and returns the
    hour's complete answer, in one HourlyCheckResult:
      the rules' findings (broken readings: they never reach the forest), the forest's diagnoses of the flagged rows,
      the hour's rows for the memory (with their trust states), and the updated last usuals.
  - one_diagnosis_per_problem: one diagnosis per flagged home, except a verdict about a phase (missing energy), which
    gets one diagnosis for the phase.

Why it exists: the operator app's backend calls it once an hour, and practice and the final test call it for every
hour of 2019 (evaluation/shared/replay.py). The caller keeps the memory: it starts from the first memory stored in the
trained model, and after each hour adds the hour's rows and keeps the updated last usuals.

check_hour, in order:
  1. the rules, and which rows they untrust                         (as in learning: learning.py)
  2. each home's voltage gap, then the usuals and the five features (as in learning)
  2b. sags and surges, now that the transformer's usual is known    (rules/sag_and_surge_rules.py)
  3. the forest scores the rows it can score; below T is flagged
  4. each flagged row's two main reasons (SHAP), the night check    (diagnosis/)
     (was its home's voltage gap normal last night?), and its verdict
  5. one diagnosis per problem
  6. missing energy: the suspected homes, or none if no home's drop matches
  7. whether each diagnosis raises an alarm, how unusual it is, and its two confidences (the verdict's, and the
     suspected homes')
  8. each row's trust state, by the live rule                       (trust.py)

Choices:
  - Two tables, not one: the rules' findings (what the rules caught: broken readings, which the forest never sees) and
    the diagnoses (what the forest flagged among the rows it could score). Each says clearly who found what.
  - SHAP's explainer is made once per run by the caller and passed in: making it takes about 12 seconds.
  - A verdict about a phase is one problem, so it gives one diagnosis, not one per flagged home: the phase's
    strangest flagged row (the lowest score) gives its reasons and its score.
  - The answer covers this hour only. Grouping the same problem's hours into one alert (incidents) is left for later.
"""

from dataclasses import dataclass  # @dataclass: a labelled box, declared once with the names of its items

import pandas as pd  # tables

from detector import settings  # the verdict and scope names
from detector import trust  # the rules' answers and the trust states, called as trust.<function>(...)
from detector.data_formats import (  # the tables' columns
    DIAGNOSES_COLUMNS,
    HOMES_MEMORY_COLUMNS,
    HOMES_TABLE_COLUMNS,
    PHASES_MEMORY_COLUMNS,
    PHASES_TABLE_COLUMNS,
)
from detector.diagnosis import night_gap_check  # the night check, called as night_gap_check.<function>(...)
from detector.diagnosis.home_naming import suspected_homes  # the 24-hour match
from detector.diagnosis.shap_reasons import pushes_toward_strange, two_main_reasons  # the reasons
from detector.diagnosis.verdict_patterns import (  # the verdicts, and the normal limit of the energy missing
    is_alarm,
    normal_phase_unexplained_energy,
    verdicts_from_reasons,
)
from detector.features.forest_table import build_forest_table  # the usuals and the five features
from detector.features.voltage_gap_with_neighbours import voltage_gap_with_neighbours  # each home's gap
from detector.forest.forest_scoring import percent_of_normal_rows_less_strange, score_rows  # scores, how unusual
from detector.incidents.confidence import confidence_of  # each claim's confidence (the verdict's, the suspected homes')
from detector.rules import sag_and_surge_rules  # the sag and surge rule, called as sag_and_surge_rules.<function>(...)
from detector.rules.findings import find_rule_findings  # every rule on one hour, in order

# The forest's verdicts about a phase rather than a home: they get one diagnosis for the phase. (Sags and surges are
# about a phase too, but the sag and surge rule finds them, not the forest.)
PHASE_VERDICTS = [settings.VERDICT_UNDER_REPORTING]


@dataclass
class HourlyCheckResult:
    """What check_hour returns, in one labelled box (result.rule_findings, result.diagnoses...)."""

    rule_findings: pd.DataFrame  # what the rules caught at the hour (RULE_FINDINGS_COLUMNS)
    diagnoses: pd.DataFrame  # what the forest flagged, diagnosed (DIAGNOSES_COLUMNS)
    new_hour_homes_with_gap_and_trust: pd.DataFrame  # the hour's home rows, for the memory (HOMES_MEMORY_COLUMNS)
    new_hour_phases_with_trust: pd.DataFrame  # the hour's phase rows, for the memory (PHASES_MEMORY_COLUMNS)
    updated_last_usuals: pd.DataFrame  # the last usuals with this hour's new medians written in


def check_hour(new_hour_homes, new_hour_phases, homes_memory, phases_memory, last_usuals, trained_model, explainer):
    """One new hour, start to finish (the steps are listed at the top of this file).

    new_hour_homes, new_hour_phases: the homes table's and the phases table's rows for the new hour.
    homes_memory, phases_memory: the rows of the 28 days before, with their gap and trust (the caller keeps them).
    last_usuals: the last usuals table, as the previous hour left it.
    trained_model: the trained model, as load_model returns it.
    explainer: SHAP's explainer for the trained model's forest (shap_reasons.make_explainer), made once per run.
    Returns an HourlyCheckResult.
    """
    # 1. The rules, with the memory (the stuck checks compare with the hours just before), and which rows they untrust.
    rule_findings = find_rule_findings(new_hour_homes, new_hour_phases, homes_memory, phases_memory)
    is_home_untrusted_by_rules = trust.is_home_untrusted_by_rules(new_hour_homes, rule_findings)
    is_phase_untrusted_by_rules = trust.is_phase_untrusted_by_rules(new_hour_phases, rule_findings)

    # 2. As in learning: each home's voltage gap with its neighbours (written into its row, so the memory keeps it),
    #    then the usuals and the five features (the forest table), and the last usuals updated.
    new_hour_homes_with_gap = new_hour_homes.copy()  # copy(): the caller's rows stay as they were
    new_hour_homes_with_gap["voltage_gap_with_neighbours"] = voltage_gap_with_neighbours(
        new_hour_homes, is_home_untrusted_by_rules
    )
    forest_table, updated_last_usuals = build_forest_table(
        new_hour_homes_with_gap,
        new_hour_phases,
        homes_memory,
        phases_memory,
        last_usuals,
        is_home_untrusted_by_rules,
        is_phase_untrusted_by_rules,
        trained_model.losses_fit,
    )

    # 2b. Sags and surges: each phase's transformer voltage against the two limits worked out from the learning year.
    #     It runs here because it needs the transformer's usual, which step 2 just computed. Its findings join the
    #     rules' findings, stacked only when there are some (stacking an empty table onto a full one turns pandas'
    #     timestamps into plain objects): with no sag or surge, the rules' findings stay exactly as they were.
    sag_limit_vs_usual_v, surge_limit_vs_usual_v = sag_and_surge_rules.sag_and_surge_limits_from_learning_year(
        trained_model.training_rows_with_scores
    )
    sag_and_surge_findings = sag_and_surge_rules.sag_and_surge_findings(
        forest_table, new_hour_homes, sag_limit_vs_usual_v, surge_limit_vs_usual_v
    )
    phases_with_a_sag_or_surge = list(sag_and_surge_findings["phase"])  # e.g. ["B"]; empty most hours
    rule_findings_with_sags_and_surges = rule_findings
    if not sag_and_surge_findings.empty:
        if rule_findings.empty:
            rule_findings_with_sags_and_surges = sag_and_surge_findings
        else:
            rule_findings_with_sags_and_surges = pd.concat([rule_findings, sag_and_surge_findings], ignore_index=True)

    # 3. The forest scores the rows it can score (not caught by a rule, measured, every feature filled in). A row
    #    scoring below T is flagged.
    is_scorable = trust.is_home_row_scorable(new_hour_homes, is_home_untrusted_by_rules, forest_table)
    scores = score_rows(trained_model.forest, forest_table[is_scorable])
    flagged_scores = scores[scores < trained_model.threshold]
    flagged_rows = forest_table.loc[flagged_scores.index]  # the flagged rows, by their row labels

    # 4. Each flagged row's two main reasons (SHAP), whether its home's voltage gap was normal last night (the meter
    #    drift line of the pattern table needs it), and its verdict (the pattern table).
    #    The night check gets last_usuals (the table before step 2), not updated_last_usuals. Step 2 wrote this hour's
    #    usuals into updated_last_usuals, over the old ones for the same hour of day. Example, at Wednesday 03:00: the
    #    night check needs the usual Tuesday 03:00 was compared with, and updated_last_usuals has already replaced it
    #    with Wednesday 03:00's.
    #    The verdicts also get the normal limit of the energy missing (2018: 1.04%): energy counts as missing only
    #    above it, since a phase is a little off even in honest hours.
    reasons = two_main_reasons(pushes_toward_strange(explainer, flagged_rows))
    normal_voltage_gap_with_neighbours_at_night_v = night_gap_check.normal_voltage_gap_with_neighbours_at_night(
        trained_model.training_rows_with_scores
    )
    is_home_voltage_gap_normal_last_night = night_gap_check.is_home_voltage_gap_normal_last_night(
        flagged_rows, homes_memory, last_usuals, normal_voltage_gap_with_neighbours_at_night_v
    )
    normal_phase_unexplained_energy_percent = normal_phase_unexplained_energy(trained_model.training_rows_with_scores)
    verdict_of_each_flagged_row = verdicts_from_reasons(
        flagged_rows, reasons, is_home_voltage_gap_normal_last_night, normal_phase_unexplained_energy_percent
    )

    # 5. One diagnosis per problem: one row per flagged home, but one row per phase for a verdict about a phase.
    diagnoses = one_diagnosis_per_problem(
        flagged_rows, flagged_scores, reasons, verdict_of_each_flagged_row, new_hour_homes
    )

    # 6. Missing energy: look for the suspected homes over the newest 24 hours (the memory's rows plus the new hour's).
    #    If nobody matches, the suspected homes stay empty. The verdict stays under_reporting either way: energy is
    #    missing on the phase whether or not a home's drop matches it.
    is_missing_energy = diagnoses["verdict"] == settings.VERDICT_UNDER_REPORTING
    if is_missing_energy.any():
        homes_rows = pd.concat([homes_memory[HOMES_TABLE_COLUMNS], new_hour_homes[HOMES_TABLE_COLUMNS]])
        phases_rows = pd.concat([phases_memory[PHASES_TABLE_COLUMNS], new_hour_phases[PHASES_TABLE_COLUMNS]])
        for row_label in diagnoses.index[is_missing_energy]:
            suspects = suspected_homes(
                diagnoses.loc[row_label, "phase"], homes_rows, phases_rows, updated_last_usuals, trained_model.losses_fit
            )
            if suspects:
                diagnoses.loc[row_label, "suspected_homes"] = ";".join(suspects)  # e.g. "H07;H12", closest first

    # 7. Whether each diagnosis raises an alarm, how unusual it is (against the training rows' scores), and its two
    #    confidences, looked up in practice's confidence table (empty until practice has filled it):
    #      verdict_confidence           how often its verdict was right in practice
    #      suspected_homes_confidence   only for an alarm with suspected homes: how often the thief was among them
    diagnoses["is_alarm"] = is_alarm(diagnoses["verdict"])
    diagnoses["percent_of_normal_rows_less_strange"] = percent_of_normal_rows_less_strange(
        diagnoses["score"], trained_model.training_rows_with_scores["score"]
    )
    diagnoses["verdict_confidence"] = confidence_of(diagnoses["verdict"], trained_model.confidence_table)
    # Each alarm's claim about its suspected homes: "suspected_homes" if it has some, nothing (None) if not. The table
    # has no row for None, so an alarm with no suspected homes gets no second confidence.
    has_suspected_homes = diagnoses["suspected_homes"].notna()  # notna: "is it filled in?"
    suspected_homes_claims = has_suspected_homes.map({True: settings.CLAIM_SUSPECTED_HOMES, False: None})
    diagnoses["suspected_homes_confidence"] = confidence_of(suspected_homes_claims, trained_model.confidence_table)

    # 8. Each row's trust state, by the live rule. Each home row's verdict: its flagged row's verdict, or empty
    #    (reindex: one value per home row, empty for the rows that weren't flagged).
    verdict_of_each_home_row = verdict_of_each_flagged_row.reindex(new_hour_homes.index)
    new_hour_homes_with_gap_and_trust = new_hour_homes_with_gap.copy()
    new_hour_homes_with_gap_and_trust["trust"] = trust.home_trust_states_live(
        new_hour_homes, is_home_untrusted_by_rules, forest_table, verdict_of_each_home_row, phases_with_a_sag_or_surge
    )
    new_hour_phases_with_trust = new_hour_phases.copy()
    new_hour_phases_with_trust["trust"] = trust.phase_trust_states_live(
        new_hour_phases, new_hour_homes, is_phase_untrusted_by_rules, forest_table, phases_with_a_sag_or_surge
    )

    return HourlyCheckResult(
        rule_findings=rule_findings_with_sags_and_surges,
        diagnoses=diagnoses[DIAGNOSES_COLUMNS],
        new_hour_homes_with_gap_and_trust=new_hour_homes_with_gap_and_trust[HOMES_MEMORY_COLUMNS],
        new_hour_phases_with_trust=new_hour_phases_with_trust[PHASES_MEMORY_COLUMNS],
        updated_last_usuals=updated_last_usuals,
    )


def one_diagnosis_per_problem(flagged_rows, flagged_scores, reasons, verdict_of_each_flagged_row, new_hour_homes):
    """The hour's diagnoses, before naming and scores: one row per flagged home row, except a verdict about a phase
    (missing energy), which gets one row for the phase, with no home.

    flagged_rows: the forest-table rows that scored below T. flagged_scores: their scores.
    reasons, verdict_of_each_flagged_row: their two main reasons and their verdicts (same row labels).
    new_hour_homes: the hour's home rows, which say each flagged row's phase.
    Returns a table with the row labels 0, 1, 2...
    """
    diagnoses = pd.DataFrame(
        {
            "timestamp": flagged_rows["timestamp"],
            "scope": settings.SCOPE_HOME,
            "phase": new_hour_homes.loc[flagged_rows.index, "phase"],
            "home_id": flagged_rows["home_id"],
            "verdict": verdict_of_each_flagged_row,
            "main_reason": reasons["main_reason"],
            "second_reason": reasons["second_reason"],
            "suspected_homes": None,  # filled in for missing energy, in check_hour's step 6
            "score": flagged_scores,
        },
        index=flagged_rows.index,
    )
    is_about_phase = diagnoses["verdict"].isin(PHASE_VERDICTS)
    home_diagnoses = diagnoses[~is_about_phase]  # "~" means "not"
    # For a phase: sort_values("score") puts the strangest row first, and drop_duplicates keeps only the first row of
    # each phase and verdict. That row becomes the phase's diagnosis, with no home.
    phase_diagnoses = diagnoses[is_about_phase].sort_values("score").drop_duplicates(["phase", "verdict"])
    phase_diagnoses = phase_diagnoses.assign(scope=settings.SCOPE_PHASE, home_id=None)
    return pd.concat([home_diagnoses, phase_diagnoses]).reset_index(drop=True)  # labels 0, 1, 2... again
