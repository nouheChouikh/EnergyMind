"""Findings: every definition rule at the new hour, in a fixed order, as one table (plan step 2).

What it does: runs the street rules, then the home rules, and writes one row per finding for the new hour:
  1. transformer problems: one row per broken phase;
  2. outages: one street row if all 3 phases are out, otherwise one row per phase that's out;
  3. all meters missing: one street row;
  4. missing, impossible, stuck: one row per home, for the homes no street finding covers.

Why it exists: each rule answers yes or no on its own. The rest of the system needs one ordered answer per hour,
where one problem gives one finding (a street-wide outage is one row, not 75 home rows).

Choices:
  - Street findings come first and cover their homes for that hour: the homes on a phase that's out, and every
    home during "all meters missing" (readings that slip through a failing collection system can't be trusted).
    A covered home gets no row of its own.
  - A transformer problem covers no home: the homes' own readings are fine.
  - Each home gets at most one verdict: missing, then impossible, then stuck. A meter stuck on an impossible
    value is reported as impossible, the stronger statement.
  - The rules are called through their files (street_rules.is_phase_out, home_rules.is_home_missing...), so each
    answer can keep the rule's full name, and the reader sees which file each rule lives in.
  - Built for live use: it judges the new hour only, from the new hour and the memory.
"""

import numpy as np  # np.select: the first verdict that fires, for each home
import pandas as pd  # tables

from detector import settings  # the verdict and scope names
from detector.data_formats import RULE_FINDINGS_COLUMNS  # the findings table's columns
from detector.rules import home_rules  # is_home_missing, is_home_impossible, is_home_stuck
from detector.rules import street_rules  # is_transformer_broken, is_phase_out, are_all_homes_missing


# =============================================================================
# ONE ROW
# =============================================================================
def finding(hour, scope, verdict, phase=None, home_id=None):
    """One row of the findings table. phase and home_id stay empty when the finding doesn't concern one."""
    return {"timestamp": hour, "scope": scope, "phase": phase, "home_id": home_id, "verdict": verdict}


# =============================================================================
# ALL THE RULES, IN ORDER
# =============================================================================
def find_rule_findings(new_hour_homes, new_hour_phases, homes_memory, phases_memory):
    """Every rule finding at the new hour, one row each.

    new_hour_homes: the homes table's rows for the hour being checked (one row per home).
    new_hour_phases: the phases table's rows for that hour (one row per phase).
    homes_memory, phases_memory: the two tables' rows for earlier hours, as kept by the operator app.
    Returns a table with the columns of RULE_FINDINGS_COLUMNS, one row per finding (empty if no rule fires).
    """
    hour = new_hour_homes["timestamp"].iloc[0]  # the hour being checked
    findings = []  # one row (a dictionary) per finding, turned into a table at the end

    # ----------------------------------------------------------------------------- 1. transformer problems
    # One row per phase where the transformer's own meter is wrong. The homes' readings are fine: no home is covered.
    is_transformer_broken = street_rules.is_transformer_broken(new_hour_homes, new_hour_phases, phases_memory)
    for phase in new_hour_phases.loc[is_transformer_broken, "phase"]:
        findings.append(finding(hour, settings.SCOPE_TRANSFORMER, settings.VERDICT_TRANSFORMER_METER, phase=phase))

    # ----------------------------------------------------------------------------- 2. outages
    # All 3 phases out: one row for the whole street. Otherwise: one row per phase that's out.
    is_phase_out = street_rules.is_phase_out(new_hour_homes, new_hour_phases)
    phases_out = list(new_hour_phases.loc[is_phase_out, "phase"])
    if len(phases_out) == len(settings.PHASES):
        findings.append(finding(hour, settings.SCOPE_STREET, settings.VERDICT_OUTAGE_STREET))
    else:
        for phase in phases_out:
            findings.append(finding(hour, settings.SCOPE_PHASE, settings.VERDICT_OUTAGE_PHASE, phase=phase))

    # ----------------------------------------------------------------------------- 3. all meters missing
    # One row for the whole street: the data link failed.
    are_all_homes_missing = street_rules.are_all_homes_missing(new_hour_homes, new_hour_phases)
    if are_all_homes_missing:
        findings.append(finding(hour, settings.SCOPE_STREET, settings.VERDICT_MISSING_ALL))

    # ----------------------------------------------------------------------------- 4. home findings
    # Which homes a street finding covers: every home during a data link failure; otherwise the homes on a phase
    # that's out. A covered home gets no row of its own.
    if are_all_homes_missing:
        is_covered = pd.Series(True, index=new_hour_homes.index)
    else:
        is_covered = new_hour_homes["phase"].isin(phases_out)

    # Each home's verdict: the first home rule that fires, in this order (missing, impossible, stuck);
    # "" when none fires.
    verdicts = np.select(
        [
            home_rules.is_home_missing(new_hour_homes),
            home_rules.is_home_impossible(new_hour_homes),
            home_rules.is_home_stuck(new_hour_homes, homes_memory),
        ],
        [settings.VERDICT_MISSING_ONE, settings.VERDICT_IMPOSSIBLE, settings.VERDICT_STUCK],
        default="",
    )
    home_verdicts = pd.Series(verdicts, index=new_hour_homes.index)

    # One row per home that has a verdict and isn't covered.
    is_reported = (home_verdicts != "") & ~is_covered
    reported_homes = new_hour_homes[is_reported]
    for home_id, phase, verdict in zip(reported_homes["home_id"], reported_homes["phase"], home_verdicts[is_reported]):
        findings.append(finding(hour, settings.SCOPE_HOME, verdict, phase=phase, home_id=home_id))

    return pd.DataFrame(findings, columns=RULE_FINDINGS_COLUMNS)
