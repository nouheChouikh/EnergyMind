"""Matches the system's alarms with the problems of the answer key.

What it does:
  - all_alarms: every alarm of the replayed hours, in one table: every rule finding, and every diagnosis that raises
    an alarm (a real change in use, normal_real_change, is only logged), with found_by saying who found it.
  - match_alarms_with_problems: which alarms fall on which problem, and what that says about each problem and each
    alarm.

Why it exists: every number of the practice and final-test reports comes from here, and so does the confidence table
(each alarm's is_alarm_verdict_right is its verdict's yes or no, and is_thief_among_suspects its suspected homes').

Where the tables are declared: every column of evaluation's own tables (the problems, the alarms, and the columns the
matching adds to them) is in the section THE TABLES below, in one place. The detector's tables are declared in
detector/data_formats.py; these can't go there, because the detector must never know the answer key.

How match_alarms_with_problems works (each result column is computed by the function of the same name):

  for each PROBLEM:                                       for each ALARM:
     find_alarms_on_problem                                  find_problems_under_alarm
     ├─ is_problem_noticed        at least one?              ├─ is_alarm_false           none of them is a fault?
     ├─ is_problem_named_right    one names it right?        ├─ is_alarm_verdict_right   its verdict right on one?
     ├─ is_thief_found            one suspects the thief?    └─ is_thief_among_suspects  the thief among its suspects?
     ├─ hours_until_first_alarm   first alarm - first hour
     └─ verdicts_given_by_alarms  each verdict given, once

The rules, one small function each:
  does_alarm_fall_on_problem: its hour is between the problem's first and last hour (both included), and its place fits:
      a home problem (theft, stuck meter...)  -> that home, or an alarm about its phase (scope phase or transformer)
      a phase problem (sag, phase outage...)  -> that phase, or any home on it
      a street problem                        -> anything
  does_alarm_name_problem_right: its verdict is the problem's expected verdict. For a theft that's under_reporting
      ("energy is missing on the phase"), whoever it suspects. For a held-out problem, any verdict.
  does_name_one_of: its suspected homes include one of these homes (for a theft: its thief).
  is_problem_named_right: one of its alarms names it right. Two exceptions: a real change in use (normal_real_change:
      a holiday absence, a new air conditioner) is named right when no alarm falls on it, and a held-out problem
      (ANY_ALERT_VERDICT) when any alarm does.

Example: a theft at H073 (phase B), from 10 March 14:00 to 12 March 08:00, and four alarms.
  alarm                                                         false?  verdict right?  thief among suspects?
  10 March 20:00, phase B, under_reporting, no suspected homes  no      yes             empty (it suspects nobody)
  11 March 03:00, phase B, under_reporting, suspects H073;H021  no      yes             yes
  13 March 10:00, H073, unknown (after the theft's last hour)   yes     no              empty
  11 March 03:00, H021 on phase A, meter_voltage_drift          yes     no              empty
  The theft: noticed, named right, thief found, first alarm after 6 hours.

Choices:
  - Only evaluation reads the answer key: the detector never sees it. This file only receives its rows.
  - An alarm on a real change in use is false: a real change is not a fault (its is_fault is False).
  - Generous on purpose: an alarm about a phase falls on every home problem of that phase, whatever it says. A wrong
    voltage_sag_upstream on phase B during a theft on phase B is not counted false, but its verdict is counted not
    right, so the confidence table stays strict.
  - An alarm with suspected homes makes two claims, judged apart: its verdict, "energy is missing on this phase"
    (right on a theft, whoever it suspects), and "the thief is among these homes" (is_thief_among_suspects). A wrong
    suspect never makes the verdict wrong, and a right verdict never hides a wrong suspect.
  - An alarm can fall on more than one problem: two problems can happen at the same hour in the same place (a theft at
    H073 and a meter drift at H008, both on phase B: an alarm about phase B falls on both). So every function that
    judges an alarm looks through each problem under it.
"""

import pandas as pd  # tables

from detector import settings  # the verdict and scope names


# =============================================================================
# THE TABLES: every column of evaluation's own tables, in one place
# =============================================================================
# The problems table: the answer key's rows for one period (read_answer_key keeps exactly these columns).
# Each column's example is practice problem E002, a theft.
PROBLEMS_COLUMNS = [
    "event_id",          # the problem's name                                                E002
    "type",              # what the problem is                                               theft
    "level",             # how big it is                                                     obvious
    "is_fault",          # True for a fault; False for a real change in use (a holiday...)   True
    "expected_verdict",  # the verdict a right alarm gives                                   under_reporting
    "scope",             # home, phase or street                                             home
    "phase",             # its phase; WHOLE_STREET for a street problem                      B
    "affected_homes",    # the homes it touches, separated by ";"                            H073
    "start",             # its first hour (a date)                                           2019-01-05 00:00
    "end",               # its last hour, included (a date)                                  2019-01-18 23:00
]
WHOLE_STREET = "ABC"  # the phase column's value for a problem on the whole street
# The expected verdict of a held-out problem (no rule or pattern was written for it): any alarm on it counts.
ANY_ALERT_VERDICT = "any_alert_on_this_meter_before_it_ends"

# The alarms table: one row per alarm and hour (all_alarms makes it from the rule findings and the diagnoses).
ALARMS_COLUMNS = [
    "timestamp",        # its hour
    "found_by",         # who found it: FOUND_BY_RULES or FOUND_BY_FOREST
    "scope",            # what it is about: home, phase, transformer or street
    "phase",            # its phase (empty for the street)
    "home_id",          # its home (empty unless its scope is home)
    "verdict",          # what it says, e.g. under_reporting
    "suspected_homes",  # for under_reporting: the suspected homes, closest first, separated by ";" (empty if none)
]
FOUND_BY_RULES = "rules"    # the rules (fixed checks) found it
FOUND_BY_FOREST = "forest"  # the forest (the machine learning) found it

# The columns match_alarms_with_problems adds to each problem; each is computed by the function of the same name.
PROBLEM_RESULT_COLUMNS = [
    "is_problem_noticed",        # at least one alarm fell on it, whatever it said
    "is_problem_named_right",    # one of its alarms gave the expected verdict (a real change in use: no alarm)
    "is_thief_found",            # a theft: one of its alarms had the thief among its suspected homes (empty if
                                 # it isn't a theft)
    "hours_until_first_alarm",   # from its first hour to its first alarm (empty if no alarm fell on it)
    "verdicts_given_by_alarms",  # the verdicts of the alarms on it, each once, a to z, separated by ";"
]
# The columns it adds to each alarm; each is computed by the function of the same name.
ALARM_RESULT_COLUMNS = [
    "is_alarm_false",           # it fell on no fault
    "is_alarm_verdict_right",   # its verdict is right on one of the problems it fell on
    "is_thief_among_suspects",  # the thief of a theft it fell on is among its suspected homes (empty if it has none)
]


# =============================================================================
# EVERY ALARM
# =============================================================================
def all_alarms(rule_findings, diagnoses):
    """Every alarm, in one table (ALARMS_COLUMNS): every rule finding, and every diagnosis that raises an alarm.

    rule_findings, diagnoses: the two tables the replay returns (RULE_FINDINGS_COLUMNS, DIAGNOSES_COLUMNS).
    """
    # 1. Every rule finding is an alarm. The rules never name suspects, so that column stays empty.
    alarms_from_rules = rule_findings.copy()
    alarms_from_rules["found_by"] = FOUND_BY_RULES
    alarms_from_rules["suspected_homes"] = None

    # 2. A diagnosis is an alarm only if it raises one (a real change in use is only logged).
    #    "== True" gives a True or False for every row, even in an empty table, whose columns have no type.
    alarms_from_forest = diagnoses[diagnoses["is_alarm"] == True].copy()
    alarms_from_forest["found_by"] = FOUND_BY_FOREST

    # 3. Both, stacked: the rules' alarms first, then the forest's. An empty table is left out, because stacking an
    #    empty table onto a full one turns the timestamp column from dates into plain objects (checked with pandas
    #    3.0), and the matching compares dates.
    tables_to_stack = []
    if not alarms_from_rules.empty:
        tables_to_stack.append(alarms_from_rules[ALARMS_COLUMNS])
    if not alarms_from_forest.empty:
        tables_to_stack.append(alarms_from_forest[ALARMS_COLUMNS])
    if not tables_to_stack:
        return pd.DataFrame(columns=ALARMS_COLUMNS)  # no alarm at all
    return pd.concat(tables_to_stack, ignore_index=True)


# =============================================================================
# MATCHING (the schema at the top of this file)
# =============================================================================
def match_alarms_with_problems(alarms, problems):
    """Which alarms fall on which problem, and what that says about each problem and each alarm.

    alarms: as all_alarms returns them (ALARMS_COLUMNS).
    problems: as read_answer_key returns them (PROBLEMS_COLUMNS).
    Returns (problems_with_results, alarms_with_results): copies of the two tables, with PROBLEM_RESULT_COLUMNS and
    ALARM_RESULT_COLUMNS added.
    """
    # to_dict("records"): a list with one dictionary per row, so each alarm is read as alarm["verdict"], and so on.
    alarm_rows = alarms.to_dict("records")
    problem_rows = problems.to_dict("records")

    # 1. For each problem: the alarms that fall on it, and what they say about it (one dictionary per problem).
    results_of_each_problem = []
    for problem in problem_rows:
        alarms_on_problem = find_alarms_on_problem(problem, alarm_rows)
        results_of_each_problem.append({
            "is_problem_noticed": is_problem_noticed(alarms_on_problem),
            "is_problem_named_right": is_problem_named_right(alarms_on_problem, problem),
            "is_thief_found": is_thief_found(alarms_on_problem, problem),
            "hours_until_first_alarm": hours_until_first_alarm(alarms_on_problem, problem),
            "verdicts_given_by_alarms": verdicts_given_by_alarms(alarms_on_problem),
        })

    # 2. For each alarm: the problems it falls on, and what that says about it (one dictionary per alarm).
    results_of_each_alarm = []
    for alarm in alarm_rows:
        problems_under_alarm = find_problems_under_alarm(alarm, problem_rows)
        results_of_each_alarm.append({
            "is_alarm_false": is_alarm_false(problems_under_alarm),
            "is_alarm_verdict_right": is_alarm_verdict_right(alarm, problems_under_alarm),
            "is_thief_among_suspects": is_thief_among_suspects(alarm, problems_under_alarm),
        })

    # 3. The results, as new columns of copies of the two tables.
    problems_with_results = with_new_columns(problems, results_of_each_problem, PROBLEM_RESULT_COLUMNS)
    alarms_with_results = with_new_columns(alarms, results_of_each_alarm, ALARM_RESULT_COLUMNS)
    return problems_with_results, alarms_with_results


def with_new_columns(table, results_of_each_row, new_columns):
    """A copy of the table with the new columns, filled from one dictionary of results per row, in the same order.

    The values go in by position (the first results to the first row, and so on), so gaps in the table's row numbers
    (after keeping only the practice months, say) can't shift them.
    """
    results = pd.DataFrame(results_of_each_row, columns=new_columns)
    table_with_new_columns = table.copy()
    for column in new_columns:
        table_with_new_columns[column] = results[column].to_numpy()  # to_numpy(): the bare values, no row numbers
    return table_with_new_columns


# =============================================================================
# WHAT THE MATCHING SAYS: the lists of matches, then one function per result column, of the same name
# =============================================================================
def find_alarms_on_problem(problem, alarm_rows):
    """The alarms that fall on the problem, as a list (each checked with does_alarm_fall_on_problem)."""
    alarms_on_problem = []
    for alarm in alarm_rows:
        if does_alarm_fall_on_problem(alarm, problem):
            alarms_on_problem.append(alarm)
    return alarms_on_problem


def find_problems_under_alarm(alarm, problem_rows):
    """The problems the alarm falls on, as a list (each checked with does_alarm_fall_on_problem)."""
    problems_under_alarm = []
    for problem in problem_rows:
        if does_alarm_fall_on_problem(alarm, problem):
            problems_under_alarm.append(problem)
    return problems_under_alarm


def is_problem_noticed(alarms_on_problem):
    """Yes if at least one alarm fell on the problem, whatever it said."""
    return len(alarms_on_problem) > 0


def is_problem_named_right(alarms_on_problem, problem):
    """Yes if one of the alarms on the problem names it right. Two exceptions: a real change in use is named right
    when no alarm fell on it, and a held-out problem when any did."""
    if problem["expected_verdict"] == settings.VERDICT_REAL_CHANGE:
        return len(alarms_on_problem) == 0  # the right answer is no alarm at all
    if problem["expected_verdict"] == ANY_ALERT_VERDICT:
        return len(alarms_on_problem) > 0  # any alarm counts
    for alarm in alarms_on_problem:
        if does_alarm_name_problem_right(alarm, problem):
            return True
    return False


def is_thief_found(alarms_on_problem, problem):
    """Was the theft's thief among the suspected homes of at least one of the alarms on it?

    Called by: match_alarms_with_problems, once per problem of the answer key.
    Why: is_problem_named_right only says that energy was found missing (under_reporting fell on the theft). An alarm
        can say that and still suspect only innocent homes. This answers the second question, apart: was the thief
        itself ever suspected?
    Takes:
        alarms_on_problem: the alarms that fell on the problem (find_alarms_on_problem).
        problem: one row of the answer key.
    Returns: for a theft, True if one of the alarms had the thief among its suspected homes, False if none did (also
        when no alarm suspected anybody). None (empty) for a problem that isn't a theft: it has no thief to find.
    Where it goes: the problem's is_thief_found column, which the practice report counts for each theft level.

    Example: the theft at H073, with two alarms on it: one suspecting nobody, one suspecting "H073;H021" -> True.
    """
    if problem["expected_verdict"] != settings.VERDICT_UNDER_REPORTING:
        return None  # not a theft: no thief to find
    thieves = problem["affected_homes"].split(";")  # "H073" -> ["H073"]
    for alarm in alarms_on_problem:
        if does_name_one_of(alarm["suspected_homes"], thieves):
            return True
    return False


def hours_until_first_alarm(alarms_on_problem, problem):
    """Hours from the problem's first hour to the first alarm on it; empty (nan) if no alarm fell on it."""
    if len(alarms_on_problem) == 0:
        return float("nan")
    first_alarm_hour = alarms_on_problem[0]["timestamp"]
    for alarm in alarms_on_problem:
        if alarm["timestamp"] < first_alarm_hour:  # an earlier alarm
            first_alarm_hour = alarm["timestamp"]
    return (first_alarm_hour - problem["start"]) / pd.Timedelta(hours=1)  # a time difference, in hours


def verdicts_given_by_alarms(alarms_on_problem):
    """The verdicts of the alarms on the problem, each once, a to z, separated by ";"
    (e.g. "meter_voltage_drift;under_reporting"); empty text if no alarm fell on it."""
    verdicts = []
    for alarm in alarms_on_problem:
        if alarm["verdict"] not in verdicts:  # each verdict once
            verdicts.append(alarm["verdict"])
    verdicts.sort()  # a to z
    return ";".join(verdicts)


def is_alarm_false(problems_under_alarm):
    """Yes if the alarm fell on no fault: on no problem at all, or only on real changes in use."""
    for problem in problems_under_alarm:
        if problem["is_fault"]:
            return False
    return True


def is_alarm_verdict_right(alarm, problems_under_alarm):
    """Yes if the alarm's verdict is right on at least one of the problems it falls on. On a theft, under_reporting
    is right whoever it suspects (its suspected homes are judged apart, by is_thief_among_suspects)."""
    for problem in problems_under_alarm:
        if does_alarm_name_problem_right(alarm, problem):
            return True
    return False


def is_thief_among_suspects(alarm, problems_under_alarm):
    """Is the thief among the alarm's suspected homes?

    Called by: match_alarms_with_problems, once per alarm.
    Why: an alarm with suspected homes makes two claims: its verdict, "energy is missing on this phase" (judged by
        is_alarm_verdict_right), and "the thief is among these homes". This judges the second one apart, so a wrong
        suspect never makes the verdict wrong, and a right verdict never hides a wrong suspect.
    Takes:
        alarm: one alarm (a row of ALARMS_COLUMNS).
        problems_under_alarm: the problems it fell on (find_problems_under_alarm): none, one, or more. More when two
            problems happen at the same hour in the same place: a theft at H073 and a meter drift at H008, both on
            phase B, and an alarm about phase B falls on both. So it looks through each one to find the theft.
    Returns: None (empty) when the alarm has no suspected homes: it made no such claim. Otherwise True if one of the
        problems under it is a theft whose thief is among its suspected homes, and False if not: only innocent homes
        suspected, or no theft under the alarm at all (then there was no thief to suspect).
    Where it goes: the alarm's is_thief_among_suspects column. Practice turns it into the confidence table's
        suspected_homes row (incidents/confidence.py), and the practice report counts it.

    Example: during the theft at H073, an alarm suspecting "H073;H021" -> True; one suspecting "H021" -> False; one
        with no suspected homes -> None.
    """
    if not isinstance(alarm["suspected_homes"], str):  # empty (None or nan): no suspected homes, no claim to judge
        return None
    for problem in problems_under_alarm:  # each problem under the alarm: more than one if problems overlap (see Takes)
        is_a_theft = problem["expected_verdict"] == settings.VERDICT_UNDER_REPORTING
        thieves = problem["affected_homes"].split(";")  # "H073" -> ["H073"]
        if is_a_theft and does_name_one_of(alarm["suspected_homes"], thieves):
            return True
    return False


# =============================================================================
# THE RULES: one question about one alarm and one problem each
# =============================================================================
def does_alarm_fall_on_problem(alarm, problem):
    """Yes if the alarm falls on the problem: its hour is inside the problem's hours, and its place fits."""
    # 1. Its hour: between the problem's first and last hour, both included.
    if not (problem["start"] <= alarm["timestamp"] <= problem["end"]):
        return False

    # 2. Its place.
    if problem["scope"] == settings.SCOPE_STREET:
        return True  # a street problem: any alarm fits
    if problem["scope"] == settings.SCOPE_PHASE:
        return alarm["phase"] in phases_of_problem(problem)  # a phase problem: that phase, or any home on it
    # A home problem: that home, or an alarm about its phase (the phase itself, or its transformer).
    is_on_its_home = alarm["home_id"] in problem["affected_homes"].split(";")  # "H001;H002" -> ["H001", "H002"]
    is_about_a_phase = alarm["scope"] in [settings.SCOPE_PHASE, settings.SCOPE_TRANSFORMER]
    is_about_its_phase = is_about_a_phase and alarm["phase"] in phases_of_problem(problem)
    return is_on_its_home or is_about_its_phase


def phases_of_problem(problem):
    """The phases a problem is on, as a list: ["A", "B", "C"] for the whole street, else its one phase, e.g. ["B"]."""
    if problem["phase"] == WHOLE_STREET:
        return ["A", "B", "C"]
    return [problem["phase"]]


def does_alarm_name_problem_right(alarm, problem):
    """Yes if the alarm's verdict is the problem's expected verdict. For a theft that's under_reporting ("energy is
    missing on the phase"), whoever it suspects: the suspected homes are judged apart (is_thief_among_suspects,
    is_thief_found). For a held-out problem, any alarm on it: its expected verdict (ANY_ALERT_VERDICT) is no verdict
    an alarm can give, so comparing the two would make every alarm on it wrong."""
    if problem["expected_verdict"] == ANY_ALERT_VERDICT:
        return True  # a held-out problem: any alarm on it names it right
    return alarm["verdict"] == problem["expected_verdict"]


def does_name_one_of(suspected_homes, homes):
    """Yes if suspected_homes (text such as "H073;H021", or empty) names at least one of these homes."""
    if not isinstance(suspected_homes, str):  # empty (None or nan): nobody was named
        return False
    for home in homes:
        if home in suspected_homes.split(";"):
            return True
    return False
