"""The numbers that say how right the detector is: counts of what the matching decided.

What it does (the matching decides yes or no for each problem and each alarm; these functions only count):
  - results_per_problem_type: for each problem type and level (the answer key's words for what the problem is and how
    big), how many problems, how many were noticed, how many named right, and the median hours until the first alarm;
  - thieves_found_per_theft_level: for each theft level, how many thefts (the answer key's), and in how many the thief
    was found (among the suspected homes of at least one alarm);
  - results_per_alarm_verdict: for each verdict the alarms gave (and who found them: the rules or the forest), how many
    alarms, how many false, and how many with the verdict right;
  - results_of_alarms_with_suspected_homes: how many alarms had suspected homes, in how many the thief was among them,
    and in how many only innocent homes were;
  - false_alarms_per_day: the false alarms ÷ the days judged, on the street.

Why it exists: practice and the final test write these numbers into their reports, and practice uses them to judge
whether a change makes the system better.

Example (made-up): 3 obvious thefts. Theft 1 noticed after 2 hours, by under_reporting (named right); theft 2 noticed
after 6 hours, by unknown alarms only (not named right); theft 3 never noticed. results_per_problem_type gives:
    type   level    number_of_problems  number_noticed  number_named_right  median_hours_until_first_alarm
    theft  obvious  3                   2               1                   4.0
  (4.0: the middle of 2 and 6 hours. Theft 3 had no alarm, so it has no hours to count.)

Choices:
  - Alarms are counted one per hour: without incidents, a false alarm that lasts 5 hours counts 5 times.
  - False alarms are counted per day on the street: there is one street (75 homes). Comparing streets of different
    sizes would need them per home and per day instead.
  - The thieves found and the alarms with suspected homes have functions of their own, not new columns in the two
    tables above: older notebooks call those two on tables saved before the matching judged the suspected homes.
  - Where the plan's other measures are found:
      - false theft suspicions, two numbers: energy said missing when it wasn't (results_per_alarm_verdict's
        under_reporting row: its alarms minus its right ones), and only innocent homes suspected
        (results_of_alarms_with_suspected_homes' number_only_innocent_homes);
      - grid events mistaken for home problems: the verdicts given to each sag and surge (the report's table of every
        problem);
      - held-out problems noticed (final test only): results_per_problem_type's row for their type.
"""


def results_per_problem_type(problems_with_results):
    """One row per problem type and level: how many problems, how many noticed, how many named right, and the median
    hours until the first alarm (of the problems noticed; empty if none was).

    problems_with_results: the problems table match_alarms_with_problems returns (PROBLEMS_COLUMNS and
        PROBLEM_RESULT_COLUMNS, in answer_matching.py).
    """
    # groupby: one group per (type, level); dropna=False keeps a problem whose level is empty, instead of dropping it.
    # agg: one new column per count, written as  new_column=(the column it is computed from, how):
    #   "size": how many rows (any column gives the same count); "sum": how many yes (a yes counts 1, a no 0);
    #   "median": the middle value, empty values (problems never noticed) left out.
    results = problems_with_results.groupby(["type", "level"], dropna=False).agg(
        number_of_problems=("is_problem_noticed", "size"),
        number_noticed=("is_problem_noticed", "sum"),
        number_named_right=("is_problem_named_right", "sum"),
        median_hours_until_first_alarm=("hours_until_first_alarm", "median"),
    )
    return results.reset_index()  # type and level back as ordinary columns


def thieves_found_per_theft_level(problems_with_results):
    """For each theft level: how many thefts, and in how many the thief was found.

    Called by: the report (report_writing.py), once per practice or final-test run.
    Why: a theft can be named right (an under_reporting alarm fell on it: energy found missing) while every alarm on
        it suspected only innocent homes. This counts, apart, the thefts whose thief was among the suspected homes.
    Takes: problems_with_results: the problems table match_alarms_with_problems returns (PROBLEMS_COLUMNS and
        PROBLEM_RESULT_COLUMNS, in answer_matching.py). Its thefts are the rows whose is_thief_found is filled in:
        every real theft of the answer key, noticed or not; the other problems have it empty.
    Returns: a table with one row per theft level, a to z: level, number_of_thefts, number_thief_found. A theft no
        alarm fell on still counts, as a theft whose thief wasn't found.
    Where it goes: section 1 of the report, under the problems per type and level.

    Example: 3 obvious thefts, the thief found in 2 of them, and 1 subtle theft, never noticed:
        level    number_of_thefts  number_thief_found
        obvious  3                 2
        subtle   1                 0
    """
    is_a_theft = problems_with_results["is_thief_found"].notna()  # notna: "is it filled in?" (only for thefts)
    thefts = problems_with_results[is_a_theft].copy()  # copy(): the caller's table stays as it was
    thefts["is_thief_found"] = thefts["is_thief_found"].astype(bool)  # yes/no, so they add up as 1 and 0
    # The same groupby and agg as above, with one group per level.
    results = thefts.groupby("level", dropna=False).agg(
        number_of_thefts=("is_thief_found", "size"),
        number_thief_found=("is_thief_found", "sum"),
    )
    return results.reset_index()  # level back as an ordinary column


def results_per_alarm_verdict(alarms_with_results):
    """One row per verdict the alarms gave, and who found them (the rules or the forest): how many alarms, how many
    false, and how many with the verdict right.

    alarms_with_results: the alarms table match_alarms_with_problems returns (ALARMS_COLUMNS and ALARM_RESULT_COLUMNS,
        in answer_matching.py).
    """
    # The same groupby and agg as above: one group per (found_by, verdict), counted the same way.
    results = alarms_with_results.groupby(["found_by", "verdict"]).agg(
        number_of_alarms=("is_alarm_false", "size"),
        number_false=("is_alarm_false", "sum"),
        number_verdict_right=("is_alarm_verdict_right", "sum"),
    )
    return results.reset_index()


def results_of_alarms_with_suspected_homes(alarms_with_results):
    """How many alarms had suspected homes, in how many of them the thief was among them, and in how many only
    innocent homes were.

    Called by: the report (report_writing.py), once per practice or final-test run.
    Why: an alarm with suspected homes makes a second claim, "the thief is among these homes", judged apart from its
        verdict (answer_matching.is_thief_among_suspects). These counts say how often that claim was right, and how
        often only innocent homes were suspected.
    Takes: alarms_with_results: the alarms table match_alarms_with_problems returns (ALARMS_COLUMNS and
        ALARM_RESULT_COLUMNS, in answer_matching.py).
    Returns: a dictionary of three counts:
        number_of_alarms              the alarms with suspected homes (an alarm with none has no answer: not counted)
        number_thief_among_suspects   those with the thief among their suspected homes
        number_only_innocent_homes    the others: only innocent homes suspected (also when no theft was under the
                                      alarm: then every home it suspected was innocent)
    Where it goes: section 2 of the report, under the alarms per verdict.

    Example: the answers yes, yes, no, empty, empty -> 3 alarms with suspected homes; the thief among them in 2; only
        innocent homes in 1.
    """
    answers = alarms_with_results["is_thief_among_suspects"]
    has_suspected_homes = answers.notna()  # empty for an alarm with no suspected homes
    number_of_alarms = int(has_suspected_homes.sum())  # each yes counts 1
    number_thief_among_suspects = int(answers[has_suspected_homes].astype(bool).sum())
    return {
        "number_of_alarms": number_of_alarms,
        "number_thief_among_suspects": number_thief_among_suspects,
        "number_only_innocent_homes": number_of_alarms - number_thief_among_suspects,
    }


def false_alarms_per_day(alarms_with_results, number_of_days):
    """How many false alarms a day, on the street: the false alarms ÷ the days judged.

    alarms_with_results: the alarms table match_alarms_with_problems returns.
    number_of_days: how many days were judged (practice: the 184 days of the odd months).
    """
    number_of_false_alarms = alarms_with_results["is_alarm_false"].sum()  # each yes counts 1
    return number_of_false_alarms / number_of_days
