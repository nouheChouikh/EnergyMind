"""The numbers that say how right the detector is: counts of what the matching decided.

What it does (the matching decides yes or no for each problem and each alarm; these functions only count):
  - results_per_problem_type: for each problem type and level (the answer key's words for what the problem is and how
    big), how many problems, how many were noticed, how many named right, and the median hours until the first alarm;
  - results_per_alarm_verdict: for each verdict the alarms gave (and who found them: the rules or the forest), how many
    alarms, how many false, and how many with the verdict right;
  - false_alarms_per_day: the false alarms ÷ the days judged, on the street.

Why it exists: practice and the final test write these numbers into their reports, and practice uses them to judge
whether a change makes the system better.

Example (made-up): 3 obvious thefts. Theft 1 noticed after 2 hours, its thief named; theft 2 noticed after 6 hours,
nobody named; theft 3 never noticed. results_per_problem_type gives:
    type   level    number_of_problems  number_noticed  number_named_right  median_hours_until_first_alarm
    theft  obvious  3                   2               1                   4.0
  (4.0: the middle of 2 and 6 hours. Theft 3 had no alarm, so it has no hours to count.)

Choices:
  - Alarms are counted one per hour: without incidents, a false alarm that lasts 5 hours counts 5 times.
  - False alarms are counted per day on the street: there is one street (75 homes). Comparing streets of different
    sizes would need them per home and per day instead.
  - Where the plan's other measures are found:
      - false theft suspicions: results_per_alarm_verdict's under_reporting row (its alarms minus its right ones);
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


def false_alarms_per_day(alarms_with_results, number_of_days):
    """How many false alarms a day, on the street: the false alarms ÷ the days judged.

    alarms_with_results: the alarms table match_alarms_with_problems returns.
    number_of_days: how many days were judged (practice: the 184 days of the odd months).
    """
    number_of_false_alarms = alarms_with_results["is_alarm_false"].sum()  # each yes counts 1
    return number_of_false_alarms / number_of_days
