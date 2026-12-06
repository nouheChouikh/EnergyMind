"""Writes the report of one practice or final-test run: a text report anyone can read, and the two tables behind it.

What it does:
  - write_report: writes into the results folder
      <run_name>_report.txt       the glossary first, then the settings, the numbers, and every problem;
      problems_with_results.csv   every problem, with what the matching says about it;
      alarms_with_results.csv     every alarm, with what the matching says about it.

Why it exists: the report is what we show to justify the system, and the two tables let anyone check any number in it.

Choices:
  - The glossary comes first: every word of the report is explained before the numbers use it.
  - Plain text, so it opens anywhere.
  - The measures are called through their file (measures.results_per_problem_type(...)), so each result is stored
    under the exact name of the function that gives it.
"""

from detector import settings  # the naming's settings, written into the report; the scope names
from shared import measures  # the counts, called as measures.<function>(...)
from shared.answer_matching import PROBLEM_RESULT_COLUMNS  # the matching's columns, shown for every problem

GLOSSARY = """WORDS USED IN THIS REPORT
  problem                  one problem of the answer key (a theft, a stuck meter, a sag...), from its first to its
                           last hour.
  level                    how big a problem is, in the answer key's words (obvious, medium, subtle; spike or
                           negative for an impossible value).
  alarm                    one rule finding, or one forest diagnosis that raises an alarm, at one hour. Without
                           incidents, a problem seen for 10 hours gives 10 alarms. A real change in use
                           (normal_real_change) is only logged: it is not an alarm.
  found_by                 who raised the alarm: the rules (fixed checks) or the forest (the machine learning).
  noticed                  at least one alarm fell on the problem: its hour is inside the problem's hours and its
                           place fits (the problem's home or phase), whatever the alarm said.
  named right              one of the problem's alarms gave the expected verdict (for a theft: under_reporting,
                           whoever it suspects). A real change in use (a holiday absence, a new air conditioner) is
                           named right when NO alarm fell on it; a held-out problem when any did.
  suspected homes          for an under_reporting alarm: the homes whose drop below their usual matches the energy
                           missing on the phase, closest first; empty when no home's drop matches.
  thief found              for a theft: at least one alarm on it had the thief among its suspected homes. A theft no
                           alarm fell on counts as not found.
  false alarm              an alarm that fell on no fault (an alarm on a real change in use is false). Generous on
                           purpose: an alarm about a phase falls on every home problem of that phase, whatever it
                           says.
  verdict right            the alarm's verdict is right on a problem it fell on (on a theft, under_reporting is right
                           whoever it suspects). Each verdict's share of right alarms becomes its confidence.
  thief among suspects     for an alarm with suspected homes: the thief is one of them (no when there was no theft
                           under the alarm). How often that holds becomes the suspected homes' confidence.
  hours until first alarm  from the problem's first hour to its first alarm.
"""


def write_report(results_folder, run_name, months_judged, problems_with_results, alarms_with_results, number_of_days,
                 threshold):
    """Writes the report and its two tables into results_folder (made if missing), and returns the report's path.

    results_folder: where to write (paths.PRACTICE_RESULTS_FOLDER, or paths.FINAL_TEST_RESULTS_FOLDER).
    run_name: "practice" or "final_test": the report is named <run_name>_report.txt.
    months_judged: which months were judged, in words, e.g. "the odd months of 2019".
    problems_with_results, alarms_with_results: the two tables match_alarms_with_problems returns.
    number_of_days: how many days were judged.
    threshold: T, from the trained model: a row scoring below it is flagged.
    """
    results_folder.mkdir(parents=True, exist_ok=True)  # make the folder if it isn't there yet

    # 1. The two tables behind the report (index=False: without the row numbers).
    problems_with_results.to_csv(results_folder / "problems_with_results.csv", index=False)
    alarms_with_results.to_csv(results_folder / "alarms_with_results.csv", index=False)

    # 2. The numbers.
    results_per_problem_type = measures.results_per_problem_type(problems_with_results)
    thieves_found_per_theft_level = measures.thieves_found_per_theft_level(problems_with_results)
    results_per_alarm_verdict = measures.results_per_alarm_verdict(alarms_with_results)
    results_of_alarms_with_suspected_homes = measures.results_of_alarms_with_suspected_homes(alarms_with_results)
    false_alarms_per_day = measures.false_alarms_per_day(alarms_with_results, number_of_days)
    number_of_false_alarms = int(alarms_with_results["is_alarm_false"].sum())  # each yes counts 1

    # 3. Every problem, one line each. A phase or street problem's affected_homes lists every home on it (too long for
    #    one line), so only a home problem's home is shown: the phase column says where the others are.
    columns_shown = ["event_id", "type", "level", "scope", "phase", "affected_homes", "start", "end"]
    every_problem = problems_with_results[columns_shown + PROBLEM_RESULT_COLUMNS].copy()
    homes_shown = []
    for scope, affected_homes in zip(every_problem["scope"], every_problem["affected_homes"]):
        if scope == settings.SCOPE_HOME:
            homes_shown.append(affected_homes)
        else:
            homes_shown.append("")
    every_problem["affected_homes"] = homes_shown

    # 4. The report: the glossary first, then the settings and the numbers. (":.0%" writes 0.3 as 30%.)
    lines = [
        f"EnergyMind detection: {run_name} report",
        f"Months judged: {months_judged}",
        "",
        GLOSSARY,
        "SETTINGS",
        f"  T: {threshold:.4f} (a row scoring below it is flagged)",
        f"  naming: over the last {settings.NAMING_WINDOW_HOURS} hours, a home is named when its drop is within "
        f"{settings.NAMING_MATCH_TOLERANCE:.0%} of the missing energy;",
        f"  nobody is named when the missing energy is {settings.NAMING_MINIMUM_MISSING_SHARE:.0%} or less of what "
        "the phase received",
        "",
        "1. THE PROBLEMS, PER TYPE AND LEVEL",
        results_per_problem_type.to_string(index=False),
        "",
        "  the thefts, per level: in how many was the thief found (among the suspected homes of an alarm on it)?",
        thieves_found_per_theft_level.to_string(index=False),
        "",
        "2. THE ALARMS, PER VERDICT AND WHO FOUND THEM",
        results_per_alarm_verdict.to_string(index=False),
        f"  days judged: {number_of_days}",
        f"  false alarms: {number_of_false_alarms:,} of {len(alarms_with_results):,} alarms, "
        f"so {false_alarms_per_day:.1f} a day on this street",
        f"  alarms with suspected homes: {results_of_alarms_with_suspected_homes['number_of_alarms']:,}; "
        f"the thief among them: {results_of_alarms_with_suspected_homes['number_thief_among_suspects']:,}; "
        f"only innocent homes: {results_of_alarms_with_suspected_homes['number_only_innocent_homes']:,}",
        "",
        "3. EVERY PROBLEM",
        every_problem.to_string(index=False),
        "",
    ]
    report_file = results_folder / f"{run_name}_report.txt"
    report_file.write_text("\n".join(lines), encoding="utf-8")
    return report_file
