"""Tests for evaluation/shared/report_writing.py: the report of one practice or final-test run.

What it does: writes a report from tiny hand-made tables (one theft, two alarms) into a temporary folder, and checks
that the three files are there, the glossary comes before the numbers, and the false alarms, the thieves found and
the alarms with suspected homes are counted.

Why it exists: the report is what we show, and it is written at the very end of a 30-minute practice run: a crash
there would lose the whole run.

Choices:
  - tmp_path: a temporary folder pytest gives the test and deletes afterwards, so the test never writes into outputs/.
  - evaluation/ is added to the folders Python searches, as in test_answer_matching.py.
"""

import sys  # sys.path: the folders Python searches for code to import
from pathlib import Path  # file paths

import pandas as pd  # tables

from detector import settings  # the verdict and scope names

# evaluation/ sits next to tests/: parents[1] is the detection/ folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from shared.report_writing import write_report  # noqa: E402 (after the path)


def test_write_report_writes_the_report_and_its_two_tables(tmp_path):
    """One theft, noticed, named right and its thief found, and two alarms (one on the theft suspecting the thief, one
    false): three files, glossary first, and every count written."""
    # Prepare: the matching's two tables, as it returns them.
    problems_with_results = pd.DataFrame([{
        "event_id": "E002", "type": "theft", "level": "obvious", "is_fault": True,
        "expected_verdict": settings.VERDICT_UNDER_REPORTING, "scope": settings.SCOPE_HOME, "phase": "B",
        "affected_homes": "H073", "start": pd.Timestamp("2019-01-05 00:00"), "end": pd.Timestamp("2019-01-18 23:00"),
        "is_problem_noticed": True, "is_problem_named_right": True, "is_thief_found": True,
        "hours_until_first_alarm": 3.0, "verdicts_given_by_alarms": settings.VERDICT_UNDER_REPORTING,
    }])
    alarms_with_results = pd.DataFrame([
        # On the theft: phase B, under_reporting, suspecting H073 (the thief).
        {"timestamp": pd.Timestamp("2019-01-05 03:00"), "found_by": "forest", "scope": settings.SCOPE_PHASE,
         "phase": "B", "home_id": None, "verdict": settings.VERDICT_UNDER_REPORTING, "suspected_homes": "H073",
         "is_alarm_false": False, "is_alarm_verdict_right": True, "is_thief_among_suspects": True},
        # After the theft, on H021 of phase A: false, with no suspected homes (so no answer about them: empty).
        {"timestamp": pd.Timestamp("2019-01-25 10:00"), "found_by": "forest", "scope": settings.SCOPE_HOME,
         "phase": "A", "home_id": "H021", "verdict": settings.VERDICT_UNKNOWN, "suspected_homes": None,
         "is_alarm_false": True, "is_alarm_verdict_right": False, "is_thief_among_suspects": None},
    ])

    # Run.
    report_file = write_report(tmp_path, "practice", "the odd months of 2019", problems_with_results,
                               alarms_with_results, number_of_days=2, threshold=-0.6459)

    # Check: the three files; the glossary before the numbers; the false alarms counted (1 over 2 days: 0.5 a day).
    assert report_file == tmp_path / "practice_report.txt"
    assert (tmp_path / "problems_with_results.csv").exists()
    assert (tmp_path / "alarms_with_results.csv").exists()
    report_text = report_file.read_text(encoding="utf-8")
    assert report_text.index("WORDS USED IN THIS REPORT") < report_text.index("1. THE PROBLEMS")
    assert "false alarms: 1 of 2 alarms, so 0.5 a day on this street" in report_text
    # The thieves table (section 1), and the alarms with suspected homes (section 2): only the first alarm has some,
    # with the thief among them; the false alarm has none, so it isn't counted there.
    assert "number_thief_found" in report_text
    assert "alarms with suspected homes: 1; the thief among them: 1; only innocent homes: 0" in report_text
