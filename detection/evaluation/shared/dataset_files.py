"""Reads the dataset's files into the detector's input format.

Only evaluation reads the dataset's files: the detector receives tables. These files exist only in our simulated
dataset; the operator app will get STEG's readings its own way.

What reaches the detector:
  - only the columns it reads (the lists in data_formats.py). That leaves out period (which months are practice and
    which the final test: STEG doesn't send it, and the detector must never use it), and the dataset's other extra
    columns, such as the homes' province, postcode and GoiEner id, which would otherwise end up in the saved model;
  - for learning, only the learning year's hours: the transformer readings and the hourly context also hold 2019,
    the practice and final-test months, which learning must never see;
  - for practice and the final test, only 2019's hours, and no street wiring: the trained model holds the wiring it
    learned on (it only fits that street).
The answer key (read_answer_key) is for scoring only: it is never passed to the detector.
"""

import pandas as pd  # tables

from detector.data_formats import (  # the columns the detector reads from each input
    HOME_READINGS_COLUMNS,
    HOURLY_CONTEXT_COLUMNS,
    STREET_WIRING_COLUMNS,
    TRANSFORMER_READINGS_COLUMNS,
)
from shared import paths  # where each file is
from shared.answer_matching import PROBLEMS_COLUMNS  # the problems table's columns, declared with the matching

LEARNING_YEAR = 2018  # the year learning learns from; practice and the final test use 2019
PRACTICE_AND_FINAL_TEST_YEAR = 2019  # the year practice and the final test replay, hour by hour
PRACTICE_MONTHS = [1, 3, 5, 7, 9, 11]  # the odd months of 2019
FINAL_TEST_MONTHS = [2, 4, 6, 8, 10, 12]  # the even months of 2019
PERIODS = ["practice", "final_test"]  # the answer key's two periods


def read_learning_year():
    """The learning year's four input tables, ready for learn(): home readings, transformer readings, street wiring
    and hourly context, with only the columns the detector reads, and only the learning year's hours."""
    # Read each file, keeping only the columns the detector reads ([COLUMNS]: those columns, in that order).
    home_readings = pd.read_parquet(paths.HOME_READINGS_2018_FILE)[HOME_READINGS_COLUMNS]  # 2018 only already
    transformer_readings = pd.read_parquet(paths.TRANSFORMER_READINGS_FILE)[TRANSFORMER_READINGS_COLUMNS]
    street_wiring = pd.read_csv(paths.STREET_WIRING_FILE)[STREET_WIRING_COLUMNS]  # one row per home: no hours
    hourly_context = pd.read_csv(paths.HOURLY_CONTEXT_FILE)[HOURLY_CONTEXT_COLUMNS]

    # The transformer readings and the hourly context hold 2018 and 2019: keep the learning year's hours only.
    # (The context's timestamps are text in its CSV file: pd.to_datetime reads them as dates to find their year;
    # preparation turns the text into dates later, as always.)
    transformer_readings = transformer_readings[transformer_readings["timestamp"].dt.year == LEARNING_YEAR]
    hourly_context = hourly_context[pd.to_datetime(hourly_context["timestamp"]).dt.year == LEARNING_YEAR]

    return home_readings, transformer_readings, street_wiring, hourly_context


def read_practice_and_final_test_year():
    """2019's three input tables, ready for the replay: home readings, transformer readings and hourly context, with
    only the columns the detector reads, and only 2019's hours.

    The street wiring isn't read: the trained model holds the wiring it learned on (it only fits that street).
    """
    # Read each file, keeping only the columns the detector reads (this leaves out the hourly context's period).
    home_readings = pd.read_parquet(paths.HOME_READINGS_2019_FILE)[HOME_READINGS_COLUMNS]  # 2019 only already
    transformer_readings = pd.read_parquet(paths.TRANSFORMER_READINGS_FILE)[TRANSFORMER_READINGS_COLUMNS]
    hourly_context = pd.read_csv(paths.HOURLY_CONTEXT_FILE)[HOURLY_CONTEXT_COLUMNS]

    # The transformer readings and the hourly context hold 2018 and 2019: keep 2019's hours only.
    transformer_readings = transformer_readings[transformer_readings["timestamp"].dt.year == PRACTICE_AND_FINAL_TEST_YEAR]
    hourly_context = hourly_context[pd.to_datetime(hourly_context["timestamp"]).dt.year == PRACTICE_AND_FINAL_TEST_YEAR]

    return home_readings, transformer_readings, hourly_context


def read_answer_key(period):
    """The answer key's problems for one period, "practice" or "final_test": the problems table, with the columns of
    PROBLEMS_COLUMNS (declared in answer_matching.py), start and end as dates, and is_fault as True or False.
    For scoring only: never passed to the detector.

    Example: read_answer_key("practice") gives the 57 practice problems. Any other word stops with an error, rather
    than quietly giving no problems.
    """
    if period not in PERIODS:
        raise ValueError(f'period must be "practice" or "final_test", not "{period}"')

    # parse_dates: read these two columns as dates, not as text.
    answer_key = pd.read_csv(paths.ANSWER_KEY_FILE, parse_dates=["start", "end"])

    # That period's rows, with only the declared columns (period itself is left out: every row has the same one),
    # numbered 0, 1, 2... again.
    problems = answer_key[answer_key["period"] == period][PROBLEMS_COLUMNS].reset_index(drop=True)
    problems["is_fault"] = problems["is_fault"] == 1  # 1 or 0 in the file: True or False here
    return problems
