"""Reads the dataset's files into the detector's input format.

Only evaluation reads the dataset's files: the detector receives tables. These files exist only in our simulated
dataset; the operator app will get STEG's readings its own way.

What reaches the detector:
  - only the columns it reads (the lists in data_formats.py). That leaves out period (which months are practice and
    which the final test: STEG doesn't send it, and the detector must never use it), and the dataset's other extra
    columns, such as the homes' province, postcode and GoiEner id, which would otherwise end up in the saved model;
  - for learning, only the learning year's hours: the transformer readings and the hourly context also hold 2019,
    the practice and final-test months, which learning must never see.
To be built with practice: the 2019 readings, and the answer key (for scoring only: never passed to the detector).
"""

import pandas as pd  # tables

from detector.data_formats import (  # the columns the detector reads from each input
    HOME_READINGS_COLUMNS,
    HOURLY_CONTEXT_COLUMNS,
    STREET_WIRING_COLUMNS,
    TRANSFORMER_READINGS_COLUMNS,
)
from shared import paths  # where each file is

LEARNING_YEAR = 2018  # the year learning learns from; practice and the final test use 2019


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
