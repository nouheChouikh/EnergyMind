"""Every file path evaluation reads or writes, in one place.

The paths are built from this file's own place in the repository (EnergyMind/detection/evaluation/shared/), so the
scripts work whatever folder they're started from.
"""

from pathlib import Path  # Path: a file or folder path; folder / "name" builds the path of something inside it

# The repository's top folder, EnergyMind/: this file sits three folders below it (detection/evaluation/shared/).
# resolve(): the full path of this file; parents[3]: three folders up from the folder holding it.
REPOSITORY_FOLDER = Path(__file__).resolve().parents[3]

# The dataset's inputs: what a utility would send, the detector's only inputs.
DATASET_INPUTS_FOLDER = REPOSITORY_FOLDER / "dataset" / "data" / "system_inputs"
HOME_READINGS_2018_FILE = DATASET_INPUTS_FOLDER / "meter_readings_2018.parquet"  # the dataset's own file name
TRANSFORMER_READINGS_FILE = DATASET_INPUTS_FOLDER / "transformer_readings.parquet"  # 2018 and 2019
STREET_WIRING_FILE = DATASET_INPUTS_FOLDER / "street_wiring.csv"
HOURLY_CONTEXT_FILE = DATASET_INPUTS_FOLDER / "hourly_context.csv"  # 2018 and 2019

# What the scripts write: the trained model, loaded later by practice, the final test and the operator app.
SAVED_MODEL_FOLDER = REPOSITORY_FOLDER / "detection" / "outputs" / "saved_model"

# To be added with practice and the final test: the 2019 home readings, the answer key, and the two results folders.
