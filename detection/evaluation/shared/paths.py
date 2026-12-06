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
HOME_READINGS_2018_FILE = DATASET_INPUTS_FOLDER / "home_readings_2018.parquet"
HOME_READINGS_2019_FILE = DATASET_INPUTS_FOLDER / "home_readings_2019.parquet"  # practice and the final test
TRANSFORMER_READINGS_FILE = DATASET_INPUTS_FOLDER / "transformer_readings.parquet"  # 2018 and 2019
STREET_WIRING_FILE = DATASET_INPUTS_FOLDER / "street_wiring.csv"
HOURLY_CONTEXT_FILE = DATASET_INPUTS_FOLDER / "hourly_context.csv"  # 2018 and 2019

# The answer key: every problem put into 2019, for scoring only. Only dataset_files.read_answer_key opens it: the
# detector never sees it.
ANSWER_KEY_FILE = REPOSITORY_FOLDER / "dataset" / "data" / "grading" / "answer_key.csv"

# What the scripts write: the trained model, loaded later by practice, the final test and the operator app;
# then the results of practice, and of the final test.
SAVED_MODEL_FOLDER = REPOSITORY_FOLDER / "detection" / "outputs" / "saved_model"
PRACTICE_RESULTS_FOLDER = REPOSITORY_FOLDER / "detection" / "outputs" / "practice_results"
FINAL_TEST_RESULTS_FOLDER = REPOSITORY_FOLDER / "detection" / "outputs" / "final_test_results"
