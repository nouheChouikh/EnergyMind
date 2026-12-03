"""The trained model: what learning produced, plus what is stored with it, and how it's saved and loaded.

Learning (learn(), in learning.py) makes a TrainedModel. save_model writes it into a folder, and load_model reads it
back, so practice, the final test and the operator app all start from the same model. This is the only detector file
allowed to write and read files: it decides how the model is stored; the caller decides where.

Save and load live here, next to TrainedModel, because they are two halves of one format: which item goes into which
file, and how. If an item is added to the box, the box, save_model and load_model change together.

Saved as one file per item, named like the item:
  forest.joblib       the forest: not a table, so joblib writes the Python object exactly as it is
  <name>.json         the small values (T, the settings, the versions): text files anyone can open and read
  <name>.parquet      each table: parquet keeps every column's type (a CSV file would turn timestamps and empty
                      values into plain text); pandas reads and writes it through the pyarrow library

The confidence table is the one item learning can't fill, because it needs the answers. Learning saves it empty ("not
measured yet"); practice fills it with save_confidence_table, which rewrites only that file. The final test and the
operator app then load the whole model, confidence table included, with load_model.
"""

import json  # JSON: a plain-text format for numbers, names and lists
import platform  # platform.python_version(): which Python is running
from dataclasses import dataclass  # @dataclass: a labelled box, declared once with the names of its items
from pathlib import Path  # Path: a file or folder path; folder / "name" builds the path of a file inside it

import joblib  # writes a Python object (here, the forest) to a file and reads it back identical
import numpy as np
import pandas as pd
import pyarrow  # the library pandas uses to write and read parquet files (imported here for its version)
import sklearn  # scikit-learn (imported here for its version)
from sklearn.ensemble import IsolationForest

from detector import settings


@dataclass
class TrainedModel:
    """Everything learning produced, plus what is stored with it, in one labelled box.

    Each item has a name, used to fill it and to read it (trained_model.forest, trained_model.threshold...). Making a
    TrainedModel without one of its items stops with an error, and so does reading a misspelled name.
    """

    # Learned from the learning year:
    forest: IsolationForest  # the trees
    threshold: float  # T: a row scoring below it is flagged
    losses_fit: pd.DataFrame  # the cables' expected losses: a and b of each phase
    training_rows_with_scores: pd.DataFrame  # the rows the forest learned from, each with its score: to tell how
    #                                          strange a new row is compared with them, and to reset T in practice
    tree_doubling_results: pd.DataFrame  # each number of trees tried, and the share of flags that stayed the same
    # The first memory: the learning year's last 28 days, handed to check_hour() for the first new hour, so practice,
    # the final test and live all start where learning ended.
    homes_memory: pd.DataFrame  # the home rows, with their voltage gap and trust
    phases_memory: pd.DataFrame  # the phase rows, with their trust
    last_usuals: pd.DataFrame  # the last usual of each home or phase, at each hour and type of day
    # Stored with it, not learned:
    street_wiring: pd.DataFrame  # the street it was trained on: the model only fits that wiring
    settings_used: dict  # every value of settings.py at learning, as current_settings returns it
    library_versions: dict  # the versions of Python and the libraries at learning, as current_library_versions does
    # Filled by practice (empty after learning):
    confidence_table: pd.DataFrame  # how often each kind of verdict was right in practice (incidents/confidence.py)


def current_settings():
    """Every value in settings.py, by name, as it is right now: stored with the model, so anyone can see exactly how
    it was made. A pair or list (like PHASES) is recorded as a list, the only kind a JSON file holds, so it loads back
    equal."""
    settings_used = {}
    for name, value in vars(settings).items():  # vars(settings): every name in settings.py, with its value
        if not name.isupper():
            continue  # settings are written in capitals; the module's other names (like its docstring) aren't settings
        settings_used[name] = list(value) if isinstance(value, tuple) else value
    return settings_used


def current_library_versions():
    """The versions of Python and of the libraries the detector uses, right now: stored with the model, because a
    forest saved by one version of scikit-learn may not behave the same when loaded by another."""
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "pyarrow": pyarrow.__version__,
    }


def save_model(trained_model, folder):
    """Writes the trained model into folder, one file per item, named like the item. Creates the folder (and any
    missing folder above it) if needed; files already there with the same names are replaced.

    trained_model: a TrainedModel, as learn() returns it.
    folder: where to save it, chosen by the caller (evaluation uses detection/outputs/saved_model/).
    """
    folder = Path(folder)  # a path, whether it was given as text or as a Path
    folder.mkdir(parents=True, exist_ok=True)  # create it and any missing folder above it; fine if it exists
    # The forest: not a table, so joblib writes the Python object exactly as it is.
    joblib.dump(trained_model.forest, folder / "forest.joblib")
    # The small values, as JSON text files.
    write_json(trained_model.threshold, folder / "threshold.json")
    write_json(trained_model.settings_used, folder / "settings_used.json")
    write_json(trained_model.library_versions, folder / "library_versions.json")
    # The tables, as parquet files: every column keeps its type, and the row labels are kept too.
    trained_model.losses_fit.to_parquet(folder / "losses_fit.parquet")
    trained_model.training_rows_with_scores.to_parquet(folder / "training_rows_with_scores.parquet")
    trained_model.tree_doubling_results.to_parquet(folder / "tree_doubling_results.parquet")
    trained_model.homes_memory.to_parquet(folder / "homes_memory.parquet")
    trained_model.phases_memory.to_parquet(folder / "phases_memory.parquet")
    trained_model.last_usuals.to_parquet(folder / "last_usuals.parquet")
    trained_model.street_wiring.to_parquet(folder / "street_wiring.parquet")
    save_confidence_table(trained_model.confidence_table, folder)  # empty after learning


def save_confidence_table(confidence_table, folder):
    """Writes the confidence table into the saved model's folder, alone: practice uses it to fill the table learning
    left empty, without rewriting the rest of the model (which doesn't change)."""
    confidence_table.to_parquet(Path(folder) / "confidence_table.parquet")


def load_model(folder):
    """Reads back a trained model that save_model wrote into folder: the same 12 items, unchanged (the confidence
    table as practice last saved it, or empty if practice hasn't run yet).

    Only load a folder you made yourself, or got from someone you trust: opening a joblib file can run code hidden
    inside it.
    """
    folder = Path(folder)
    return TrainedModel(
        forest=joblib.load(folder / "forest.joblib"),
        threshold=read_json(folder / "threshold.json"),
        losses_fit=pd.read_parquet(folder / "losses_fit.parquet"),
        training_rows_with_scores=pd.read_parquet(folder / "training_rows_with_scores.parquet"),
        tree_doubling_results=pd.read_parquet(folder / "tree_doubling_results.parquet"),
        homes_memory=pd.read_parquet(folder / "homes_memory.parquet"),
        phases_memory=pd.read_parquet(folder / "phases_memory.parquet"),
        last_usuals=pd.read_parquet(folder / "last_usuals.parquet"),
        street_wiring=pd.read_parquet(folder / "street_wiring.parquet"),
        settings_used=read_json(folder / "settings_used.json"),
        library_versions=read_json(folder / "library_versions.json"),
        confidence_table=pd.read_parquet(folder / "confidence_table.parquet"),
    )


def write_json(value, path):
    """Writes a small value (a number, or names with their values) as a JSON text file, one entry per line."""
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def read_json(path):
    """Reads back a value that write_json wrote."""
    return json.loads(path.read_text(encoding="utf-8"))
