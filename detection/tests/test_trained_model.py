"""Tests for trained_model.py: the trained model's box, saving it and loading it back.

The made-up data: a small trained model built by hand (make_trained_model). Its forest is grown on 300 made-up rows
and its T comes from their scores; its eight tables are small and different from each other, so a swap would show.
Between them they hold every kind of column the real tables have: timestamps, text, whole numbers, decimals, empty
values, and row labels that don't start at 0.
Each test saves into tmp_path: a temporary folder pytest makes for that test and deletes afterwards.
"""

import numpy as np  # np.random.default_rng (a random generator), np.nan (an empty value)
import pandas as pd  # tables; pd.testing.assert_frame_equal compares two tables

from detector.data_formats import CONFIDENCE_TABLE_COLUMNS  # the confidence table's columns
from detector.forest.forest_scoring import score_rows
from detector.forest.forest_training import find_threshold, train_forest
from detector.trained_model import (  # the code being tested
    TrainedModel,
    current_library_versions,
    current_settings,
    load_model,
    save_confidence_table,
    save_model,
)


def make_training_rows():
    """300 made-up training rows: one home, one row per hour, each feature wobbling a little around 0 ("as usual").
    A random generator with a fixed start (0) makes the same rows at every run. The timestamps are in microseconds,
    like every table preparation builds."""
    random_generator = np.random.default_rng(0)
    timestamps = pd.date_range("2019-07-01 00:00", periods=300, freq="h", unit="us")
    return pd.DataFrame({
        "timestamp": timestamps,
        "home_id": "H1",
        "consumption_vs_usual": random_generator.normal(0.0, 0.3, 300),
        "voltage_gap_with_neighbours_vs_usual": random_generator.normal(0.0, 0.5, 300),
        "phase_unexplained_energy": random_generator.normal(0.0, 0.3, 300),
        "transformer_voltage_vs_usual": random_generator.normal(0.0, 0.4, 300),
        "hour": timestamps.hour,
    })


def make_trained_model():
    """A small trained model, built by hand: every item filled in, each table small and different from the others.
    The losses fit, last usuals and street wiring have their real columns; the two memories keep a few of theirs."""
    training_rows = make_training_rows()
    forest = train_forest(training_rows, number_of_trees=100)
    scores = score_rows(forest, training_rows)
    return TrainedModel(
        forest=forest,
        threshold=find_threshold(scores),
        losses_fit=pd.DataFrame({
            "phase": ["A", "B", "C"],
            "a": [0.000127, 0.001120, -0.000773],
            "b": [0.000779, 0.000708, 0.000821],
        }),
        training_rows_with_scores=training_rows.assign(score=scores),  # assign: a copy with one more column
        tree_doubling_results=pd.DataFrame({
            "number_of_trees": [100, 200],
            "share_of_flags_unchanged": [np.nan, 0.97],  # the first number has nothing to compare with
        }),
        homes_memory=pd.DataFrame(
            {
                "timestamp": pd.to_datetime(["2019-06-30 22:00", "2019-06-30 23:00"]).as_unit("us"),
                "home_id": ["H1", "H2"],
                "kwh": [0.4, np.nan],  # H2 sent nothing at 23:00
                "estimated": [0, 0],
                "trust": ["trusted", "unchecked"],
            },
            index=[5, 6],  # row labels that don't start at 0, as a memory window cut from a bigger table has
        ),
        phases_memory=pd.DataFrame({
            "timestamp": pd.to_datetime(["2019-06-30 23:00"]).as_unit("us"),
            "phase": ["A"],
            "transformer_voltage_v": [231.2],
            "trust": ["trusted"],
        }),
        last_usuals=pd.DataFrame({
            "usual_of": ["consumption", "transformer_voltage"],
            "home_or_phase": ["H1", "A"],
            "hour_of_day": [23, 23],
            "day_type": ["weekend_or_holiday", "weekend_or_holiday"],
            "usual": [0.38, 231.0],
        }),
        street_wiring=pd.DataFrame({
            "home_id": ["H1", "H2"],
            "cable": [1, 1],
            "phase": ["A", "B"],
            "contracted_kw": [3.3, 4.4],
        }),
        settings_used=current_settings(),
        library_versions=current_library_versions(),
        confidence_table=make_confidence_table(),
    )


def make_confidence_table():
    """A small confidence table, as practice would fill it: two claims, both verdicts."""
    return pd.DataFrame({
        "claim": ["under_reporting", "meter_voltage_drift"],
        "number_of_alarms": [10, 4],
        "number_right": [8, 1],
        "confidence": [0.75, 2 / 6],  # (8 + 1) / (10 + 2) and (1 + 1) / (4 + 2)
    })


def test_saving_then_loading_gives_back_every_item_unchanged(tmp_path):
    """Everything comes back exactly as saved: each table with the same values, columns, types (timestamps stay
    timestamps), empty values and row labels; T to the last digit (a rounded T could flip a row sitting right at it);
    the settings and the versions."""
    # Prepare: the hand-made model.
    trained_model = make_trained_model()

    # Run: save it into the temporary folder, then load it back.
    save_model(trained_model, tmp_path)
    loaded_model = load_model(tmp_path)

    # Check each table: assert_frame_equal stops the test at the first difference (a value, a column, a type, a label).
    pd.testing.assert_frame_equal(loaded_model.losses_fit, trained_model.losses_fit)
    pd.testing.assert_frame_equal(loaded_model.training_rows_with_scores, trained_model.training_rows_with_scores)
    pd.testing.assert_frame_equal(loaded_model.tree_doubling_results, trained_model.tree_doubling_results)
    pd.testing.assert_frame_equal(loaded_model.homes_memory, trained_model.homes_memory)
    pd.testing.assert_frame_equal(loaded_model.phases_memory, trained_model.phases_memory)
    pd.testing.assert_frame_equal(loaded_model.last_usuals, trained_model.last_usuals)
    pd.testing.assert_frame_equal(loaded_model.street_wiring, trained_model.street_wiring)
    pd.testing.assert_frame_equal(loaded_model.confidence_table, trained_model.confidence_table)
    # And the small values: T exactly (==, not "about"), the settings and the versions.
    assert loaded_model.threshold == trained_model.threshold
    assert loaded_model.settings_used == trained_model.settings_used
    assert loaded_model.library_versions == trained_model.library_versions


def test_loaded_forest_scores_rows_exactly_like_the_saved_one(tmp_path):
    """The forest that comes back is the same forest: every row gets exactly the same score from it."""
    # Prepare and run: save the hand-made model, then load it back.
    trained_model = make_trained_model()
    save_model(trained_model, tmp_path)
    loaded_model = load_model(tmp_path)

    # Check: the 300 training rows score exactly the same with both forests.
    rows = trained_model.training_rows_with_scores
    assert list(score_rows(loaded_model.forest, rows)) == list(score_rows(trained_model.forest, rows))


def test_save_model_creates_its_folder(tmp_path):
    """The first time learning runs, the folder doesn't exist yet: saving creates it, and any missing folder above."""
    # Prepare: a folder two levels deep that doesn't exist yet.
    folder = tmp_path / "outputs" / "saved_model"
    trained_model = make_trained_model()

    # Run.
    save_model(trained_model, folder)

    # Check: the model loads back from it.
    assert load_model(folder).threshold == trained_model.threshold


def test_save_model_writes_one_file_per_item_named_like_the_item(tmp_path):
    """Someone opening the saved model's folder finds each item under its own name, and nothing else."""
    # Run.
    save_model(make_trained_model(), tmp_path)

    # Check: exactly the 12 files (iterdir(): everything in the folder; sorted: in alphabetical order).
    file_names = sorted(path.name for path in tmp_path.iterdir())
    assert file_names == sorted([
        "forest.joblib",
        "threshold.json",
        "losses_fit.parquet",
        "training_rows_with_scores.parquet",
        "tree_doubling_results.parquet",
        "homes_memory.parquet",
        "phases_memory.parquet",
        "last_usuals.parquet",
        "street_wiring.parquet",
        "settings_used.json",
        "library_versions.json",
        "confidence_table.parquet",
    ])


def test_save_confidence_table_replaces_learnings_empty_table(tmp_path):
    """Learning saves the model with an empty confidence table; practice then saves its filled table on its own.
    Loading gives the empty table before, practice's filled table after, and the rest of the model unchanged."""
    # Prepare: a model saved with an empty confidence table, as learning saves it.
    trained_model = make_trained_model()
    trained_model.confidence_table = pd.DataFrame(columns=CONFIDENCE_TABLE_COLUMNS)
    save_model(trained_model, tmp_path)
    # Before practice: loading works and gives the empty table, with the right columns (practice's first step).
    model_before_practice = load_model(tmp_path)
    assert model_before_practice.confidence_table.empty
    assert list(model_before_practice.confidence_table.columns) == CONFIDENCE_TABLE_COLUMNS

    # Run: practice saves its filled table.
    save_confidence_table(make_confidence_table(), tmp_path)

    # Check: loading now gives practice's table, exactly, and the rest is unchanged (T, for example).
    model_after_practice = load_model(tmp_path)
    pd.testing.assert_frame_equal(model_after_practice.confidence_table, make_confidence_table())
    assert model_after_practice.threshold == trained_model.threshold


def test_current_settings_records_every_setting_as_it_is():
    """The model records every value of settings.py, so anyone can see exactly how it was made. A pair like
    HOME_VOLTAGE_MEDIAN_RANGE (200.0, 260.0) is recorded as a list, the only kind a JSON file holds, so it loads back
    equal."""
    # Run.
    settings_used = current_settings()

    # Check a number, a name and a pair, and that only settings are recorded (their names are in capitals).
    assert settings_used["ROWS_PER_TREE"] == 256
    assert settings_used["TRUST_TRUSTED"] == "trusted"
    assert settings_used["HOME_VOLTAGE_MEDIAN_RANGE"] == [200.0, 260.0]
    assert all(name.isupper() for name in settings_used)
