"""Tests for forest/forest_training.py: which rows the forest learns from, and training it.

Two kinds of made-up data are used:
  - small tables written by hand, where each row shows one case (kept, or left out and why);
  - ordinary rows made by a random generator with a fixed start, so they are the same at every run: enough rows
    (hundreds) for real trees to grow.
"""

import numpy as np  # np.random.default_rng (a random generator), np.nan (an empty value)
import pandas as pd  # tables
import pytest  # pytest.raises: checks that a call stops with an error

from detector import settings  # ROWS_PER_TREE
from detector.data_formats import FOREST_FEATURES  # the five features' names, in their agreed order
from detector.forest.forest_training import pick_training_rows, train_forest  # the code being tested


# =============================================================================
# PICKING THE TRAINING ROWS: pick_training_rows
# =============================================================================
def make_home_row(timestamp, home_id, trust, estimated=0):
    """One home row as the replay returns it, with only the columns pick_training_rows reads (the real rows have
    more): its hour, its home, whether the utility estimated it (1) or the meter measured it (0), and its trust."""
    return {"timestamp": pd.Timestamp(timestamp), "home_id": home_id, "estimated": estimated, "trust": trust}


def make_forest_row(timestamp, home_id, consumption_vs_usual=0.0, phase_unexplained_energy=0.0):
    """One forest table row: its name tag (hour and home) and its five features, each "as usual" (0) unless given
    (np.nan: empty). The hour feature is the hour of the timestamp."""
    timestamp = pd.Timestamp(timestamp)
    return {
        "timestamp": timestamp,
        "home_id": home_id,
        "consumption_vs_usual": consumption_vs_usual,
        "voltage_gap_with_neighbours_vs_usual": 0.0,
        "phase_unexplained_energy": phase_unexplained_energy,
        "transformer_voltage_vs_usual": 0.0,
        "hour": timestamp.hour,
    }


def make_seven_rows():
    """7 hand-made rows of a made-up learning year, each showing one case: the home rows (with their trust) and the
    forest table rows (with their features), lined up row by row as the replay returns them.

    The year starts on Monday 3 June 2019 at 18:00, not on 1 January, on purpose: the 29th day must be counted from
    the year's first hour. So the first training hour is 28 days later: Monday 1 July 2019 at 18:00.
    Rows 3 and 7 are the only ones to keep; they get their own consumption values (0.5 and -1), so a test can see
    that each kept row brings its own features.
    """
    home_rows = pd.DataFrame([
        make_home_row("2019-06-03 18:00", "H1", "trusted"),  # 1: day 1, before the 29th day
        make_home_row("2019-07-01 17:00", "H1", "trusted"),  # 2: one hour before the first training hour
        make_home_row("2019-07-01 18:00", "H1", "trusted"),  # 3: the first training hour: kept
        make_home_row("2019-07-01 18:00", "H2", "untrusted"),  # 4: a rule caught it
        make_home_row("2019-07-02 18:00", "H1", "unchecked"),  # 5: one of its features couldn't be computed
        make_home_row("2019-07-02 18:00", "H2", "trusted", estimated=1),  # 6: the utility's guess, not a measurement
        make_home_row("2019-07-03 18:00", "H2", "trusted"),  # 7: an ordinary row: kept
    ])
    forest_rows = pd.DataFrame([
        make_forest_row("2019-06-03 18:00", "H1"),
        make_forest_row("2019-07-01 17:00", "H1"),
        make_forest_row("2019-07-01 18:00", "H1", consumption_vs_usual=0.5),
        make_forest_row("2019-07-01 18:00", "H2"),
        make_forest_row("2019-07-02 18:00", "H1", consumption_vs_usual=np.nan),  # unchecked: e.g. no usual yet
        make_forest_row("2019-07-02 18:00", "H2", phase_unexplained_energy=np.nan),  # estimated: no phase balance
        make_forest_row("2019-07-03 18:00", "H2", consumption_vs_usual=-1.0),
    ])
    return home_rows, forest_rows


def test_pick_training_rows_keeps_trusted_measured_rows_from_the_29th_day():
    """The forest learns only from rows that are trusted (checked and found normal), measured (not the utility's
    guess), and from the learning year's 29th day on, counted from its first hour: by then every usual comes from a
    full 28-day window."""
    # Prepare: the 7 rows (see make_seven_rows); the first training hour is 1 July 2019 at 18:00.
    home_rows, forest_rows = make_seven_rows()

    # Run.
    training_rows = pick_training_rows(home_rows, forest_rows)

    # Check: only rows 3 (the first training hour) and 7 (an ordinary row) are kept, each with its own features,
    # numbered 0 and 1, with the forest table's columns (the name tag, then the five features).
    assert list(training_rows["timestamp"]) == [pd.Timestamp("2019-07-01 18:00"), pd.Timestamp("2019-07-03 18:00")]
    assert list(training_rows["home_id"]) == ["H1", "H2"]
    assert list(training_rows["consumption_vs_usual"]) == [0.5, -1.0]
    assert list(training_rows.index) == [0, 1]
    assert list(training_rows.columns) == ["timestamp", "home_id", *FOREST_FEATURES]


@pytest.mark.parametrize("how_the_forest_table_is_broken", ["row 4 missing", "rows 3 and 4 swapped"])
def test_pick_training_rows_stops_if_the_two_tables_dont_line_up(how_the_forest_table_is_broken):
    """Row N of the home rows and row N of the forest table must be the same home at the same hour. If one table were
    shifted, every trust state would land on another row's features, and the forest would learn from the wrong rows
    without any visible error. So it stops instead."""
    # Prepare: the 7 rows, then the forest table broken one of two ways.
    home_rows, forest_rows = make_seven_rows()
    if how_the_forest_table_is_broken == "row 4 missing":
        forest_rows = forest_rows.drop(index=3)  # the table numbers its rows from 0, so row 4 is number 3
    else:
        forest_rows = forest_rows.iloc[[0, 1, 3, 2, 4, 5, 6]]  # rows 3 and 4 trade places (same hour, other homes)

    # Run and check: it stops with an error that says the tables don't line up.
    with pytest.raises(ValueError, match="line up"):
        pick_training_rows(home_rows, forest_rows)


def test_pick_training_rows_stops_if_a_kept_row_has_an_empty_feature():
    """A trusted, measured row always has its five features: that's what made it trusted. An empty one means
    something went wrong before (in the features or the trust), and the forest must not learn from it, so it stops."""
    # Prepare: the 7 rows, but row 7 (trusted, measured, kept) has an empty consumption.
    home_rows, forest_rows = make_seven_rows()
    forest_rows.loc[6, "consumption_vs_usual"] = np.nan  # the table numbers its rows from 0, so row 7 is number 6

    # Run and check: it stops with an error that names the empty feature.
    with pytest.raises(ValueError, match="empty feature"):
        pick_training_rows(home_rows, forest_rows)


# =============================================================================
# TRAINING THE FOREST: train_forest
# =============================================================================
def make_ordinary_training_rows(number_of_rows):
    """Made-up training rows of ordinary hours, one home, one row per hour: each feature wobbles a little around
    "as usual" (0), and the hour feature goes 0, 1, ..., 23, then starts again.

    A random generator makes the wobbles. It starts from a fixed number (0), so it makes the same rows at every run.
    normal(0, size, n): n random values around 0, most of them within about 2 x size of it.
    """
    random_generator = np.random.default_rng(0)
    timestamps = pd.date_range("2019-07-01 00:00", periods=number_of_rows, freq="h")  # one row per hour
    return pd.DataFrame({
        "timestamp": timestamps,
        "home_id": "H1",
        "consumption_vs_usual": random_generator.normal(0.0, 0.3, number_of_rows),
        "voltage_gap_with_neighbours_vs_usual": random_generator.normal(0.0, 0.5, number_of_rows),
        "phase_unexplained_energy": random_generator.normal(0.0, 0.3, number_of_rows),
        "transformer_voltage_vs_usual": random_generator.normal(0.0, 0.4, number_of_rows),
        "hour": timestamps.hour,
    })


def test_train_forest_grows_the_asked_number_of_trees_from_256_rows_each():
    """The forest has as many trees as asked, and each tree learns from ROWS_PER_TREE (256) random rows."""
    # Prepare: 300 ordinary rows, more than 256.
    training_rows = make_ordinary_training_rows(300)

    # Run.
    forest = train_forest(training_rows, number_of_trees=100)

    # Check: 100 trees (estimators_: scikit-learn's name for the forest's list of trees), each grown from 256 rows
    # (max_samples_: how many rows each tree drew).
    assert len(forest.estimators_) == 100
    assert forest.max_samples_ == settings.ROWS_PER_TREE  # 256


def test_train_forest_lets_each_tree_take_every_row_when_there_are_fewer_than_256():
    """On fewer rows than ROWS_PER_TREE (a small street, or a short test), each tree takes them all, without the
    warning scikit-learn gives when asked for more rows than exist (and a warning fails the test)."""
    # Prepare: only 50 ordinary rows.
    training_rows = make_ordinary_training_rows(50)

    # Run.
    forest = train_forest(training_rows, number_of_trees=100)

    # Check: each tree drew all 50 rows.
    assert forest.max_samples_ == 50


def test_train_forest_learns_from_the_five_features_only_in_their_order():
    """The forest learns from the five features, in their agreed order, never from the name tag (timestamp, home_id):
    scoring will give it the same five columns, so they must match."""
    # Prepare and run: 300 ordinary rows, 100 trees.
    forest = train_forest(make_ordinary_training_rows(300), number_of_trees=100)

    # Check: feature_names_in_ is the list of columns the forest was trained on, as scikit-learn remembers it.
    assert list(forest.feature_names_in_) == FOREST_FEATURES


def test_train_forest_lets_each_tree_draw_its_own_random_rows():
    """Inside one forest, each tree draws its own ROWS_PER_TREE random rows, so different trees learn from different
    rows and make different cuts. (On the real learning year's 606,450 rows, two trees' 256 rows share about 0.1 row
    on average: 256 x 256 / 606,450.)"""
    # Prepare: 1,000 ordinary rows, so each tree's 256 rows are only a part of them.
    training_rows = make_ordinary_training_rows(1000)

    # Run.
    forest = train_forest(training_rows, number_of_trees=100)

    # Check: the first two trees drew different rows. estimators_samples_ holds, for each tree, the numbers of the
    # rows it drew (scikit-learn numbers trees from 0, so [0] is the first tree); set(): those numbers, in any order.
    rows_drawn_by_first_tree = set(forest.estimators_samples_[0])
    rows_drawn_by_second_tree = set(forest.estimators_samples_[1])
    assert rows_drawn_by_first_tree != rows_drawn_by_second_tree


def test_train_forest_gives_the_same_forest_from_the_same_rows():
    """Every random choice of the forest starts from FOREST_SEED, so training twice on the same rows gives the same
    forest: learning can be run again and gives the same result."""
    # Prepare: 300 ordinary rows.
    training_rows = make_ordinary_training_rows(300)

    # Run: train twice.
    first_forest = train_forest(training_rows, number_of_trees=100)
    second_forest = train_forest(training_rows, number_of_trees=100)

    # Check with scikit-learn's own scoring (score_samples; ours, score_rows, comes later): every row gets exactly the
    # same score from both forests.
    features = training_rows[FOREST_FEATURES]
    assert list(first_forest.score_samples(features)) == list(second_forest.score_samples(features))


def test_train_forest_with_more_trees_keeps_the_first_trees():
    """Two separate forests started from the same seed: the 200-tree forest's tree 1 is the 100-tree forest's tree 1,
    and so on up to tree 100; trees 101 to 200 are new. (Inside each forest, every tree still draws its own rows.)
    The doubling of the trees relies on it: when it compares 100 trees with 200, only the new trees differ."""
    # Prepare: 300 ordinary rows.
    training_rows = make_ordinary_training_rows(300)

    # Run: two separate forests, 100 trees, then 200.
    forest_with_100_trees = train_forest(training_rows, number_of_trees=100)
    forest_with_200_trees = train_forest(training_rows, number_of_trees=200)

    # Check, for each of the first 100 trees (numbered from 0): the tree with the same number in the other forest
    # drew the same rows (estimators_samples_) and made the same cuts (tree_.feature: which feature each cut uses;
    # tree_.threshold: where it falls).
    for tree_number in range(100):
        tree_in_100 = forest_with_100_trees.estimators_[tree_number].tree_
        tree_in_200 = forest_with_200_trees.estimators_[tree_number].tree_
        rows_drawn_in_100 = forest_with_100_trees.estimators_samples_[tree_number]
        rows_drawn_in_200 = forest_with_200_trees.estimators_samples_[tree_number]
        assert list(rows_drawn_in_200) == list(rows_drawn_in_100)
        assert list(tree_in_200.feature) == list(tree_in_100.feature)
        assert list(tree_in_200.threshold) == list(tree_in_100.threshold)
