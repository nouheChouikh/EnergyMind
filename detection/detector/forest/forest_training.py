"""Training the forest: which rows it learns from, and the forest itself.

Learning calls these once, on the learning year; the hourly check never trains. In this file's order:
  - pick_training_rows: the forest table's rows of trusted, measured home-hours, from the learning year's 29th day;
  - train_forest: one Isolation Forest, with the number of trees it's given, trained on those rows' five features;
  - find_threshold: T, the score below which a row is flagged, from the training rows' scores;
  - rows_flagged_by_forest: the rows a forest flags (those below its own T);
  - share_of_flags_unchanged: of a bigger forest's flags, the share a smaller forest had already flagged;
  - train_forest_with_enough_trees: grows forests with train_forest, doubling the trees until doubling barely changes
    which rows are flagged (judged with the two functions above), and keeps the last forest grown.

How an Isolation Forest learns "normal", without labels: each tree draws ROWS_PER_TREE random rows of its own and
keeps cutting them in two (a random feature, at a random point between its smallest and largest value among the rows
in hand) until each row is alone, or the branch is 8 cuts deep (scikit-learn sets that limit from the 256 rows:
2 to the power 8 = 256). Only the cuts are kept. A strange row is separated in a few cuts; an ordinary one,
surrounded by look-alikes, needs many.
"""

import numpy as np  # np.nan: an empty value
import pandas as pd  # tables, pd.Timedelta (a length of time)
from sklearn.ensemble import IsolationForest  # the forest itself, from scikit-learn

from detector import settings  # the trust names, the 28-day window, the forest's settings
from detector.data_formats import FOREST_FEATURES  # the five features' names, in their agreed order
from detector.forest.forest_scoring import score_rows  # a forest's flags come from its scores


def pick_training_rows(homes_table_with_gap_and_trust, forest_table_of_every_hour):
    """The rows the forest learns from: the forest table's rows whose home row is trusted and measured, from the
    learning year's 29th day on.

    homes_table_with_gap_and_trust: every hour's home rows with their trust state, as replay_learning_year returns them.
    forest_table_of_every_hour: every hour's forest table rows, lined up row by row with the home rows (same order).
    Returns the kept forest table rows (timestamp, home_id, then the five features), numbered from 0.
    Stops with an error if the two tables don't line up, or if a kept row has an empty feature.
    """
    # Check 1: row N of the home rows and row N of the forest table must be the same home at the same hour. If one
    # table were shifted by even one row, every trust state would land on another row's features, and the forest
    # would learn from the wrong rows without any visible error.
    # Each row's name tag (its hour and its home), as a grid of values: to_numpy() keeps only the values, so the two
    # grids are compared position by position (first row with first row...), whatever the rows' labels.
    name_tags_of_home_rows = homes_table_with_gap_and_trust[["timestamp", "home_id"]].to_numpy()
    name_tags_of_forest_rows = forest_table_of_every_hour[["timestamp", "home_id"]].to_numpy()
    are_lined_up = (
        name_tags_of_home_rows.shape == name_tags_of_forest_rows.shape  # the same number of rows
        and (name_tags_of_home_rows == name_tags_of_forest_rows).all()  # the same hour and home on every row
    )
    if not are_lined_up:
        raise ValueError(
            "The home rows and the forest table don't line up: row by row, they must be the same home at the same hour."
        )

    # Which rows the forest may learn from, as one yes/no per row:
    #   trusted: checked and found normal (during learning: no rule caught it, and all five features exist);
    is_trusted = (homes_table_with_gap_and_trust["trust"] == settings.TRUST_TRUSTED).to_numpy()
    #   measured: the meter's own reading, not the utility's estimate (an estimated row is trusted, but never scored);
    is_measured = (homes_table_with_gap_and_trust["estimated"] == 0).to_numpy()
    #   from the 29th day: from 28 days after the learning year's first hour, every usual comes from a full 28-day
    #   window (a median of 3 values is noisier than a median of 20, and the forest shouldn't learn that noise).
    first_hour_of_learning_year = homes_table_with_gap_and_trust["timestamp"].min()
    first_training_hour = first_hour_of_learning_year + pd.Timedelta(days=settings.USUAL_WINDOW_DAYS)
    has_full_usual_window = (homes_table_with_gap_and_trust["timestamp"] >= first_training_hour).to_numpy()
    is_kept = is_trusted & is_measured & has_full_usual_window
    # The kept forest table rows, numbered 0, 1, 2... again (reset_index(drop=True)).
    training_rows = forest_table_of_every_hour[is_kept].reset_index(drop=True)

    # Check 2: a trusted, measured row always has its five features (that's what made it trusted). An empty one
    # means something went wrong before, in the features or the trust, and the forest must not learn from it.
    if training_rows[FOREST_FEATURES].isna().to_numpy().any():
        raise ValueError("A training row has an empty feature, though trusted, measured rows always have all five.")
    return training_rows


def train_forest(training_rows, number_of_trees):
    """An Isolation Forest of number_of_trees trees, trained on the training rows' five features.

    training_rows: rows with the five features, as pick_training_rows returns them (the name tag is left out: the
      forest only ever sees the features).
    number_of_trees: how many trees to grow.
    Each tree learns from ROWS_PER_TREE random rows of its own, and every random choice starts from FOREST_SEED, so
    the same rows and the same number of trees always give the same forest. Asked for more trees with the same seed,
    it grows the same first trees, then new ones: scikit-learn draws one starting number per tree, in order, from the
    seed.
    """
    forest = IsolationForest(
        n_estimators=number_of_trees,  # scikit-learn calls the trees "estimators"
        # On fewer rows than ROWS_PER_TREE (a small test street), each tree takes them all: asking for more rows than
        # exist would only give a warning.
        max_samples=min(settings.ROWS_PER_TREE, len(training_rows)),
        random_state=settings.FOREST_SEED,  # scikit-learn calls the seed "random_state"
    )
    # Not used: scikit-learn's own flagging (its "contamination" setting and predict()). Learning sets T itself,
    # from the training rows' scores.
    # fit(): grow the trees, from the five features only, in their agreed order (scoring will give the same columns).
    forest.fit(training_rows[FOREST_FEATURES])
    return forest


def find_threshold(scores_of_training_rows):
    """T, the score below which a row is flagged: set where SHARE_OF_TRAINING_ROWS_BELOW_THRESHOLD (0.1%) of the
    training rows' scores fall below it.

    scores_of_training_rows: the training rows' scores, as score_rows returns them.
    Learning treats its training rows as normal, so each one below T would be a false alarm: T allows 1 in 1,000.
    """
    # quantile(share): the score with that share of the scores below it. When it falls between two scores, it lies
    # between them: on 2,000 scores, 0.1% is 2 scores below T, so T lies between the 2nd and the 3rd lowest.
    return float(scores_of_training_rows.quantile(settings.SHARE_OF_TRAINING_ROWS_BELOW_THRESHOLD))


def rows_flagged_by_forest(forest, training_rows):
    """The training rows this forest flags: those that score below this forest's own T (its lowest 0.1%).
    Returns their row labels, as a set (labels in no particular order)."""
    scores = score_rows(forest, training_rows)
    threshold = find_threshold(scores)
    return set(scores.index[scores < threshold])


def share_of_flags_unchanged(flagged_by_smaller_forest, flagged_by_bigger_forest):
    """Of the rows the bigger forest flags, the share the smaller forest had already flagged, from 0 to 1.
    Both are sets of row labels, as rows_flagged_by_forest returns them.
    """
    # A forest flags nothing when its lowest scores are all equal (rows all alike, as on a small made-up street; never
    # on a real year). Two forests that flag nothing agree completely; if only the bigger one flags nothing, none of
    # its flags can match.
    if not flagged_by_bigger_forest:
        return 1.0 if not flagged_by_smaller_forest else 0.0
    flagged_by_both = flagged_by_smaller_forest & flagged_by_bigger_forest  # "&" on two sets: the rows in both
    return len(flagged_by_both) / len(flagged_by_bigger_forest)


def train_forest_with_enough_trees(training_rows):
    """The forest learning keeps, grown with enough trees: start at STARTING_NUMBER_OF_TREES and double, with the same
    seed, until doubling barely changes which rows are flagged. Keeps the last forest grown (the bigger one).

    "Barely changes": at least SHARE_OF_FLAGS_UNCHANGED_TO_STOP (95%) of the bigger forest's flagged rows were already
    flagged by the smaller one. Same seed: the bigger forest is the smaller one plus as many new trees, so only the new
    trees' luck can change the flags. The doubling never goes past MAXIMUM_NUMBER_OF_TREES.
    training_rows: the rows the forest learns from, as pick_training_rows returns them.
    Returns (forest, tree_doubling_results):
      forest: the last forest grown, the one learning keeps (it isn't grown again);
      tree_doubling_results: one row per number of trees tried (number_of_trees, and share_of_flags_unchanged, empty
        for the first number, which has nothing to compare with). It shows how the flags settled, or by how much they
        still moved at the maximum.
    """
    # The first forest, with the starting number of trees: the one kept so far.
    number_of_trees = settings.STARTING_NUMBER_OF_TREES
    kept_forest = train_forest(training_rows, number_of_trees)
    flagged_by_kept_forest = rows_flagged_by_forest(kept_forest, training_rows)
    tree_doubling_results = [{"number_of_trees": number_of_trees, "share_of_flags_unchanged": np.nan}]

    # Double while the doubled number stays within the maximum (100, 200, 400, 800, 1,600 at most).
    while number_of_trees * 2 <= settings.MAXIMUM_NUMBER_OF_TREES:
        number_of_trees = number_of_trees * 2
        bigger_forest = train_forest(training_rows, number_of_trees)
        flagged_by_bigger_forest = rows_flagged_by_forest(bigger_forest, training_rows)
        share = share_of_flags_unchanged(flagged_by_kept_forest, flagged_by_bigger_forest)
        tree_doubling_results.append({"number_of_trees": number_of_trees, "share_of_flags_unchanged": share})
        # The bigger forest is kept now: settled or not, it has the most trees, so the least luck.
        kept_forest = bigger_forest
        flagged_by_kept_forest = flagged_by_bigger_forest
        if share >= settings.SHARE_OF_FLAGS_UNCHANGED_TO_STOP:
            break  # settled: stop doubling, and keep this forest

    return kept_forest, pd.DataFrame(tree_doubling_results)
