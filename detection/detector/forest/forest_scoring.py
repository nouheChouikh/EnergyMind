"""Scoring rows with the trained forest.

  - score_rows: each row's score, from -1 to 0: the lower, the stranger.
  - percent_of_normal_rows_less_strange: how unusual a row is, compared with the learning year's rows: the % of them
    that scored higher, so were less strange ("more unusual than 99.97% of 2018's normal rows").

What a score is: each tree isolates a strange row in a few cuts and an ordinary one in many. The forest averages, over
all its trees, the cuts a row needed (for a row the 8-cut limit stopped in a group, plus an estimate of the cuts it
still needed), and scikit-learn turns that average into
    score = -2^(-average cuts ÷ 10.2)
where 10.2 is the average number of cuts a row needs in a random tree of 256 rows. A row needing exactly 10.2 cuts
scores -0.5; the most ordinary rows need more and score above -0.5 (14 cuts: -0.39); strange rows need fewer and score
toward -1 (3 cuts: -0.82).
"""

import numpy as np  # np.nan: an empty value
import pandas as pd  # tables

from detector.data_formats import FOREST_FEATURES  # the five features' names, in their agreed order


def score_rows(forest, forest_rows):
    """Each row's score from the forest: from -1 to 0, the lower, the stranger.

    forest: the trained forest, as train_forest returns it.
    forest_rows: rows with the five features: a forest table, or the training rows.
    Returns one score per row, with the rows' own labels, so each score stays on its own row.
    A row with an empty feature gets no score (empty). That's a safety net, not a decision: the hourly check sends the
    forest only the rows trust.is_home_row_scorable accepts, and trust is never decided here. If an incomplete row
    arrives anyway, it gets no score instead of a fake one or a crash.
    """
    # Start with every score empty: one per row, with the rows' labels.
    scores = pd.Series(np.nan, index=forest_rows.index)
    # The rows that have all five features (notna: "is it filled in?"; all(axis=1): all five, row by row).
    is_complete = forest_rows[FOREST_FEATURES].notna().all(axis=1)
    # scikit-learn stops with an error if asked to score zero rows, so an hour with no complete row keeps every
    # score empty.
    if is_complete.any():
        # score_samples: scikit-learn's score, from the formula above. (Not decision_function: it keeps the same order
        # but shifts every score up by 0.5.) Only the five features, in their agreed order, as in training.
        scores.loc[is_complete] = forest.score_samples(forest_rows.loc[is_complete, FOREST_FEATURES])
    return scores


def percent_of_normal_rows_less_strange(scores, training_scores):
    """How unusual each row is: the % of the training rows (the normal year) that scored higher, so were less strange.

    scores: the rows' scores (usually the flagged rows of an hour).
    training_scores: the training rows' scores, kept in the trained model.
    Returns one % per row, with the rows' own labels. A flagged row is below T, so its % is at least 99.9.
    Example: training scores -0.40, -0.45, -0.50, -0.55, -0.60 and a row scoring -0.52: three are higher, so 60%.
    """
    percents = []
    for score in scores:  # one row at a time
        # training_scores > score: yes or no for each training row ("did it score higher?"); the mean of yes/no
        # answers is the share of yes; x 100 makes it a %.
        percents.append((training_scores > score).mean() * 100)
    return pd.Series(percents, index=scores.index, dtype=float)
