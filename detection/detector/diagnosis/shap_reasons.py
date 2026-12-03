"""Why a row was flagged: each feature's push toward strange, and the row's two main reasons.

What it does:
  - make_explainer: makes SHAP's explainer for the forest, once per run.
  - pushes_toward_strange: for each flagged row, how many cuts each of the five features took away.
  - two_main_reasons: for each flagged row, the features with the biggest and the second-biggest push.

Why it exists: the forest gives each row one number, its average cuts over all the trees (the fewer cuts, the
stranger the row), but never says which value made the row strange. SHAP splits that number fairly into one share per
feature, like splitting a restaurant bill by what each friend ordered. The diagnosis reads the two biggest shares as
the row's reasons.

How the shares work, on a real 2018 row (H038 on 30 October 2018 at 23:00, using 20 times its usual): an average row
needs 12.07 cuts and this row needed 5.03, so 7.04 fewer. SHAP splits those 7.04 cuts among the five features:
consumption took away the most (2.088), then the voltage gap (2.015). The shares always add up to the difference.

Choices:
  - A push is a feature's share with its sign flipped. SHAP's share is below 0 when a feature takes cuts away (makes
    the row stranger); flipped, the strongest reason is the biggest number, which reads more naturally.
  - The explainer is made once per run, by the caller, then reused every hour: making it reads every tree of the
    forest, which takes about 12 seconds for our 1,600 trees.
"""

import pandas as pd  # tables
import shap  # SHAP: splits a model's answer for one row into one share per feature

from detector.data_formats import FOREST_FEATURES  # the five features, in the forest's order

REASON_COLUMNS = ["main_reason", "second_reason"]  # the two columns two_main_reasons returns


def make_explainer(forest):
    """SHAP's explainer for the forest. Make it once per run and reuse it every hour: making it reads every tree of
    the forest (about 12 seconds for our 1,600 trees)."""
    return shap.TreeExplainer(forest)  # TreeExplainer: SHAP's exact and fast method for forests of trees


def pushes_toward_strange(explainer, flagged_rows):
    """For each flagged row, the push of each of the five features: how many cuts it took away. Above 0, the feature
    made the row stranger; below 0, it made the row look more ordinary.

    explainer: made by make_explainer, from the forest that flagged the rows.
    flagged_rows: forest-table rows (they hold the five features).
    Returns a table with flagged_rows' row labels and one column per feature, in FOREST_FEATURES' order.
    """
    if flagged_rows.empty:
        # An hour with no flagged row: nothing to explain (SHAP can't be asked about zero rows).
        return pd.DataFrame(columns=FOREST_FEATURES, dtype=float)
    # SHAP's shares, one row of five per flagged row: below 0 when a feature took cuts away.
    shares = explainer.shap_values(flagged_rows[FOREST_FEATURES])
    # The pushes are the shares with their sign flipped, so the strongest reason is the biggest number.
    return pd.DataFrame(-shares, index=flagged_rows.index, columns=FOREST_FEATURES)


def two_main_reasons(pushes):
    """For each row of pushes, its main reason (the feature with the biggest push) and its second reason (the
    feature with the next biggest). Returns a table with the pushes' row labels and the columns of REASON_COLUMNS."""
    main_reasons = []
    second_reasons = []
    for row_label, row_pushes in pushes.iterrows():  # one row at a time: its label, then its five pushes
        # nlargest(2): the two biggest pushes, biggest first; .index: the features they belong to.
        two_biggest = row_pushes.nlargest(2).index
        main_reasons.append(two_biggest[0])
        second_reasons.append(two_biggest[1])
    return pd.DataFrame({"main_reason": main_reasons, "second_reason": second_reasons}, index=pushes.index)
