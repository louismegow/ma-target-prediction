"""Sample splits (coding-plan §7.1): held-out firms, embargoed dev folds, walk-forward test folds.

Author: Lou Megow (ADA 2026). AI assistance: Claude Code (Anthropic), reviewed by the author.
"""
import hashlib

import pandas as pd

from . import config


def heldout(cik):
    """About 20% of firms, fixed by a hash of the CIK: never used for training or tuning."""
    n = round(1 / config.HOLDOUT_FIRM_SHARE)
    return pd.Series([int(hashlib.md5(f"ada2026-{c}".encode()).hexdigest(), 16) % n == 0 for c in cik],
                     index=cik.index)


def _check(panel, train, cohort, embargo):
    held = heldout(panel["cik"])
    assert not held[train].any(), "a held-out firm is in a training fold"
    assert panel.loc[train, "cohort"].max() <= cohort - 1 - embargo, "embargo violated"


def dev_folds(panel, val_cohorts=config.DEV_VAL_COHORTS, embargo=config.EMBARGO):
    """Yield (cohort, train mask, validation mask). Train: cohorts up to v-1-embargo; both exclude held-out firms."""
    held = heldout(panel["cik"])
    for v in val_cohorts:
        train = (panel["cohort"] <= v - 1 - embargo) & ~held
        val = (panel["cohort"] == v) & ~held
        _check(panel, train, v, embargo)
        yield v, train.to_numpy(), val.to_numpy()


def walk_forward_folds(panel, test_cohorts=config.TEST_COHORTS, embargo=config.EMBARGO):
    """Yield (cohort, train mask, test mask). Test: every firm of cohort Y, held-out firms included."""
    held = heldout(panel["cik"])
    for y in test_cohorts:
        train = (panel["cohort"] <= y - 1 - embargo) & ~held
        test = panel["cohort"] == y
        _check(panel, train, y, embargo)
        yield y, train.to_numpy(), test.to_numpy()


def fold_summary(panel, folds):
    rows = []
    for c, tr, te in folds:
        rows.append({"cohort": c, "train_rows": int(tr.sum()), "train_events": int(panel.loc[tr, "y_bid"].sum()),
                     "train_cohorts": f"{panel.loc[tr, 'cohort'].min()}-{panel.loc[tr, 'cohort'].max()}",
                     "eval_rows": int(te.sum()), "eval_events": int(panel.loc[te, "y_bid"].sum())})
    return pd.DataFrame(rows)
