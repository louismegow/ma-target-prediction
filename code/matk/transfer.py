"""US -> Swiss transfer (coding-plan §7.5, §8.5): US-trained [T] models scored on SIX-listed Swiss firms.

The Swiss data is never used for fitting. A Swiss firm-year of cohort Y is scored by the US model trained on
US cohorts <= Y - 1 - EMBARGO (non-held-out firms), exactly as in the US walk-forward test.

Author: Lou Megow (ADA 2026). AI assistance: Claude (Anthropic), reviewed by the author.
"""
import numpy as np
import pandas as pd

from . import config, models, splits

# transfer model -> registry key whose frozen parameters (results/cv/selected_params.json) are reused
TRANSFER = {"logit_T": "logit_palepu", "hgb_T": "hgb"}


def ch_folds(us, ch, cohorts, embargo=config.EMBARGO):
    """Yield (cohort, US train mask, Swiss test mask); cohorts without any US training data are skipped."""
    held = splits.heldout(us["cik"]).to_numpy()
    for y in cohorts:
        train = (us["cohort"] <= y - 1 - embargo).to_numpy() & ~held
        test = (ch["cohort"] == y).to_numpy()
        if train.any() and test.any():
            assert us.loc[train, "cohort"].max() <= y - 1 - embargo
            yield y, train, test


def score_ch(us, ch, selected, cohorts, label="y_bid", embargo=config.EMBARGO):
    """One row per (transfer model, Swiss firm-year): score and the US training base rate of that fold."""
    feats = config.FEATURES_T
    out = []
    for name, key in TRANSFER.items():
        params = selected[key]["params"]
        for y, tr, te in ch_folds(us, ch, cohorts, embargo):
            pipe = models.make_pipeline(key, params, feats).fit(us.loc[tr, feats], us.loc[tr, label].to_numpy())
            out.append(ch.loc[te, ["isin", "cohort", label]].assign(
                model=name, score=pipe.predict_proba(ch.loc[te, feats])[:, 1], train_rate=us.loc[tr, label].mean()))
    return pd.concat(out, ignore_index=True)


def score_us(us, selected, label="y_bid"):
    """The same [T] models on the US test cohorts: separates the 'fewer features' loss from the 'country' loss."""
    folds = list(splits.walk_forward_folds(us))
    return pd.concat([models.walk_forward(us, folds, selected, [key], label=label, features=config.FEATURES_T,
                                          name=name) for name, key in TRANSFER.items()], ignore_index=True)


def shift_to_rate(prob, rate):
    """Intercept shift of probabilities so that their mean equals `rate` (prior correction to the Swiss base rate).

    Changes Brier and calibration only, not the ranking. Solved by bisection on the logit offset.
    """
    p = np.clip(np.asarray(prob, float), 1e-9, 1 - 1e-9)
    z = np.log(p / (1 - p))
    lo, hi = -20.0, 20.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(z + mid)))).mean() > rate:
            hi = mid
        else:
            lo = mid
    return 1 / (1 + np.exp(-(z + (lo + hi) / 2)))
