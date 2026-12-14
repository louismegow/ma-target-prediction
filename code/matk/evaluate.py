"""Test-set evaluation (coding-plan §8): metrics, within-cohort top-k, firm-clustered bootstrap, calibration.

Author: Lou Megow (ADA 2026). AI assistance: Claude Code (Anthropic), reviewed by the author.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from . import config

FRACS = (0.01, 0.05, 0.10)


def expected_hits(y, s, k):
    """Hits among the k highest scores; ties at the cut-off get fractional credit (no arbitrary order)."""
    if k <= 0:
        return 0.0
    order = np.sort(s)[::-1]
    t = order[k - 1]
    above = s > t
    at = s == t
    return y[above].sum() + (k - above.sum()) * y[at].mean()


def precision_at_k(y, s, frac):
    """(hits, k) for the top `frac` of firms by score."""
    k = max(1, int(round(frac * len(y))))
    return expected_hits(np.asarray(y, float), np.asarray(s, float), k), k


def prior_correct(score, train_rate, balanced):
    """Undo class weighting: a balanced model's odds are rescaled to the training base rate (King & Zeng 2001)."""
    if not balanced:
        return score
    s = np.clip(score, 1e-9, 1 - 1e-9)
    odds = s / (1 - s) * train_rate / (1 - train_rate)
    return odds / (1 + odds)


def balanced_models(selected):
    return {k for k, v in selected.items() if str(v["params"].get("class_weight", None)).startswith("balanced")}


def add_prob(pred, selected):
    """Column `prob`: scores of class-weighted models prior-corrected, others unchanged."""
    bal = balanced_models(selected)
    out = pred.copy()
    out["prob"] = out["score"]
    for m in bal & set(out["model"]):
        i = out["model"] == m
        out.loc[i, "prob"] = prior_correct(out.loc[i, "score"].to_numpy(), out.loc[i, "train_rate"].to_numpy(), True)
    return out


def metrics(pred, label="y_bid"):
    """Pooled ROC-AUC, PR-AUC, Brier and Brier skill (vs. the training base rate) per model.

    `brier_raw` uses the model's own scores; `brier` and `brier_skill` use `prob` (prior-corrected for
    class-weighted models). AdaBoost scores are not probabilities, so its Brier is reported but not meaningful.
    """
    rows = []
    for m, g in pred.groupby("model", sort=False):
        y, s, p = g[label].to_numpy(), g["score"].to_numpy(), g["prob"].to_numpy()
        ref = brier_score_loss(y, g["train_rate"].to_numpy())
        rows.append({"model": m, "n": len(g), "positives": int(y.sum()), "base_rate": y.mean(),
                     "roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s),
                     "pr_auc_lift": average_precision_score(y, s) / y.mean(),
                     "brier_raw": brier_score_loss(y, s), "brier_skill_raw": 1 - brier_score_loss(y, s) / ref,
                     "brier": brier_score_loss(y, p), "brier_skill": 1 - brier_score_loss(y, p) / ref})
    return pd.DataFrame(rows).set_index("model")


def per_cohort(pred, label="y_bid"):
    return pred.groupby(["model", "cohort"]).apply(
        lambda g: average_precision_score(g[label], g["score"])).unstack()


def topk_table(pred, fracs=FRACS, label="y_bid"):
    """Precision, recall and lift at the top k% of firms, computed within each cohort and pooled."""
    rows = []
    for (m, c), g in pred.groupby(["model", "cohort"]):
        for f in fracs:
            h, k = precision_at_k(g[label], g["score"], f)
            rows.append({"model": m, "cohort": c, "frac": f, "hits": h, "k": k, "positives": g[label].sum(),
                         "n": len(g)})
    t = pd.DataFrame(rows)
    pooled = t.groupby(["model", "frac"])[["hits", "k", "positives", "n"]].sum().reset_index()
    pooled["cohort"] = "pooled"
    t = pd.concat([t, pooled], ignore_index=True)
    t["precision"] = t["hits"] / t["k"]
    t["recall"] = t["hits"] / t["positives"]
    t["lift"] = t["precision"] / (t["positives"] / t["n"])
    return t


def confusion_at_k(pred, frac=0.05, label="y_bid"):
    """Confusion matrix and F1 when the top `frac` of each cohort is flagged (pooled over cohorts)."""
    t = topk_table(pred, (frac,), label)
    t = t[t["cohort"] == "pooled"].set_index("model")
    tp = t["hits"]
    fp = t["k"] - tp
    fn = t["positives"] - tp
    tn = t["n"] - tp - fp - fn
    out = pd.DataFrame({"TP": tp, "FP": fp, "FN": fn, "TN": tn, "precision": t["precision"], "recall": t["recall"]})
    out["F1"] = 2 * out["precision"] * out["recall"] / (out["precision"] + out["recall"])
    return out


def calibration(pred, models, bins=10, label="y_bid"):
    """Reliability table: mean predicted probability vs. observed rate in score-quantile bins."""
    rows = []
    for m in models:
        g = pred[pred["model"] == m]
        b = pd.qcut(g["prob"].rank(method="first"), bins, labels=False)
        for i, h in g.groupby(b):
            rows.append({"model": m, "bin": int(i) + 1, "mean_prob": h["prob"].mean(), "observed": h[label].mean(),
                         "n": len(h)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- firm-clustered bootstrap

def _wide(pred, label):
    w = pred.pivot_table(index=["fy_id", "cik", "cohort", label], columns="model", values="score").reset_index()
    assert w.notna().all().all(), "every model must score the same firm-years"
    return w


def _stats(y, cohort, S, frac):
    """ROC-AUC, PR-AUC and within-cohort P@frac for each column of S."""
    out = np.empty((S.shape[1], 3))
    cohorts = [np.flatnonzero(cohort == c) for c in np.unique(cohort)]
    for j in range(S.shape[1]):
        s = S[:, j]
        hits = k_sum = 0.0
        for idx in cohorts:
            k = max(1, int(round(frac * len(idx))))
            hits += expected_hits(y[idx], s[idx], k)
            k_sum += k
        out[j] = roc_auc_score(y, s), average_precision_score(y, s), hits / k_sum
    return out


def _one_resample(seed, groups, y, cohort, S, frac):
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(groups), len(groups))
    idx = np.concatenate([groups[i] for i in pick])
    return _stats(y[idx], cohort[idx], S[idx], frac)


def bootstrap(pred, B=1000, seed=config.SEED, ref="logit_palepu", frac=0.05, label="y_bid", n_jobs=-1):
    """95% percentile CIs (firm-clustered: CIKs drawn with replacement) and paired differences vs. `ref`."""
    w = _wide(pred, label)
    models = [m for m in pred["model"].unique()]
    S = w[models].to_numpy()
    y = w[label].to_numpy().astype(float)
    cohort = w["cohort"].to_numpy()
    groups = [np.asarray(v) for v in w.groupby("cik").indices.values()]
    point = _stats(y, cohort, S, frac)
    seeds = np.random.SeedSequence(seed).generate_state(B)
    draws = np.stack(Parallel(n_jobs=n_jobs)(delayed(_one_resample)(int(s), groups, y, cohort, S, frac)
                                             for s in seeds))                      # B x models x 3
    names = ["roc_auc", "pr_auc", f"p_at_{int(frac * 100)}"]
    r = models.index(ref)
    rows = []
    for j, m in enumerate(models):
        for q, name in enumerate(names):
            d = draws[:, j, q] - draws[:, r, q]
            rows.append({"model": m, "metric": name, "estimate": point[j, q],
                         "ci_low": np.percentile(draws[:, j, q], 2.5), "ci_high": np.percentile(draws[:, j, q], 97.5),
                         f"diff_vs_{ref}": point[j, q] - point[r, q],
                         "diff_ci_low": np.percentile(d, 2.5), "diff_ci_high": np.percentile(d, 97.5),
                         "share_diff_le_0": float((d <= 0).mean())})
    return pd.DataFrame(rows)


def permutation_importance_wf(panel, folds, key, params, n_repeats=10, label="y_bid", seed=config.SEED):
    """Permutation importance (drop in test PR-AUC) per walk-forward cohort, averaged over cohorts."""
    from sklearn.inspection import permutation_importance
    from . import models
    feats = models.REGISTRY[key][0]
    rows = []
    for c, tr, te in folds:
        pipe = models.make_pipeline(key, params).fit(panel.loc[tr, feats], panel.loc[tr, label])
        r = permutation_importance(pipe, panel.loc[te, feats], panel.loc[te, label], scoring="average_precision",
                                   n_repeats=n_repeats, random_state=seed, n_jobs=-1)
        rows.append(pd.DataFrame({"feature": feats, "cohort": c, "drop_pr_auc": r.importances_mean}))
    out = pd.concat(rows).groupby("feature")["drop_pr_auc"].agg(["mean", "std"])
    return out.sort_values("mean", ascending=False).assign(model=key)
