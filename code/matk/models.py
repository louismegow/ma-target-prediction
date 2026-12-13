"""Model registry, preprocessing pipelines and dev-CV tuning (coding-plan §5.5, §7.2-7.3).

Only long-established scikit-learn API. Preprocessing is fitted inside each Pipeline, i.e. on the training fold.

Author: Lou Megow (ADA 2026). AI assistance: Claude Code (Anthropic), reviewed by the author.
"""
import ast
import itertools
import time

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from . import config

SEED = config.SEED
_SK = tuple(int(x) for x in sklearn.__version__.split(".")[:2])


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to its training-fold quantiles (NaN kept)."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


def make_logit(kind, C=1.0, class_weight=None):
    """Logistic regression that works before and after scikit-learn 1.8 (which deprecated `penalty`)."""
    if kind == "none":
        if _SK >= (1, 8):
            return LogisticRegression(C=np.inf, max_iter=5000, class_weight=class_weight)
        return LogisticRegression(penalty=None, max_iter=5000, class_weight=class_weight)
    if _SK >= (1, 8):
        return LogisticRegression(l1_ratio=1.0, solver="saga", C=C, max_iter=5000, class_weight=class_weight,
                                  random_state=SEED)
    return LogisticRegression(penalty="l1", solver="saga", C=C, max_iter=5000, class_weight=class_weight,
                              random_state=SEED)


def preprocess(features, impute, scale):
    """Winsorize continuous ratios; impute (median + missing indicators) and scale only where the model needs it."""
    cont = [c for c in features if c in config.WINSORIZE]
    rest = [c for c in features if c not in config.WINSORIZE]
    steps = [("winsor", ColumnTransformer([("w", Winsorizer(), cont), ("p", "passthrough", rest)]))]
    if impute:
        steps.append(("impute", SimpleImputer(strategy="median", add_indicator=True)))
    if scale:
        steps.append(("scale", StandardScaler()))
    return steps


def _grid(**axes):
    keys = list(axes)
    return [dict(zip(keys, vals)) for vals in itertools.product(*axes.values())]


SIC_DIVS = [c for c in config.FEATURES_FULL if c.startswith("sic_div_")]

# key -> (features, builder(params) -> estimator, grid, impute, scale, simplicity(params) for tie-breaks)
REGISTRY = {
    "logit_palepu": (config.FEATURES_P + SIC_DIVS, lambda p: make_logit("none"), [{}], True, True, lambda p: 0),
    "logit_l1": (config.FEATURES_FULL,
                 lambda p: make_logit("l1", p["C"], p["class_weight"]),
                 _grid(C=[0.01, 0.03, 0.1, 0.3, 1], class_weight=[None, "balanced"]), True, True,
                 lambda p: (p["C"], p["class_weight"] is not None)),
    "tree": (config.FEATURES_FULL,
             lambda p: DecisionTreeClassifier(max_depth=p["max_depth"], min_samples_leaf=200,
                                              class_weight=p["class_weight"], random_state=SEED),
             _grid(max_depth=[3, 4, 5], class_weight=[None, "balanced"]), True, False,
             lambda p: (p["max_depth"], p["class_weight"] is not None)),
    "rf": (config.FEATURES_FULL,
           lambda p: RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED, **p),
           _grid(max_depth=[6, 10, None], min_samples_leaf=[20, 100], max_features=["sqrt", 0.3],
                 class_weight=[None, "balanced_subsample"]), True, False,
           lambda p: (p["max_depth"] or 99, -p["min_samples_leaf"], p["max_features"] == 0.3,
                      p["class_weight"] is not None)),
    "ada": (config.FEATURES_FULL,
            lambda p: AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=2), n_estimators=300,
                                         learning_rate=p["learning_rate"], random_state=SEED),
            _grid(learning_rate=[0.05, 0.2]), True, False, lambda p: p["learning_rate"]),
    "hgb": (config.FEATURES_FULL,
            lambda p: HistGradientBoostingClassifier(max_iter=600, early_stopping=True, validation_fraction=0.15,
                                                     n_iter_no_change=30, scoring="loss", random_state=SEED, **p),
            _grid(learning_rate=[0.03, 0.1], max_leaf_nodes=[15, 31], min_samples_leaf=[50, 200],
                  l2_regularization=[0.0, 1.0], class_weight=[None, "balanced"]), False, False,
            lambda p: (p["max_leaf_nodes"], -p["min_samples_leaf"], -p["l2_regularization"],
                       p["class_weight"] is not None, p["learning_rate"])),
    "mlp": (config.FEATURES_FULL,
            lambda p: MLPClassifier(hidden_layer_sizes=tuple(p["hidden"]), alpha=p["alpha"], early_stopping=True,
                                    validation_fraction=0.15, max_iter=300, random_state=SEED),
            _grid(hidden=[(32,), (64, 32)], alpha=[1e-4, 1e-3, 1e-2]), True, True,
            lambda p: (len(p["hidden"]), -p["alpha"])),
}
REGISTRY["hgb_palepu"] = (config.FEATURES_P,) + REGISTRY["hgb"][1:]


def make_pipeline(key, params, features=None):
    """Registry model `key` with `params`; `features` overrides its feature list (ablations, transfer)."""
    feats, build, _, impute, scale, _ = REGISTRY[key]
    return Pipeline(preprocess(features or feats, impute, scale) + [("model", build(params))])


def _fit_score(key, params, cohort, X_tr, y_tr, X_va, y_va):
    t = time.time()
    pipe = make_pipeline(key, params).fit(X_tr, y_tr)
    s = pipe.predict_proba(X_va)[:, 1]
    return {"model": key, "params": repr(params), "cohort": cohort, "pr_auc": average_precision_score(y_va, s),
            "roc_auc": roc_auc_score(y_va, s), "base_rate": y_va.mean(), "seconds": time.time() - t}


def tune(panel, folds, keys, log=None, n_jobs=-1):
    """Every config of every model on every dev fold. Returns one row per (model, config, fold)."""
    folds = list(folds)
    rows = []
    for key in keys:
        feats, _, grid, *_ = REGISTRY[key]
        t = time.time()
        jobs = [delayed(_fit_score)(key, p, c, panel.loc[tr, feats], panel.loc[tr, "y_bid"].to_numpy(),
                                    panel.loc[va, feats], panel.loc[va, "y_bid"].to_numpy())
                for p in grid for c, tr, va in folds]
        # RF already uses every core; run its configs one after another
        rows += Parallel(n_jobs=1 if key == "rf" else n_jobs)(jobs)
        if log:
            log.info("%s: %d configs x %d folds in %.0f s", key, len(grid), len(folds), time.time() - t)
    return pd.DataFrame(rows)


def select(cv):
    """Best mean dev PR-AUC per model; exact ties go to the simpler config (registry order of simplicity)."""
    mean = cv.groupby(["model", "params"], as_index=False).agg(
        pr_auc=("pr_auc", "mean"), pr_auc_sd=("pr_auc", "std"), roc_auc=("roc_auc", "mean"),
        seconds=("seconds", "sum"))
    out = {}
    for key, g in mean.groupby("model"):
        simple = REGISTRY[key][5]
        g = g.assign(simplicity=g["params"].map(lambda s: simple(ast.literal_eval(s))))
        tied = g[np.isclose(g["pr_auc"], g["pr_auc"].max(), rtol=0, atol=1e-12)]
        best = tied.iloc[sorted(range(len(tied)), key=lambda i: tied["simplicity"].iloc[i])[0]]
        out[key] = {"params": ast.literal_eval(best["params"]), "dev_pr_auc": round(best["pr_auc"], 4),
                    "dev_pr_auc_sd": round(best["pr_auc_sd"], 4), "dev_roc_auc": round(best["roc_auc"], 4)}
    return out, mean


def _fit_predict(key, params, cohort, X_tr, y_tr, X_te, features=None):
    t = time.time()
    s = make_pipeline(key, params, features).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    return key, cohort, s, y_tr.mean(), time.time() - t


def walk_forward(panel, folds, selected, keys, label="y_bid", log=None, n_jobs=-1, features=None, name=None):
    """Refit each model with its frozen params on every walk-forward fold and score the test cohort.

    Rows with a missing label are left out of training (and of the test rows). `features`/`name` run one
    registry model on another feature list under another name (ablations). Returns one row per
    (model, test firm-year): score and the training base rate of that fold.
    """
    folds = list(folds)
    out = []
    for key in keys:
        feats, params = features or REGISTRY[key][0], selected[key]["params"]
        known = panel[label].notna().to_numpy()
        folds_k = [(c, tr & known, te & known) for c, tr, te in folds]
        t = time.time()
        jobs = [delayed(_fit_predict)(key, params, c, panel.loc[tr, feats], panel.loc[tr, label].to_numpy(),
                                      panel.loc[te, feats], features) for c, tr, te in folds_k]
        for k, c, s, rate, sec in Parallel(n_jobs=1 if key == "rf" else n_jobs)(jobs):
            k = name or k
            te = dict((f[0], f[2]) for f in folds_k)[c]
            out.append(panel.loc[te, ["fy_id", "cik", "cohort", label]].assign(
                model=k, score=s, train_rate=rate, seconds=sec))
        if log:
            log.info("%s: %d test cohorts in %.0f s", key, len(folds), time.time() - t)
    return pd.concat(out, ignore_index=True)
