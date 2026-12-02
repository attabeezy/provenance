"""Shared detector utilities: folk-classifier fitting, thresholds, CIs.

Used by experiments/e3_detector.py, e5_vintage.py and meta_audit.py.
"""
import math

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ..features import FEATURE_KEYS


def matrix(rows):
    return np.array([[float(r[k]) for k in FEATURE_KEYS] for r in rows])


def stack_folk(ai_rows, hu_rows):
    """Stack folk-feature matrices and labels for a matched pair."""
    X = np.vstack([matrix(ai_rows), matrix(hu_rows)])
    y = np.array([1] * len(ai_rows) + [0] * len(hu_rows))
    return X, y


def fit_folk(ai_rows, hu_rows):
    """Fit the 9-feature logistic-regression 'folk' classifier.

    Deterministic split (test_size=0.2, random_state=13, stratified).
    Returns scaler, classifier, and the held-out test tensors.
    """
    X, y = stack_folk(ai_rows, hu_rows)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=13, stratify=y)
    scaler = StandardScaler().fit(X_tr)
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(scaler.transform(X_tr), y_tr)
    probs_te = clf.predict_proba(scaler.transform(X_te))[:, 1]
    return {
        "scaler": scaler, "clf": clf,
        "X_te": X_te, "y_te": y_te, "probs_te": probs_te,
        "weights": {k: float(c) for k, c in zip(FEATURE_KEYS, clf.coef_[0])},
    }


def threshold_for_tpr(y_te, probs, tpr_target):
    """Probability threshold achieving a target TPR on positive test rows."""
    pos = sorted(probs[y_te == 1])
    k = int(np.ceil(tpr_target * len(pos)))
    return pos[-k] if k > 0 else pos[0]


def fpr_at(scores, thr):
    """Fraction of scores at or above the threshold (scores of negatives)."""
    return float(np.mean(scores >= thr))


def wilson(k, n, z=1.96):
    """Wilson score interval for a proportion, as (lo, hi)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (round(max(0.0, center - half), 4),
            round(min(1.0, center + half), 4))


def prop_with_ci(k, n):
    """Proportion with Wilson 95% CI: {'rate', 'ci_lo', 'ci_hi', 'n'}."""
    lo, hi = wilson(k, n)
    return {"rate": round(k / n, 4) if n else 0.0,
            "ci_lo": lo, "ci_hi": hi, "n": n}


def bootstrap_auc_ci(y, scores, n_boot=1000, seed=13):
    """Percentile bootstrap 95% CI for AUC over stratified resampling."""
    y = np.asarray(y)
    scores = np.asarray(scores)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        ps = rng.choice(pos, len(pos), replace=True)
        ns = rng.choice(neg, len(neg), replace=True)
        yy = np.concatenate([np.ones(len(ps)), np.zeros(len(ns))])
        ss = np.concatenate([scores[ps], scores[ns]])
        aucs.append(roc_auc_score(yy, ss))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))
