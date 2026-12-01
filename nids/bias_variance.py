"""Bias-variance and regularisation analysis (course topics: bias-variance, regularisation, trees).

* validation_curves : train vs validation F1 while one complexity knob changes
                      (tree depth, min_samples_leaf, number of trees)
* learning_curves   : train vs validation F1 as the training set grows
* decomposition     : empirical bias^2 / variance of the predicted attack probability,
                      estimated from B bootstrap-trained models (squared-error loss):
                          mean_b (p_b - y)^2 = (mean_b p_b - y)^2 + Var_b(p_b)
                      i.e. expected squared error = bias^2 (incl. irreducible noise) + variance.
All of it uses the TRAINING and VALIDATION sets only (never the test set).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .models import make_model
from .preprocessing import cap_xy


def _f1(y, p):
    return float(f1_score(y, p, zero_division=0))


def validation_curves(best, Xtr, ytr, Xva, yva, seed, n_jobs, depths, leaves, trees):
    rows = []

    def run(curve, name, param, values, override=None):
        for v in values:
            p = {**best[name], **(override or {}), param: v}
            m = make_model(name, seed, n_jobs, **p)
            m.fit(Xtr, ytr)
            rows.append({"curve": curve, "value": float(v),
                         "train_f1": _f1(ytr, m.predict(Xtr)), "val_f1": _f1(yva, m.predict(Xva))})
            print(f"  [validation curve] {curve} = {v}: val F1={rows[-1]['val_f1']:.4f}")

    run("Decision Tree: max_depth", "Decision Tree", "max_depth", depths)
    run("Decision Tree: min_samples_leaf (no depth limit)", "Decision Tree", "min_samples_leaf",
        leaves, override={"max_depth": None})
    run("Random Forest: n_estimators", "Random Forest", "n_estimators", trees)
    return pd.DataFrame(rows)


def learning_curves(best, Xtr, ytr, Xva, yva, fracs, seed, n_jobs, rf_trees=50):
    specs = {"Decision Tree": best["Decision Tree"],
             "Random Forest": {**best["Random Forest"],
                               "n_estimators": min(best["Random Forest"].get("n_estimators", rf_trees), rf_trees)}}
    rows = []
    for name, p in specs.items():
        for f in fracs:
            Xs, ys = cap_xy(Xtr, ytr, max(int(f * len(Xtr)), 50), seed)
            m = make_model(name, seed, n_jobs, **p)
            m.fit(Xs, ys)
            rows.append({"model": name, "train_rows": len(Xs),
                         "train_f1": _f1(ys, m.predict(Xs)), "val_f1": _f1(yva, m.predict(Xva))})
            print(f"  [learning curve] {name} n={len(Xs)}: val F1={rows[-1]['val_f1']:.4f}")
    return pd.DataFrame(rows)


def decomposition(best, Xtr, ytr, Xva, yva, n_boot, seed, n_jobs, rf_trees=30):
    """Bias^2 / variance of predicted probabilities over bootstrap-trained models."""
    dt = {**best["Decision Tree"], "class_weight": None}   # class weights would shift probabilities
    rf = {**best["Random Forest"], "class_weight": None,
          "n_estimators": min(best["Random Forest"].get("n_estimators", rf_trees), rf_trees)}
    specs = {
        "Decision Tree (depth 3: high bias)": ("Decision Tree", {**dt, "max_depth": 3}),
        "Decision Tree (tuned)": ("Decision Tree", dt),
        "Decision Tree (unpruned: high variance)": ("Decision Tree", {**dt, "max_depth": None, "min_samples_leaf": 1}),
        "Random Forest (tuned)": ("Random Forest", rf),
    }
    rng = np.random.default_rng(seed)
    probs = {k: [] for k in specs}
    n = len(Xtr)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        Xb, yb = Xtr.iloc[idx], ytr.iloc[idx]
        for k, (name, p) in specs.items():
            m = make_model(name, seed + b, n_jobs, **p)
            m.fit(Xb, yb)
            probs[k].append(m.predict_proba(Xva)[:, 1])
        print(f"  [bias-variance] bootstrap {b + 1}/{n_boot}")
    y = yva.to_numpy().astype(float)
    rows = []
    for k, plist in probs.items():
        P = np.vstack(plist)
        mean = P.mean(axis=0)
        rows.append({"model": k, "expected_sq_error": float(((P - y) ** 2).mean()),
                     "bias_sq": float(((mean - y) ** 2).mean()),
                     "variance": float(P.var(axis=0).mean())})
    return pd.DataFrame(rows)
