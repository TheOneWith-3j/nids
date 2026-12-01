"""Model definitions, hyper-parameter grids and validation-based tuning."""
import itertools
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)

GRIDS = {
    "full": {
        "Decision Tree": {
            "max_depth": [5, 10, 15, 20, None],
            "min_samples_leaf": [1, 5],
            "class_weight": [None, "balanced"],
        },
        "Random Forest": {
            "n_estimators": [50, 100],
            "max_depth": [10, 20, None],
            "class_weight": [None, "balanced_subsample"],
        },
    },
    "quick": {
        "Decision Tree": {
            "max_depth": [5, 15, None],
            "min_samples_leaf": [1],
            "class_weight": [None, "balanced"],
        },
        "Random Forest": {
            "n_estimators": [30],
            "max_depth": [10, None],
            "class_weight": [None],
        },
    },
}

# Baselines used by the advanced experiments (item 1)
BASELINE_GRIDS = {
    "full": {
        "Logistic Regression": {"C": [0.1, 1.0, 10.0], "class_weight": [None, "balanced"]},
        "Linear SVM": {"C": [0.1, 1.0], "class_weight": [None, "balanced"]},
        "Dummy (all benign)": {"strategy": ["most_frequent"]},
    },
    "quick": {
        "Logistic Regression": {"C": [1.0], "class_weight": [None, "balanced"]},
        "Linear SVM": {"C": [1.0], "class_weight": [None, "balanced"]},
        "Dummy (all benign)": {"strategy": ["most_frequent"]},
    },
}


def signed_log1p(X):
    """Compress the heavy-tailed CIC-IDS2017 features (keeps the sign)."""
    X = np.asarray(X, dtype=np.float64)
    return np.sign(X) * np.log1p(np.abs(X))


def _scaled(clf):
    # Stateless log transform + StandardScaler fitted on the training data only
    # (inside the Pipeline, so cross-validation never leaks scaling statistics).
    return Pipeline([("log", FunctionTransformer(signed_log1p, validate=False)),
                     ("scale", StandardScaler()),
                     ("clf", clf)])


def make_model(name: str, seed: int, n_jobs: int, **params):
    if name == "Decision Tree":
        return DecisionTreeClassifier(random_state=seed, **params)
    if name == "Random Forest":
        return RandomForestClassifier(random_state=seed, n_jobs=n_jobs, **params)
    if name == "Logistic Regression":
        return _scaled(LogisticRegression(max_iter=300, random_state=seed, **params))
    if name == "Linear SVM":
        return _scaled(LinearSVC(dual=False, max_iter=2000, random_state=seed, **params))
    if name == "Dummy (all benign)":
        return DummyClassifier(random_state=seed, **params)
    raise ValueError(name)


def tune(name, grid, X_train, y_train, X_val, y_val, seed=42, n_jobs=-1):
    """Fit one model per grid point on TRAIN, score on VALIDATION, keep best F1.

    Returns (best_model, best_params, best_fit_seconds, results_dataframe).
    The test set is never touched here.
    """
    keys = list(grid)
    rows, best = [], None
    combos = list(itertools.product(*grid.values()))
    for i, combo in enumerate(combos, start=1):
        params = dict(zip(keys, combo))
        model = make_model(name, seed, n_jobs, **params)
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        fit_s = time.perf_counter() - t0
        pred = model.predict(X_val)
        tn, fp, fn, tp = confusion_matrix(y_val, pred, labels=[0, 1]).ravel()
        f1 = f1_score(y_val, pred, zero_division=0)
        rows.append({**params, "val_f1": f1,
                     "val_recall": recall_score(y_val, pred, zero_division=0),
                     "val_fpr": fp / (fp + tn) if (fp + tn) else 0.0,
                     "train_time_s": fit_s})
        print(f"  [{name}] {i}/{len(combos)} {params} -> val F1={f1:.4f} ({fit_s:.1f}s)")
        if best is None or f1 > best[0]:
            best = (f1, params, model, fit_s)
    return best[2], best[1], best[3], pd.DataFrame(rows)
