"""Item 7: imbalance handling - none vs class weights vs undersampling vs SMOTE.

All resampling is applied to the TRAINING data only; validation/test stay untouched.
SMOTE is implemented here (simplified, no extra dependency): synthetic minority
flows are interpolations between a minority flow and one of its k nearest
minority neighbours (neighbours found in log-scaled space).
"""
import time

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .evaluate import basic_metrics
from .models import make_model, signed_log1p
from .preprocessing import cap_xy


def random_undersample(X, y, ratio: float, seed: int):
    """Keep all minority rows and sample the majority to len(minority)/ratio."""
    rng = np.random.default_rng(seed)
    cls, cnt = np.unique(y, return_counts=True)
    mn, mj = cls[np.argmin(cnt)], cls[np.argmax(cnt)]
    i_mn, i_mj = np.where(y == mn)[0], np.where(y == mj)[0]
    keep = rng.choice(i_mj, size=min(len(i_mj), int(len(i_mn) / ratio)), replace=False)
    idx = np.concatenate([i_mn, keep])
    rng.shuffle(idx)
    return X[idx], y[idx]


def smote(X, y, ratio: float, seed: int, k: int = 5, pool: int = 10000, max_new: int = 200000):
    """Oversample the minority class until minority/majority ~= ratio."""
    rng = np.random.default_rng(seed)
    cls, cnt = np.unique(y, return_counts=True)
    mn = cls[np.argmin(cnt)]
    n_new = min(int(ratio * cnt.max()) - int(cnt.min()), max_new)
    if n_new <= 0:
        return X, y
    Xm = X[y == mn]
    if len(Xm) > pool:  # neighbour search on a capped pool keeps it fast
        Xm = Xm[rng.choice(len(Xm), size=pool, replace=False)]
    k = max(1, min(k, len(Xm) - 1))
    Z = StandardScaler().fit_transform(signed_log1p(Xm))
    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z, return_distance=False)[:, 1:]
    base = rng.integers(0, len(Xm), n_new)
    neigh = nbrs[base, rng.integers(0, k, n_new)]
    lam = rng.random((n_new, 1)).astype(np.float32)
    X_new = Xm[base] + lam * (Xm[neigh] - Xm[base])
    X_out = np.vstack([X, X_new.astype(X.dtype)])
    y_out = np.concatenate([y, np.full(n_new, mn, dtype=y.dtype)])
    return X_out, y_out


def imbalance_experiment(best_params: dict, X_train, y_train, X_val, y_val, X_test, y_test,
                         seed: int, n_jobs: int, cap: int, pool: int, models=("Decision Tree", "Random Forest")):
    Xc, yc = cap_xy(X_train, y_train, cap, seed)
    Xtr, ytr = Xc.to_numpy(np.float32), yc.to_numpy()
    Xva, Xte = X_val.to_numpy(np.float32), X_test.to_numpy(np.float32)
    yva, yte = y_val.to_numpy(), y_test.to_numpy()

    print("  [imbalance] building resampled training sets ...")
    Xu, yu = random_undersample(Xtr, ytr, 1.0, seed)
    Xs, ys = smote(Xtr, ytr, 1.0, seed, pool=pool)
    strategies = {
        "none": (Xtr, ytr, False),
        "class weights": (Xtr, ytr, True),
        "random undersampling": (Xu, yu, False),
        "SMOTE (simplified)": (Xs, ys, False),
    }
    rows = []
    for name in models:
        for strat, (Xs_, ys_, weighted) in strategies.items():
            p = dict(best_params[name])
            p["class_weight"] = ("balanced" if name == "Decision Tree" else "balanced_subsample") if weighted else None
            m = make_model(name, seed, n_jobs, **p)
            t0 = time.perf_counter()
            m.fit(Xs_, ys_)
            fit_s = time.perf_counter() - t0
            mv = basic_metrics(yva, m.predict(Xva))
            mt = basic_metrics(yte, m.predict(Xte))
            print(f"  [imbalance] {name} / {strat}: test recall={mt['recall']:.3f} fpr={mt['fpr']:.4f}")
            rows.append({"model": name, "strategy": strat, "train_rows": len(ys_),
                         "train_malicious_share": float(ys_.mean()), "fit_time_s": fit_s,
                         "val_f1": mv["f1"], "test_precision": mt["precision"],
                         "test_recall": mt["recall"], "test_f1": mt["f1"], "test_fpr": mt["fpr"]})
    return pd.DataFrame(rows)
