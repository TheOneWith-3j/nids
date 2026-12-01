"""Uncertainty quantification: how trustworthy are the predicted attack probabilities?

Reliability (calibration) curves, Brier score, log-loss and expected calibration
error (ECE), before and after post-hoc calibration (Platt scaling, isotonic
regression). Calibrators are fitted on the VALIDATION set and evaluated on the test set.
"""
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss


def expected_calibration_error(y, p, bins: int = 10) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    idx = np.clip(np.digitize(p, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.sum() * abs(y[m].mean() - p[m].mean())
    return float(total / len(y))


def _metrics(y, p):
    return {"brier": float(brier_score_loss(y, p)),
            "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])),
            "ece": expected_calibration_error(y, p)}


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def calibrate_and_score(val_p: dict, test_p: dict, y_val, y_test):
    rows, curves = [], {}
    y_val, y_test = np.asarray(y_val), np.asarray(y_test)
    for name in val_p:
        pv, pt = np.asarray(val_p[name], float), np.asarray(test_p[name], float)
        platt = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(pv), y_val)
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(pv, y_val)
        variants = {"raw": pt,
                    "Platt scaling": platt.predict_proba(_logit(pt))[:, 1],
                    "isotonic": iso.predict(pt)}
        for v, p in variants.items():
            rows.append({"model": name, "variant": v, **_metrics(y_test, p)})
            try:
                frac_pos, mean_pred = calibration_curve(y_test, p, n_bins=10, strategy="quantile")
            except ValueError:
                frac_pos, mean_pred = np.array([]), np.array([])
            curves[(name, v)] = (mean_pred, frac_pos)
    return pd.DataFrame(rows), curves
