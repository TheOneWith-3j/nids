"""Item 3: choose the decision threshold on the validation set for a target FPR."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from .evaluate import basic_metrics


def threshold_for_fpr(y_val, s_val, target_fpr: float) -> float:
    """Highest-recall threshold whose VALIDATION false-positive rate <= target."""
    fpr, tpr, thr = roc_curve(y_val, s_val)
    ok = np.where(fpr <= target_fpr)[0]
    i = ok[np.argmax(tpr[ok])]
    return float(thr[i])


def threshold_table(val_scores: dict, test_scores: dict, y_val, y_test, targets):
    rows = []
    for name in val_scores:
        for t in targets:
            thr = threshold_for_fpr(y_val, val_scores[name], t)
            mv = basic_metrics(y_val, (val_scores[name] >= thr).astype(int))
            mt = basic_metrics(y_test, (test_scores[name] >= thr).astype(int))
            rows.append({"model": name, "target_fpr": t, "threshold": thr,
                         "val_fpr": mv["fpr"], "test_fpr": mt["fpr"],
                         "test_recall": mt["recall"], "test_precision": mt["precision"],
                         "test_f1": mt["f1"]})
    return pd.DataFrame(rows)
