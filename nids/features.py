"""Item 8: feature analysis - importance methods, selection and PCA vs top-k features."""
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .evaluate import basic_metrics
from .models import make_model, signed_log1p
from .preprocessing import cap_xy


def feature_rankings(models: dict, X_train, y_train, X_val, y_val, seed: int,
                     mi_cap: int, perm_cap: int, perm_repeats: int):
    """Importance scores from four views. Impurity uses the training data, mutual
    information a training subsample, permutation importance the VALIDATION set
    (never the test set)."""
    rank = pd.DataFrame(index=list(X_train.columns))
    rank["rf_impurity"] = models["Random Forest"].feature_importances_
    rank["dt_impurity"] = models["Decision Tree"].feature_importances_
    Xs, ys = cap_xy(X_train, y_train, mi_cap, seed)
    rank["mutual_info"] = mutual_info_classif(Xs, ys, random_state=seed)
    Xv, yv = cap_xy(X_val, y_val, perm_cap, seed)
    for tag, name in (("rf", "Random Forest"), ("dt", "Decision Tree")):
        print(f"  [features] permutation importance ({name}) ...")
        r = permutation_importance(models[name], Xv, yv, scoring="f1",
                                   n_repeats=perm_repeats, random_state=seed, n_jobs=1)
        rank[f"perm_{tag}"] = r.importances_mean
    rho, p = stats.spearmanr(rank["rf_impurity"], rank["perm_rf"])
    return rank, {"spearman_rf_impurity_vs_permutation": float(rho), "p_value": float(p)}


def selection_curve(rank, X_train, y_train, X_val, y_val, X_test, y_test, best_params: dict,
                    ks, cap: int, seed: int, n_jobs: int, rf_trees: int = 50):
    """Test performance with only the top-k features chosen by each method, and
    with k PCA components. Rankings never use the test set."""
    Xtr, ytr = cap_xy(X_train, y_train, cap, seed)
    n = Xtr.shape[1]
    ks = sorted({k for k in ks if k < n} | {n})
    orders = {
        "RF impurity": rank["rf_impurity"].sort_values(ascending=False).index.tolist(),
        "Mutual information": rank["mutual_info"].sort_values(ascending=False).index.tolist(),
        "Permutation (RF)": rank["perm_rf"].sort_values(ascending=False).index.tolist(),
    }
    params = {"Decision Tree": best_params["Decision Tree"],
              "Random Forest": {**best_params["Random Forest"],
                                "n_estimators": min(best_params["Random Forest"].get("n_estimators", rf_trees), rf_trees)}}
    ytr_n, yva_n, yte_n = ytr.to_numpy(), y_val.to_numpy(), y_test.to_numpy()
    rows = []

    def fit_eval(method, k, Ftr, Fva, Fte):
        for name, p in params.items():
            m = make_model(name, seed, n_jobs, **p)
            m.fit(Ftr, ytr_n)
            mv = basic_metrics(yva_n, m.predict(Fva))
            mt = basic_metrics(yte_n, m.predict(Fte))
            rows.append({"method": method, "k": k, "model": name, "val_f1": mv["f1"],
                         "test_f1": mt["f1"], "test_recall": mt["recall"], "test_fpr": mt["fpr"]})
        print(f"  [features] {method} k={k} done")

    for method, order in orders.items():
        for k in ks:
            cols = order[:k]
            fit_eval(method, k, Xtr[cols].to_numpy(), X_val[cols].to_numpy(), X_test[cols].to_numpy())

    pca = Pipeline([("log", FunctionTransformer(signed_log1p, validate=False)),
                    ("scale", StandardScaler()),
                    ("pca", PCA(n_components=n, random_state=seed))]).fit(Xtr)
    Ptr, Pva, Pte = pca.transform(Xtr), pca.transform(X_val), pca.transform(X_test)
    for k in ks:
        fit_eval("PCA", k, Ptr[:, :k], Pva[:, :k], Pte[:, :k])
    return pd.DataFrame(rows)
