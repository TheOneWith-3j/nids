"""Item 4: which attacks are missed, and what do missed / falsely flagged flows look like?"""
import pandas as pd


def analyze_errors(X_test, y_test, labels_test, pred, top_features):
    pred = pd.Series(pred, index=y_test.index)
    groups = {
        "TP (attack caught)": (y_test == 1) & (pred == 1),
        "FN (attack missed)": (y_test == 1) & (pred == 0),
        "TN (benign ok)": (y_test == 0) & (pred == 0),
        "FP (false alarm)": (y_test == 0) & (pred == 1),
    }
    total = labels_test[y_test == 1].value_counts()
    missed = labels_test[groups["FN (attack missed)"]].value_counts()
    by_attack = pd.DataFrame({"n_test_flows": total, "missed": missed}).fillna(0)
    by_attack["missed"] = by_attack["missed"].astype(int)
    by_attack["n_test_flows"] = by_attack["n_test_flows"].astype(int)
    by_attack["miss_rate"] = by_attack["missed"] / by_attack["n_test_flows"]
    by_attack = by_attack.sort_values("miss_rate", ascending=False)

    profile = pd.DataFrame({g: X_test.loc[m, top_features].median() for g, m in groups.items()})
    profile.insert(0, "feature", profile.index)

    fp_ports = None
    if "Destination Port" in X_test.columns and groups["FP (false alarm)"].any():
        fp_ports = (X_test.loc[groups["FP (false alarm)"], "Destination Port"]
                    .astype(int).value_counts().head(8).rename_axis("port").reset_index(name="false_alarms"))
    return by_attack.reset_index(names="attack"), profile.reset_index(drop=True), fp_ports
