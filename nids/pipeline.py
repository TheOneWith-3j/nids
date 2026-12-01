"""End-to-end experiment: load -> clean -> split -> tune -> test -> report."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.tree import export_text

from . import plots
from .config import LABEL_COL, SYNTHETIC_DATA_DIR
from .data import load_raw
from .evaluate import evaluate, per_attack_detection
from .models import GRIDS, tune
from .preprocessing import clean, split_data
from .synthetic import generate_synthetic


def _md_table(df: pd.DataFrame, floatfmt="{:.4f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        out.append("| " + " | ".join(
            floatfmt.format(v) if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(out)


def run(args) -> dict:
    out = Path(args.output_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir(exist_ok=True)

    # 1. Data ---------------------------------------------------------------
    if args.synthetic:
        print(f"[1/6] Generating SYNTHETIC demo data ({args.n_synthetic:,} rows) ...")
        data_dir = generate_synthetic(SYNTHETIC_DATA_DIR, n_rows=args.n_synthetic, seed=args.seed)
        sample_frac = 1.0
    else:
        data_dir, sample_frac = args.data_dir, args.sample_frac
        print(f"[1/6] Loading CIC-IDS2017 from {data_dir} (sample_frac={sample_frac}) ...")
    raw = load_raw(data_dir, sample_frac=sample_frac, seed=args.seed)

    # 2. Cleaning -------------------------------------------------------------
    print("[2/6] Cleaning ...")
    df, report = clean(raw, drop_dest_port=args.drop_dest_port)
    del raw
    label_counts = df[LABEL_COL].value_counts()
    label_counts.to_csv(out / "class_distribution.csv", header=["count"])
    plots.plot_class_distribution(label_counts, out / "figures" / "class_distribution.png")
    print(f"      {report['rows_raw']:,} raw -> {report['rows_clean']:,} clean rows "
          f"({report['benign_rows']:,} benign / {report['malicious_rows']:,} malicious)")

    # 3. Split ------------------------------------------------------------------
    print("[3/6] Stratified train / validation / test split (60/20/20) ...")
    s = split_data(df, seed=args.seed)
    X_train, y_train = s["X_train"], s["y_train"]
    X_val, y_val = s["X_val"], s["y_val"]
    X_test, y_test = s["X_test"], s["y_test"]
    sizes = {"train": len(X_train), "validation": len(X_val), "test": len(X_test)}
    print(f"      sizes: {sizes}; constant columns removed: {s['constant_columns_removed']}")
    del df

    # 4. Tuning on validation set ---------------------------------------------
    grids = GRIDS["quick" if args.quick else "full"]
    models, best_params, tuning = {}, {}, {}
    fit_times = {}
    print("[4/6] Hyper-parameter selection on the validation set ...")
    for name, grid in grids.items():
        m, p, t, res = tune(name, grid, X_train, y_train, X_val, y_val,
                            seed=args.seed, n_jobs=args.n_jobs)
        models[name], best_params[name], fit_times[name], tuning[name] = m, p, t, res
        res.to_csv(out / f"tuning_{name.lower().replace(' ', '_')}.csv", index=False)
        print(f"      best {name}: {p}")

    # 5. Final evaluation (test set used ONCE) ----------------------------------
    print("[5/6] Evaluating on the held-out test set ...")
    metrics, preds, scores, detection, importances = {}, {}, {}, {}, {}
    for name, model in models.items():
        metrics[name], preds[name], scores[name] = evaluate(model, X_test, y_test, fit_times[name])
        detection[name] = per_attack_detection(s["labels_test"], preds[name])
        importances[name] = pd.Series(model.feature_importances_, index=X_train.columns)
        joblib.dump(model, out / "models" / f"{name.lower().replace(' ', '_')}.joblib", compress=3)
        importances[name].sort_values(ascending=False).to_csv(
            out / f"feature_importance_{name.lower().replace(' ', '_')}.csv", header=["importance"])

    comparison = pd.DataFrame(metrics).T
    comparison.to_csv(out / "metrics_comparison.csv")
    det_table = pd.concat(detection, axis=1)
    det_table.to_csv(out / "per_attack_detection.csv")

    with open(out / "decision_tree_rules.txt", "w") as fh:
        fh.write(export_text(models["Decision Tree"], feature_names=list(X_train.columns), max_depth=5))
    with open(out / "metrics.json", "w") as fh:
        json.dump({"best_params": best_params, "metrics": metrics, "split_sizes": sizes,
                   "cleaning": report, "constant_columns_removed": s["constant_columns_removed"],
                   "synthetic_data": bool(args.synthetic)}, fh, indent=2, default=str)

    # 6. Figures + report -----------------------------------------------------
    print("[6/6] Writing figures and report ...")
    f = out / "figures"
    plots.plot_confusion_matrices(metrics, f / "confusion_matrices.png")
    plots.plot_metric_comparison(metrics, f / "metric_comparison.png")
    plots.plot_fpr_fnr(metrics, f / "fpr_fnr.png")
    plots.plot_roc(scores, y_test, f / "roc_curves.png")
    plots.plot_feature_importances(importances, f / "feature_importances.png")
    plots.plot_per_attack(detection, f / "per_attack_detection.png")
    plots.plot_decision_tree(models["Decision Tree"], X_train.columns, f / "decision_tree_top_levels.png")

    show = comparison[["accuracy", "precision", "recall", "f1", "roc_auc", "fpr", "fnr",
                       "train_time_s", "predict_time_s", "total_tree_nodes"]].copy()
    show.insert(0, "model", show.index)
    show["total_tree_nodes"] = show["total_tree_nodes"].astype(int)
    banner = ("> **WARNING: synthetic demo data. These numbers are meaningless for real "
              "network security.**\n\n" if args.synthetic else "")
    top = {n: importances[n].sort_values(ascending=False).head(5).index.tolist() for n in importances}
    det = det_table.copy()
    det.columns = [f"{a} {b}" for a, b in det.columns]
    det.insert(0, "attack", det.index)
    report_md = f"""# Results: Decision Tree vs Random Forest

{banner}## Data
- Rows: {report['rows_raw']:,} raw -> {report['rows_clean']:,} after cleaning
  ({report['rows_dropped_missing_or_inf']:,} missing/inf rows and {report['rows_dropped_duplicates']:,} duplicates removed)
- Benign: {report['benign_rows']:,} | Malicious: {report['malicious_rows']:,}
- Split (stratified): {sizes}
- Columns dropped: {report['dropped_columns']} (identifiers) + constant columns {s['constant_columns_removed']}

## Selected hyper-parameters (best validation F1)
{json.dumps(best_params, indent=2, default=str)}

## Test-set comparison
{_md_table(show)}

False positive rate = benign flows flagged malicious; false negative rate = attacks missed.

## Per-attack detection rate (test set)
{_md_table(det)}

## Top-5 features
- Decision Tree: {top['Decision Tree']}
- Random Forest: {top['Random Forest']}

Figures are in `figures/`; Decision Tree rules in `decision_tree_rules.txt`.
"""
    (out / "results_summary.md").write_text(report_md)
    print(f"\nDone. Everything is in: {out}\n")
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return {"metrics": metrics, "best_params": best_params}
