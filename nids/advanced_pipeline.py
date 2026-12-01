"""Full experiment suite: core comparison + baselines (1), CV & significance (2),
threshold tuning (3), error analysis (4), day-based generalisation (5),
multi-class (6), imbalance handling (7) and feature analysis (8)."""
import json
import time
import traceback
from functools import partial
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.tree import export_text

from . import plots, plots_adv
from .config import LABEL_COL, SYNTHETIC_DATA_DIR
from .data import load_raw
from .bias_variance import decomposition, learning_curves, validation_curves
from .calibration import calibrate_and_score
from .error_analysis import analyze_errors
from .evaluate import evaluate, get_scores, per_attack_detection
from .features import feature_rankings, selection_curve
from .imbalance import imbalance_experiment
from .models import BASELINE_GRIDS, GRIDS, make_model, tune
from .multiclass import run_multiclass
from .pipeline import _md_table
from .preprocessing import cap_xy, clean, split_data
from .stats import bootstrap_difference, cv_all, cv_summary, mcnemar, paired_tests
from .synthetic import generate_synthetic
from .temporal import run_temporal
from .thresholds import threshold_table

SECTIONS = ["cv", "significance", "threshold", "errors", "temporal", "multiclass", "imbalance",
            "features", "biasvariance", "calibration"]
CORE = ["Decision Tree", "Random Forest"]


def _f(df):
    """float32/numpy-float cells -> python floats so the markdown table formats them."""
    return df.map(lambda v: float(v) if isinstance(v, (np.floating, float)) else v)


def run_advanced(args) -> dict:
    t_start = time.time()
    out = Path(args.output_dir)
    fig = out / "figures"
    (out / "models").mkdir(parents=True, exist_ok=True)
    fig.mkdir(exist_ok=True)
    skip = {s.strip().lower() for s in args.skip.split(",") if s.strip()}
    unknown = skip - set(SECTIONS)
    if unknown:
        raise SystemExit(f"Unknown --skip value(s) {sorted(unknown)}; choose from {SECTIONS}")
    q, seed = args.quick, args.seed
    cfg = dict(
        cv_folds=3 if q else args.cv_folds, cv_cap=20000 if q else args.cap,
        n_boot=200 if q else args.n_boot, cap=30000 if q else args.cap,
        perm_cap=5000 if q else 15000, perm_repeats=2 if q else 5, mi_cap=5000 if q else 20000,
        fs_cap=20000 if q else min(args.cap, 60000), fs_ks=[5, 15] if q else [3, 5, 10, 20, 40],
        smote_pool=3000 if q else 10000,
        bv_cap=20000 if q else min(args.cap, 60000), bv_boot=5 if q else 15,
        bv_decomp_cap=5000 if q else 30000, bv_fracs=[0.1, 0.4, 1.0] if q else [0.05, 0.1, 0.2, 0.4, 0.7, 1.0],
        bv_depths=[2, 5, 10, 20] if q else [1, 2, 3, 5, 8, 12, 16, 24, 32],
        bv_leaves=[1, 10, 100] if q else [1, 2, 5, 10, 20, 50, 100, 200],
        bv_trees=[1, 10, 30] if q else [1, 3, 10, 25, 50, 100],
    )
    cfg["cv_cap"] = cfg["cv_cap"] if q else min(args.cap, 100000)
    md, failures = [], []

    # ---------------------------------------------------------------- data
    if args.synthetic:
        print(f"[data] Generating SYNTHETIC demo data ({args.n_synthetic:,} rows) ...")
        data_dir = generate_synthetic(SYNTHETIC_DATA_DIR, n_rows=args.n_synthetic, seed=seed)
        frac = 1.0
    else:
        data_dir, frac = args.data_dir, args.sample_frac
        print(f"[data] Loading CIC-IDS2017 from {data_dir} (sample_frac={frac}) ...")
    raw = load_raw(data_dir, sample_frac=frac, seed=seed)
    df, report = clean(raw, drop_dest_port=args.drop_dest_port)
    del raw
    counts = df[LABEL_COL].value_counts()
    counts.to_csv(out / "class_distribution.csv", header=["count"])
    plots.plot_class_distribution(counts, fig / "class_distribution.png")
    print(f"[data] {report['rows_raw']:,} raw -> {report['rows_clean']:,} clean "
          f"({report['benign_rows']:,} benign / {report['malicious_rows']:,} malicious)")

    s = split_data(df, seed=seed)
    X_train, y_train = s["X_train"], s["y_train"]
    X_val, y_val = s["X_val"], s["y_val"]
    X_test, y_test, l_test = s["X_test"], s["y_test"], s["labels_test"]
    sizes = {"train": len(X_train), "validation": len(X_val), "test": len(X_test)}
    print(f"[data] split sizes {sizes}")

    # ------------------------------------------------ tuning (core + baselines)
    mode = "quick" if q else "full"
    grids = {**GRIDS[mode], **BASELINE_GRIDS[mode]}
    models, best, fit_t = {}, {}, {}
    for name, grid in grids.items():
        print(f"\n[tune] {name}")
        m, p, t, res = tune(name, grid, X_train, y_train, X_val, y_val, seed=seed, n_jobs=args.n_jobs)
        models[name], best[name], fit_t[name] = m, p, t
        res.to_csv(out / f"tuning_{name.lower().replace(' ', '_').replace('(', '').replace(')', '')}.csv", index=False)
        print(f"  best {name}: {p}")

    # --------------------------------------------------- test-set evaluation
    print("\n[eval] test set")
    metrics, preds, scores, val_scores = {}, {}, {}, {}
    for name, m in models.items():
        metrics[name], preds[name], scores[name] = evaluate(m, X_test, y_test, fit_t[name])
        val_scores[name] = get_scores(m, X_val)
        joblib.dump(m, out / "models" / f"{name.lower().replace(' ', '_').replace('(', '').replace(')', '')}.joblib", compress=3)
    comparison = pd.DataFrame(metrics).T
    comparison.to_csv(out / "metrics_all_models.csv")
    imp = {n: pd.Series(models[n].feature_importances_, index=X_train.columns) for n in CORE}
    det = {n: per_attack_detection(l_test, preds[n]) for n in CORE}
    pd.concat(det, axis=1).to_csv(out / "per_attack_detection.csv")
    for n in CORE:
        imp[n].sort_values(ascending=False).to_csv(out / f"feature_importance_{n.lower().replace(' ', '_')}.csv", header=["importance"])
    (out / "decision_tree_rules.txt").write_text(
        export_text(models["Decision Tree"], feature_names=list(X_train.columns), max_depth=5))

    plots.plot_confusion_matrices({n: metrics[n] for n in CORE}, fig / "confusion_matrices.png")
    plots.plot_metric_comparison(metrics, fig / "metric_comparison_all.png")
    plots.plot_fpr_fnr(metrics, fig / "fpr_fnr_all.png")
    plots.plot_roc(scores, y_test, fig / "roc_curves_all.png")
    plots.plot_feature_importances(imp, fig / "feature_importances.png")
    plots.plot_per_attack(det, fig / "per_attack_detection.png")
    plots.plot_decision_tree(models["Decision Tree"], X_train.columns, fig / "decision_tree_top_levels.png")

    banner = ("> **WARNING: synthetic demo data. These numbers are meaningless for real network security.**\n\n"
              if args.synthetic else "")
    show = comparison[["accuracy", "precision", "recall", "f1", "roc_auc", "fpr", "fnr", "train_time_s", "predict_time_s"]].copy()
    show.insert(0, "model", show.index)
    md.append(f"# Results (advanced suite)\n\n{banner}## Data\n"
              f"- {report['rows_raw']:,} raw rows -> {report['rows_clean']:,} clean "
              f"({report['rows_dropped_missing_or_inf']:,} missing/inf, {report['rows_dropped_duplicates']:,} duplicates removed)\n"
              f"- Benign {report['benign_rows']:,} | malicious {report['malicious_rows']:,} | split {sizes}\n"
              f"- Identifier columns dropped: {report['dropped_columns']}\n\n"
              f"## 1. Models and baselines (test set)\n"
              f"Selected hyper-parameters (best validation F1):\n```\n{json.dumps(best, indent=2, default=str)}\n```\n\n"
              f"{_md_table(_f(show))}\n\n"
              "`Dummy (all benign)` shows what accuracy alone rewards on imbalanced data. "
              "Figures: `metric_comparison_all.png`, `roc_curves_all.png`, `fpr_fnr_all.png`.\n")

    def section(name, fn):
        if name in skip:
            print(f"\n=== {name}: skipped ===")
            return
        print(f"\n=== {name} ===")
        t0 = time.time()
        try:
            chunk = fn()
            if chunk:
                md.append(chunk)
        except Exception:
            traceback.print_exc()
            failures.append(name)
            md.append(f"## {name}\n\n**FAILED** - see console output.\n")
        print(f"--- {name} finished in {time.time() - t0:.0f}s")

    # ------------------------------------------------ 2. cross-validation
    def sec_cv():
        Xc, yc = cap_xy(X_train, y_train, cfg["cv_cap"], seed)
        cv_df = cv_all(models, Xc, yc, cfg["cv_folds"], seed)
        cv_df.to_csv(out / "cv_results.csv", index=False)
        plots_adv.plot_cv(cv_df, fig / "cv_results.png")
        pt = paired_tests(cv_df, "Decision Tree", "Random Forest")
        pt.to_csv(out / "cv_paired_ttest_dt_vs_rf.csv", index=False)
        return (f"## 2a. Stratified {cfg['cv_folds']}-fold cross-validation (training data, {len(Xc):,} rows)\n"
                f"{_md_table(cv_summary(cv_df))}\n\n"
                f"Paired t-test over folds, Random Forest minus Decision Tree (few folds: indicative only):\n\n"
                f"{_md_table(_f(pt))}\n\nFigure: `cv_results.png`.\n")
    section("cv", sec_cv)

    def sec_sig():
        mc = mcnemar(y_test, preds["Decision Tree"], preds["Random Forest"])
        bs = bootstrap_difference(y_test, preds["Decision Tree"], preds["Random Forest"], cfg["n_boot"], seed)
        bs.to_csv(out / "bootstrap_rf_minus_dt.csv", index=False)
        (out / "mcnemar_dt_vs_rf.json").write_text(json.dumps(mc, indent=2))
        return (f"## 2b. Significance on the test set (Decision Tree = A, Random Forest = B)\n"
                f"- Exact McNemar test: A-only-correct={mc['only_A_correct']:,}, "
                f"B-only-correct={mc['only_B_correct']:,}, p = {mc['p_value']:.3g}\n"
                f"- Bootstrap ({cfg['n_boot']} resamples) 95 % CI of metric(B) - metric(A):\n\n{_md_table(_f(bs))}\n")
    section("significance", sec_sig)

    # ---------------------------------------------------- 3. thresholds
    def sec_thr():
        names = [n for n in models if not n.startswith("Dummy")]
        tab = threshold_table({n: val_scores[n] for n in names}, {n: scores[n] for n in names},
                              y_val, y_test, args.target_fprs)
        tab.to_csv(out / "threshold_operating_points.csv", index=False)
        plots_adv.plot_pr_curves(y_test, {n: scores[n] for n in names}, fig / "pr_curves.png")
        plots_adv.plot_recall_at_fpr(tab, fig / "recall_at_target_fpr.png")
        return (f"## 3. Threshold tuning for a false-alarm budget\n"
                "Threshold chosen on the validation set (highest recall with validation FPR <= target), then applied to the test set.\n\n"
                f"{_md_table(_f(tab))}\n\nNotes: `threshold = inf` means no threshold met the FPR budget on the validation set (so nothing is flagged and test recall is 0). "
                "A single Decision Tree outputs only a handful of distinct leaf scores, so it often cannot reach a very small FPR; "
                "forests and linear models give finer scores. `nan` precision means no flow was flagged.\n\n"
                "Figures: `pr_curves.png`, `recall_at_target_fpr.png`.\n")
    section("threshold", sec_thr)

    # ------------------------------------------------- 4. error analysis
    def sec_err():
        top = imp["Random Forest"].sort_values(ascending=False).head(8).index.tolist()
        chunks = ["## 4. Error analysis\n"]
        for n in CORE:
            by_attack, prof, ports = analyze_errors(X_test, y_test, l_test, preds[n], top)
            tag = n.lower().replace(" ", "_")
            by_attack.to_csv(out / f"errors_{tag}_by_attack.csv", index=False)
            prof.to_csv(out / f"errors_{tag}_feature_profile.csv", index=False)
            chunks.append(f"### {n}: miss rate per attack type\n{_md_table(_f(by_attack))}\n\n"
                          f"Median value of the top features for caught / missed attacks and correct / false alarms:\n\n{_md_table(_f(prof))}\n")
            if ports is not None:
                ports.to_csv(out / f"errors_{tag}_false_alarm_ports.csv", index=False)
                chunks.append(f"Most common destination ports among false alarms:\n\n{_md_table(ports)}\n")
        chunks.append("Discuss: do the missed attacks resemble benign traffic on the top features? Which rare classes are hardest, and why?\n")
        return "\n".join(chunks)
    section("errors", sec_err)

    factories = {n: partial(make_model, n, seed, args.n_jobs, **best[n])
                 for n in ["Decision Tree", "Random Forest", "Logistic Regression"]}

    # ------------------------------------------ 5. day-based generalisation
    def sec_temporal():
        tg = [d for d in args.train_days.split(",") if d.strip()] if args.train_days else None
        scenario, comp, pa, lodo = run_temporal(df, factories, seed, tg, cfg["cap"],
                                                {n: metrics[n] for n in factories})
        comp.to_csv(out / "temporal_split_comparison.csv", index=False)
        pa.to_csv(out / "temporal_per_attack.csv", index=False)
        lodo.to_csv(out / "leave_one_day_out.csv", index=False)
        plots_adv.plot_temporal(comp, fig / "temporal_vs_random_split.png")
        plots_adv.plot_lodo(lodo, fig / "leave_one_day_out.png")
        comp_show = comp.copy()
        for c in ("n", "n_attack"):
            comp_show[c] = comp_show[c].map(lambda v: "-" if pd.isna(v) else str(int(v)))
        return (f"## 5. Generalisation to unseen days\nScenario: **{scenario}** (hyper-parameters fixed from the main run).\n\n"
                f"{_md_table(_f(comp_show))}\n\nPer-attack detection (`seen_in_training` tells whether that attack type existed in the training days):\n\n"
                f"{_md_table(_f(pa))}\n\nLeave-one-day-out (recall is blank/NaN for days with no attacks):\n\n{_md_table(_f(lodo))}\n\n"
                "Figures: `temporal_vs_random_split.png`, `leave_one_day_out.png`.\n")
    section("temporal", sec_temporal)

    # ------------------------------------------------------ 6. multi-class
    def sec_mc():
        summ, f1t, per_class, cms, classes, rare = run_multiclass(df, factories, seed, args.min_class_count, cfg["cap"])
        summ.to_csv(out / "multiclass_summary.csv", index=False)
        f1t.to_csv(out / "multiclass_per_class_f1.csv", index=False)
        for n, d in per_class.items():
            d.to_csv(out / f"multiclass_report_{n.lower().replace(' ', '_')}.csv")
            plots_adv.plot_multiclass_cm(cms[n], classes, f"{n}: row-normalised confusion matrix",
                                         fig / f"multiclass_cm_{n.lower().replace(' ', '_')}.png")
        pooled = f"Classes with fewer than {args.min_class_count} flows were pooled into 'Other-Rare': {rare}.\n\n" if rare else ""
        return (f"## 6. Multi-class attack-type classification (80/20 stratified split, hyper-parameters from the binary tuning)\n{pooled}"
                f"{_md_table(_f(summ))}\n\nPer-class F1 and support:\n\n{_md_table(_f(f1t))}\n\n"
                "Macro-F1 weights every class equally, so it exposes weakness on rare attacks that accuracy hides.\n")
    section("multiclass", sec_mc)

    # ---------------------------------------------------- 7. imbalance
    def sec_imb():
        tab = imbalance_experiment(best, X_train, y_train, X_val, y_val, X_test, y_test, seed, args.n_jobs,
                                   cfg["cap"], cfg["smote_pool"])
        tab.to_csv(out / "imbalance_strategies.csv", index=False)
        plots_adv.plot_imbalance(tab, fig / "imbalance_strategies.png")
        return (f"## 7. Imbalance handling (training set capped at {cfg['cap']:,} rows)\n{_md_table(_f(tab))}\n\n"
                "Resampling touches the training data only. Compare recall vs false-positive rate: oversampling/class weights usually raise recall and FPR together.\n")
    section("imbalance", sec_imb)

    # ------------------------------------------------ 8. feature analysis
    def sec_feat():
        rank, rho = feature_rankings(models, X_train, y_train, X_val, y_val, seed,
                                     cfg["mi_cap"], cfg["perm_cap"], cfg["perm_repeats"])
        rank.sort_values("rf_impurity", ascending=False).to_csv(out / "feature_rankings.csv")
        plots_adv.plot_importance_methods(rank, fig / "feature_importance_methods.png")
        sel = selection_curve(rank, X_train, y_train, X_val, y_val, X_test, y_test, best,
                              cfg["fs_ks"], cfg["fs_cap"], seed, args.n_jobs)
        sel.to_csv(out / "feature_selection_curve.csv", index=False)
        plots_adv.plot_selection_curve(sel, fig / "feature_selection_curve.png")
        top = {c: rank[c].sort_values(ascending=False).head(5).index.tolist()
               for c in ("rf_impurity", "perm_rf", "mutual_info")}
        return (f"## 8. Feature analysis\nTop-5 by method: {json.dumps(top)}\n\n"
                f"Spearman correlation between RF impurity and permutation importance: rho = {rho['spearman_rf_impurity_vs_permutation']:.3f} "
                f"(p = {rho['p_value']:.2g}). Impurity importance can be biased towards high-cardinality features, so disagreement is worth discussing.\n\n"
                f"Test F1 using only the top-k features (or k PCA components), training capped at {cfg['fs_cap']:,} rows:\n\n{_md_table(_f(sel))}\n\n"
                "Figures: `feature_importance_methods.png`, `feature_selection_curve.png`.\n")
    section("features", sec_feat)


    # ------------------------------------------- 9. bias-variance / regularisation
    def sec_bv():
        Xb, yb = cap_xy(X_train, y_train, cfg["bv_cap"], seed)
        vc = validation_curves(best, Xb, yb, X_val, y_val, seed, args.n_jobs,
                               cfg["bv_depths"], cfg["bv_leaves"], cfg["bv_trees"])
        lc = learning_curves(best, Xb, yb, X_val, y_val, cfg["bv_fracs"], seed, args.n_jobs)
        Xd, yd = cap_xy(X_train, y_train, cfg["bv_decomp_cap"], seed)
        bv = decomposition(best, Xd, yd, X_val, y_val, cfg["bv_boot"], seed, args.n_jobs)
        vc.to_csv(out / "validation_curves.csv", index=False)
        lc.to_csv(out / "learning_curves.csv", index=False)
        bv.to_csv(out / "bias_variance_decomposition.csv", index=False)
        plots_adv.plot_validation_curves(vc, fig / "validation_curves.png")
        plots_adv.plot_learning_curves(lc, fig / "learning_curves.png")
        plots_adv.plot_bias_variance(bv, fig / "bias_variance_decomposition.png")
        return (f"## 9. Bias-variance and regularisation\n"
                f"Validation curves and learning curves use a training subset of {len(Xb):,} rows and the validation set.\n\n"
                f"Validation curves (a large train-vs-validation gap = high variance / over-fitting; both low = high bias):\n\n{_md_table(_f(vc))}\n\n"
                f"Learning curves:\n\n{_md_table(_f(lc))}\n\n"
                f"Empirical decomposition of the squared error of P(attack) over {cfg['bv_boot']} bootstrap-trained models "
                f"(class weights switched off; training subset {len(Xd):,} rows; evaluated on the validation set). "
                "Expected squared error = bias² (includes irreducible noise) + variance:\n\n"
                f"{_md_table(_f(bv))}\n\n"
                "Figures: `validation_curves.png`, `learning_curves.png`, `bias_variance_decomposition.png`. "
                "Compare the variance column across models (averaging many trees is meant to reduce it) and the bias² column (a shallow tree is meant to raise it); report what you measure.\n")
    section("biasvariance", sec_bv)

    # ------------------------------------------------ 10. calibration / uncertainty
    def sec_cal():
        names = ["Decision Tree", "Random Forest", "Logistic Regression"]
        tab, curves = calibrate_and_score({n: val_scores[n] for n in names}, {n: scores[n] for n in names},
                                          y_val, y_test)
        tab.to_csv(out / "calibration_metrics.csv", index=False)
        plots_adv.plot_reliability(curves, fig / "reliability_diagrams.png")
        return ("## 10. Calibration of predicted probabilities (uncertainty quantification)\n"
                "Lower Brier score, log-loss and ECE = better calibrated. Platt scaling and isotonic regression are fitted on the validation set and evaluated on the test set. "
                "Note: models trained with class weights output inflated probabilities, so raw calibration can look poor even when ranking (ROC-AUC) is fine.\n\n"
                f"{_md_table(_f(tab))}\n\nFigure: `reliability_diagrams.png`.\n")
    section("calibration", sec_cal)

    # ------------------------------------------------------------ wrap up
    elapsed = time.time() - t_start
    md.append(f"\n---\nRun time: {elapsed / 60:.1f} min. Sections that failed: {failures or 'none'}.\n")
    (out / "results_summary.md").write_text("\n".join(md))
    (out / "run_config.json").write_text(json.dumps(
        {"args": {k: str(v) for k, v in vars(args).items()}, "best_params": best,
         "split_sizes": sizes, "cleaning": report, "failed_sections": failures}, indent=2, default=str))
    print(f"\nDone in {elapsed / 60:.1f} min. Open: {out / 'results_summary.md'}")
    if failures:
        print(f"WARNING: these sections failed: {failures}")
    return {"metrics": metrics, "failures": failures}
