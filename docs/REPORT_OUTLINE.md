# Suggested report structure (maps to the code outputs)

1. **Introduction**: NIDS, imbalance, research question (from the proposal).
2. **Dataset and preprocessing**: CIC-IDS2017, subset used (`--sample-frac`), cleaning counts, identifiers removed, duplicates removed before splitting, class distribution figure.
3. **Methods**: Decision Tree, Random Forest, baselines (LR, Linear SVM, dummy); 60/20/20 stratified split; tuning on validation only; metrics (precision, recall, F1, FPR, ROC-AUC, PR-AP).
4. **Main results**: `results_summary.md` section 1 + confusion matrices, ROC/PR curves, FPR/FNR.
5. **Statistical rigour**: CV mean ± std, McNemar, bootstrap CIs (section 2).
6. **Operating points**: recall at fixed FPR budgets (section 3).
7. **Error analysis**: which attacks are missed and why (section 4).
8. **Generalisation**: random vs day-based split, leave-one-day-out, seen vs unseen attacks (section 5).
9. **Multi-class results** (section 6) and **imbalance handling** (section 7).
10. **Feature analysis**: importance methods, top-k and PCA curves, interpretability of the Decision Tree rules (section 8).
10b. **Bias-variance and calibration**: validation/learning curves and the bootstrap decomposition (section 9) explain *why* a forest differs from a single tree; reliability diagrams and Brier/ECE (section 10) show how trustworthy the probabilities are. These link directly to the course topics.
11. **Discussion**: detection vs false alarms; accuracy vs interpretability vs cost (train/predict time, node counts); answer the research question from measured numbers only.
12. **Limitations**: simulated 2017 traffic, random-split leakage, subsample, no SHAP, hyper-parameters reused for multi-class.
13. **Team contributions** and reproducibility (seed, commands).

## Fitting it into 4 pages (rubric: Problem Formulation, Analysis, Clarity)
- Main text allows ONE table or figure: use the headline comparison (or the random-vs-day-split figure) and point to the appendix for the rest.
- Put CV, significance, threshold, error-analysis, multi-class, imbalance, feature and calibration results in the unlimited appendix.
- Required after the 4 pages: figures/tables, **GenAI usage disclosure** (be specific), references. Upload the code zip and the PDF.
