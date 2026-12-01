# Network Intrusion Detection: Decision Tree vs Random Forest (CIC-IDS2017)

Implements the project proposal: a head-to-head comparison of a single **Decision Tree**
and a **Random Forest** for separating benign from malicious network flows on a
manageable subset of **CIC-IDS2017**, with one shared preprocessing/evaluation pipeline.

Research question: *How well does a Random Forest perform compared with a single
Decision Tree at detecting malicious traffic while keeping false alarms to a minimum?*

> **Two entry points.** `run_advanced.py` runs the *full project* (core Decision Tree vs
> Random Forest comparison **plus** 10 advanced experiments, see section 8). `run_pipeline.py`
> is the lighter core-only version. Use `run_advanced.py` for the final submission.

## 1. Setup

Requires Python 3.9+.

```bash
cd nids_project
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Get the dataset (one-time)

*Short version:* download `MachineLearningCSV.zip`, then run
`python prepare_data.py ~/Downloads/MachineLearningCSV.zip` (copies the 8 CSVs into `data/raw/`).
Sources:
- Official page (Canadian Institute for Cybersecurity, UNB): https://www.unb.ca/cic/datasets/ids-2017.html
  (follow its download link; it may ask for a short registration form).
- Fallback: an *unofficial* Hugging Face mirror, `bencorn/CICIDS2017`, lists `MachineLearningCSV.zip`
  among its files. Cite the official source/paper in your report, not the mirror.
  Python download: `pip install huggingface_hub`, then
  `from huggingface_hub import hf_hub_download;
  print(hf_hub_download(repo_id="bencorn/CICIDS2017", repo_type="dataset", filename="MachineLearningCSV.zip"))`
- Avoid the single pre-processed `cic-ids-2017.csv` files on Zenodo: they are one merged file with features
  removed, so the day-based experiments would not work.

1. Download CIC-IDS2017 from the Canadian Institute for Cybersecurity:
   https://www.unb.ca/cic/datasets/ids-2017.html
   Use **MachineLearningCSV.zip** (~230 MB, 8 CSVs, 78 features + Label). The
   "TrafficLabelling" version also works (identifier columns are dropped automatically).
   Kaggle mirrors of the same CSVs also work.
2. Unzip and put **all the `.csv` files** in `data/raw/`:

```
data/raw/Monday-WorkingHours.pcap_ISCX.csv
data/raw/Tuesday-WorkingHours.pcap_ISCX.csv
... (8 files)
```

## 3. Run

```bash
# A) Smoke test, no download needed (synthetic stand-in data, ~1 minute)
python run_pipeline.py --synthetic --quick

# B) Real data, 10 % stratified subset (default; good first run)
python run_pipeline.py

# C) Bigger subset / all rows (slower, more memory)
python run_pipeline.py --sample-frac 0.25
python run_pipeline.py --sample-frac 1.0

# D) Also drop 'Destination Port' (ablation: removes a possible shortcut feature)
python run_pipeline.py --drop-dest-port --output-dir results/no_port
```

Useful flags: `--quick` (small grid), `--n-jobs 4` (limit CPU cores), `--seed 7`,
`--output-dir PATH`. Run `python run_pipeline.py -h` for all options.

Tests: `pip install pytest && pytest -q`

> **Important:** `--synthetic` data only exercises the code. Never report its numbers.
> Report only results from real CIC-IDS2017 runs (outputs go to `results/real/`).

## 4. What the pipeline does (maps to the proposal)

| Step | Proposal item | Where |
|---|---|---|
| Load CSVs, strip header whitespace, stratified subset (rare attacks kept: min 50 rows/label) | Data preparation | `nids/data.py` |
| Remove inf/NaN rows, duplicates (before splitting), identifiers (IPs, ports, Flow ID, Timestamp) | Data preparation / leakage | `nids/preprocessing.py` |
| All attack labels -> one *malicious* class (binary) | Data preparation | `nids/preprocessing.py` |
| Stratified **60/20/20** train/validation/test; constant-column removal fitted on train only | Splitting | `nids/preprocessing.py` |
| Hyper-parameter search on the **validation** set (best F1): depth, leaf size, class weights, number of trees | Models | `nids/models.py` |
| Test set used **once**: accuracy, precision, recall, F1, ROC-AUC, confusion matrix, FPR/FNR | Evaluation | `nids/evaluate.py` |
| Training time, prediction time, tree-node counts, feature importances, DT rules | Evaluation | `nids/evaluate.py`, `nids/plots.py` |

No feature scaling is applied: tree models are invariant to monotonic feature scaling.
Both models see identical data, splits and evaluation code.

## 5. Outputs (`results/real/`)

- `results_summary.md`: the main comparison table, best hyper-parameters, cleaning report
- `metrics_comparison.csv`, `metrics.json`, `per_attack_detection.csv`
- `tuning_decision_tree.csv`, `tuning_random_forest.csv`: all validation results
- `feature_importance_*.csv`, `decision_tree_rules.txt` (human-readable rules)
- `models/*.joblib`: trained models (`joblib.load`)
- `figures/`: class distribution, confusion matrices, metric comparison, FPR/FNR,
  ROC curves, feature importances, per-attack detection, Decision Tree top levels

## 6. Project layout

```
nids_project/
  run_pipeline.py        CLI entry point
  requirements.txt
  nids/
    config.py            paths, label names, identifier columns
    columns.py           the 78 CIC-IDS2017 feature names
    data.py              CSV loading + stratified subsampling
    preprocessing.py     cleaning, binary labels, stratified split
    models.py            DT / RF definitions, grids, validation-based tuning
    evaluate.py          metrics, FPR, timing, per-attack detection
    plots.py             figures
    pipeline.py          orchestrates the experiment and writes the report
    synthetic.py         synthetic stand-in data (testing only)
  tests/test_pipeline.py smoke tests
  data/raw/              put the CIC-IDS2017 CSVs here
  results/               outputs
```

## 7. Notes and limitations

- Subsampling keeps the benign/attack imbalance, so accuracy alone is misleading; read
  recall, FPR and F1 first.
- Duplicate removal and a stratified random split mean near-identical flows from the same
  attack session can still land in different splits. Scores on CIC-IDS2017 are often very
  high (>99 %) for this reason; mention it in the discussion.
- CIC-IDS2017 is simulated 2017 traffic and may not transfer to live networks (as noted in
  the proposal).
- Write your conclusions from the measured numbers in `results/real/`; do not copy any
  expectation in advance.

## 8. Advanced suite (`run_advanced.py`)

```bash
python run_advanced.py --synthetic --quick          # smoke test, ~2-4 minutes, no data needed
python run_advanced.py --sample-frac 0.05 --quick   # real data, fast first run
python run_advanced.py --sample-frac 0.1            # real data, full grids (slow: hours possible)
python run_advanced.py --skip features,imbalance    # leave out the slowest sections
python run_advanced.py --train-days Monday,Tuesday,Wednesday   # day split (default: first 60 % of days)
```
Outputs go to `results/advanced_real/` (open `results_summary.md` first).

| # | Upgrade | What it does | Key outputs |
|---|---|---|---|
| 1 | Baselines | Logistic Regression and Linear SVM (log-transform + scaling fitted on train only, inside a Pipeline) and an "always benign" dummy; all tuned on validation | `metrics_all_models.csv`, `metric_comparison_all.png`, `roc_curves_all.png` |
| 2 | Cross-validation and significance | Stratified k-fold CV on training data (mean ± std), paired t-test over folds, exact McNemar test and bootstrap 95 % CI of RF-minus-DT on the test set | `cv_results.csv`, `bootstrap_rf_minus_dt.csv`, `mcnemar_dt_vs_rf.json` |
| 3 | Threshold tuning | Threshold chosen on validation for a target FPR (0.1 / 0.5 / 1 / 5 %), applied to test; PR curves | `threshold_operating_points.csv`, `pr_curves.png`, `recall_at_target_fpr.png` |
| 4 | Error analysis | Miss rate per attack type, median feature values of caught vs missed attacks and correct vs false alarms, ports of false alarms | `errors_*_by_attack.csv`, `errors_*_feature_profile.csv` |
| 5 | Generalisation to unseen days | Train on some capture days, test on the others; plus leave-one-day-out. Flags whether each attack type was seen in training | `temporal_split_comparison.csv`, `leave_one_day_out.csv`, `temporal_per_attack.csv` |
| 6 | Multi-class | Predict the attack type; macro/weighted F1, per-class F1, normalised confusion matrices (classes under `--min-class-count` pooled) | `multiclass_summary.csv`, `multiclass_per_class_f1.csv`, `multiclass_cm_*.png` |
| 7 | Imbalance handling | none vs class weights vs random undersampling vs SMOTE (own simplified implementation), training data only | `imbalance_strategies.csv`, `imbalance_strategies.png` |
| 8 | Feature analysis | RF impurity vs permutation importance (validation) vs mutual information; Spearman agreement; test F1 with top-k features and with k PCA components | `feature_rankings.csv`, `feature_selection_curve.csv`, `feature_selection_curve.png` |
| 9 | Bias-variance and regularisation | Validation curves (tree depth, `min_samples_leaf`, number of trees), learning curves, and an empirical bias² / variance decomposition from bootstrap-trained models | `validation_curves.csv`, `learning_curves.csv`, `bias_variance_decomposition.csv`, matching PNGs |
| 10 | Calibration / uncertainty | Reliability diagrams, Brier score, log-loss, ECE; Platt and isotonic calibration fitted on validation, scored on test | `calibration_metrics.csv`, `reliability_diagrams.png` |

Runtime notes: every section is wrapped so a failure in one does not lose the others
(failed sections are listed at the bottom of `results_summary.md`). Heavy sub-experiments
(day split, multi-class, imbalance, feature selection, CV) use a capped, stratified
training subset (`--cap`, default 150,000 rows) to stay tractable. Use `--n-jobs` to limit
CPU cores and `--skip` to drop sections.

Honest caveats to mention in the report:
- CIC-IDS2017 is known to contain labelling/flow-construction errors reported in later papers (search for "Errors in the CICIDS2017 dataset" and "Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 case study" and verify before citing). Mention this as a limitation.
- SHAP is not included; permutation importance is used as the model-agnostic check on impurity importance.
- The day split on real CIC-IDS2017 tests *unseen attack families* (Thu/Fri attacks are absent from Mon-Wed), so low recall there is expected and is itself a finding.
- Multi-class and imbalance experiments reuse the hyper-parameters tuned for the binary task; they are analyses, not separately tuned models.
- Resampling and class weights trade recall against false alarms; read both, not F1 alone.
