# Results (advanced suite)

> **WARNING: synthetic demo data. These numbers are meaningless for real network security.**

## Data
- 40,400 raw rows -> 39,878 clean (122 missing/inf, 400 duplicates removed)
- Benign 31,903 | malicious 7,975 | split {'train': 23926, 'validation': 7976, 'test': 7976}
- Identifier columns dropped: ['Flow ID', 'Source IP', 'Source Port', 'Destination IP', 'Timestamp']

## 1. Models and baselines (test set)
Selected hyper-parameters (best validation F1):
```
{
  "Decision Tree": {
    "max_depth": 15,
    "min_samples_leaf": 1,
    "class_weight": "balanced"
  },
  "Random Forest": {
    "n_estimators": 30,
    "max_depth": null,
    "class_weight": null
  },
  "Logistic Regression": {
    "C": 1.0,
    "class_weight": "balanced"
  },
  "Linear SVM": {
    "C": 1.0,
    "class_weight": "balanced"
  },
  "Dummy (all benign)": {
    "strategy": "most_frequent"
  }
}
```

| model | accuracy | precision | recall | f1 | roc_auc | fpr | fnr | train_time_s | predict_time_s |
|---|---|---|---|---|---|---|---|---|---|
| Decision Tree | 0.8390 | 0.5706 | 0.7875 | 0.6617 | 0.8269 | 0.1481 | 0.2125 | 1.5228 | 0.0017 |
| Random Forest | 0.8759 | 0.8721 | 0.4445 | 0.5889 | 0.8709 | 0.0163 | 0.5555 | 0.7546 | 0.0147 |
| Logistic Regression | 0.6709 | 0.3456 | 0.7229 | 0.4677 | 0.7687 | 0.3421 | 0.2771 | 0.1712 | 0.0044 |
| Linear SVM | 0.6760 | 0.3537 | 0.7492 | 0.4805 | 0.7823 | 0.3423 | 0.2508 | 0.7669 | 0.0041 |
| Dummy (all benign) | 0.8000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0000 | 1.0000 | 0.0006 | 0.0002 |

`Dummy (all benign)` shows what accuracy alone rewards on imbalanced data. Figures: `metric_comparison_all.png`, `roc_curves_all.png`, `fpr_fnr_all.png`.

## 2a. Stratified 3-fold cross-validation (training data, 20,000 rows)
| model | f1 | recall | precision | fpr |
|---|---|---|---|---|
| Decision Tree | 0.6557 ± 0.0097 | 0.7595 ± 0.0155 | 0.5769 ± 0.0114 | 0.1393 ± 0.0069 |
| Random Forest | 0.5707 ± 0.0106 | 0.4250 ± 0.0116 | 0.8687 ± 0.0047 | 0.0161 ± 0.0008 |
| Logistic Regression | 0.4588 ± 0.0055 | 0.7065 ± 0.0114 | 0.3397 ± 0.0041 | 0.3433 ± 0.0052 |
| Linear SVM | 0.4754 ± 0.0034 | 0.7383 ± 0.0097 | 0.3506 ± 0.0031 | 0.3419 ± 0.0066 |
| Dummy (all benign) | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |

Paired t-test over folds, Random Forest minus Decision Tree (few folds: indicative only):

| metric | Decision Tree mean | Random Forest mean | mean diff (b-a) | t | p_value |
|---|---|---|---|---|---|
| f1 | 0.6557 | 0.5707 | -0.0850 | -16.2249 | 0.0038 |
| recall | 0.7595 | 0.4250 | -0.3345 | -131.1784 | 0.0001 |
| fpr | 0.1393 | 0.0161 | -0.1232 | -34.6149 | 0.0008 |

Figure: `cv_results.png`.

## 2b. Significance on the test set (Decision Tree = A, Random Forest = B)
- Exact McNemar test: A-only-correct=560, B-only-correct=854, p = 5.29e-15
- Bootstrap (200 resamples) 95 % CI of metric(B) - metric(A):

| metric | mean diff (B-A) | ci95_low | ci95_high | significant |
|---|---|---|---|---|
| f1 | -0.0731 | -0.0946 | -0.0498 | True |
| recall | -0.3430 | -0.3677 | -0.3171 | True |
| precision | 0.3012 | 0.2793 | 0.3254 | True |
| fpr | -0.1317 | -0.1396 | -0.1241 | True |

## 3. Threshold tuning for a false-alarm budget
Threshold chosen on the validation set (highest recall with validation FPR <= target), then applied to the test set.

| model | target_fpr | threshold | val_fpr | test_fpr | test_recall | test_precision | test_f1 |
|---|---|---|---|---|---|---|---|
| Decision Tree | 0.0010 | inf | 0.0000 | 0.0000 | 0.0000 | nan | 0.0000 |
| Decision Tree | 0.0050 | inf | 0.0000 | 0.0000 | 0.0000 | nan | 0.0000 |
| Decision Tree | 0.0100 | inf | 0.0000 | 0.0000 | 0.0000 | nan | 0.0000 |
| Decision Tree | 0.0500 | 0.9231 | 0.0335 | 0.0318 | 0.2790 | 0.6867 | 0.3968 |
| Random Forest | 0.0010 | 0.8000 | 0.0009 | 0.0013 | 0.2207 | 0.9778 | 0.3601 |
| Random Forest | 0.0050 | 0.7000 | 0.0034 | 0.0044 | 0.2853 | 0.9420 | 0.4379 |
| Random Forest | 0.0100 | 0.6333 | 0.0080 | 0.0080 | 0.3429 | 0.9147 | 0.4989 |
| Random Forest | 0.0500 | 0.4000 | 0.0454 | 0.0445 | 0.5856 | 0.7668 | 0.6641 |
| Logistic Regression | 0.0010 | 0.8490 | 0.0009 | 0.0011 | 0.0947 | 0.9557 | 0.1723 |
| Logistic Regression | 0.0050 | 0.8309 | 0.0047 | 0.0028 | 0.1248 | 0.9171 | 0.2196 |
| Logistic Regression | 0.0100 | 0.8048 | 0.0099 | 0.0083 | 0.1555 | 0.8239 | 0.2616 |
| Logistic Regression | 0.0500 | 0.7261 | 0.0500 | 0.0462 | 0.2777 | 0.6003 | 0.3798 |
| Linear SVM | 0.0010 | 0.7418 | 0.0009 | 0.0005 | 0.1116 | 0.9834 | 0.2005 |
| Linear SVM | 0.0050 | 0.6444 | 0.0049 | 0.0045 | 0.1404 | 0.8854 | 0.2424 |
| Linear SVM | 0.0100 | 0.5832 | 0.0099 | 0.0092 | 0.1655 | 0.8173 | 0.2753 |
| Linear SVM | 0.0500 | 0.4032 | 0.0495 | 0.0458 | 0.2922 | 0.6148 | 0.3961 |

Notes: `threshold = inf` means no threshold met the FPR budget on the validation set (so nothing is flagged and test recall is 0). A single Decision Tree outputs only a handful of distinct leaf scores, so it often cannot reach a very small FPR; forests and linear models give finer scores. `nan` precision means no flow was flagged.

Figures: `pr_curves.png`, `recall_at_target_fpr.png`.

## 4. Error analysis

### Decision Tree: miss rate per attack type
| attack | n_test_flows | missed | miss_rate |
|---|---|---|---|
| Bot | 75 | 47 | 0.6267 |
| DDoS | 402 | 138 | 0.3433 |
| FTP-Patator | 113 | 25 | 0.2212 |
| Web Attack - Brute Force | 89 | 18 | 0.2022 |
| DoS Hulk | 473 | 81 | 0.1712 |
| SSH-Patator | 127 | 12 | 0.0945 |
| PortScan | 316 | 18 | 0.0570 |

Median value of the top features for caught / missed attacks and correct / false alarms:

| feature | TP (attack caught) | FN (attack missed) | TN (benign ok) | FP (false alarm) |
|---|---|---|---|---|
| Destination Port | 80.0000 | 80.0000 | 123.0000 | 80.0000 |
| Total Length of Bwd Packets | 918.1289 | 1221.2357 | 947.2689 | 1318.0206 |
| Average Packet Size | 145.5852 | 218.3047 | 191.5761 | 206.2188 |
| Total Length of Fwd Packets | 292.6115 | 381.7169 | 366.0352 | 344.0412 |
| Flow IAT Mean | 15711.0107 | 13319.6553 | 21286.7031 | 23024.2207 |
| Fwd IAT Mean | 18350.5312 | 17013.8438 | 25026.8594 | 25822.0332 |
| Bwd Packet Length Max | 413.8666 | 466.2395 | 373.2653 | 578.8357 |
| Total Fwd Packets | 6.0000 | 5.0000 | 4.0000 | 5.0000 |

Most common destination ports among false alarms:

| port | false_alarms |
|---|---|
| 80 | 568 |
| 443 | 190 |
| 21 | 87 |
| 8080 | 40 |
| 53 | 20 |
| 22 | 16 |
| 3389 | 12 |
| 445 | 5 |

### Random Forest: miss rate per attack type
| attack | n_test_flows | missed | miss_rate |
|---|---|---|---|
| Bot | 75 | 75 | 1.0000 |
| DDoS | 402 | 336 | 0.8358 |
| FTP-Patator | 113 | 90 | 0.7965 |
| Web Attack - Brute Force | 89 | 57 | 0.6404 |
| DoS Hulk | 473 | 277 | 0.5856 |
| SSH-Patator | 127 | 29 | 0.2283 |
| PortScan | 316 | 22 | 0.0696 |

Median value of the top features for caught / missed attacks and correct / false alarms:

| feature | TP (attack caught) | FN (attack missed) | TN (benign ok) | FP (false alarm) |
|---|---|---|---|---|
| Destination Port | 80.0000 | 80.0000 | 123.0000 | 80.0000 |
| Total Length of Bwd Packets | 318.8279 | 1284.9050 | 978.5827 | 2519.7705 |
| Average Packet Size | 23.5653 | 207.0605 | 191.9430 | 338.6315 |
| Total Length of Fwd Packets | 175.4679 | 396.8997 | 359.7727 | 506.9009 |
| Flow IAT Mean | 10295.4980 | 20869.4277 | 21283.4473 | 28619.9824 |
| Fwd IAT Mean | 12185.0264 | 23997.5625 | 24817.8711 | 32782.5547 |
| Bwd Packet Length Max | 43.0120 | 551.1306 | 388.4388 | 1413.9094 |
| Total Fwd Packets | 5.0000 | 6.0000 | 4.0000 | 7.5000 |

Most common destination ports among false alarms:

| port | false_alarms |
|---|---|
| 80 | 84 |
| 21 | 18 |
| 22 | 2 |

Discuss: do the missed attacks resemble benign traffic on the top features? Which rare classes are hardest, and why?

## 5. Generalisation to unseen days
Scenario: **train synthetic_day1+synthetic_day2 -> test synthetic_day3+synthetic_day4** (hyper-parameters fixed from the main run).

| scenario | model | n | n_attack | accuracy | precision | recall | f1 | fpr |
|---|---|---|---|---|---|---|---|---|
| temporal split | Decision Tree | 19733 | 3907 | 0.8276 | 0.5445 | 0.7914 | 0.6451 | 0.1635 |
| random split (main) | Decision Tree | - | - | 0.8390 | 0.5706 | 0.7875 | 0.6617 | 0.1481 |
| temporal split | Random Forest | 19733 | 3907 | 0.8721 | 0.8548 | 0.4264 | 0.5690 | 0.0179 |
| random split (main) | Random Forest | - | - | 0.8759 | 0.8721 | 0.4445 | 0.5889 | 0.0163 |
| temporal split | Logistic Regression | 19733 | 3907 | 0.6745 | 0.3435 | 0.7067 | 0.4622 | 0.3335 |
| random split (main) | Logistic Regression | - | - | 0.6709 | 0.3456 | 0.7229 | 0.4677 | 0.3421 |

Per-attack detection (`seen_in_training` tells whether that attack type existed in the training days):

| model | attack | n_test_flows | detection_rate | seen_in_training |
|---|---|---|---|---|
| Decision Tree | Bot | 201 | 0.4975 | True |
| Decision Tree | DDoS | 962 | 0.7110 | True |
| Decision Tree | DoS Hulk | 1187 | 0.8391 | True |
| Decision Tree | FTP-Patator | 317 | 0.6088 | True |
| Decision Tree | PortScan | 756 | 0.9286 | True |
| Decision Tree | SSH-Patator | 292 | 0.8596 | True |
| Decision Tree | Web Attack - Brute Force | 192 | 0.8646 | True |
| Random Forest | Bot | 201 | 0.0050 | True |
| Random Forest | DDoS | 962 | 0.1954 | True |
| Random Forest | DoS Hulk | 1187 | 0.3892 | True |
| Random Forest | FTP-Patator | 317 | 0.1893 | True |
| Random Forest | PortScan | 756 | 0.9180 | True |
| Random Forest | SSH-Patator | 292 | 0.6541 | True |
| Random Forest | Web Attack - Brute Force | 192 | 0.3646 | True |
| Logistic Regression | Bot | 201 | 0.4179 | True |
| Logistic Regression | DDoS | 962 | 0.6715 | True |
| Logistic Regression | DoS Hulk | 1187 | 0.5720 | True |
| Logistic Regression | FTP-Patator | 317 | 0.9085 | True |
| Logistic Regression | PortScan | 756 | 0.9339 | True |
| Logistic Regression | SSH-Patator | 292 | 0.8801 | True |
| Logistic Regression | Web Attack - Brute Force | 192 | 0.5260 | True |

Leave-one-day-out (recall is blank/NaN for days with no attacks):

| held_out_day | model | n_flows | n_attack_flows | recall | fpr | f1 |
|---|---|---|---|---|---|---|
| synthetic_day1 | Decision Tree | 10073 | 2008 | 0.7913 | 0.1561 | 0.6544 |
| synthetic_day1 | Random Forest | 10073 | 2008 | 0.4412 | 0.0192 | 0.5812 |
| synthetic_day1 | Logistic Regression | 10073 | 2008 | 0.7196 | 0.3449 | 0.4635 |
| synthetic_day2 | Decision Tree | 10072 | 2060 | 0.7898 | 0.1641 | 0.6505 |
| synthetic_day2 | Random Forest | 10072 | 2060 | 0.4767 | 0.0232 | 0.6084 |
| synthetic_day2 | Logistic Regression | 10072 | 2060 | 0.7316 | 0.3445 | 0.4764 |
| synthetic_day3 | Decision Tree | 10070 | 1991 | 0.7875 | 0.1463 | 0.6615 |
| synthetic_day3 | Random Forest | 10070 | 1991 | 0.4475 | 0.0192 | 0.5868 |
| synthetic_day3 | Logistic Regression | 10070 | 1991 | 0.7062 | 0.3389 | 0.4584 |
| synthetic_day4 | Decision Tree | 9663 | 1916 | 0.8006 | 0.1583 | 0.6561 |
| synthetic_day4 | Random Forest | 9663 | 1916 | 0.4682 | 0.0200 | 0.6044 |
| synthetic_day4 | Logistic Regression | 9663 | 1916 | 0.7249 | 0.3354 | 0.4706 |

Figures: `temporal_vs_random_split.png`, `leave_one_day_out.png`.

## 6. Multi-class attack-type classification (80/20 stratified split, hyper-parameters from the binary tuning)
| model | accuracy | macro_precision | macro_recall | macro_f1 | weighted_f1 |
|---|---|---|---|---|---|
| Decision Tree | 0.6757 | 0.4846 | 0.6972 | 0.5344 | 0.7312 |
| Random Forest | 0.8617 | 0.5949 | 0.3960 | 0.4403 | 0.8227 |
| Logistic Regression | 0.4472 | 0.3558 | 0.6951 | 0.3803 | 0.5196 |

Per-class F1 and support:

| class | support | Decision Tree F1 | Random Forest F1 | Logistic Regression F1 |
|---|---|---|---|---|
| BENIGN | 6381 | 0.7902 | 0.9226 | 0.5448 |
| Bot | 80 | 0.2180 | 0.0000 | 0.1073 |
| DDoS | 399 | 0.2527 | 0.1324 | 0.2774 |
| DoS Hulk | 478 | 0.4169 | 0.3848 | 0.3645 |
| FTP-Patator | 119 | 0.5584 | 0.3214 | 0.3010 |
| PortScan | 320 | 0.8671 | 0.9456 | 0.8546 |
| SSH-Patator | 119 | 0.8835 | 0.8155 | 0.4502 |
| Web Attack - Brute Force | 80 | 0.2882 | 0.0000 | 0.1422 |

Macro-F1 weights every class equally, so it exposes weakness on rare attacks that accuracy hides.

## 7. Imbalance handling (training set capped at 30,000 rows)
| model | strategy | train_rows | train_malicious_share | fit_time_s | val_f1 | test_precision | test_recall | test_f1 | test_fpr |
|---|---|---|---|---|---|---|---|---|---|
| Decision Tree | none | 23926 | 0.2000 | 1.5080 | 0.6369 | 0.6465 | 0.6282 | 0.6372 | 0.0859 |
| Decision Tree | class weights | 23926 | 0.2000 | 1.4274 | 0.6542 | 0.5706 | 0.7875 | 0.6617 | 0.1481 |
| Decision Tree | random undersampling | 9570 | 0.5000 | 0.4897 | 0.5911 | 0.4740 | 0.8013 | 0.5957 | 0.2222 |
| Decision Tree | SMOTE (simplified) | 38282 | 0.5000 | 2.4152 | 0.6386 | 0.6037 | 0.7248 | 0.6587 | 0.1189 |
| Random Forest | none | 23926 | 0.2000 | 0.7763 | 0.5598 | 0.8721 | 0.4445 | 0.5889 | 0.0163 |
| Random Forest | class weights | 23926 | 0.2000 | 0.6750 | 0.5906 | 0.8366 | 0.4558 | 0.5901 | 0.0223 |
| Random Forest | random undersampling | 9570 | 0.5000 | 0.2465 | 0.6955 | 0.6488 | 0.7492 | 0.6954 | 0.1014 |
| Random Forest | SMOTE (simplified) | 38282 | 0.5000 | 1.3782 | 0.6410 | 0.7589 | 0.5586 | 0.6436 | 0.0444 |

Resampling touches the training data only. Compare recall vs false-positive rate: oversampling/class weights usually raise recall and FPR together.

## 8. Feature analysis
Top-5 by method: {"rf_impurity": ["Destination Port", "Total Length of Bwd Packets", "Average Packet Size", "Total Length of Fwd Packets", "Flow IAT Mean"], "perm_rf": ["Destination Port", "Bwd Packet Length Mean", "Bwd Packet Length Max", "Total Fwd Packets", "Average Packet Size"], "mutual_info": ["Destination Port", "Average Packet Size", "Total Length of Bwd Packets", "Flow Duration", "Bwd Packet Length Max"]}

Spearman correlation between RF impurity and permutation importance: rho = 0.489 (p = 5.5e-06). Impurity importance can be biased towards high-cardinality features, so disagreement is worth discussing.

Test F1 using only the top-k features (or k PCA components), training capped at 20,000 rows:

| method | k | model | val_f1 | test_f1 | test_recall | test_fpr |
|---|---|---|---|---|---|---|
| RF impurity | 5 | Decision Tree | 0.6261 | 0.6185 | 0.7592 | 0.1740 |
| RF impurity | 5 | Random Forest | 0.6029 | 0.6099 | 0.5392 | 0.0572 |
| RF impurity | 15 | Decision Tree | 0.6404 | 0.6656 | 0.7987 | 0.1503 |
| RF impurity | 15 | Random Forest | 0.6393 | 0.6667 | 0.5687 | 0.0343 |
| RF impurity | 78 | Decision Tree | 0.6367 | 0.6308 | 0.7605 | 0.1627 |
| RF impurity | 78 | Random Forest | 0.5636 | 0.5873 | 0.4439 | 0.0169 |
| Mutual information | 5 | Decision Tree | 0.6138 | 0.6297 | 0.7655 | 0.1664 |
| Mutual information | 5 | Random Forest | 0.6013 | 0.6099 | 0.5386 | 0.0569 |
| Mutual information | 15 | Decision Tree | 0.6428 | 0.6550 | 0.7837 | 0.1523 |
| Mutual information | 15 | Random Forest | 0.6411 | 0.6555 | 0.5530 | 0.0335 |
| Mutual information | 78 | Decision Tree | 0.6342 | 0.6335 | 0.7655 | 0.1628 |
| Mutual information | 78 | Random Forest | 0.5570 | 0.5757 | 0.4313 | 0.0168 |
| Permutation (RF) | 5 | Decision Tree | 0.6362 | 0.6440 | 0.7893 | 0.1655 |
| Permutation (RF) | 5 | Random Forest | 0.6106 | 0.6107 | 0.5386 | 0.0563 |
| Permutation (RF) | 15 | Decision Tree | 0.6477 | 0.6672 | 0.7824 | 0.1407 |
| Permutation (RF) | 15 | Random Forest | 0.6437 | 0.6597 | 0.5712 | 0.0401 |
| Permutation (RF) | 78 | Decision Tree | 0.6312 | 0.6376 | 0.7655 | 0.1589 |
| Permutation (RF) | 78 | Random Forest | 0.5785 | 0.5813 | 0.4470 | 0.0227 |
| PCA | 5 | Decision Tree | 0.4831 | 0.4939 | 0.7078 | 0.2896 |
| PCA | 5 | Random Forest | 0.4532 | 0.4491 | 0.3292 | 0.0342 |
| PCA | 15 | Decision Tree | 0.4940 | 0.5090 | 0.6909 | 0.2559 |
| PCA | 15 | Random Forest | 0.4154 | 0.4354 | 0.2978 | 0.0176 |
| PCA | 78 | Decision Tree | 0.5146 | 0.5269 | 0.6539 | 0.2070 |
| PCA | 78 | Random Forest | 0.3799 | 0.3800 | 0.2426 | 0.0086 |

Figures: `feature_importance_methods.png`, `feature_selection_curve.png`.

## 9. Bias-variance and regularisation
Validation curves and learning curves use a training subset of 20,000 rows and the validation set.

Validation curves (a large train-vs-validation gap = high variance / over-fitting; both low = high bias):

| curve | value | train_f1 | val_f1 |
|---|---|---|---|
| Decision Tree: max_depth | 2.0000 | 0.4535 | 0.4510 |
| Decision Tree: max_depth | 5.0000 | 0.6728 | 0.6501 |
| Decision Tree: max_depth | 10.0000 | 0.7503 | 0.6554 |
| Decision Tree: max_depth | 20.0000 | 0.8886 | 0.6368 |
| Decision Tree: min_samples_leaf (no depth limit) | 1.0000 | 1.0000 | 0.5790 |
| Decision Tree: min_samples_leaf (no depth limit) | 10.0000 | 0.8074 | 0.6105 |
| Decision Tree: min_samples_leaf (no depth limit) | 100.0000 | 0.6996 | 0.6558 |
| Random Forest: n_estimators | 1.0000 | 0.8216 | 0.4932 |
| Random Forest: n_estimators | 10.0000 | 0.9634 | 0.5159 |
| Random Forest: n_estimators | 30.0000 | 0.9961 | 0.5467 |

Learning curves:

| model | train_rows | train_f1 | val_f1 |
|---|---|---|---|
| Decision Tree | 2000 | 0.9390 | 0.5938 |
| Decision Tree | 8000 | 0.8629 | 0.6431 |
| Decision Tree | 20000 | 0.8243 | 0.6352 |
| Random Forest | 2000 | 0.9962 | 0.3838 |
| Random Forest | 8000 | 0.9966 | 0.4875 |
| Random Forest | 20000 | 0.9961 | 0.5467 |

Empirical decomposition of the squared error of P(attack) over 5 bootstrap-trained models (class weights switched off; training subset 5,000 rows; evaluated on the validation set). Expected squared error = bias² (includes irreducible noise) + variance:

| model | expected_sq_error | bias_sq | variance |
|---|---|---|---|
| Decision Tree (depth 3: high bias) | 0.1218 | 0.1178 | 0.0040 |
| Decision Tree (tuned) | 0.1639 | 0.1048 | 0.0591 |
| Decision Tree (unpruned: high variance) | 0.1884 | 0.1111 | 0.0772 |
| Random Forest (tuned) | 0.1087 | 0.1046 | 0.0040 |

Figures: `validation_curves.png`, `learning_curves.png`, `bias_variance_decomposition.png`. Compare the variance column across models (averaging many trees is meant to reduce it) and the bias² column (a shallow tree is meant to raise it); report what you measure.

## 10. Calibration of predicted probabilities (uncertainty quantification)
Lower Brier score, log-loss and ECE = better calibrated. Platt scaling and isotonic regression are fitted on the validation set and evaluated on the test set. Note: models trained with class weights output inflated probabilities, so raw calibration can look poor even when ranking (ROC-AUC) is fine.

| model | variant | brier | log_loss | ece |
|---|---|---|---|---|
| Decision Tree | raw | 0.1317 | 0.9550 | 0.1257 |
| Decision Tree | Platt scaling | 0.1203 | 0.3943 | 0.1081 |
| Decision Tree | isotonic | 0.0997 | 0.3332 | 0.0090 |
| Random Forest | raw | 0.0939 | 0.3343 | 0.0451 |
| Random Forest | Platt scaling | 0.0917 | 0.3278 | 0.0275 |
| Random Forest | isotonic | 0.0899 | 0.3063 | 0.0068 |
| Logistic Regression | raw | 0.1970 | 0.5706 | 0.2384 |
| Logistic Regression | Platt scaling | 0.1317 | 0.4182 | 0.0135 |
| Logistic Regression | isotonic | 0.1304 | 0.4155 | 0.0054 |

Figure: `reliability_diagrams.png`.


---
Run time: 1.3 min. Sections that failed: none.
