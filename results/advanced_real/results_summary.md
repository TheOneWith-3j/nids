# Results (advanced suite)

## Data
- 283,138 raw rows -> 269,108 clean (275 missing/inf, 13,755 duplicates removed)
- Benign 220,438 | malicious 48,670 | split {'train': 161464, 'validation': 53822, 'test': 53822}
- Identifier columns dropped: []

## 1. Models and baselines (test set)
Selected hyper-parameters (best validation F1):
```
{
  "Decision Tree": {
    "max_depth": 20,
    "min_samples_leaf": 1,
    "class_weight": "balanced"
  },
  "Random Forest": {
    "n_estimators": 50,
    "max_depth": 20,
    "class_weight": "balanced_subsample"
  },
  "Logistic Regression": {
    "C": 10.0,
    "class_weight": null
  },
  "Linear SVM": {
    "C": 1.0,
    "class_weight": null
  },
  "Dummy (all benign)": {
    "strategy": "most_frequent"
  }
}
```

| model | accuracy | precision | recall | f1 | roc_auc | fpr | fnr | train_time_s | predict_time_s |
|---|---|---|---|---|---|---|---|---|---|
| Decision Tree | 0.9985 | 0.9945 | 0.9973 | 0.9959 | 0.9983 | 0.0012 | 0.0027 | 3.8040 | 0.0067 |
| Random Forest | 0.9984 | 0.9956 | 0.9958 | 0.9957 | 0.9998 | 0.0010 | 0.0042 | 2.0670 | 0.0296 |
| Logistic Regression | 0.9826 | 0.9606 | 0.9426 | 0.9515 | 0.9947 | 0.0085 | 0.0574 | 2.7794 | 0.0354 |
| Linear SVM | 0.9831 | 0.9605 | 0.9458 | 0.9531 | 0.9946 | 0.0086 | 0.0542 | 6.8468 | 0.0329 |
| Dummy (all benign) | 0.8191 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0000 | 1.0000 | 0.0029 | 0.0002 |

`Dummy (all benign)` shows what accuracy alone rewards on imbalanced data. Figures: `metric_comparison_all.png`, `roc_curves_all.png`, `fpr_fnr_all.png`.

## 2a. Stratified 5-fold cross-validation (training data, 100,000 rows)
| model | f1 | recall | precision | fpr |
|---|---|---|---|---|
| Decision Tree | 0.9941 ± 0.0013 | 0.9958 ± 0.0014 | 0.9925 ± 0.0016 | 0.0017 ± 0.0004 |
| Random Forest | 0.9947 ± 0.0009 | 0.9938 ± 0.0021 | 0.9956 ± 0.0008 | 0.0010 ± 0.0002 |
| Logistic Regression | 0.9477 ± 0.0020 | 0.9395 ± 0.0034 | 0.9562 ± 0.0041 | 0.0095 ± 0.0009 |
| Linear SVM | 0.9505 ± 0.0020 | 0.9438 ± 0.0031 | 0.9573 ± 0.0062 | 0.0093 ± 0.0014 |
| Dummy (all benign) | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |

Paired t-test over folds, Random Forest minus Decision Tree (few folds: indicative only):

| metric | Decision Tree mean | Random Forest mean | mean diff (b-a) | t | p_value |
|---|---|---|---|---|---|
| f1 | 0.9941 | 0.9947 | 0.0006 | 1.9349 | 0.1251 |
| recall | 0.9958 | 0.9938 | -0.0020 | -4.9220 | 0.0079 |
| fpr | 0.0017 | 0.0010 | -0.0007 | -4.7918 | 0.0087 |

Figure: `cv_results.png`.

## 2b. Significance on the test set (Decision Tree = A, Random Forest = B)
- Exact McNemar test: A-only-correct=30, B-only-correct=26, p = 0.689
- Bootstrap (1000 resamples) 95 % CI of metric(B) - metric(A):

| metric | mean diff (B-A) | ci95_low | ci95_high | significant |
|---|---|---|---|---|
| f1 | -0.0002 | -0.0009 | 0.0006 | False |
| recall | -0.0015 | -0.0026 | -0.0005 | True |
| precision | 0.0011 | 0.0001 | 0.0023 | True |
| fpr | -0.0003 | -0.0005 | -0.0000 | True |

## 3. Threshold tuning for a false-alarm budget
Threshold chosen on the validation set (highest recall with validation FPR <= target), then applied to the test set.

| model | target_fpr | threshold | val_fpr | test_fpr | test_recall | test_precision | test_f1 |
|---|---|---|---|---|---|---|---|
| Decision Tree | 0.0010 | 0.9991 | 0.0010 | 0.0008 | 0.9340 | 0.9959 | 0.9640 |
| Decision Tree | 0.0050 | 0.8191 | 0.0016 | 0.0012 | 0.9973 | 0.9945 | 0.9959 |
| Decision Tree | 0.0100 | 0.8191 | 0.0016 | 0.0012 | 0.9973 | 0.9945 | 0.9959 |
| Decision Tree | 0.0500 | 0.8191 | 0.0016 | 0.0012 | 0.9973 | 0.9945 | 0.9959 |
| Random Forest | 0.0010 | 0.5471 | 0.0010 | 0.0010 | 0.9949 | 0.9957 | 0.9953 |
| Random Forest | 0.0050 | 0.1263 | 0.0043 | 0.0043 | 0.9989 | 0.9810 | 0.9899 |
| Random Forest | 0.0100 | 0.0470 | 0.0100 | 0.0087 | 0.9994 | 0.9621 | 0.9804 |
| Random Forest | 0.0500 | 0.0146 | 0.0321 | 0.0300 | 0.9996 | 0.8803 | 0.9362 |
| Logistic Regression | 0.0010 | 0.9834 | 0.0010 | 0.0009 | 0.5485 | 0.9926 | 0.7065 |
| Logistic Regression | 0.0050 | 0.7251 | 0.0050 | 0.0042 | 0.9101 | 0.9793 | 0.9435 |
| Logistic Regression | 0.0100 | 0.4919 | 0.0100 | 0.0086 | 0.9440 | 0.9603 | 0.9521 |
| Logistic Regression | 0.0500 | 0.0818 | 0.0498 | 0.0478 | 0.9888 | 0.8203 | 0.8967 |
| Linear SVM | 0.0010 | 1.0763 | 0.0010 | 0.0010 | 0.5599 | 0.9916 | 0.7157 |
| Linear SVM | 0.0050 | 0.2668 | 0.0050 | 0.0050 | 0.9081 | 0.9756 | 0.9406 |
| Linear SVM | 0.0100 | -0.0016 | 0.0100 | 0.0086 | 0.9460 | 0.9603 | 0.9531 |
| Linear SVM | 0.0500 | -0.6954 | 0.0493 | 0.0479 | 0.9880 | 0.8199 | 0.8961 |

Notes: `threshold = inf` means no threshold met the FPR budget on the validation set (so nothing is flagged and test recall is 0). A single Decision Tree outputs only a handful of distinct leaf scores, so it often cannot reach a very small FPR; forests and linear models give finer scores. `nan` precision means no flow was flagged.

Figures: `pr_curves.png`, `recall_at_target_fpr.png`.

## 4. Error analysis

### Decision Tree: miss rate per attack type
| attack | n_test_flows | missed | miss_rate |
|---|---|---|---|
| Web Attack - Sql Injection | 3 | 1 | 0.3333 |
| Infiltration | 10 | 3 | 0.3000 |
| Bot | 46 | 7 | 0.1522 |
| Web Attack - Brute Force | 35 | 1 | 0.0286 |
| DoS slowloris | 111 | 2 | 0.0180 |
| DoS GoldenEye | 220 | 1 | 0.0045 |
| DDoS | 2578 | 6 | 0.0023 |
| PortScan | 2866 | 4 | 0.0014 |
| DoS Hulk | 3522 | 1 | 0.0003 |
| DoS Slowhttptest | 107 | 0 | 0.0000 |
| FTP-Patator | 137 | 0 | 0.0000 |
| Heartbleed | 1 | 0 | 0.0000 |
| SSH-Patator | 80 | 0 | 0.0000 |
| Web Attack - XSS | 18 | 0 | 0.0000 |

Median value of the top features for caught / missed attacks and correct / false alarms:

| feature | TP (attack caught) | FN (attack missed) | TN (benign ok) | FP (false alarm) |
|---|---|---|---|---|
| Bwd Packet Length Std | 1495.7224 | 0.0000 | 0.0000 | 0.0000 |
| Average Packet Size | 534.0000 | 8.0000 | 76.1667 | 5.0000 |
| Bwd Packet Length Mean | 881.2500 | 6.0000 | 80.0000 | 6.0000 |
| Packet Length Variance | 1228375.2500 | 0.0000 | 871.1111 | 5.3333 |
| Packet Length Mean | 424.8055 | 6.0000 | 60.0000 | 3.3333 |
| Destination Port | 80.0000 | 101.5000 | 80.0000 | 1120.0000 |
| Fwd Packet Length Max | 20.0000 | 6.0000 | 41.0000 | 2.0000 |
| Max Packet Length | 2907.0000 | 6.0000 | 95.0000 | 6.0000 |

Most common destination ports among false alarms:

| port | false_alarms |
|---|---|
| 80 | 20 |
| 8080 | 9 |
| 22 | 2 |
| 443 | 2 |
| 32769 | 1 |
| 1088 | 1 |
| 54832 | 1 |
| 51493 | 1 |

### Random Forest: miss rate per attack type
| attack | n_test_flows | missed | miss_rate |
|---|---|---|---|
| Bot | 46 | 20 | 0.4348 |
| Web Attack - Sql Injection | 3 | 1 | 0.3333 |
| Infiltration | 10 | 3 | 0.3000 |
| Web Attack - Brute Force | 35 | 1 | 0.0286 |
| DoS slowloris | 111 | 2 | 0.0180 |
| SSH-Patator | 80 | 1 | 0.0125 |
| DoS Hulk | 3522 | 7 | 0.0020 |
| DDoS | 2578 | 5 | 0.0019 |
| PortScan | 2866 | 1 | 0.0003 |
| DoS GoldenEye | 220 | 0 | 0.0000 |
| DoS Slowhttptest | 107 | 0 | 0.0000 |
| FTP-Patator | 137 | 0 | 0.0000 |
| Heartbleed | 1 | 0 | 0.0000 |
| Web Attack - XSS | 18 | 0 | 0.0000 |

Median value of the top features for caught / missed attacks and correct / false alarms:

| feature | TP (attack caught) | FN (attack missed) | TN (benign ok) | FP (false alarm) |
|---|---|---|---|---|
| Bwd Packet Length Std | 1495.7224 | 0.0000 | 0.0000 | 0.0000 |
| Average Packet Size | 677.7222 | 9.0000 | 76.1667 | 3.0000 |
| Bwd Packet Length Mean | 1288.3334 | 6.0000 | 80.0000 | 6.0000 |
| Packet Length Variance | 1269426.3750 | 0.0000 | 871.1111 | 5.3333 |
| Packet Length Mean | 631.5263 | 6.0000 | 60.0000 | 2.5714 |
| Destination Port | 80.0000 | 444.0000 | 80.0000 | 1088.0000 |
| Fwd Packet Length Max | 20.0000 | 6.0000 | 41.0000 | 0.0000 |
| Max Packet Length | 2920.0000 | 6.0000 | 95.0000 | 6.0000 |

Most common destination ports among false alarms:

| port | false_alarms |
|---|---|
| 80 | 20 |
| 8080 | 6 |
| 32769 | 1 |
| 1088 | 1 |
| 51493 | 1 |
| 30951 | 1 |
| 2557 | 1 |
| 212 | 1 |

Discuss: do the missed attacks resemble benign traffic on the top features? Which rare classes are hardest, and why?

## 5. Generalisation to unseen days
Scenario: **train Monday+Tuesday+Wednesday -> test Thursday+Friday** (hyper-parameters fixed from the main run).

| scenario | model | n | n_attack | accuracy | precision | recall | f1 | fpr |
|---|---|---|---|---|---|---|---|---|
| temporal split | Decision Tree | 112064 | 27755 | 0.8239 | 0.9944 | 0.2904 | 0.4495 | 0.0005 |
| random split (main) | Decision Tree | - | - | 0.9985 | 0.9945 | 0.9973 | 0.9959 | 0.0012 |
| temporal split | Random Forest | 112064 | 27755 | 0.8240 | 0.9956 | 0.2905 | 0.4498 | 0.0004 |
| random split (main) | Random Forest | - | - | 0.9984 | 0.9956 | 0.9958 | 0.9957 | 0.0010 |
| temporal split | Logistic Regression | 112064 | 27755 | 0.8213 | 0.9462 | 0.2952 | 0.4499 | 0.0055 |
| random split (main) | Logistic Regression | - | - | 0.9826 | 0.9606 | 0.9426 | 0.9515 | 0.0085 |

Per-attack detection (`seen_in_training` tells whether that attack type existed in the training days):

| model | attack | n_test_flows | detection_rate | seen_in_training |
|---|---|---|---|---|
| Decision Tree | Bot | 194 | 0.0000 | False |
| Decision Tree | DDoS | 12802 | 0.6269 | False |
| Decision Tree | Infiltration | 36 | 0.0000 | False |
| Decision Tree | PortScan | 14489 | 0.0010 | False |
| Decision Tree | Web Attack - Brute Force | 148 | 0.0541 | False |
| Decision Tree | Web Attack - Sql Injection | 21 | 0.6190 | False |
| Decision Tree | Web Attack - XSS | 65 | 0.0000 | False |
| Random Forest | Bot | 194 | 0.0000 | False |
| Random Forest | DDoS | 12802 | 0.6279 | False |
| Random Forest | Infiltration | 36 | 0.0000 | False |
| Random Forest | PortScan | 14489 | 0.0010 | False |
| Random Forest | Web Attack - Brute Force | 148 | 0.0135 | False |
| Random Forest | Web Attack - Sql Injection | 21 | 0.3810 | False |
| Random Forest | Web Attack - XSS | 65 | 0.0154 | False |
| Logistic Regression | Bot | 194 | 0.0000 | False |
| Logistic Regression | DDoS | 12802 | 0.6284 | False |
| Logistic Regression | Infiltration | 36 | 0.0000 | False |
| Logistic Regression | PortScan | 14489 | 0.0099 | False |
| Logistic Regression | Web Attack - Brute Force | 148 | 0.0000 | False |
| Logistic Regression | Web Attack - Sql Injection | 21 | 0.0952 | False |
| Logistic Regression | Web Attack - XSS | 65 | 0.0154 | False |

Leave-one-day-out (recall is blank/NaN for days with no attacks):

| held_out_day | model | n_flows | n_attack_flows | recall | fpr | f1 |
|---|---|---|---|---|---|---|
| Monday | Decision Tree | 51752 | 0 | nan | 0.0026 | 0.0000 |
| Monday | Random Forest | 51752 | 0 | nan | 0.0009 | 0.0000 |
| Monday | Logistic Regression | 51752 | 0 | nan | 0.0145 | 0.0000 |
| Tuesday | Decision Tree | 43164 | 1071 | 0.0000 | 0.0012 | 0.0000 |
| Tuesday | Random Forest | 43164 | 1071 | 0.0075 | 0.0018 | 0.0139 |
| Tuesday | Logistic Regression | 43164 | 1071 | 0.2848 | 0.0160 | 0.2976 |
| Wednesday | Decision Tree | 62128 | 19844 | 0.1339 | 0.0008 | 0.2358 |
| Wednesday | Random Forest | 62128 | 19844 | 0.0069 | 0.0000 | 0.0137 |
| Wednesday | Logistic Regression | 62128 | 19844 | 0.0239 | 0.0041 | 0.0464 |
| Thursday | Decision Tree | 43812 | 270 | 0.0593 | 0.0564 | 0.0117 |
| Thursday | Random Forest | 43812 | 270 | 0.0037 | 0.0028 | 0.0051 |
| Thursday | Logistic Regression | 43812 | 270 | 0.0111 | 0.0930 | 0.0014 |
| Friday | Decision Tree | 68252 | 27485 | 0.2937 | 0.0006 | 0.4537 |
| Friday | Random Forest | 68252 | 27485 | 0.2935 | 0.0005 | 0.4536 |
| Friday | Logistic Regression | 68252 | 27485 | 0.2951 | 0.0052 | 0.4530 |

Figures: `temporal_vs_random_split.png`, `leave_one_day_out.png`.

## 6. Multi-class attack-type classification (80/20 stratified split, hyper-parameters from the binary tuning)
Classes with fewer than 20 flows were pooled into 'Other-Rare': ['Heartbleed'].

| model | accuracy | macro_precision | macro_recall | macro_f1 | weighted_f1 |
|---|---|---|---|---|---|
| Decision Tree | 0.9970 | 0.8348 | 0.8682 | 0.8478 | 0.9972 |
| Random Forest | 0.9958 | 0.8591 | 0.8421 | 0.8322 | 0.9964 |
| Logistic Regression | 0.9953 | 0.8751 | 0.7823 | 0.8016 | 0.9951 |

Per-class F1 and support:

| class | support | Decision Tree F1 | Random Forest F1 | Logistic Regression F1 |
|---|---|---|---|---|
| BENIGN | 44088 | 0.9985 | 0.9977 | 0.9976 |
| Bot | 39 | 0.6139 | 0.3314 | 0.4314 |
| DDoS | 2560 | 0.9998 | 0.9996 | 0.9988 |
| DoS GoldenEye | 206 | 0.9805 | 0.9902 | 0.9655 |
| DoS Hulk | 3539 | 0.9962 | 0.9930 | 0.9827 |
| DoS Slowhttptest | 108 | 0.9677 | 0.9633 | 0.9005 |
| DoS slowloris | 114 | 0.9692 | 0.9821 | 0.9013 |
| FTP-Patator | 133 | 0.9962 | 0.9962 | 0.9962 |
| Infiltration | 7 | 0.9333 | 0.7273 | 0.7692 |
| Other-Rare | 2 | 1.0000 | 1.0000 | 1.0000 |
| PortScan | 2898 | 0.9921 | 0.9966 | 0.9955 |
| SSH-Patator | 81 | 0.9938 | 0.9938 | 0.9689 |
| Web Attack - Brute Force | 30 | 0.6032 | 0.7188 | 0.7164 |
| Web Attack - Sql Injection | 4 | 0.2857 | 0.5714 | 0.4000 |
| Web Attack - XSS | 13 | 0.3871 | 0.2222 | 0.0000 |

Macro-F1 weights every class equally, so it exposes weakness on rare attacks that accuracy hides.

## 7. Imbalance handling (training set capped at 150,000 rows)
| model | strategy | train_rows | train_malicious_share | fit_time_s | val_f1 | test_precision | test_recall | test_f1 | test_fpr |
|---|---|---|---|---|---|---|---|---|---|
| Decision Tree | none | 150000 | 0.1809 | 4.0639 | 0.9935 | 0.9949 | 0.9952 | 0.9950 | 0.0011 |
| Decision Tree | class weights | 150000 | 0.1809 | 3.5363 | 0.9948 | 0.9942 | 0.9976 | 0.9959 | 0.0013 |
| Decision Tree | random undersampling | 54258 | 0.5000 | 0.8964 | 0.9914 | 0.9870 | 0.9976 | 0.9923 | 0.0029 |
| Decision Tree | SMOTE (simplified) | 245742 | 0.5000 | 5.4559 | 0.9946 | 0.9934 | 0.9980 | 0.9957 | 0.0015 |
| Random Forest | none | 150000 | 0.1809 | 2.0272 | 0.9940 | 0.9956 | 0.9949 | 0.9952 | 0.0010 |
| Random Forest | class weights | 150000 | 0.1809 | 1.8796 | 0.9955 | 0.9955 | 0.9957 | 0.9956 | 0.0010 |
| Random Forest | random undersampling | 54258 | 0.5000 | 0.5383 | 0.9933 | 0.9913 | 0.9969 | 0.9941 | 0.0019 |
| Random Forest | SMOTE (simplified) | 245742 | 0.5000 | 4.0883 | 0.9951 | 0.9946 | 0.9969 | 0.9957 | 0.0012 |

Resampling touches the training data only. Compare recall vs false-positive rate: oversampling/class weights usually raise recall and FPR together.

## 8. Feature analysis
Top-5 by method: {"rf_impurity": ["Bwd Packet Length Std", "Average Packet Size", "Bwd Packet Length Mean", "Packet Length Variance", "Packet Length Mean"], "perm_rf": ["Destination Port", "Fwd IAT Min", "Init_Win_bytes_forward", "Init_Win_bytes_backward", "URG Flag Count"], "mutual_info": ["Packet Length Std", "Packet Length Variance", "Average Packet Size", "Packet Length Mean", "Subflow Bwd Bytes"]}

Spearman correlation between RF impurity and permutation importance: rho = 0.182 (p = 0.13). Impurity importance can be biased towards high-cardinality features, so disagreement is worth discussing.

Test F1 using only the top-k features (or k PCA components), training capped at 60,000 rows:

| method | k | model | val_f1 | test_f1 | test_recall | test_fpr |
|---|---|---|---|---|---|---|
| RF impurity | 3 | Decision Tree | 0.9557 | 0.9571 | 0.9449 | 0.0065 |
| RF impurity | 3 | Random Forest | 0.9578 | 0.9594 | 0.9454 | 0.0056 |
| RF impurity | 5 | Decision Tree | 0.9593 | 0.9616 | 0.9469 | 0.0050 |
| RF impurity | 5 | Random Forest | 0.9608 | 0.9618 | 0.9460 | 0.0047 |
| RF impurity | 10 | Decision Tree | 0.9367 | 0.9393 | 0.9959 | 0.0275 |
| RF impurity | 10 | Random Forest | 0.9376 | 0.9399 | 0.9952 | 0.0270 |
| RF impurity | 20 | Decision Tree | 0.9868 | 0.9884 | 0.9953 | 0.0041 |
| RF impurity | 20 | Random Forest | 0.9888 | 0.9903 | 0.9962 | 0.0035 |
| RF impurity | 40 | Decision Tree | 0.9935 | 0.9937 | 0.9952 | 0.0017 |
| RF impurity | 40 | Random Forest | 0.9938 | 0.9942 | 0.9937 | 0.0012 |
| RF impurity | 70 | Decision Tree | 0.9934 | 0.9932 | 0.9942 | 0.0017 |
| RF impurity | 70 | Random Forest | 0.9932 | 0.9933 | 0.9923 | 0.0013 |
| Mutual information | 3 | Decision Tree | 0.9274 | 0.9312 | 0.9314 | 0.0152 |
| Mutual information | 3 | Random Forest | 0.9340 | 0.9360 | 0.9351 | 0.0139 |
| Mutual information | 5 | Decision Tree | 0.9595 | 0.9607 | 0.9467 | 0.0053 |
| Mutual information | 5 | Random Forest | 0.9613 | 0.9620 | 0.9453 | 0.0044 |
| Mutual information | 10 | Decision Tree | 0.9600 | 0.9623 | 0.9475 | 0.0048 |
| Mutual information | 10 | Random Forest | 0.9619 | 0.9635 | 0.9471 | 0.0042 |
| Mutual information | 20 | Decision Tree | 0.9902 | 0.9900 | 0.9900 | 0.0022 |
| Mutual information | 20 | Random Forest | 0.9926 | 0.9922 | 0.9921 | 0.0017 |
| Mutual information | 40 | Decision Tree | 0.9909 | 0.9931 | 0.9939 | 0.0017 |
| Mutual information | 40 | Random Forest | 0.9917 | 0.9917 | 0.9891 | 0.0013 |
| Mutual information | 70 | Decision Tree | 0.9930 | 0.9934 | 0.9947 | 0.0017 |
| Mutual information | 70 | Random Forest | 0.9930 | 0.9933 | 0.9922 | 0.0012 |
| Permutation (RF) | 3 | Decision Tree | 0.9216 | 0.9219 | 0.9778 | 0.0317 |
| Permutation (RF) | 3 | Random Forest | 0.9233 | 0.9241 | 0.9799 | 0.0311 |
| Permutation (RF) | 5 | Decision Tree | 0.9873 | 0.9877 | 0.9923 | 0.0038 |
| Permutation (RF) | 5 | Random Forest | 0.9885 | 0.9893 | 0.9929 | 0.0032 |
| Permutation (RF) | 10 | Decision Tree | 0.9887 | 0.9891 | 0.9912 | 0.0029 |
| Permutation (RF) | 10 | Random Forest | 0.9927 | 0.9928 | 0.9945 | 0.0020 |
| Permutation (RF) | 20 | Decision Tree | 0.9931 | 0.9932 | 0.9950 | 0.0019 |
| Permutation (RF) | 20 | Random Forest | 0.9948 | 0.9952 | 0.9955 | 0.0011 |
| Permutation (RF) | 40 | Decision Tree | 0.9937 | 0.9939 | 0.9948 | 0.0015 |
| Permutation (RF) | 40 | Random Forest | 0.9951 | 0.9950 | 0.9950 | 0.0011 |
| Permutation (RF) | 70 | Decision Tree | 0.9931 | 0.9935 | 0.9945 | 0.0017 |
| Permutation (RF) | 70 | Random Forest | 0.9932 | 0.9935 | 0.9925 | 0.0012 |
| PCA | 3 | Decision Tree | 0.9551 | 0.9552 | 0.9579 | 0.0105 |
| PCA | 3 | Random Forest | 0.9657 | 0.9653 | 0.9660 | 0.0078 |
| PCA | 5 | Decision Tree | 0.9764 | 0.9757 | 0.9784 | 0.0060 |
| PCA | 5 | Random Forest | 0.9866 | 0.9859 | 0.9812 | 0.0021 |
| PCA | 10 | Decision Tree | 0.9831 | 0.9840 | 0.9841 | 0.0035 |
| PCA | 10 | Random Forest | 0.9892 | 0.9907 | 0.9882 | 0.0015 |
| PCA | 20 | Decision Tree | 0.9853 | 0.9858 | 0.9881 | 0.0037 |
| PCA | 20 | Random Forest | 0.9916 | 0.9913 | 0.9890 | 0.0014 |
| PCA | 40 | Decision Tree | 0.9863 | 0.9858 | 0.9875 | 0.0035 |
| PCA | 40 | Random Forest | 0.9923 | 0.9918 | 0.9893 | 0.0012 |
| PCA | 70 | Decision Tree | 0.9840 | 0.9832 | 0.9861 | 0.0044 |
| PCA | 70 | Random Forest | 0.9923 | 0.9916 | 0.9885 | 0.0012 |

Figures: `feature_importance_methods.png`, `feature_selection_curve.png`.

## 9. Bias-variance and regularisation
Validation curves and learning curves use a training subset of 60,000 rows and the validation set.

Validation curves (a large train-vs-validation gap = high variance / over-fitting; both low = high bias):

| curve | value | train_f1 | val_f1 |
|---|---|---|---|
| Decision Tree: max_depth | 1.0000 | 0.6569 | 0.6555 |
| Decision Tree: max_depth | 2.0000 | 0.6898 | 0.6945 |
| Decision Tree: max_depth | 3.0000 | 0.8447 | 0.8465 |
| Decision Tree: max_depth | 5.0000 | 0.9610 | 0.9579 |
| Decision Tree: max_depth | 8.0000 | 0.9872 | 0.9856 |
| Decision Tree: max_depth | 12.0000 | 0.9922 | 0.9897 |
| Decision Tree: max_depth | 16.0000 | 0.9979 | 0.9939 |
| Decision Tree: max_depth | 24.0000 | 0.9999 | 0.9928 |
| Decision Tree: max_depth | 32.0000 | 0.9999 | 0.9928 |
| Decision Tree: min_samples_leaf (no depth limit) | 1.0000 | 0.9999 | 0.9928 |
| Decision Tree: min_samples_leaf (no depth limit) | 2.0000 | 0.9972 | 0.9923 |
| Decision Tree: min_samples_leaf (no depth limit) | 5.0000 | 0.9945 | 0.9915 |
| Decision Tree: min_samples_leaf (no depth limit) | 10.0000 | 0.9929 | 0.9905 |
| Decision Tree: min_samples_leaf (no depth limit) | 20.0000 | 0.9890 | 0.9865 |
| Decision Tree: min_samples_leaf (no depth limit) | 50.0000 | 0.9755 | 0.9744 |
| Decision Tree: min_samples_leaf (no depth limit) | 100.0000 | 0.9645 | 0.9648 |
| Decision Tree: min_samples_leaf (no depth limit) | 200.0000 | 0.9346 | 0.9369 |
| Random Forest: n_estimators | 1.0000 | 0.9951 | 0.9880 |
| Random Forest: n_estimators | 3.0000 | 0.9980 | 0.9913 |
| Random Forest: n_estimators | 10.0000 | 0.9989 | 0.9924 |
| Random Forest: n_estimators | 25.0000 | 0.9988 | 0.9930 |
| Random Forest: n_estimators | 50.0000 | 0.9989 | 0.9934 |
| Random Forest: n_estimators | 100.0000 | 0.9990 | 0.9934 |

Learning curves:

| model | train_rows | train_f1 | val_f1 |
|---|---|---|---|
| Decision Tree | 3000 | 1.0000 | 0.9697 |
| Decision Tree | 6000 | 1.0000 | 0.9834 |
| Decision Tree | 12000 | 1.0000 | 0.9872 |
| Decision Tree | 24000 | 1.0000 | 0.9900 |
| Decision Tree | 42000 | 0.9996 | 0.9927 |
| Decision Tree | 60000 | 0.9993 | 0.9930 |
| Random Forest | 3000 | 1.0000 | 0.9784 |
| Random Forest | 6000 | 1.0000 | 0.9837 |
| Random Forest | 12000 | 1.0000 | 0.9900 |
| Random Forest | 24000 | 0.9998 | 0.9909 |
| Random Forest | 42000 | 0.9995 | 0.9921 |
| Random Forest | 60000 | 0.9989 | 0.9934 |

Empirical decomposition of the squared error of P(attack) over 15 bootstrap-trained models (class weights switched off; training subset 30,000 rows; evaluated on the validation set). Expected squared error = bias² (includes irreducible noise) + variance:

| model | expected_sq_error | bias_sq | variance |
|---|---|---|---|
| Decision Tree (depth 3: high bias) | 0.0387 | 0.0367 | 0.0020 |
| Decision Tree (tuned) | 0.0048 | 0.0026 | 0.0022 |
| Decision Tree (unpruned: high variance) | 0.0049 | 0.0026 | 0.0023 |
| Random Forest (tuned) | 0.0034 | 0.0029 | 0.0005 |

Figures: `validation_curves.png`, `learning_curves.png`, `bias_variance_decomposition.png`. Compare the variance column across models (averaging many trees is meant to reduce it) and the bias² column (a shallow tree is meant to raise it); report what you measure.

## 10. Calibration of predicted probabilities (uncertainty quantification)
Lower Brier score, log-loss and ECE = better calibrated. Platt scaling and isotonic regression are fitted on the validation set and evaluated on the test set. Note: models trained with class weights output inflated probabilities, so raw calibration can look poor even when ranking (ROC-AUC) is fine.

| model | variant | brier | log_loss | ece |
|---|---|---|---|---|
| Decision Tree | raw | 0.0015 | 0.0173 | 0.0014 |
| Decision Tree | Platt scaling | 0.0015 | 0.0109 | 0.0010 |
| Decision Tree | isotonic | 0.0015 | 0.0100 | 0.0004 |
| Random Forest | raw | 0.0015 | 0.0077 | 0.0015 |
| Random Forest | Platt scaling | 0.0015 | 0.0075 | 0.0013 |
| Random Forest | isotonic | 0.0014 | 0.0065 | 0.0003 |
| Logistic Regression | raw | 0.0132 | 0.0558 | 0.0072 |
| Logistic Regression | Platt scaling | 0.0131 | 0.0553 | 0.0048 |
| Logistic Regression | isotonic | 0.0127 | 0.0498 | 0.0013 |

Figure: `reliability_diagrams.png`.


---
Run time: 6.1 min. Sections that failed: none.
