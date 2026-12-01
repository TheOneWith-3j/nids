# Results: Decision Tree vs Random Forest

> **WARNING: synthetic demo data. These numbers are meaningless for real network security.**

## Data
- Rows: 40,400 raw -> 39,878 after cleaning
  (122 missing/inf rows and 400 duplicates removed)
- Benign: 31,903 | Malicious: 7,975
- Split (stratified): {'train': 23926, 'validation': 7976, 'test': 7976}
- Columns dropped: ['Flow ID', 'Source IP', 'Source Port', 'Destination IP', 'Timestamp'] (identifiers) + constant columns []

## Selected hyper-parameters (best validation F1)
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
  }
}

## Test-set comparison
| model | accuracy | precision | recall | f1 | roc_auc | fpr | fnr | train_time_s | predict_time_s | total_tree_nodes |
|---|---|---|---|---|---|---|---|---|---|---|
| Decision Tree | 0.8390 | 0.5706 | 0.7875 | 0.6617 | 0.8269 | 0.1481 | 0.2125 | 1.4123 | 0.0018 | 1439 |
| Random Forest | 0.8759 | 0.8721 | 0.4445 | 0.5889 | 0.8709 | 0.0163 | 0.5555 | 0.7290 | 0.0140 | 105262 |

False positive rate = benign flows flagged malicious; false negative rate = attacks missed.

## Per-attack detection rate (test set)
| attack | Decision Tree detection_rate | Decision Tree n_test_flows | Random Forest detection_rate | Random Forest n_test_flows |
|---|---|---|---|---|
| Bot | 0.3733 | 75 | 0.0000 | 75 |
| DDoS | 0.6567 | 402 | 0.1642 | 402 |
| DoS Hulk | 0.8288 | 473 | 0.4144 | 473 |
| FTP-Patator | 0.7788 | 113 | 0.2035 | 113 |
| PortScan | 0.9430 | 316 | 0.9304 | 316 |
| SSH-Patator | 0.9055 | 127 | 0.7717 | 127 |
| Web Attack - Brute Force | 0.7978 | 89 | 0.3596 | 89 |

## Top-5 features
- Decision Tree: ['Destination Port', 'Average Packet Size', 'Bwd Packet Length Mean', 'Flow IAT Mean', 'Total Fwd Packets']
- Random Forest: ['Destination Port', 'Total Length of Bwd Packets', 'Average Packet Size', 'Total Length of Fwd Packets', 'Flow IAT Mean']

Figures are in `figures/`; Decision Tree rules in `decision_tree_rules.txt`.
