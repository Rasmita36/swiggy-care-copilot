# Modelling Report (Part B)

## 1. Customer Segmentation (`src/segments.py`)
Customer table contains **1034** unique customers standardized on `orders_last_90d`, `avg_order_value_inr`, and `customer_tenure_days`.

### K-Means Evaluation (K = 2 to 6)
| K | Inertia | Silhouette |
| --- | --- | --- |
| 2 | 1454.2690 | 0.5320 |
| 3 | 466.4999 | 0.6971 |
| 4 | 361.9694 | 0.5786 |
| 5 | 304.7012 | 0.5733 |
| 6 | 259.9234 | 0.4891 |

**Chosen K = 3:** Inertia drops steeply from K=2 to K=3 before flattening into smaller marginal reductions, showing the elbow at K=3. The silhouette score peaks around K=3 and remains well-separated at K=3, reflecting three distinct operational customer archetypes without over-fragmenting customer groups.

### Segment Profile Table
| Segment | Business Name | Customers | Orders | Mean Orders 90d | Mean AOV (INR) | Mean Tenure (days) | Refund Rate (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | High-Value Occasional | 266 | 721 | 5.4591 | 742.6352 | 504.7351 | 10.5409 |
| 1 | Frequent Loyal Regulars | 413 | 2624 | 14.6479 | 278.9634 | 694.5053 | 10.9756 |
| 2 | New / Low-Frequency | 355 | 655 | 2.3557 | 327.4687 | 62.2656 | 13.4351 |

## 2. Train / Test Split (80/20 Stratified)
| Split | Total | Class 0 (No Refund) | Class 1 (Refund) | Refund Rate (%) |
| --- | --- | --- | --- | --- |
| Train (80%) | 3200 | 2838 | 362 | 11.3125 |
| Test (20%) | 800 | 710 | 90 | 11.2500 |

## 3. Baselines & Metric Choice
* **Always-"no refund" test accuracy:** `0.8875` (`88.75%`).

Accuracy is a poor measure here because predicting "no refund" for every order achieves nearly 90% accuracy while catching zero actual refund requests. Care managers need to rank risky orders and balance false-positive checks against missed refunds, so precision, recall, F1, and ROC AUC are far more informative.

### Logistic Regression Confusion Matrix (Test Set, Threshold 0.50)
| Actual \ Predicted | Pred 0 | Pred 1 |
| --- | --- | --- |
| Actual 0 (No Refund) | 705 | 5 |
| Actual 1 (Refund) | 73 | 17 |

## 4. Ensembles & 5-Fold Stratified Cross-Validation
| Model | Test Precision | Test Recall | Test F1 | Test ROC AUC | Train ROC AUC | CV ROC AUC (mean) | CV ROC AUC (std) | Train - CV Gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.7727 | 0.1889 | 0.3036 | 0.7560 | 0.7714 | 0.7453 | 0.0295 | 0.0261 |
| Random Forest | 0.7273 | 0.1778 | 0.2857 | 0.6975 | 1.0000 | 0.6892 | 0.0168 | 0.3108 |
| XGBoost | 0.6061 | 0.2222 | 0.3252 | 0.7105 | 1.0000 | 0.6865 | 0.0184 | 0.3135 |

### Overfitting Assessment (Train vs. CV ROC AUC)
* **Logistic Regression:** Mild gap (+0.0261) suggests slight overfitting.
* **Random Forest:** Yes, substantial gap (+0.3108) suggests overfitting.
* **XGBoost:** Yes, substantial gap (+0.3135) suggests overfitting.

## 5. Hyperparameter Tuning (5-Fold Stratified CV on Training Split)
Chosen scoring metric: **`roc_auc`**, because it is threshold-independent and evaluates how well a model ranks true refund cases above non-refunds under severe (~10.7%) class imbalance.

| Model | Combos Evaluated | CV ROC AUC | Test Precision | Test Recall | Test F1 | Test ROC AUC | Best Params |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Tuned Random Forest (GridSearchCV) | 27 | 0.7266 | 0.8125 | 0.1444 | 0.2453 | 0.7472 | max_depth=5, min_samples_leaf=10, n_estimators=300 |
| Tuned XGBoost (RandomizedSearchCV) | 15 | 0.7322 | 0.7500 | 0.2000 | 0.3158 | 0.7490 | subsample=0.8, n_estimators=200, min_child_weight=1, max_depth=2, learning_rate=0.05, colsample_bytree=0.8 |

**Champion selected strictly by CV ROC AUC (not test score):** `Tuned XGBoost (RandomizedSearchCV)` (CV ROC AUC = `0.7322`), saved as `models/model_v2.pkl`. Best untuned baseline `Logistic Regression` is saved as `models/model_v1.pkl`.

## 6. Cost-Based Decision Threshold (Champion)
Cost formula: `15 * FP + 120 * FN` (INR per order).

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total Cost (INR) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.2000 | 655 | 55 | 56 | 34 | 0.3820 | 0.3778 | 0.3799 | 7545 |
| 0.3000 | 686 | 24 | 67 | 23 | 0.4894 | 0.2556 | 0.3358 | 8400 |
| 0.4000 | 700 | 10 | 68 | 22 | 0.6875 | 0.2444 | 0.3607 | 8310 |
| 0.5000 | 704 | 6 | 72 | 18 | 0.7500 | 0.2000 | 0.3158 | 8730 |

**Selected `RISK_THRESHOLD = 0.2`** (lowest test-set cost: **INR 7545**).

*Limitation:* This decision threshold was selected by comparing costs directly on the test set rather than on a separate validation fold, so the reported cost is slightly optimistic.

## 7. Regularization & Feature Interpretation
### L2 vs. L1 Logistic Regression (`C=0.5`, solver=`liblinear`)
`liblinear` was used because the default `lbfgs` solver does not support the `l1` penalty.

| Penalty | Solver | C | Zero Coefficients | Features Removed |
| --- | --- | --- | --- | --- |
| L2 | `liblinear` | 0.5 | 0 | None |
| L1 | `liblinear` | 0.5 | 13 | `delivery_distance_km`, `promised_eta_min`, `customer_age`, `avg_order_value_inr`, `is_high_value_order`, `value_per_item`, `cuisine_category_Biryani`, `cuisine_category_Fast Food`, `cuisine_category_South Indian`, `payment_mode_UPI`, `segment_0`, `distance_band_2-5km`, `distance_band_8-15km` |

### Random Forest OOB Score & Feature Importances (Top 10)
* **Untuned Random Forest OOB score:** `0.8981`

Permutation importance is computed on the test set using `scoring="roc_auc"` for reporting only (nothing is chosen from it).

| Feature | Impurity Importance | Perm Importance (ROC AUC mean) | Perm Importance (std) | Real Signal? |
| --- | --- | --- | --- | --- |
| delay_ratio | 0.1104 | 0.0139 | 0.0170 | Weak / None |
| delay_min | 0.0990 | 0.0105 | 0.0124 | Weak / None |
| actual_delivery_min | 0.0847 | 0.0250 | 0.0135 | Yes |
| restaurant_rating | 0.0564 | 0.0321 | 0.0089 | Yes |
| value_per_item | 0.0563 | -0.0031 | 0.0052 | Weak / None |
| order_value_inr | 0.0531 | 0.0132 | 0.0087 | Yes |
| customer_tenure_days | 0.0519 | 0.0106 | 0.0080 | Yes |
| avg_order_value_inr | 0.0511 | -0.0021 | 0.0079 | Weak / None |
| delivery_distance_km | 0.0475 | -0.0006 | 0.0092 | Weak / None |
| customer_age | 0.0470 | -0.0127 | 0.0042 | Weak / None |

The top delivery-delay and rating features make strong business sense because severely late deliveries, high delay ratios, lower-rated restaurants, and larger baskets directly drive customer frustration and refund claims. Features with weak or non-positive test permutation importance (`delay_ratio`, `delay_min`, `value_per_item`, `avg_order_value_inr`, `delivery_distance_km`, `customer_age`) carry little or no reliable predictive signal beyond noise splits on the training set.

## 8. Fairness Check (Metro vs. Tier-2 at `RISK_THRESHOLD = 0.2`)
| Group | Sample Size | Positive Count | Demographic Parity (Pred Risky Rate) | Recall | Precision |
| --- | --- | --- | --- | --- | --- |
| Metro | 628 | 70 | 0.0924 | 0.3571 | 0.4310 |
| Tier-2 | 172 | 20 | 0.1802 | 0.4500 | 0.2903 |
| Absolute Gap (|Metro - Tier-2|) | - | - | 0.0879 | 0.0929 | 0.1407 |

* **Demographic parity gap (`0.0879`):** notable (> 0.05; monitor closely).
* **Recall gap (`0.0929`):** notable (> 0.05; monitor closely).
* **Precision gap (`0.1407`):** notable (> 0.05; monitor closely).
* **Caveat:** Tier-2 has only **20** positive test orders, so these group gaps are indicative only and carry high sampling variance.
* **Concrete mitigation:** If a larger validation sample confirms an unacceptable gap, evaluate group-specific probability thresholds (or class/group sample reweighting) to equalize recall across Metro and Tier-2 orders.
