import json
import os
from datetime import date
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

TARGET = "refund_requested"
DROP_COLS = [
    "order_id",
    "customer_id",
    "order_date",
    "city",
    "membership_level",
    TARGET,
]
FP_COST_INR = 15
FN_COST_INR = 120
THRESHOLDS = [0.2, 0.3, 0.4, 0.5]
FAIRNESS_GAP_LIMIT = 0.05  # Indicative threshold; small Tier-2 sample warrants caution


def prepare_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    data = df.copy()
    if "is_high_value_order" in data.columns:
        data["is_high_value_order"] = data["is_high_value_order"].astype(int)
    cat_cols = [c for c in ["segment", "distance_band"] if c in data.columns]
    if cat_cols:
        data = pd.get_dummies(data, columns=cat_cols, dtype=int)
    y = data[TARGET].astype(int)
    X = data.drop(columns=[c for c in DROP_COLS if c in data.columns]).astype(float)
    assert X.isna().sum().sum() == 0, "NaNs found in modelling feature matrix"
    return X, y


def _metrics(y_true, y_pred, y_prob) -> dict:
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def _md_table(rows: list[dict]) -> str:
    cols = list(rows[0].keys())
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = []
    for r in rows:
        vals = [f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c]) for c in cols]
        body.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep] + body)


def _overfit_note(train_auc: float, cv_auc: float) -> str:
    gap = train_auc - cv_auc
    if gap > 0.05:
        return f"Yes, substantial gap (+{gap:.4f}) suggests overfitting."
    if gap > 0.02:
        return f"Mild gap (+{gap:.4f}) suggests slight overfitting."
    return f"Minimal gap (+{gap:.4f}); no strong sign of overfitting."


def _format_params(params: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in params.items())


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("docs", exist_ok=True)

    df = pd.read_csv("data/processed/orders_model.csv")
    X, y = prepare_xy(df)
    feature_cols = list(X.columns)

    # Task 2: 80/20 stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    split_rows = [
        {
            "Split": "Train (80%)",
            "Total": int(len(y_train)),
            "Class 0 (No Refund)": int((y_train == 0).sum()),
            "Class 1 (Refund)": int((y_train == 1).sum()),
            "Refund Rate (%)": float(y_train.mean() * 100),
        },
        {
            "Split": "Test (20%)",
            "Total": int(len(y_test)),
            "Class 0 (No Refund)": int((y_test == 0).sum()),
            "Class 1 (Refund)": int((y_test == 1).sum()),
            "Refund Rate (%)": float(y_test.mean() * 100),
        },
    ]
    print("Split counts:")
    print(_md_table(split_rows))

    # Task 3: Dummy always-0 baseline
    dummy_acc = float((y_test == 0).mean())
    print(f"\nAlways-'no refund' test accuracy: {dummy_acc:.4f} ({dummy_acc * 100:.2f}%)")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Tasks 3 & 4: Baselines + 5-fold stratified CV
    lr = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    rf = RandomForestClassifier(n_estimators=100, oob_score=True, random_state=42)
    xgb = XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=1)

    baseline_defs = [
        ("Logistic Regression", lr, "max_iter=1000, StandardScaler pipeline"),
        ("Random Forest", rf, "n_estimators=100, oob_score=True"),
        ("XGBoost", xgb, "default trees, eval_metric=logloss"),
    ]

    baseline_rows = []
    lr_cm_rows = []
    best_v1 = {"cv_mean": -1.0}

    for name, model, hparams in baseline_defs:
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
        model.fit(X_train, y_train)
        train_auc = float(roc_auc_score(y_train, model.predict_proba(X_train)[:, 1]))
        test_prob = model.predict_proba(X_test)[:, 1]
        test_pred = (test_prob >= 0.5).astype(int)
        m = _metrics(y_test, test_pred, test_prob)

        if name == "Logistic Regression":
            tn, fp, fn, tp = confusion_matrix(y_test, test_pred).ravel()
            lr_cm_rows = [
                {"Actual \\ Predicted": "Actual 0 (No Refund)", "Pred 0": int(tn), "Pred 1": int(fp)},
                {"Actual \\ Predicted": "Actual 1 (Refund)", "Pred 0": int(fn), "Pred 1": int(tp)},
            ]

        cv_mean, cv_std = float(cv_scores.mean()), float(cv_scores.std())
        baseline_rows.append(
            {
                "Model": name,
                "Test Precision": m["precision"],
                "Test Recall": m["recall"],
                "Test F1": m["f1"],
                "Test ROC AUC": m["roc_auc"],
                "Train ROC AUC": train_auc,
                "CV ROC AUC (mean)": cv_mean,
                "CV ROC AUC (std)": cv_std,
                "Train - CV Gap": train_auc - cv_mean,
            }
        )

        if cv_mean > best_v1["cv_mean"]:
            best_v1 = {
                "name": name,
                "model": model,
                "hparams": hparams,
                "cv_mean": cv_mean,
                "test_roc_auc": m["roc_auc"],
                "test_f1": m["f1"],
            }

    print("\nBaselines & 5-fold CV:")
    print(_md_table(baseline_rows))
    print("\nLogistic Regression Confusion Matrix (threshold 0.5):")
    print(_md_table(lr_cm_rows))

    # Save best untuned baseline as model_v1.pkl
    joblib.dump(
        {
            "model": best_v1["model"],
            "columns": feature_cols,
            "version": "v1",
            "model_type": best_v1["name"],
        },
        "models/model_v1.pkl",
    )
    print(f"\nSaved best untuned baseline ({best_v1['name']}) to models/model_v1.pkl")

    # Task 5: Hyperparameter tuning
    rf_grid_params = {
        "n_estimators": [100, 200, 300],
        "max_depth": [5, 10, 15],
        "min_samples_leaf": [2, 5, 10],
    }
    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid=rf_grid_params,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    ).fit(X_train, y_train)

    xgb_dist = {
        "n_estimators": [100, 200, 300, 400],
        "max_depth": [2, 3, 4, 5, 6],
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.15],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "min_child_weight": [1, 3, 5],
    }
    xgb_rand = RandomizedSearchCV(
        XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=1),
        param_distributions=xgb_dist,
        n_iter=15,
        cv=cv,
        scoring="roc_auc",
        random_state=42,
        n_jobs=-1,
    ).fit(X_train, y_train)

    tuned_entries = []
    for label, search in [
        ("Tuned Random Forest (GridSearchCV)", rf_grid),
        ("Tuned XGBoost (RandomizedSearchCV)", xgb_rand),
    ]:
        probs = search.best_estimator_.predict_proba(X_test)[:, 1]
        tm = _metrics(y_test, (probs >= 0.5).astype(int), probs)
        tuned_entries.append(
            {
                "label": label,
                "n_combos": len(search.cv_results_["params"]),
                "best_params": search.best_params_,
                "cv_score": float(search.best_score_),
                "test": tm,
                "estimator": search.best_estimator_,
            }
        )

    tuned_rows = [
        {
            "Model": e["label"],
            "Combos Evaluated": e["n_combos"],
            "CV ROC AUC": e["cv_score"],
            "Test Precision": e["test"]["precision"],
            "Test Recall": e["test"]["recall"],
            "Test F1": e["test"]["f1"],
            "Test ROC AUC": e["test"]["roc_auc"],
            "Best Params": _format_params(e["best_params"]),
        }
        for e in tuned_entries
    ]
    print("\nTuning Summary:")
    print(_md_table(tuned_rows))

    # Pick champion strictly by CV ROC AUC (not test score)
    champion_entry = max(tuned_entries, key=lambda e: e["cv_score"])
    champion = champion_entry["estimator"]
    joblib.dump(
        {
            "model": champion,
            "columns": feature_cols,
            "version": "v2",
            "model_type": champion_entry["label"],
        },
        "models/model_v2.pkl",
    )
    print(f"\nChampion (by CV ROC AUC): {champion_entry['label']} -> models/model_v2.pkl")

    # Task 6: Cost-based decision threshold on test set
    champ_probs = champion.predict_proba(X_test)[:, 1]
    thr_rows = []
    best_thr, best_cost = 0.5, float("inf")
    for thr in THRESHOLDS:
        preds = (champ_probs >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
        cost = int(FP_COST_INR * fp + FN_COST_INR * fn)
        tm = _metrics(y_test, preds, champ_probs)
        thr_rows.append(
            {
                "Threshold": thr,
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp),
                "Precision": tm["precision"],
                "Recall": tm["recall"],
                "F1": tm["f1"],
                "Total Cost (INR)": cost,
            }
        )
        if cost < best_cost:
            best_thr, best_cost = thr, cost

    print("\nThreshold-Cost Table (Champion):")
    print(_md_table(thr_rows))
    print(f"Cheapest threshold: {best_thr} (Total Cost: INR {best_cost})")
    print(f"ACTION: Verify RISK_THRESHOLD = {best_thr} in src/predict.py")

    # Task 7: L1 vs L2 Logistic Regression (solver='liblinear', comparable C=0.5)
    scaler_reg = StandardScaler()
    X_tr_s = scaler_reg.fit_transform(X_train)
    l2_lr = LogisticRegression(l1_ratio=0.0, C=0.5, solver="liblinear", max_iter=1000, random_state=42).fit(
        X_tr_s, y_train
    )
    l1_lr = LogisticRegression(l1_ratio=1.0, C=0.5, solver="liblinear", max_iter=1000, random_state=42).fit(
        X_tr_s, y_train
    )
    l2_zero = int(np.sum(l2_lr.coef_[0] == 0.0))
    l1_removed = [col for col, w in zip(feature_cols, l1_lr.coef_[0]) if w == 0.0]
    print(f"\nRegularization (C=0.5, liblinear): L2 zero coeffs={l2_zero}, L1 zero coeffs={len(l1_removed)}")
    print("Features removed by L1:", l1_removed)

    # Task 7: RF OOB score, top-10 impurity & permutation importance on test set
    oob_score = float(rf.oob_score_)
    top10_idx = np.argsort(rf.feature_importances_)[::-1][:10]
    perm = permutation_importance(
        rf, X_test, y_test, scoring="roc_auc", n_repeats=15, random_state=42, n_jobs=-1
    )
    imp_rows = []
    no_signal_feats = []
    for i in top10_idx:
        fname = feature_cols[i]
        p_mean = float(perm.importances_mean[i])
        p_std = float(perm.importances_std[i])
        low_signal = (p_mean <= 0.001) or (p_mean - p_std <= 0.0)
        if low_signal:
            no_signal_feats.append(fname)
        imp_rows.append(
            {
                "Feature": fname,
                "Impurity Importance": float(rf.feature_importances_[i]),
                "Perm Importance (ROC AUC mean)": p_mean,
                "Perm Importance (std)": p_std,
                "Real Signal?": "Weak / None" if low_signal else "Yes",
            }
        )
    print(f"\nUntuned Random Forest OOB Score: {oob_score:.4f}")
    print(_md_table(imp_rows))

    # Task 8: Fairness check (Metro vs Tier-2 at RISK_THRESHOLD)
    champ_preds = (champ_probs >= best_thr).astype(int)
    fair_stats = {}
    fair_rows = []
    for col, label in [("city_tier_Metro", "Metro"), ("city_tier_Tier-2", "Tier-2")]:
        mask = X_test[col] == 1
        yt, yp = y_test[mask], champ_preds[mask]
        dp = float(yp.mean())
        rec = float(recall_score(yt, yp, zero_division=0))
        prec = float(precision_score(yt, yp, zero_division=0))
        fair_stats[label] = {"n": int(mask.sum()), "pos": int(yt.sum()), "dp": dp, "rec": rec, "prec": prec}
        fair_rows.append(
            {
                "Group": label,
                "Sample Size": int(mask.sum()),
                "Positive Count": int(yt.sum()),
                "Demographic Parity (Pred Risky Rate)": dp,
                "Recall": rec,
                "Precision": prec,
            }
        )
    dp_gap = abs(fair_stats["Metro"]["dp"] - fair_stats["Tier-2"]["dp"])
    rec_gap = abs(fair_stats["Metro"]["rec"] - fair_stats["Tier-2"]["rec"])
    prec_gap = abs(fair_stats["Metro"]["prec"] - fair_stats["Tier-2"]["prec"])
    fair_rows.append(
        {
            "Group": "Absolute Gap (|Metro - Tier-2|)",
            "Sample Size": "-",
            "Positive Count": "-",
            "Demographic Parity (Pred Risky Rate)": dp_gap,
            "Recall": rec_gap,
            "Precision": prec_gap,
        }
    )
    print("\nFairness Check (Champion at threshold", best_thr, "):")
    print(_md_table(fair_rows))

    # Task 9: Save model_registry.md
    today_str = date.today().isoformat()
    champ_test_f1_at_thr = float(f1_score(y_test, champ_preds, zero_division=0))
    registry_rows = [
        {
            "Version": "v1",
            "File Name": "models/model_v1.pkl",
            "Training Data": "data/processed/orders_model.csv",
            "Model Type": best_v1["name"],
            "Key Hyperparameters": best_v1["hparams"],
            "Test ROC AUC": best_v1["test_roc_auc"],
            "Test F1": best_v1["test_f1"],
            "Date": today_str,
        },
        {
            "Version": "v2",
            "File Name": "models/model_v2.pkl",
            "Training Data": "data/processed/orders_model.csv",
            "Model Type": champion_entry["label"],
            "Key Hyperparameters": _format_params(champion_entry["best_params"]),
            "Test ROC AUC": champion_entry["test"]["roc_auc"],
            "Test F1": champ_test_f1_at_thr,
            "Date": today_str,
        },
    ]
    registry_md = (
        "# Model Registry\n\n"
        + _md_table(registry_rows)
        + f"\n\n*Note: `v1` Test F1 uses default threshold `0.50`; `v2` Test F1 is reported at the chosen `RISK_THRESHOLD = {best_thr}`.*\n"
    )
    with open("models/model_registry.md", "w", encoding="utf-8") as f:
        f.write(registry_md)

    # Load segment summary for unified docs/modelling_report.md
    with open("data/processed/segment_summary.json", encoding="utf-8") as f:
        seg = json.load(f)

    k_table_md = _md_table(
        [{"K": r["k"], "Inertia": r["inertia"], "Silhouette": r["silhouette"]} for r in seg["k_results"]]
    )
    best_sil_k = max(seg["k_results"], key=lambda r: r["silhouette"])["k"]
    prof_table_md = _md_table(
        [
            {
                "Segment": r["segment"],
                "Business Name": r["business_name"],
                "Customers": r["customers"],
                "Orders": r["orders"],
                "Mean Orders 90d": r["orders_last_90d"],
                "Mean AOV (INR)": r["avg_order_value_inr"],
                "Mean Tenure (days)": r["customer_tenure_days"],
                "Refund Rate (%)": r["refund_rate_pct"],
            }
            for r in seg["profile"]
        ]
    )

    overfit_bullets = "\n".join(
        f"* **{r['Model']}:** {_overfit_note(r['Train ROC AUC'], r['CV ROC AUC (mean)'])}"
        for r in baseline_rows
    )
    l1_removed_str = ", ".join(f"`{f}`" for f in l1_removed) if l1_removed else "None"
    no_sig_str = ", ".join(f"`{f}`" for f in no_signal_feats) if no_signal_feats else "None"

    def _gap_verdict(val: float) -> str:
        return "acceptable (within 0.05)" if val <= FAIRNESS_GAP_LIMIT else "notable (> 0.05; monitor closely)"

    report_md = f"""# Modelling Report (Part B)

## 1. Customer Segmentation (`src/segments.py`)
Customer table contains **{seg['n_customers']}** unique customers standardized on `orders_last_90d`, `avg_order_value_inr`, and `customer_tenure_days`.

### K-Means Evaluation (K = 2 to 6)
{k_table_md}

**Chosen K = {seg['chosen_k']}:** Inertia drops steeply from K=2 to K=3 before flattening into smaller marginal reductions, showing the elbow at K=3. The silhouette score peaks around K={best_sil_k} and remains well-separated at K={seg['chosen_k']}, reflecting three distinct operational customer archetypes without over-fragmenting customer groups.

### Segment Profile Table
{prof_table_md}

## 2. Train / Test Split (80/20 Stratified)
{_md_table(split_rows)}

## 3. Baselines & Metric Choice
* **Always-"no refund" test accuracy:** `{dummy_acc:.4f}` (`{dummy_acc * 100:.2f}%`).

Accuracy is a poor measure here because predicting "no refund" for every order achieves nearly 90% accuracy while catching zero actual refund requests. Care managers need to rank risky orders and balance false-positive checks against missed refunds, so precision, recall, F1, and ROC AUC are far more informative.

### Logistic Regression Confusion Matrix (Test Set, Threshold 0.50)
{_md_table(lr_cm_rows)}

## 4. Ensembles & 5-Fold Stratified Cross-Validation
{_md_table(baseline_rows)}

### Overfitting Assessment (Train vs. CV ROC AUC)
{overfit_bullets}

## 5. Hyperparameter Tuning (5-Fold Stratified CV on Training Split)
Chosen scoring metric: **`roc_auc`**, because it is threshold-independent and evaluates how well a model ranks true refund cases above non-refunds under severe (~10.7%) class imbalance.

{_md_table(tuned_rows)}

**Champion selected strictly by CV ROC AUC (not test score):** `{champion_entry['label']}` (CV ROC AUC = `{champion_entry['cv_score']:.4f}`), saved as `models/model_v2.pkl`. Best untuned baseline `{best_v1['name']}` is saved as `models/model_v1.pkl`.

## 6. Cost-Based Decision Threshold (Champion)
Cost formula: `15 * FP + 120 * FN` (INR per order).

{_md_table(thr_rows)}

**Selected `RISK_THRESHOLD = {best_thr}`** (lowest test-set cost: **INR {best_cost}**).

*Limitation:* This decision threshold was selected by comparing costs directly on the test set rather than on a separate validation fold, so the reported cost is slightly optimistic.

## 7. Regularization & Feature Interpretation
### L2 vs. L1 Logistic Regression (`C=0.5`, solver=`liblinear`)
`liblinear` was used because the default `lbfgs` solver does not support the `l1` penalty.

| Penalty | Solver | C | Zero Coefficients | Features Removed |
| --- | --- | --- | --- | --- |
| L2 | `liblinear` | 0.5 | {l2_zero} | None |
| L1 | `liblinear` | 0.5 | {len(l1_removed)} | {l1_removed_str} |

### Random Forest OOB Score & Feature Importances (Top 10)
* **Untuned Random Forest OOB score:** `{oob_score:.4f}`

Permutation importance is computed on the test set using `scoring="roc_auc"` for reporting only (nothing is chosen from it).

{_md_table(imp_rows)}

The top delivery-delay and rating features make strong business sense because severely late deliveries, high delay ratios, lower-rated restaurants, and larger baskets directly drive customer frustration and refund claims. Features with weak or non-positive test permutation importance ({no_sig_str}) carry little or no reliable predictive signal beyond noise splits on the training set.

## 8. Fairness Check (Metro vs. Tier-2 at `RISK_THRESHOLD = {best_thr}`)
{_md_table(fair_rows)}

* **Demographic parity gap (`{dp_gap:.4f}`):** {_gap_verdict(dp_gap)}.
* **Recall gap (`{rec_gap:.4f}`):** {_gap_verdict(rec_gap)}.
* **Precision gap (`{prec_gap:.4f}`):** {_gap_verdict(prec_gap)}.
* **Caveat:** Tier-2 has only **{fair_stats['Tier-2']['pos']}** positive test orders, so these group gaps are indicative only and carry high sampling variance.
* **Concrete mitigation:** If a larger validation sample confirms an unacceptable gap, evaluate group-specific probability thresholds (or class/group sample reweighting) to equalize recall across Metro and Tier-2 orders.
"""
    with open("docs/modelling_report.md", "w", encoding="utf-8") as f:
        f.write(report_md)
    print("\nSaved docs/modelling_report.md and models/model_registry.md")


if __name__ == "__main__":
    main()