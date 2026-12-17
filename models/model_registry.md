# Model Registry

| Version | File Name | Training Data | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 | Date |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v1 | models/model_v1.pkl | data/processed/orders_model.csv | Logistic Regression | max_iter=1000, StandardScaler pipeline | 0.7560 | 0.3036 | 2026-12-17 |
| v2 | models/model_v2.pkl | data/processed/orders_model.csv | Tuned XGBoost (RandomizedSearchCV) | subsample=0.8, n_estimators=200, min_child_weight=1, max_depth=2, learning_rate=0.05, colsample_bytree=0.8 | 0.7490 | 0.3799 | 2026-12-17 |

*Note: `v1` Test F1 uses default threshold `0.50`; `v2` Test F1 is reported at the chosen `RISK_THRESHOLD = 0.2`.*
