import pandas as pd

DISTANCE_BINS = [0.0, 2.0, 5.0, 8.0, 15.0]
DISTANCE_LABELS = ["0-2km", "2-5km", "5-8km", "8-15km"]
MEMBERSHIP_MAP = {"Basic": 0, "Silver": 1, "Gold": 2}
NOMINAL_COLS = ["city_tier", "cuisine_category", "payment_mode", "weather"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    feat = df.copy()
    dt = pd.to_datetime(feat["order_date"])

    # Date-time features
    feat["order_month"] = dt.dt.month
    feat["order_dayofweek"] = dt.dt.dayofweek
    feat["is_weekend"] = (feat["order_dayofweek"] >= 5).astype(int)

    # Derived features
    feat["delay_min"] = feat["actual_delivery_min"] - feat["promised_eta_min"]
    feat["delay_ratio"] = feat["delay_min"] / feat["promised_eta_min"]
    feat["value_per_item"] = feat["order_value_inr"] / feat["items_count"]

    # Binned distance_band
    feat["distance_band"] = pd.cut(
        feat["delivery_distance_km"],
        bins=DISTANCE_BINS,
        labels=DISTANCE_LABELS,
        include_lowest=True,
    )
    assert feat["distance_band"].isna().sum() == 0, "Missing values in distance_band"

    # Ordinal encoding: Basic < Silver < Gold
    feat["membership_level_code"] = feat["membership_level"].map(MEMBERSHIP_MAP)
    assert feat["membership_level_code"].isna().sum() == 0, "Unmapped membership level"

    # One-hot encoding for nominal columns (no scaling here)
    feat = pd.get_dummies(feat, columns=NOMINAL_COLS, dtype=int)

    return feat


if __name__ == "__main__":
    clean = pd.read_csv("data/processed/orders_clean.csv")
    features = build_features(clean)
    features.to_csv("data/processed/orders_features.csv", index=False)
    print("Saved data/processed/orders_features.csv:", features.shape)