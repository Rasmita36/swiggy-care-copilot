if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from src.features import build_features

#RISK_THRESHOLD = 0.2  # Match the exact cheapest threshold printed by src/train.py
RISK_THRESHOLD = 0.35  # keep your exact Part B threshold here
_MODEL_CACHE = {}
_MODEL_CACHE: dict[str, dict] = {}
_SEGMENTS_DF: pd.DataFrame | None = None
_SEGMENTER_BUNDLE: dict | None = None


def load_model(version: str = "v2") -> dict:
    """Load serialized model bundle 'v1' or 'v2' from models/."""
    if version not in ("v1", "v2"):
        raise ValueError(f"Unsupported model version '{version}'. Expected 'v1' or 'v2'.")
    if version not in _MODEL_CACHE:
        _MODEL_CACHE[version] = joblib.load(f"models/model_{version}.pkl")
    return _MODEL_CACHE[version]


def _get_segments_df() -> pd.DataFrame:
    global _SEGMENTS_DF
    if _SEGMENTS_DF is None:
        _SEGMENTS_DF = pd.read_csv("data/processed/customer_segments.csv")
    return _SEGMENTS_DF


def _fallback_segment(df: pd.DataFrame) -> pd.Series:
    """Assign segment via saved K-Means segmenter if a customer_id is unseen."""
    global _SEGMENTER_BUNDLE
    if _SEGMENTER_BUNDLE is None:
        _SEGMENTER_BUNDLE = joblib.load("models/segmenter.pkl")
    cols = _SEGMENTER_BUNDLE["columns"]
    # scaled = _SEGMENTER_BUNDLE["scaler"].transform(df[cols])
    # return pd.Series(_SEGMENTER_BUNDLE["kmeans"].predict(scaled), index=df.index)
    if all(c in df.columns for c in cols):
        scaled = _SEGMENTER_BUNDLE["scaler"].transform(df[cols])
        return pd.Series(_SEGMENTER_BUNDLE["kmeans"].predict(scaled), index=df.index)
    default_seg = int(_get_segments_df()["segment"].mode().iloc[0])
    return pd.Series(default_seg, index=df.index)

def _prepare_features(df: pd.DataFrame, model_columns: list[str]) -> pd.DataFrame:
    feat = build_features(df)
    seg_lookup = _get_segments_df()
    feat = feat.merge(seg_lookup, on="customer_id", how="left")

    missing_mask = feat["segment"].isna()
    if missing_mask.any():
        feat.loc[missing_mask, "segment"] = _fallback_segment(feat.loc[missing_mask])
    feat["segment"] = feat["segment"].astype(int)

    if "is_high_value_order" in feat.columns:
        feat["is_high_value_order"] = feat["is_high_value_order"].astype(int)

    feat = pd.get_dummies(feat, columns=["segment", "distance_band"], dtype=int)
    return feat.reindex(columns=model_columns, fill_value=0).astype(float)


def predict_one(order_dict: dict, version: str = "v2") -> float:
    """Return refund-risk probability for a single cleaned order dictionary."""
    bundle = load_model(version)
    X = _prepare_features(pd.DataFrame([order_dict]), bundle["columns"])
    return float(bundle["model"].predict_proba(X)[0, 1])


def predict_batch(
    input_csv: str, output_csv: str, version: str = "v2"
) -> pd.DataFrame:
    """Score all cleaned orders in input_csv, write output_csv, and return DataFrame."""
    bundle = load_model(version)
    df = pd.read_csv(input_csv)
    X = _prepare_features(df, bundle["columns"])
    probs = bundle["model"].predict_proba(X)[:, 1]
    out = pd.DataFrame(
        {
            "order_id": df["order_id"],
            "risk_probability": probs,
            "high_risk": probs >= RISK_THRESHOLD,
        }
    )
    out.to_csv(output_csv, index=False)
    return out


if __name__ == "__main__":
    import os
    os.makedirs("data/processed", exist_ok=True)
    # Smoke-test both versions and single-vs-batch agreement
    assert load_model("v1")["version"] == "v1"
    assert load_model("v2")["version"] == "v2"

    clean = pd.read_csv("data/processed/orders_clean.csv")
    batch_df = predict_batch(
        "data/processed/orders_clean.csv",
        "data/processed/orders_predictions.csv",
        version="v2",
    )
    sample = clean.head(20).drop(columns=["refund_requested"])
    single_probs = [predict_one(row.to_dict(), version="v2") for _, row in sample.iterrows()]
    max_diff = float(max(abs(a - b) for a, b in zip(single_probs, batch_df["risk_probability"].head(20))))
    print(f"Loaded v1 & v2 successfully. Max single-vs-batch diff (20 orders): {max_diff:.2e}")
    assert max_diff < 1e-9, f"Mismatch between predict_one and predict_batch: {max_diff}"