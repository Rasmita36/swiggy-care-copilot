import os
import sys
import numpy as np
import pandas as pd


def read_orders(path: str = "data/raw/orders.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def read_tickets(path: str = "data/raw/tickets.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def audit_orders(df: pd.DataFrame) -> dict:
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing_counts": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_summary": df.describe(),
    }


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    clean = df.drop_duplicates(keep="first").copy()
    clean["order_date"] = pd.to_datetime(clean["order_date"], format="%d-%m-%Y")

    # Median imputation is robust to skewness and outliers
    clean["restaurant_rating"] = clean["restaurant_rating"].fillna(
        clean["restaurant_rating"].median()
    )
    clean["customer_age"] = clean["customer_age"].fillna(
        clean["customer_age"].median()
    )

    # Flag IQR outliers on order_value_inr without deleting
    q1 = clean["order_value_inr"].quantile(0.25)
    q3 = clean["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    clean["is_high_value_order"] = (clean["order_value_inr"] < lower) | (
        clean["order_value_inr"] > upper
    )

    assert len(clean) == 4000, f"Expected 4000 rows, got {len(clean)}"
    assert clean.isna().sum().sum() == 0, "Missing values remain after cleaning"
    assert clean["order_id"].is_unique, "Duplicate order_id found after cleaning"
    return clean


def _df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, row in df.iterrows():
        vals = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep] + rows)


def write_audit_report(raw_df: pd.DataFrame, clean_df: pd.DataFrame, path: str = "docs/data_audit.md"):
    audit = audit_orders(raw_df)
    schema_df = pd.DataFrame({
        "column": raw_df.columns,
        "dtype": audit["dtypes"].values,
        "missing_raw": audit["missing_counts"].values,
    })
    desc_df = audit["numeric_summary"].round(3).reset_index().rename(columns={"index": "stat"})
    hv_count = int(clean_df["is_high_value_order"].sum())
    med_rating = raw_df.drop_duplicates(keep="first")["restaurant_rating"].median()
    med_age = raw_df.drop_duplicates(keep="first")["customer_age"].median()

    md = f"""# Data Audit Report (Part A)

## Environment Versions
* Python: `{sys.version.split()[0]}`
* NumPy: `{np.__version__}`
* pandas: `{pd.__version__}`

## Raw Orders Overview
* **Shape:** {audit['shape'][0]} rows x {audit['shape'][1]} columns
* **Fully duplicated rows:** {audit['duplicate_rows']}
* **Unique orders after deduplication:** {len(clean_df)}
* **Distinct customers:** {clean_df['customer_id'].nunique()}

### Column Data Types & Missing Values
{_df_to_md(schema_df)}

### Numeric Summary (Raw)
{_df_to_md(desc_df)}

## Cleaning Decisions
1. **Exact duplicates:** Removed {audit['duplicate_rows']} exact duplicate rows keeping the first occurrence, leaving {len(clean_df)} unique orders.
2. **Date parsing:** Converted `order_date` to `datetime64` using explicit format `%d-%m-%Y`.
3. **Missing values:**
   * `restaurant_rating` imputed with the **median ({med_rating:.2f})** because ratings are bounded (`2.5` to `5.0`) and slightly skewed, so the median avoids pulling imputed values toward extremes.
   * `customer_age` imputed with the **median ({med_age:.1f})** because it preserves a realistic integer-like central age without sensitivity to tail values.
4. **High-value order outliers:** Added boolean `is_high_value_order` using the `1.5 x IQR` rule, flagging **{hv_count} orders ({hv_count / len(clean_df) * 100:.2f}%)**. Deleting these rows would be wrong because most flagged orders are legitimate high-value customer baskets (alongside 8 extreme orders), and high-value orders carry important business and refund-risk signal.

## Feature Engineering Decisions
* **`distance_band` bin edges:** `[0.0, 2.0, 5.0, 8.0, 15.0]` with labels `["0-2km", "2-5km", "5-8km", "8-15km"]`, covering the full `0.4`–`14.0` km range with zero missing values.
* **Ordinal encoding (`membership_level_code`):** Mapped explicitly as `Basic: 0`, `Silver: 1`, `Gold: 2`. An alphabetical integer encoding would map `Basic -> 0`, `Gold -> 1`, `Silver -> 2`, which breaks the true tier hierarchy. Treating `Silver` as higher than `Gold` would mislead linear and distance-based models about customer loyalty.
* **Deferred scaling:** Numeric features are not scaled in `build_features`; scaling is performed inside Part B modelling using only the training split so test-set statistics never leak into training. As a known simplification by design, the cleaning imputation medians in Part A and customer segmentation statistics in Part B are computed on all rows.
"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(md)


def write_eda_report(clean_df: pd.DataFrame, path: str = "docs/eda_findings.md"):
    cols = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]

    # (a) Five-number summary & skewness
    summary_rows, outlier_rows = [], []
    skews = {}
    for c in cols:
        s = clean_df[c]
        q1, med, q3 = s.quantile(0.25), s.median(), s.quantile(0.75)
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((s < low) | (s > high)).sum())
        skews[c] = float(s.skew())
        summary_rows.append({
            "column": c, "min": s.min(), "Q1": q1, "median": med,
            "Q3": q3, "max": s.max(), "skewness": skews[c],
        })
        outlier_rows.append({
            "column": c, "lower_fence": low, "upper_fence": high, "outlier_count": n_out,
        })

    most_skewed = max(skews, key=lambda k: abs(skews[k]))

    # (c) Correlations with refund_requested
    num_df = clean_df.select_dtypes(include=[np.number])
    corrs = num_df.corr()["refund_requested"].drop("refund_requested")
    corr_df = (
        pd.DataFrame({"feature": corrs.index, "correlation": corrs.values})
        .assign(abs_corr=lambda d: d["correlation"].abs())
        .sort_values("abs_corr", ascending=False)
        .drop(columns=["abs_corr"])
    )

    # (d) Refund rate by city_tier, payment_mode, weather
    def rate_table(col: str) -> str:
        grp = (
            clean_df.groupby(col)["refund_requested"]
            .agg(orders="count", refunds="sum", refund_rate_pct=lambda x: x.mean() * 100)
            .reset_index()
        )
        return _df_to_md(grp)

    md = f"""# Exploratory Data Analysis Findings (Part A)

Computed on the 4,000 deduplicated, cleaned orders (`data/processed/orders_clean.csv`).

## (a) Five-Number Summary & Skewness
{_df_to_md(pd.DataFrame(summary_rows))}

**Most skewed column:** `{most_skewed}` (skewness = {skews[most_skewed]:.3f}), because a long right tail of high-value baskets and injected extreme values (up to {clean_df[most_skewed].max():.0f}) pulls the upper end far above the median.

## (b) Outlier Counts (1.5 x IQR Rule)
{_df_to_md(pd.DataFrame(outlier_rows))}

## (c) Numeric Correlations with `refund_requested` (Sorted by |r|)
{_df_to_md(corr_df)}

## (d) Refund Rate by Group

### By `city_tier`
{rate_table("city_tier")}

### By `payment_mode`
{rate_table("payment_mode")}

### By `weather`
{rate_table("weather")}
"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(md)


if __name__ == "__main__":
    os.makedirs("data/processed", exist_ok=True)
    raw = read_orders()
    cleaned = clean_orders(raw)
    cleaned.to_csv("data/processed/orders_clean.csv", index=False)
    write_audit_report(raw, cleaned)
    write_eda_report(cleaned)
    print("Saved orders_clean.csv, docs/data_audit.md, and docs/eda_findings.md")