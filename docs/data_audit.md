# Data Audit Report (Part A)

## Environment Versions
* Python: `3.13.7`
* NumPy: `2.5.5`
* pandas: `3.1.2`

## Raw Orders Overview
* **Shape:** 4080 rows x 21 columns
* **Fully duplicated rows:** 80
* **Unique orders after deduplication:** 4000
* **Distinct customers:** 1034

### Column Data Types & Missing Values
| column | dtype | missing_raw |
| --- | --- | --- |
| order_id | str | 0 |
| customer_id | str | 0 |
| order_date | str | 0 |
| order_hour | int64 | 0 |
| city | str | 0 |
| city_tier | str | 0 |
| cuisine_category | str | 0 |
| membership_level | str | 0 |
| payment_mode | str | 0 |
| weather | str | 0 |
| items_count | int64 | 0 |
| order_value_inr | int64 | 0 |
| delivery_distance_km | float64 | 0 |
| promised_eta_min | int64 | 0 |
| actual_delivery_min | int64 | 0 |
| restaurant_rating | float64 | 160 |
| customer_age | float64 | 0 |
| customer_tenure_days | int64 | 0 |
| orders_last_90d | int64 | 0 |
| avg_order_value_inr | int64 | 0 |
| refund_requested | int64 | 0 |

### Numeric Summary (Raw)
| stat | order_hour | items_count | order_value_inr | delivery_distance_km | promised_eta_min | actual_delivery_min | restaurant_rating | customer_age | customer_tenure_days | orders_last_90d | avg_order_value_inr | refund_requested |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| count | 4080.0000 | 4080.0000 | 4080.0000 | 4080.0000 | 4080.0000 | 4080.0000 | 3920.0000 | 4080.0000 | 4080.0000 | 4080.0000 | 4080.0000 | 4080.0000 |
| mean | 17.3070 | 3.5880 | 398.2940 | 4.1520 | 36.5750 | 50.9170 | 4.0860 | 40.6370 | 556.2570 | 10.9680 | 370.7570 | 0.1120 |
| std | 3.7630 | 1.5920 | 372.1850 | 2.3820 | 9.9890 | 18.0090 | 0.4890 | 13.9940 | 288.3850 | 5.7500 | 183.6220 | 0.3150 |
| min | 10.0000 | 1.0000 | 104.0000 | 0.4000 | 15.0000 | 14.0000 | 2.5000 | 18.0000 | 3.0000 | 1.0000 | 156.0000 | 0.0000 |
| 25% | 14.0000 | 2.0000 | 247.7500 | 2.4000 | 29.0000 | 39.0000 | 3.8000 | 28.0000 | 422.0000 | 5.0000 | 262.0000 | 0.0000 |
| 50% | 18.0000 | 3.0000 | 313.0000 | 3.7000 | 35.0000 | 48.0000 | 4.1000 | 40.0000 | 585.0000 | 13.0000 | 299.0000 | 0.0000 |
| 75% | 20.0000 | 5.0000 | 432.0000 | 5.5000 | 42.0000 | 59.0000 | 4.4000 | 53.0000 | 742.0000 | 15.0000 | 356.0000 | 0.0000 |
| max | 23.0000 | 9.0000 | 8716.0000 | 14.0000 | 79.0000 | 276.0000 | 5.0000 | 65.0000 | 1309.0000 | 22.0000 | 963.0000 | 1.0000 |

## Cleaning Decisions
1. **Exact duplicates:** Removed 80 exact duplicate rows keeping the first occurrence, leaving 4000 unique orders.
2. **Date parsing:** Converted `order_date` to `datetime64` using explicit format `%d-%m-%Y`.
3. **Missing values:**
   * `restaurant_rating` imputed with the **median (4.10)** because ratings are bounded (`2.5` to `5.0`) and slightly skewed, so the median avoids pulling imputed values toward extremes.
   * `customer_age` imputed with the **median (40.5)** because it preserves a realistic integer-like central age without sensitivity to tail values.
4. **High-value order outliers:** Added boolean `is_high_value_order` using the `1.5 x IQR` rule, flagging **415 orders (10.38%)**. Deleting these rows would be wrong because most flagged orders are legitimate high-value customer baskets (alongside 8 extreme orders), and high-value orders carry important business and refund-risk signal.

## Feature Engineering Decisions
* **`distance_band` bin edges:** `[0.0, 2.0, 5.0, 8.0, 15.0]` with labels `["0-2km", "2-5km", "5-8km", "8-15km"]`, covering the full `0.4`–`14.0` km range with zero missing values.
* **Ordinal encoding (`membership_level_code`):** Mapped explicitly as `Basic: 0`, `Silver: 1`, `Gold: 2`. An alphabetical integer encoding would map `Basic -> 0`, `Gold -> 1`, `Silver -> 2`, which breaks the true tier hierarchy. Treating `Silver` as higher than `Gold` would mislead linear and distance-based models about customer loyalty.
* **Deferred scaling:** Numeric features are not scaled in `build_features`; scaling is performed inside Part B modelling using only the training split so test-set statistics never leak into training. As a known simplification by design, the cleaning imputation medians in Part A and customer segmentation statistics in Part B are computed on all rows.
