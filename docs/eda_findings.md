# Exploratory Data Analysis Findings (Part A)

Computed on the 4,000 deduplicated, cleaned orders (`data/processed/orders_clean.csv`).

## (a) Five-Number Summary & Skewness
| column | min | Q1 | median | Q3 | max | skewness |
| --- | --- | --- | --- | --- | --- | --- |
| order_value_inr | 104.0000 | 247.0000 | 313.0000 | 431.2500 | 8716.0000 | 12.7562 |
| delivery_distance_km | 0.4000 | 2.4000 | 3.7000 | 5.5000 | 14.0000 | 1.0317 |
| actual_delivery_min | 14.0000 | 39.0000 | 48.0000 | 59.0000 | 276.0000 | 2.4091 |
| restaurant_rating | 2.5000 | 3.8000 | 4.1000 | 4.4000 | 5.0000 | -0.1842 |

**Most skewed column:** `order_value_inr` (skewness = 12.756), because a long right tail of high-value baskets and injected extreme values (up to 8716) pulls the upper end far above the median.

## (b) Outlier Counts (1.5 x IQR Rule)
| column | lower_fence | upper_fence | outlier_count |
| --- | --- | --- | --- |
| order_value_inr | -29.3750 | 707.6250 | 415 |
| delivery_distance_km | -2.2500 | 10.1500 | 89 |
| actual_delivery_min | 9.0000 | 89.0000 | 106 |
| restaurant_rating | 2.9000 | 5.3000 | 29 |

## (c) Numeric Correlations with `refund_requested` (Sorted by |r|)
| feature | correlation |
| --- | --- |
| actual_delivery_min | 0.3053 |
| restaurant_rating | -0.1278 |
| order_hour | 0.0606 |
| items_count | 0.0463 |
| orders_last_90d | -0.0208 |
| customer_age | 0.0201 |
| delivery_distance_km | 0.0099 |
| avg_order_value_inr | -0.0085 |
| promised_eta_min | 0.0082 |
| customer_tenure_days | 0.0026 |
| order_value_inr | 0.0012 |

## (d) Refund Rate by Group

### By `city_tier`
| city_tier | orders | refunds | refund_rate_pct |
| --- | --- | --- | --- |
| Metro | 3180 | 316 | 9.9371 |
| Tier-2 | 820 | 136 | 16.5854 |

### By `payment_mode`
| payment_mode | orders | refunds | refund_rate_pct |
| --- | --- | --- | --- |
| Card | 760 | 92 | 12.1053 |
| Cash on Delivery | 698 | 69 | 9.8854 |
| UPI | 2111 | 230 | 10.8953 |
| Wallet | 431 | 61 | 14.1531 |

### By `weather`
| weather | orders | refunds | refund_rate_pct |
| --- | --- | --- | --- |
| Clear | 3226 | 325 | 10.0744 |
| Rain | 774 | 127 | 16.4083 |
