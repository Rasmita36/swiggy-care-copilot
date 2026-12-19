# FastAPI Request Log & Batch vs. Real-Time Benchmark (Part F)

## 1. Server Start Command

```powershell
uvicorn app:app --host 127.0.0.1 --port 8000
```

## 2. `GET /health`

### Health Check
**Request:** *(no body)*

**Response JSON (HTTP 200, 27.02 ms):**
```json
{
  "status": "ok",
  "model_version": "v2",
  "risk_threshold": 0.35
}
```

## 3. `POST /predict-risk`

### Valid Request 1 (Order Row 0)
**Request JSON:**
```json
{
  "order_id": "ORD001627",
  "customer_id": "C0742",
  "order_date": "2026-06-09",
  "order_hour": 20,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "Card",
  "weather": "Clear",
  "items_count": 3,
  "order_value_inr": 350,
  "delivery_distance_km": 7.0,
  "promised_eta_min": 50,
  "actual_delivery_min": 67,
  "restaurant_rating": 4.4,
  "customer_age": 65.0,
  "customer_tenure_days": 964,
  "orders_last_90d": 15,
  "avg_order_value_inr": 324,
  "is_high_value_order": false
}
```

**Response JSON (HTTP 200, 245.29 ms):**
```json
{
  "customer_id": "C0742",
  "risk_probability": 0.054206,
  "risk_threshold": 0.35,
  "high_risk": false
}
```

### Valid Request 2 (Order Row 1)
**Request JSON:**
```json
{
  "order_id": "ORD001259",
  "customer_id": "C0282",
  "order_date": "2026-06-29",
  "order_hour": 20,
  "city": "Delhi",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 1,
  "order_value_inr": 461,
  "delivery_distance_km": 4.9,
  "promised_eta_min": 42,
  "actual_delivery_min": 66,
  "restaurant_rating": 4.6,
  "customer_age": 21.0,
  "customer_tenure_days": 81,
  "orders_last_90d": 4,
  "avg_order_value_inr": 305,
  "is_high_value_order": false
}
```

**Response JSON (HTTP 200, 47.43 ms):**
```json
{
  "customer_id": "C0282",
  "risk_probability": 0.093057,
  "risk_threshold": 0.35,
  "high_risk": false
}
```

### Invalid Request 3 (Malformed fields & negative value -> Rejected)
**Request JSON:**
```json
{
  "customer_id": "",
  "order_date": "bad-date",
  "city": "Pune",
  "city_tier": "Tier 1",
  "cuisine_category": "North Indian",
  "items_count": 0,
  "order_value_inr": -120.0,
  "payment_mode": "UPI",
  "delivery_distance_km": 25.0,
  "promised_eta_min": 30,
  "actual_delivery_min": 45,
  "weather": "Clear",
  "restaurant_rating": 4.2,
  "customer_age": 28,
  "membership_level": "Platinum"
}
```

**Response JSON (HTTP 422, 7.28 ms):**
```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "customer_id"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    },
    {
      "type": "string_pattern_mismatch",
      "loc": [
        "body",
        "order_date"
      ],
      "msg": "String should match pattern '^\\d{4}-\\d{2}-\\d{2}$'",
      "input": "bad-date",
      "ctx": {
        "pattern": "^\\d{4}-\\d{2}-\\d{2}$"
      }
    },
    {
      "type": "greater_than_equal",
      "loc": [
        "body",
        "items_count"
      ],
      "msg": "Input should be greater than or equal to 1",
      "input": 0,
      "ctx": {
        "ge": 1
      }
    },
    {
      "type": "greater_than",
      "loc": [
        "body",
        "order_value_inr"
      ],
      "msg": "Input should be greater than 0",
      "input": -120.0,
      "ctx": {
        "gt": 0.0
      }
    },
    {
      "type": "less_than_equal",
      "loc": [
        "body",
        "delivery_distance_km"
      ],
      "msg": "Input should be less than or equal to 15",
      "input": 25.0,
      "ctx": {
        "le": 15.0
      }
    },
    {
      "type": "literal_error",
      "loc": [
        "body",
        "membership_level"
      ],
      "msg": "Input should be 'Basic', 'Silver' or 'Gold'",
      "input": "Platinum",
      "ctx": {
        "expected": "'Basic', 'Silver' or 'Gold'"
      }
    }
  ]
}
```

## 4. `POST /triage`

### Valid Request 1 (Late delivery)
**Request JSON:**
```json
{
  "ticket_text": "My order has not arrived and it is over an hour late"
}
```

**Response JSON (HTTP 200, 1836.55 ms):**
```json
{
  "category": "late_delivery",
  "confidence": 0.937437
}
```

### Valid Request 2 (Payment issue)
**Request JSON:**
```json
{
  "ticket_text": "Money got debited via UPI but the order failed"
}
```

**Response JSON (HTTP 200, 16.87 ms):**
```json
{
  "category": "payment_failure",
  "confidence": 0.966309
}
```

### Invalid Request 3 (Blank ticket_text -> Rejected)
**Request JSON:**
```json
{
  "ticket_text": "   "
}
```

**Response JSON (HTTP 422, 3.25 ms):**
```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": [
        "body",
        "ticket_text"
      ],
      "msg": "Value error, ticket_text cannot be empty or whitespace.",
      "input": "   ",
      "ctx": {
        "error": {}
      }
    }
  ]
}
```

## 5. `POST /ask`

### Valid Request 1 (Order lookup in session s1)
**Request JSON:**
```json
{
  "message": "ORD000266 was delivered late, what do I get?",
  "session_id": "demo_session_1"
}
```

**Response JSON (HTTP 200, 52.96 ms):**
```json
{
  "session_id": "demo_session_1",
  "answer": "Order ORD000266 had a delay of 19 minutes (promised 38 min, actual 57 min), which is under 30 minutes, so compensation is INR 0 (refund risk probability: 0.06). [P01]",
  "trace": [
    {
      "thought": "Using order ORD000266 from message (classified as wrong_or_missing_item); calling get_order_details first to verify order exists and check delivery times.",
      "action": "get_order_details",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "city": "Jaipur",
        "payment_mode": "UPI",
        "promised_eta_min": 38,
        "actual_delivery_min": 57,
        "delay_min": 19,
        "order_value_inr": 146,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Order found; calling check_delay_compensation to apply policy P01.",
      "action": "check_delay_compensation",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 19,
        "compensation_inr": 0,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Calling predict_refund_risk to score order refund likelihood.",
      "action": "predict_refund_risk",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.055196,
        "threshold": 0.35,
        "high_risk": false
      }
    }
  ]
}
```

### Valid Request 2 (Policy question in session s1)
**Request JSON:**
```json
{
  "message": "How long does a card refund take?",
  "session_id": "demo_session_1"
}
```

**Response JSON (HTTP 200, 45.64 ms):**
```json
{
  "session_id": "demo_session_1",
  "answer": "Refund Timelines Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
  "trace": [
    {
      "thought": "No order ID present (classified as refund_status); calling search_policy to retrieve the relevant care handbook section.",
      "action": "search_policy",
      "action_input": "How long does a card refund take?",
      "observation": [
        {
          "chunk_id": "P02",
          "text": "## P02 - Refund Timelines Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.",
          "score": 0.7222
        },
        {
          "chunk_id": "P01",
          "text": "## P01 - Late Delivery Compensation When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.",
          "score": 0.379
        },
        {
          "chunk_id": "P05",
          "text": "## P05 - Failed Payments with Amount Deducted If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.",
          "score": 0.3724
        }
      ]
    }
  ]
}
```

### Invalid Request 3 (Empty message & session_id -> Rejected)
**Request JSON:**
```json
{
  "message": "   ",
  "session_id": ""
}
```

**Response JSON (HTTP 422, 2.62 ms):**
```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": [
        "body",
        "message"
      ],
      "msg": "Value error, Field cannot be empty or whitespace.",
      "input": "   ",
      "ctx": {
        "error": {}
      }
    },
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "session_id"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

## 6. Batch vs. Real-Time Prediction Benchmark (`src/predict.py`)

| Mode | Scope | Total Time (ms) | Average / Per-Order Time (ms) |

| --- | --- | --- | --- |

| Real-time (`predict_one`) | 100 individual calls | 764.53 | 7.6453 |

| Batch (`predict_batch`) | 1 call over 4,000 orders | 1088.17 | 0.2720 |


* **Agreement check (20 orders):** Max absolute difference in memory = **`0.00e+00`** (`<= 1e-9` required); max difference after CSV round-trip = **`4.83e-09`** (`<= 1e-6` required).

### Use-Case Mode Selection

Real-time inference (`predict_one` via `/predict-risk`, `/triage`, and `/ask`) should be used for live customer chat replies, instant ticket routing, and on-demand order lookups where a user or support executive is waiting for a sub-second response.

Batch inference (`predict_batch`) amortizes DataFrame construction, feature encoding, and vectorized scoring across thousands of rows, making its per-order latency orders of magnitude lower.

Batch mode is therefore the right fit for scheduled nightly or hourly jobs—such as scoring all completed orders from the day to build a proactive retention outreach queue or updating customer refund-risk dashboards.

Keeping both modes backed by the same feature pipeline ensures proactive batch lists and live agent decisions stay numerically consistent.
