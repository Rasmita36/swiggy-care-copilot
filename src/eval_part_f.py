if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import os
import time
import numpy as np
import pandas as pd
import requests

from src.predict import predict_batch, predict_one

BASE_URL = "http://127.0.0.1:8000"
SERVER_CMD = "uvicorn app:app --host 127.0.0.1 --port 8000"
ORDERS_CLEAN_PATH = "data/processed/orders_clean.csv"
BATCH_OUT_PATH = "data/processed/orders_predictions_batch.csv"
LOG_PATH = "docs/api_log.md"


def _call(method: str, path: str, payload: dict | None = None) -> dict:
    url = f"{BASE_URL}{path}"
    t0 = time.perf_counter()
    if method == "GET":
        resp = requests.get(url, timeout=30)
    else:
        resp = requests.post(url, json=payload, timeout=30)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    try:
        body = resp.json()
    except Exception:
        body = {"raw_text": resp.text}
    return {
        "method": method,
        "path": path,
        "status_code": resp.status_code,
        "elapsed_ms": round(elapsed_ms, 2),
        "request": payload,
        "response": body,
    }


def _fmt_call(label: str, record: dict) -> str:
    req_block = (
        f"**Request JSON:**\n```json\n{json.dumps(record['request'], indent=2)}\n```\n"
        if record["request"] is not None
        else "**Request:** *(no body)*\n"
    )
    resp_block = f"**Response JSON (HTTP {record['status_code']}, {record['elapsed_ms']:.2f} ms):**\n```json\n{json.dumps(record['response'], indent=2)}\n```"
    return f"### {label}\n{req_block}\n{resp_block}\n"


def _row_to_payload(row: pd.Series) -> dict:
    d = row.drop(labels=["refund_requested"], errors="ignore").to_dict()
    cleaned = {}
    for k, v in d.items():
        if isinstance(v, np.integer):
            cleaned[k] = int(v)
        elif isinstance(v, np.floating):
            cleaned[k] = float(v)
        else:
            cleaned[k] = v
    return cleaned


def main():
    os.makedirs("docs", exist_ok=True)
    df = pd.read_csv(ORDERS_CLEAN_PATH)

    # 1. Verify server is up via GET /health
    health_call = _call("GET", "/health")
    assert health_call["status_code"] == 200, f"GET /health failed: {health_call}"

    # 2. Three calls to POST /predict-risk (2 valid + 1 invalid)
    valid_order_1 = _row_to_payload(df.iloc[0])
    valid_order_2 = _row_to_payload(df.iloc[1])
    invalid_order = {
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
        "membership_level": "Platinum",
    }
    risk_calls = [
        ("Valid Request 1 (Order Row 0)", _call("POST", "/predict-risk", valid_order_1)),
        ("Valid Request 2 (Order Row 1)", _call("POST", "/predict-risk", valid_order_2)),
        ("Invalid Request 3 (Malformed fields & negative value -> Rejected)", _call("POST", "/predict-risk", invalid_order)),
    ]
    assert risk_calls[0][1]["status_code"] == 200
    assert risk_calls[1][1]["status_code"] == 200
    assert risk_calls[2][1]["status_code"] in (400, 422)

    # 3. Three calls to POST /triage (2 valid + 1 invalid)
    triage_calls = [
        ("Valid Request 1 (Late delivery)", _call("POST", "/triage", {"ticket_text": "My order has not arrived and it is over an hour late"})),
        ("Valid Request 2 (Payment issue)", _call("POST", "/triage", {"ticket_text": "Money got debited via UPI but the order failed"})),
        ("Invalid Request 3 (Blank ticket_text -> Rejected)", _call("POST", "/triage", {"ticket_text": "   "})),
    ]
    assert triage_calls[0][1]["status_code"] == 200
    assert triage_calls[1][1]["status_code"] == 200
    assert triage_calls[2][1]["status_code"] in (400, 422)

    # 4. Three calls to POST /ask (2 valid stateful turns + 1 invalid)
    ask_calls = [
        ("Valid Request 1 (Order lookup in session s1)", _call("POST", "/ask", {"message": "ORD000266 was delivered late, what do I get?", "session_id": "demo_session_1"})),
        ("Valid Request 2 (Policy question in session s1)", _call("POST", "/ask", {"message": "How long does a card refund take?", "session_id": "demo_session_1"})),
        ("Invalid Request 3 (Empty message & session_id -> Rejected)", _call("POST", "/ask", {"message": "   ", "session_id": ""})),
    ]
    assert ask_calls[0][1]["status_code"] == 200
    assert ask_calls[1][1]["status_code"] == 200
    assert ask_calls[2][1]["status_code"] in (400, 422)

    print("All API endpoint calls and rejection checks passed.")

    # 5. Batch vs. real-time parity check on 20 orders (<= 1e-9 in memory, <= 1e-6 after CSV)
    # t_b0 = time.perf_counter()
    # batch_probs = np.asarray(predict_batch(ORDERS_CLEAN_PATH, BATCH_OUT_PATH), dtype=np.float64)
    # batch_total_ms = (time.perf_counter() - t_b0) * 1000.0
    # batch_per_order_ms = batch_total_ms / len(df)
    t_b0 = time.perf_counter()
    batch_res = predict_batch(ORDERS_CLEAN_PATH, BATCH_OUT_PATH)
    batch_total_ms = (time.perf_counter() - t_b0) * 1000.0
    batch_per_order_ms = batch_total_ms / len(df)
    batch_probs = np.asarray(
        batch_res["risk_probability"] if isinstance(batch_res, pd.DataFrame) else batch_res,
        dtype=np.float64,
    )

    sample_20_idx = list(range(20))
    one_probs_20 = np.array(
        [float(predict_one(_row_to_payload(df.iloc[i]))) for i in sample_20_idx],
        dtype=np.float64,
    )
    max_in_mem_diff = float(np.max(np.abs(batch_probs[sample_20_idx] - one_probs_20)))
    assert max_in_mem_diff <= 1e-9, f"In-memory mismatch > 1e-9: {max_in_mem_diff:.2e}"

    reread = pd.read_csv(BATCH_OUT_PATH)
    csv_probs_20 = reread["risk_probability"].iloc[sample_20_idx].to_numpy(dtype=np.float64)
    max_csv_diff = float(np.max(np.abs(csv_probs_20 - one_probs_20)))
    assert max_csv_diff <= 1e-6, f"CSV round-trip mismatch > 1e-6: {max_csv_diff:.2e}"

    # 6. Real-time benchmark: 100 predict_one calls
    sample_100 = [_row_to_payload(df.iloc[i]) for i in range(100)]
    t_r0 = time.perf_counter()
    for rec in sample_100:
        _ = predict_one(rec)
    rt_total_100_ms = (time.perf_counter() - t_r0) * 1000.0
    rt_avg_ms = rt_total_100_ms / 100.0

    print(f"Parity verified: max in-memory diff = {max_in_mem_diff:.2e}, max CSV diff = {max_csv_diff:.2e}")
    print(f"Real-time avg (100 calls): {rt_avg_ms:.3f} ms/order | Batch (4,000 rows): {batch_total_ms:.2f} ms total ({batch_per_order_ms:.4f} ms/order)")

    # 7. Write docs/api_log.md
    sections = [
        "# FastAPI Request Log & Batch vs. Real-Time Benchmark (Part F)\n",
        "## 1. Server Start Command\n",
        f"```powershell\n{SERVER_CMD}\n```\n",
        "## 2. `GET /health`\n",
        _fmt_call("Health Check", health_call),
        "## 3. `POST /predict-risk`\n",
        *[_fmt_call(lbl, rec) for lbl, rec in risk_calls],
        "## 4. `POST /triage`\n",
        *[_fmt_call(lbl, rec) for lbl, rec in triage_calls],
        "## 5. `POST /ask`\n",
        *[_fmt_call(lbl, rec) for lbl, rec in ask_calls],
        "## 6. Batch vs. Real-Time Prediction Benchmark (`src/predict.py`)\n",
        "| Mode | Scope | Total Time (ms) | Average / Per-Order Time (ms) |\n",
        "| --- | --- | --- | --- |\n",
        f"| Real-time (`predict_one`) | 100 individual calls | {rt_total_100_ms:.2f} | {rt_avg_ms:.4f} |\n",
        f"| Batch (`predict_batch`) | 1 call over {len(df):,} orders | {batch_total_ms:.2f} | {batch_per_order_ms:.4f} |\n",
        "",
        f"* **Agreement check (20 orders):** Max absolute difference in memory = **`{max_in_mem_diff:.2e}`** (`<= 1e-9` required); max difference after CSV round-trip = **`{max_csv_diff:.2e}`** (`<= 1e-6` required).\n",
        "### Use-Case Mode Selection\n",
        "Real-time inference (`predict_one` via `/predict-risk`, `/triage`, and `/ask`) should be used for live customer chat replies, instant ticket routing, and on-demand order lookups where a user or support executive is waiting for a sub-second response.\n",
        "Batch inference (`predict_batch`) amortizes DataFrame construction, feature encoding, and vectorized scoring across thousands of rows, making its per-order latency orders of magnitude lower.\n",
        "Batch mode is therefore the right fit for scheduled nightly or hourly jobs—such as scoring all completed orders from the day to build a proactive retention outreach queue or updating customer refund-risk dashboards.\n",
        "Keeping both modes backed by the same feature pipeline ensures proactive batch lists and live agent decisions stay numerically consistent.\n",
    ]

    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(sections))
    print(f"Saved {LOG_PATH}")


if __name__ == "__main__":
    main()