if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import re
import pandas as pd
from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve

ORDERS_CLEAN_PATH = "data/processed/orders_clean.csv"
ORDER_ID_RE = re.compile(r"^ORD\d{6}$")

_ORDERS_CACHE: pd.DataFrame | None = None


def _get_orders_df() -> pd.DataFrame:
    global _ORDERS_CACHE
    if _ORDERS_CACHE is None:
        _ORDERS_CACHE = pd.read_csv(ORDERS_CLEAN_PATH)
    return _ORDERS_CACHE


def _validate_order_id(order_id: str) -> str | None:
    if not isinstance(order_id, str):
        return None
    cleaned = order_id.strip()
    return cleaned if ORDER_ID_RE.match(cleaned) else None


def get_order_details(order_id: str) -> dict:
    """Look up an order in data/processed/orders_clean.csv by ID (ORD + 6 digits).

    Returns a dictionary with order_id, city, payment_mode, promised_eta_min,
    actual_delivery_min, delay_min, order_value_inr, and membership_level,
    or {"error": ...} if the order ID is malformed or not found.
    """
    valid_id = _validate_order_id(order_id)
    if valid_id is None:
        return {"error": f"Malformed order ID '{order_id}'. Expected format ORD followed by 6 digits."}

    df = _get_orders_df()
    match = df[df["order_id"] == valid_id]
    if match.empty:
        return {"error": f"Order {valid_id} was not found in the order records."}

    row = match.iloc[0]
    promised = int(row["promised_eta_min"])
    actual = int(row["actual_delivery_min"])
    return {
        "order_id": str(row["order_id"]),
        "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_eta_min": promised,
        "actual_delivery_min": actual,
        "delay_min": int(actual - promised),
        "order_value_inr": int(row["order_value_inr"]),
        "membership_level": str(row["membership_level"]),
    }


def check_delay_compensation(order_id: str) -> dict:
    """Apply policy P01 to calculate late-delivery wallet credit in INR.

    Policy P01 rules: delay >= 60 min -> INR 100; delay >= 30 min -> INR 50;
    otherwise INR 0. Returns delay_min, compensation_inr, and policy_id, or {"error": ...}.
    """
    details = get_order_details(order_id)
    if "error" in details:
        return details

    delay = int(details["delay_min"])
    if delay >= 60:
        comp = 100
    elif delay >= 30:
        comp = 50
    else:
        comp = 0

    return {
        "order_id": details["order_id"],
        "delay_min": delay,
        "compensation_inr": int(comp),
        "policy_id": "P01",
    }


def predict_refund_risk(order_id: str) -> dict:
    """Predict refund probability for an order using Part A features and models/model_v2.pkl.

    Returns order_id, risk_probability, threshold, and high_risk (at or above RISK_THRESHOLD),
    or {"error": ...} if the order ID is malformed or not found.
    """
    valid_id = _validate_order_id(order_id)
    if valid_id is None:
        return {"error": f"Malformed order ID '{order_id}'. Expected format ORD followed by 6 digits."}

    df = _get_orders_df()
    match = df[df["order_id"] == valid_id]
    if match.empty:
        return {"error": f"Order {valid_id} was not found in the order records."}

    row = match.iloc[0]
    order_dict = row.drop(labels=["refund_requested"], errors="ignore").to_dict()
    prob = float(predict_one(order_dict, version="v2"))
    return {
        "order_id": valid_id,
        "risk_probability": round(prob, 6),
        "threshold": float(RISK_THRESHOLD),
        "high_risk": bool(prob >= RISK_THRESHOLD),
    }


def search_policy(query: str) -> dict:
    """Retrieve the top-3 relevant care policy chunks using Part D's RAG retriever."""
    if not isinstance(query, str) or not query.strip():
        return {"error": "Policy search query cannot be empty."}
    results = retrieve(query.strip(), k=3)
    return {
        "query": query.strip(),
        "results": [
            {
                "chunk_id": str(r["chunk_id"]),
                "text": str(r["text"]),
                "score": round(float(r["score"]), 4),
            }
            for r in results
        ],
    }


if __name__ == "__main__":
    print("Details ORD000266 :", get_order_details("ORD000266"))
    print("Comp    ORD000266 :", check_delay_compensation("ORD000266"))
    print("Risk    ORD000266 :", predict_refund_risk("ORD000266"))
    print("Missing ORD999999 :", get_order_details("ORD999999"))
    print("Bad ID  ORD00026  :", get_order_details("ORD00026"))
    print("Policy  card      :", search_policy("How long does a card refund take?")["results"][0]["chunk_id"])