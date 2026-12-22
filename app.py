from typing import Any, Literal
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator
import re

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, predict_one
from src.text import classify_ticket

MODEL_VERSION = "v2"
SESSIONS: dict[str, Memory] = {}

app = FastAPI(
    title="Swiggy Care Copilot API",
    version="1.0.0",
    description="Serves refund-risk scoring (Part B), ticket triage (Part C), and the Care Agent (Part E).",
)


def _to_jsonable(obj: Any) -> Any:
    """Convert NumPy scalars/arrays recursively so FastAPI JSON serialization never fails."""
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


class OrderRiskRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    customer_id: str = Field(..., min_length=1, description="Customer identifier")
    order_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$", description="YYYY-MM-DD")
    city: str = Field(..., min_length=1)
    city_tier: str = Field(..., min_length=1)
    cuisine_category: str = Field(..., min_length=1)
    items_count: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    payment_mode: str = Field(..., min_length=1)
    delivery_distance_km: float = Field(..., ge=0.0, le=15.0)
    promised_eta_min: int = Field(..., gt=0)
    actual_delivery_min: int = Field(..., gt=0)
    weather: str = Field(..., min_length=1)
    restaurant_rating: float = Field(..., ge=0.0, le=5.0)
    customer_age: float = Field(..., ge=13.0, le=120.0)
    membership_level: Literal["Basic", "Silver", "Gold"]

    @field_validator("customer_id", "city", "city_tier", "cuisine_category", "payment_mode", "weather")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Field cannot be empty or whitespace.")
        return v.strip()


class TriageRequest(BaseModel):
    ticket_text: str = Field(..., min_length=1)

    @field_validator("ticket_text")
    @classmethod
    def check_non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("ticket_text cannot be empty or whitespace.")
        return v.strip()


class AskRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)

    @field_validator("message", "session_id")
    @classmethod
    def check_non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Field cannot be empty or whitespace.")
        return v.strip()


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_version": MODEL_VERSION,
        "risk_threshold": float(RISK_THRESHOLD),
    }


@app.post("/predict-risk")
def predict_risk_endpoint(payload: OrderRiskRequest) -> dict:
    try:
        order_dict = payload.model_dump()
        prob = float(predict_one(order_dict))
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid order payload: {exc}") from exc

    return {
        "customer_id": payload.customer_id,
        "risk_probability": round(prob, 6),
        "risk_threshold": float(RISK_THRESHOLD),
        "high_risk": bool(prob >= RISK_THRESHOLD),
    }


@app.post("/triage")
def triage_endpoint(payload: TriageRequest) -> dict:
    try:
        category, confidence = classify_ticket(payload.ticket_text)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Unable to classify ticket: {exc}") from exc

    return {
        "category": str(category),
        "confidence": round(float(confidence), 6),
    }


POLICY_TAG_RE = re.compile(r"\[(P\d{2})\]")

@app.post("/ask")
def ask_endpoint(payload: AskRequest) -> dict:
    session = SESSIONS.setdefault(payload.session_id, Memory())
    try:
        result = run_agent(payload.message, session)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Agent execution failed: {exc}") from exc

    answer = str(result["answer"])
    match = POLICY_TAG_RE.search(answer)
    policy_id = match.group(1) if match else None
    answer = POLICY_TAG_RE.sub("", answer).strip()

    return {
        "session_id": payload.session_id,
        "policy_id": policy_id,
        "answer": answer,
        "trace": _to_jsonable(result["trace"]),
    }