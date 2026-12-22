if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os
import re
from src.llm import MIN_SCORE, build_prompt, mock_llm
from src.memory import MAX_CONTEXT_TOKENS, Memory
from src.text import classify_ticket
from src.tools import (
    check_delay_compensation,
    get_order_details,
    predict_refund_risk,
    search_policy,
)

# Matches ORD followed by digits (catches valid ORD000266 and malformed ORD00026 / ORD1234567)
# without false-matching the English word "order"
ANY_ORD_RE = re.compile(r"\bORD\d+[A-Za-z0-9]*\b", re.IGNORECASE)
VALID_ORD_RE = re.compile(r"^ORD\d{6}$")

LATE_COMP_KEYWORDS = ("late", "delay", "delayed", "compensation", "wait", "waiting")
KEY_FACT_PHRASES = ("remind me", "what is my name", "which order", "my name")
RECALL_PHRASES = ("what did i ask earlier", "asked earlier", "ask earlier", "earlier about")
GREETING_STARTS = ("hi", "hello", "hey")

REPORT_PATH = os.path.join("docs", "agent_report.md")

POLICY_OUTCOMES: dict[str, str] = {
    "P03": "Care will refund or arrange a replacement delivery for missing items.",
    # Add custom one-line customer outcomes for any other policy ID (P02, P04–P12) if needed.
}
OUTCOME_KEYWORDS = (
    "care will", "you will", "you receive", "refund", "replacement",
    "credit", "waive", "escalat", "within", "allowed", "eligible", "free",
)


def _extract_customer_outcome(chunk_id: str, policy_text: str) -> str:
    """Return customer-facing entitlements from a policy without headers or risk scores."""
    if chunk_id in POLICY_OUTCOMES:
        return POLICY_OUTCOMES[chunk_id]

    raw_lines = [ln.strip() for ln in policy_text.splitlines() if ln.strip()]
    non_heading = [ln for ln in raw_lines if not ln.startswith("#")]

    if non_heading:
        body = " ".join(non_heading)
    else:
        # Single-line chunk starting with '## PXX ...': strip only the heading prefix, not the whole line
        body = re.sub(r"^#{1,6}\s*(?:P\d+\s*[-–—:]?\s*)?", "", " ".join(raw_lines)).strip()

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if s.strip()]
    matched = [s for s in sentences if any(k in s.lower() for k in OUTCOME_KEYWORDS)]
    result = " ".join(matched) if matched else body
    return result or policy_text.strip()

SCRIPTED_TURNS = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]

SCENARIOS = [
    {
        "id": 1,
        "message": "ORD000266 was delivered so late, what do I get?",
        "expected": "delay 104, INR 100, policy P01",
        "check_delay": 104,
        "check_comp": 100,
        "check_policy": "P01",
    },
    {
       "id": 2,
        "message": "Order ORD000047 arrived late",
        "expected": "delay 58, INR 50, policy P01",
        "check_delay": 58,
        "check_comp": 50,
        "check_policy": "P01",
    },
    {
        "id": 3,
        "message": "ORD000009 reached after a long wait",
        "expected": "delay 30, INR 50, policy P01",
        "check_delay": 30,
        "check_comp": 50,
        "check_policy": "P01",
    },
    {
        "id": 4,
        "message": "ORD000001 was a bit late",
        "expected": "delay 29, INR 0",
        "check_delay": 29,
        "check_comp": 0,
        "check_policy": "P01",
    },
    {
        "id": 5,
        "message": "ORD000002 was fine, just checking the status",
        "expected": "delay 8, INR 0",
        "check_delay": 8,
        "check_comp": 0,
        "check_policy": "P01",
    },
    {
        "id": 6,
        "message": "ORD999999 never reached me",
        "expected": "order not found: only get_order_details called, polite refusal",
        "check_not_found": True,
    },
    {
        "id": 7,
        "message": "Where is ORD00026?",
        "expected": "malformed ID rejected, no tool called at all",
        "check_malformed": True,
    },
    {
        "id": 8,
        "message": "How long does a card refund take?",
        "expected": "no order ID, search_policy used, policy P02 cited",
        "check_policy_only": "P02",
    },
]


def _format_prompt_history(session: Memory, recalled: list[dict]) -> tuple[str, int, bool]:
    """Assemble key facts, bounded buffer view, and recalled turns for build_prompt."""
    buf_text, buf_tokens, dropped = session.buffer_view_info()
    facts_line = (
        f"name={session.get_fact('name', 'unknown')}, "
        f"city={session.get_fact('city', 'unknown')}, "
        f"last_order_id={session.get_fact('last_order_id', 'none')}"
    )
    if recalled:
        rec_lines = "; ".join(
            f"Turn {r['turn']} (sim={r['score']:.4f}): {r['text']}" for r in recalled
        )
    else:
        rec_lines = "None"

    combined = (
        f"Key Facts: {facts_line}\n"
        f"Recalled Past Turns: {rec_lines}\n"
        f"Recent Buffer:\n{buf_text}"
    )
    return combined, buf_tokens, dropped


def run_agent(message: str, session: Memory | None = None) -> dict:
    """Run the 4-stage Perceive -> Reason -> Act -> Observe care agent loop.

    Returns a dictionary containing at minimum 'answer' and 'trace' (list of dicts
    with keys thought, action, action_input, observation).
    """
    if session is None:
        session = Memory()

    trace: list[dict] = []
    tools_called: list[str] = []

    # --- Validation 1: Empty or whitespace-only message (0 tools called) ---
    if not isinstance(message, str) or not message.strip():
        ans = "I didn't receive a message. Please share your order ID or care question so I can help."
        trace.append(
            {
                "thought": "Input message is empty or whitespace-only; refusing politely without calling any tool.",
                "action": "none",
                "action_input": str(message),
                "observation": "Validation failed: empty message.",
            }
        )
        _, buf_tokens, dropped = session.buffer_view_info()
        return {
            "answer": ans,
            "trace": trace,
            "tools_called": tools_called,
            "buffer_tokens": buf_tokens,
            "older_turns_dropped": dropped,
            "recalled_turns": [],
            "memory_source": "none",
        }

    raw_text = message.strip()
    lower = raw_text.lower()

    # --- 1. PERCEIVE ---
    raw_order_matches = ANY_ORD_RE.findall(raw_text)
    extracted_id = raw_order_matches[0] if raw_order_matches else None
    category, confidence = classify_ticket(raw_text)
    perceived = {
        "raw_text": raw_text,
        "order_id": extracted_id,
        "category": category,
        "confidence": round(float(confidence), 4),
    }

    # --- Validation 2: Malformed order ID (0 tools called) ---
    if extracted_id is not None and not VALID_ORD_RE.match(extracted_id):
        ans = (
            f"Sorry, '{extracted_id}' is not a valid order ID. "
            "Order IDs must start with 'ORD' followed by exactly six digits (for example, ORD000266)."
        )
        trace.append(
            {
                "thought": (
                    f"Perceived malformed order ID '{extracted_id}' (category={category}); "
                    "refusing politely without calling any tool."
                ),
                "action": "none",
                "action_input": extracted_id,
                "observation": "Validation failed: malformed order ID.",
            }
        )
        _, buf_tokens, dropped = session.buffer_view_info()
        return {
            "answer": ans,
            "trace": trace,
            "tools_called": tools_called,
            "buffer_tokens": buf_tokens,
            "older_turns_dropped": dropped,
            "recalled_turns": [],
            "memory_source": "none",
            "perceive": perceived,
        }

    # Recall past user turns BEFORE adding current turn so current turn doesn't self-match
    recalled = session.recall(raw_text, k=2)
    session.add_turn("user", raw_text)
    prompt_history, buf_tokens, dropped = _format_prompt_history(session, recalled)

    # --- 2. REASON & 3. ACT ---
    context_chunks: list[dict] = []
    memory_source = "none"
    comp_result: dict | None = None

    is_recall_q = any(p in lower for p in RECALL_PHRASES)
    is_key_fact_q = any(p in lower for p in KEY_FACT_PHRASES)
    is_greeting = (
        extracted_id is None
        and "?" not in raw_text
        and any(lower.startswith(g) for g in GREETING_STARTS)
        and not any(k in lower for k in LATE_COMP_KEYWORDS)
    )
    needs_remembered_order = (
        extracted_id is None
        and session.get_fact("last_order_id", "") != ""
        and any(k in lower for k in LATE_COMP_KEYWORDS)
    )
    target_order_id = extracted_id or (
        session.get_fact("last_order_id", "") if needs_remembered_order else None
    )

    if is_recall_q:
        memory_source = "vector_memory"
        if recalled:
            top = recalled[0]
            mem_text = (
                f"From conversation vector memory, in turn {top['turn']} "
                f"(similarity {top['score']:.4f}) you asked: \"{top['text']}\""
            )
            obs = top
        else:
            mem_text = "I do not have an earlier turn in memory matching that question."
            obs = {"recalled": None}
        trace.append(
            {
                "thought": (
                    f"Message asks about an earlier question (category={category}); "
                    "answering from vector memory recall without calling external tools."
                ),
                "action": "memory_recall",
                "action_input": raw_text,
                "observation": obs,
            }
        )
        context_chunks.append({"chunk_id": "MEMORY", "text": mem_text})

    elif is_key_fact_q:
        memory_source = "key_facts"
        name = session.get_fact("name", "not provided")
        city = session.get_fact("city", "not provided")
        last_oid = session.get_fact("last_order_id", "none on record")
        mem_text = (
            f"Your name is {name} (city: {city}) and the order you complained about is {last_oid}."
        )
        trace.append(
            {
                "thought": (
                    f"Message asks to recall saved customer facts (category={category}); "
                    "reading key_facts safely via .get() without calling external tools."
                ),
                "action": "memory_key_facts",
                "action_input": "name, city, last_order_id",
                "observation": {"name": name, "city": city, "last_order_id": last_oid},
            }
        )
        context_chunks.append({"chunk_id": "MEMORY", "text": mem_text})

    elif is_greeting:
        memory_source = "key_facts"
        name = session.get_fact("name", "")
        city = session.get_fact("city", "")
        greet = f"Hello {name}!" if name else "Hello!"
        if city:
            greet += f" Noted that you are from {city}."
        greet += " How can I assist you with your Swiggy order or care policy question today?"
        trace.append(
            {
                "thought": "Customer greeting/introduction detected; saved key facts and replying politely.",
                "action": "none",
                "action_input": raw_text,
                "observation": dict(session.key_facts),
            }
        )
        context_chunks.append({"chunk_id": "MEMORY", "text": greet})

    elif target_order_id:
        if needs_remembered_order:
            memory_source = "key_facts"
            source_note = f"remembered order {target_order_id} from key_facts"
        else:
            source_note = f"order {target_order_id} from message"

        # Step A: Always call get_order_details first
        details = get_order_details(target_order_id)
        tools_called.append("get_order_details")
        trace.append(
            {
                "thought": (
                    f"Using {source_note} (classified as {category}); "
                    "calling get_order_details first to verify order exists and check delivery times."
                ),
                "action": "get_order_details",
                "action_input": target_order_id,
                "observation": details,
            }
        )

        # Validation 3: Well-formed order ID not found -> stop immediately, 0 other tools called
        if "error" in details:
            ans = (
                f"Sorry, I could not find order {target_order_id} in our records. "
                "Please double-check your order ID and try again."
            )
            session.add_turn("AI", ans)
            return {
                "answer": ans,
                "trace": trace,
                "tools_called": tools_called,
                "buffer_tokens": buf_tokens,
                "older_turns_dropped": dropped,
                "recalled_turns": recalled,
                "memory_source": memory_source,
                "perceive": perceived,
            }

        # Step B: Check P01 delay compensation
        comp_result = check_delay_compensation(target_order_id)
        tools_called.append("check_delay_compensation")
        trace.append(
            {
                "thought": "Order found; calling check_delay_compensation to apply policy P01.",
                "action": "check_delay_compensation",
                "action_input": target_order_id,
                "observation": comp_result,
            }
        )

        # Step C: Predict refund risk using Part B champion model
        risk_result = predict_refund_risk(target_order_id)
        tools_called.append("predict_refund_risk")
        trace.append(
            {
                "thought": "Calling predict_refund_risk to score order refund likelihood.",
                "action": "predict_refund_risk",
                "action_input": target_order_id,
                "observation": risk_result,
            }
        )

        prob = risk_result.get("risk_probability", 0.0)
        delay = comp_result["delay_min"]
        comp_inr = comp_result["compensation_inr"]
        if comp_inr > 0:
            order_summary = (
                f"Order {target_order_id} was delayed by {delay} minutes, "
                f"so you will receive INR {comp_inr} wallet credit automatically within 24 hours."
            )
        else:
            order_summary = (
                f"Order {target_order_id} had a delay of {delay} minutes "
                f"(under 30 minutes), so compensation is INR 0."
            )

        is_late_or_status = any(k in lower for k in LATE_COMP_KEYWORDS + ("status",))
        policy_query = ANY_ORD_RE.sub("", raw_text).strip(" ,.-:?!")

        if not is_late_or_status and policy_query:
            pol_obs = search_policy(policy_query)
            tools_called.append("search_policy")
            pol_results = pol_obs.get("results", [])
            trace.append(
                {
                    "thought": (
                        f"Order {target_order_id} message is not a delay/status check "
                        f"(classified as {category}); calling search_policy to match P01–P12."
                    ),
                    "action": "search_policy",
                    "action_input": policy_query,
                    "observation": pol_results,
                }
            )
            if (
                pol_results
                and pol_results[0]["score"] >= MIN_SCORE
                and pol_results[0]["chunk_id"] != "P01"
            ):
                top_pol = pol_results[0]
                outcome = _extract_customer_outcome(top_pol["chunk_id"], top_pol["text"])
                context_chunks.append(
                    {
                        "chunk_id": top_pol["chunk_id"],
                        "text": f"For order {target_order_id}: {outcome}",
                    }
                )

        # Must stay at 8-space indent (aligned with `if not is_late_or_status`, NOT inside it)
        context_chunks.append({"chunk_id": "P01", "text": order_summary})
        
    else:
        # Policy question path
        pol_obs = search_policy(raw_text)
        tools_called.append("search_policy")
        results = pol_obs.get("results", [])
        trace.append(
            {
                "thought": (
                    f"No order ID present (classified as {category}); "
                    "calling search_policy to retrieve the relevant care handbook section."
                ),
                "action": "search_policy",
                "action_input": raw_text,
                "observation": results,
            }
        )
        if results and results[0]["score"] >= MIN_SCORE:
            top_pol = results[0]
            outcome = _extract_customer_outcome(top_pol["chunk_id"], top_pol["text"])
            context_chunks.append({"chunk_id": top_pol["chunk_id"], 
                                   "text": outcome or top_pol["text"],
                    "score": top_pol["score"],})

    # --- 4. OBSERVE ---
    prompt = build_prompt(raw_text, context_chunks, history=prompt_history)
    final_answer = mock_llm(prompt)
    session.add_turn("AI", final_answer)

    return {
        "answer": final_answer,
        "trace": trace,
        "tools_called": tools_called,
        "buffer_tokens": buf_tokens,
        "older_turns_dropped": dropped,
        "recalled_turns": recalled,
        "memory_source": memory_source,
        "compensation": comp_result,
        "perceive": perceived,
        "prompt": prompt,
    }


def _md_table(rows: list[dict]) -> str:
    cols = list(rows[0].keys())
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = []
    for r in rows:
        vals = [str(r[c]).replace("|", "\\|").replace("\n", " ") for c in cols]
        body.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep] + body)


def main():
    os.makedirs("docs", exist_ok=True)

    # 1. Three validation cases
    val_cases = [
        ("Malformed order ID", "Where is ORD00026?"),
        ("Empty / whitespace message", "   "),
        ("Unknown valid order ID", "ORD999999 never reached me"),
    ]
    val_rows = []
    for label, msg in val_cases:
        out = run_agent(msg, Memory())
        for step in out["trace"]:
            assert {"thought", "action", "action_input", "observation"} <= set(step.keys())
        if label == "Unknown valid order ID":
            assert out["tools_called"] == ["get_order_details"], f"Unexpected tools: {out['tools_called']}"
        else:
            assert out["tools_called"] == [], f"Expected no tools, got {out['tools_called']}"
        val_rows.append(
            {
                "Case": label,
                "Input": repr(msg),
                "Tools Called": ", ".join(out["tools_called"]) or "None",
                "Agent Answer": out["answer"],
            }
        )
    print("Passed all 3 validation cases.")

    # 2. Scripted 12-turn session
    session = Memory()
    turn_rows = []
    turn_outputs = []
    for t_num, msg in enumerate(SCRIPTED_TURNS, start=1):
        out = run_agent(msg, session)
        turn_outputs.append(out)
        assert out["buffer_tokens"] <= MAX_CONTEXT_TOKENS
        for step in out["trace"]:
            assert {"thought", "action", "action_input", "observation"} <= set(step.keys())

        rec_str = (
            "; ".join(f"T{r['turn']} ({r['score']:.3f})" for r in out["recalled_turns"])
            if out["recalled_turns"]
            else "None"
        )
        turn_rows.append(
            {
                "Turn": t_num,
                "User Text": msg,
                "Tools Called": ", ".join(out["tools_called"]) or "None",
                "Memory Source": out["memory_source"],
                "Buffer Tokens": out["buffer_tokens"],
                "Older Dropped?": "Yes" if out["older_turns_dropped"] else "No",
                "Recalled Turns": rec_str,
                "Agent Answer": out["answer"],
            }
        )

    # Verify acceptance criteria on turns 3, 11, and 12
    t3_ans = turn_outputs[2]["answer"]
    t3_comp = turn_outputs[2]["compensation"]
    t3_details = turn_outputs[2]["trace"][0]["observation"]
    assert (
        t3_comp is not None
        and "ORD000266" in t3_ans
        and f"{t3_comp['delay_min']} minutes" in t3_ans
        and f"INR {t3_comp['compensation_inr']}" in t3_ans
        and "[P01]" in t3_ans
        and t3_details["delay_min"] == t3_comp["delay_min"]
    ), f"Turn 3 failed: {t3_ans}"
    t3_exp_comp = 100 if t3_details["delay_min"] >= 60 else 50 if t3_details["delay_min"] >= 30 else 0
    assert t3_comp["compensation_inr"] == t3_exp_comp
    t11_out = turn_outputs[10]
    assert t11_out["older_turns_dropped"], "Expected older turns dropped by Turn 11"
    assert "ORD000266" in t11_out["answer"] and "Aarav" in t11_out["answer"], f"Turn 11 failed: {t11_out['answer']}"
    t12_out = turn_outputs[11]
    assert "turn 6" in t12_out["answer"].lower() and "mobile number" in t12_out["answer"].lower(), (
        f"Turn 12 failed: {t12_out['answer']}"
    )
    t12_top = t12_out["recalled_turns"][0]
    assert t12_top["turn"] == 6, f"Expected Turn 6 recalled on Turn 12, got {t12_top}"
    print(f"Passed 12-turn session (Turn 12 recalled Turn {t12_top['turn']}, sim={t12_top['score']:.4f}).")

    # 3. Eight single-message scenarios (fresh session each)
    scen_rows = []
    for sc in SCENARIOS:
        out = run_agent(sc["message"], Memory())
        tools_str = ", ".join(out["tools_called"]) or "None"
        comp_info = out.get("compensation")
        comp_str = (
            f"delay {comp_info['delay_min']}, INR {comp_info['compensation_inr']} ({comp_info['policy_id']})"
            if comp_info
            else "N/A"
        )
        expected = sc["expected"]
        is_order_scenario = "order_id" in sc or "check_delay" in sc
        if is_order_scenario:
            oid = sc.get("order_id") or ANY_ORD_RE.findall(sc["message"])[0]
            order_details = get_order_details(oid)
            expected_delay = int(order_details["delay_min"])
            expected_comp = 100 if expected_delay >= 60 else (50 if expected_delay >= 30 else 0)
            expected = (
                f"promised {order_details['promised_eta_min']}, actual {order_details['actual_delivery_min']}, "
                f"delay {expected_delay}, INR {expected_comp}, policy P01"
            )
            ok = (
                comp_info is not None
                and comp_info["delay_min"] == expected_delay
                and comp_info["compensation_inr"] == expected_comp
                and f"{expected_delay} minutes" in out["answer"]
                and f"INR {expected_comp}" in out["answer"]
                and "[P01]" in out["answer"]
                and "get_order_details" in out["tools_called"]
                and "check_delay_compensation" in out["tools_called"]
            )
        elif sc.get("check_not_found"):
            ok = out["tools_called"] == ["get_order_details"] and "could not find" in out["answer"].lower()
        elif sc.get("check_malformed"):
            ok = out["tools_called"] == [] and "not a valid order id" in out["answer"].lower()
        elif "check_policy_only" in sc:
            ok = out["tools_called"] == ["search_policy"] and f"[{sc['check_policy_only']}]" in out["answer"]
        else:
            ok = False

        assert ok, f"Scenario {sc['id']} failed: tools={tools_str}, comp={comp_str}, ans={out['answer']}"
        scen_rows.append(
            {
                "#": sc["id"],
                "Message": sc["message"],
                "Tools Called": tools_str,
                "Delay / Compensation": comp_str,
                "Expected": expected ,
                "Matches?": "Yes" if ok else "No",
                "Answer (preview)": out["answer"][:85] + ("..." if len(out["answer"]) > 85 else ""),
            }
        )
    print("Passed all 8 single-message scenarios.")

    rule_rows = [
        {
            "Priority": 1,
            "Condition": "Empty or whitespace-only message",
            "Tools Called": "None",
            "Output Tag / Behaviour": "Polite refusal; no tool called",
        },
        {
            "Priority": 2,
            "Condition": "Malformed order ID (matches ORD+digits but not ^ORD\\d{6}$)",
            "Tools Called": "None",
            "Output Tag / Behaviour": "Polite refusal; no tool called",
        },
        {
            "Priority": 3,
            "Condition": "Question about an earlier turn ('what did I ask earlier', etc.)",
            "Tools Called": "None (vector memory recall)",
            "Output Tag / Behaviour": "First Context chunk tagged [MEMORY]",
        },
        {
            "Priority": 4,
            "Condition": "Question about saved customer facts ('my name', 'which order', 'remind me')",
            "Tools Called": "None (key_facts .get() lookup)",
            "Output Tag / Behaviour": "First Context chunk tagged [MEMORY]",
        },
        {
            "Priority": 5,
            "Condition": "Pure greeting / self-introduction (no question, no order ID)",
            "Tools Called": "None (key_facts updated)",
            "Output Tag / Behaviour": "Polite welcome tagged [MEMORY]",
        },
        {
            "Priority": 6,
            "Condition": "Valid order ID in message OR remembered order ID with lateness/compensation query (any ticket class)",
            "Tools Called": "get_order_details -> if found: check_delay_compensation, predict_refund_risk",
            "Output Tag / Behaviour": "Not found: stop after get_order_details & refuse; Found: answer via mock_llm [P01]",
        },
        {
            "Priority": 7,
            "Condition": "All other messages (policy / care questions routed by classify_ticket)",
            "Tools Called": "search_policy",
            "Output Tag / Behaviour": "Grounded answer via mock_llm [PXX] if top score >= MIN_SCORE else refusal",
        },
    ]

    report_md = f"""# Care Agent with Tools and Memory Report (Part E)

## 1. Explicit Tool-Routing Rule Table (`src/agent.py`)
`run_agent(message, session)` executes **Perceive → Reason → Act → Observe** in order and logs every step as `{{thought, action, action_input, observation}}`.

{_md_table(rule_rows)}

## 2. Validation & Refusal Behaviour
{_md_table(val_rows)}

## 3. Scripted 12-Turn Conversation Transcript
Context-window guard: `MAX_CONTEXT_TOKENS = {MAX_CONTEXT_TOKENS}` (whitespace-separated words). Older turns are trimmed from `history_for_prompt()` once the buffer exceeds 150 words while remaining intact in `key_facts` and `vector_memory`.

{_md_table(turn_rows)}

### Memory Verification Summary
* **Turn 3 (`Will I get any compensation for it?`):** Supplied by **`key_facts`** (`last_order_id = ORD000266`), returning delay `{t3_comp['delay_min']}` minutes and `INR {t3_comp['compensation_inr']}` under `P01` based on the active order record.
* **Turn 11 (`Remind me which order I complained about and what is my name?`):** Older turns were already dropped from the 150-token buffer view (`Older Dropped? = Yes`); supplied by **`key_facts`**, returning `Aarav` and `ORD000266` tagged `[MEMORY]`.
* **Turn 12 (`What did I ask earlier about changing my number?`):** Supplied by **`vector_memory`** (`recall`), retrieving **Turn {t12_top['turn']}** (`"{t12_top['text']}"`) with cosine similarity **`{t12_top['score']:.4f}`**, tagged `[MEMORY]`.

## 4. Eight Single-Message Scenarios (Fresh Session Each)
{_md_table(scen_rows)}

## 5. Single Agent vs. Several Agents
A single agent is the right fit here because this care workflow has only four lightweight, local tools, deterministic routing rules, and a single shared conversation memory.
Keeping all orchestration in one loop avoids inter-agent latency, keeps Thought–Action–Observation traces unified for auditing, and simplifies testing on a single laptop CPU.
I would split this into multiple agents once tool counts grow large, live external APIs introduce independent failure modes, or strict permission boundaries require isolating write actions (like issuing real refunds) from read-only policy lookup.
In a multi-agent design, a **Triage & Router Agent** would classify incoming tickets, extract entities, and hand off `(intent, order_id, user_facts)` to specialized workers.
An **Order & Refund Ops Agent** would query live order status, calculate P01 compensation, and run the refund-risk model, passing `(order_facts, eligibility, risk_flag)` forward.
A **Policy RAG Agent** would retrieve verified handbook sections and citations, while an **Escalation / Review Agent** would receive high-risk orders or unresolved 48-hour tickets (`P12`) for human handoff.
"""
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_md)
    print(f"Saved {REPORT_PATH}")


if __name__ == "__main__":
    main()