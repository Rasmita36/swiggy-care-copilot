if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os
import re

SYSTEM_PROMPT_PATH = os.path.join("prompts", "system_prompt.md")
REFUSAL_TEXT = "No policy found for this question."

# Initial threshold — verify against the 15-query table printed by python -m src.rag
# and adjust if any out-of-scope query scores >= MIN_SCORE.
MIN_SCORE = 0.35

_FALLBACK_SYSTEM_PROMPT = """#Goal: Answer Swiggy customer care policy questions accurately using only the provided care policy context.

Constraint: Answer only from the Context section. Always cite the source tag in square brackets at the end (for example [P05] for a policy chunk or [MEMORY] for a recalled memory chunk). When the Context section does not contain the answer or is marked INSUFFICIENT_CONTEXT, reply plainly with exactly: No policy found for this question. Keep every answer under 80 words.

Format: <concise grounded answer derived solely from the first context chunk> [<SOURCE_TAG>]

Example:
Q: How long does a UPI refund take after approval?
A: Approved refunds go back to the original payment method. UPI refunds take 2 to 3 business days after approval. [P02]

Q: What is the capital of Australia?
A: No policy found for this question.
"""


def load_system_prompt(path: str = SYSTEM_PROMPT_PATH) -> str:
    """Load the static prompt template from prompts/system_prompt.md."""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    return _FALLBACK_SYSTEM_PROMPT


def build_prompt(query: str, chunks: list[dict], history: str = "") -> str:
    """Build a structured prompt string with Goal, Context, Constraint, Format, and Example."""
    template = load_system_prompt()
    if not chunks:
        ctx_block = "INSUFFICIENT_CONTEXT"
    else:
        lines = []
        for c in chunks:
            tag = str(c.get("chunk_id", "POLICY")).strip()
            clean_txt = " ".join(str(c.get("text", "")).split())
            lines.append(f"[{tag}] {clean_txt}")
        ctx_block = "\n".join(lines)

    if "\n\nConstraint:" in template:
        goal_part, rest_part = template.split("\n\nConstraint:", 1)
        assembled = f"{goal_part}\n\nContext:\n{ctx_block}\n\nConstraint:{rest_part}"
    else:
        assembled = f"{template}\n\nContext:\n{ctx_block}"

    hist_block = f"\n\nHistory:\n{history.strip()}" if history and history.strip() else ""
    return f"{assembled}{hist_block}\n\nQuestion: {query.strip()}\nAnswer:"


def mock_llm(prompt: str) -> str:
    """Deterministic local mock LLM that answers solely from the first Context chunk."""
    m = re.search(
        r"Context:\s*\n(.*?)(?=\n\s*\n(?:Constraint|History|Question):|\Z)",
        prompt,
        flags=re.S,
    )
    if not m:
        return REFUSAL_TEXT

    ctx = m.group(1).strip()
    if not ctx or "INSUFFICIENT_CONTEXT" in ctx:
        return REFUSAL_TEXT

    first_line = ctx.splitlines()[0].strip()
    tag_match = re.match(r"^\[([^\]]+)\]\s*(.+)$", first_line)
    if not tag_match:
        return REFUSAL_TEXT

    tag = tag_match.group(1).strip()
    content = tag_match.group(2).strip()
    # Strip markdown heading markers like "## P01 - " from policy chunks while keeping the rule text
    content = re.sub(r"^#{1,6}\s*P\d+\s*[-–—:]?\s*", "", content).strip()
    if not content:
        return REFUSAL_TEXT

    # Keep total answer strictly under 80 words (reserve room for the citation tag)
    words = content.split()
    if len(words) > 65:
        content = " ".join(words[:65]).rstrip(".,;:") + "..."
    return f"{content} [{tag}]"


def answer_with_details(query: str, min_score: float = MIN_SCORE, k: int = 3) -> dict:
    """Retrieve policies, apply MIN_SCORE sufficiency gate, build prompt, and call mock_llm."""
    from src.rag import retrieve

    results = retrieve(query, k=k)
    top_id = results[0]["chunk_id"] if results else "NONE"
    top_score = float(results[0]["score"]) if results else 0.0
    sufficient = bool(results) and top_score >= min_score
    chunks = results if sufficient else []
    prompt = build_prompt(query, chunks)
    reply = mock_llm(prompt)
    return {
        "query": query,
        "answer": reply,
        "top_id": top_id,
        "top_score": top_score,
        "sufficient": sufficient,
        "prompt": prompt,
    }


def answer(query: str, min_score: float = MIN_SCORE) -> str:
    """Return a grounded policy answer (or refusal) for a customer query."""
    return answer_with_details(query, min_score=min_score)["answer"]


if __name__ == "__main__":
    sample_chunks = [
        {
            "chunk_id": "P05",
            "text": "## P05 - Failed Payments with Amount Deducted If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours.",
        }
    ]
    p_ok = build_prompt("Money deducted but no order?", sample_chunks)
    p_no = build_prompt("What is the capital of Australia?", [])
    print("In-scope mock output :", mock_llm(p_ok))
    print("Refusal mock output  :", mock_llm(p_no))
    assert mock_llm(p_ok) == mock_llm(p_ok)
    assert mock_llm(p_no) == REFUSAL_TEXT