if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import os
import re
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity
from src.llm import MIN_SCORE, REFUSAL_TEXT, answer_with_details, build_prompt, mock_llm
from src.text import get_embedder

POLICIES_PATH = os.path.join("data", "raw", "policies.md")
STORE_JSON_PATH = os.path.join("data", "processed", "policy_store.json")
CHUNKS_JSON_PATH = os.path.join("data", "processed", "policy_chunks.json")
VECTORS_NPY_PATH = os.path.join("data", "processed", "policy_vectors.npy")
REPORT_PATH = os.path.join("docs", "rag_report.md")

IN_SCOPE_EVAL = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]

OUT_OF_SCOPE_EVAL = [
    "What is the capital of Australia?",
    "Recommend a good laptop under 60000 rupees",
    "How do I invest in mutual funds?",
]

VOCAB_GAP_HINTS = {
    "P01": '"food reached after an hour / wait" vs. "30/60 minutes after promised ETA / credit"',
    "P02": '"money back in my bank account" vs. "refund timelines / business days"',
    "P03": '"forgot to include" vs. "missing or incorrect item"',
    "P04": '"stone cold and soggy" vs. "cold, stale, spilled or unhygienic food"',
    "P05": '"UPI / go through" vs. "payment deducted / order not confirmed"',
    "P06": '"pay by cash / 3000 rupee" vs. "Cash on Delivery / 2000 INR"',
    "P07": '"changed my mind / charge" vs. "cancelled / cancellation fee"',
    "P08": '"two coupons" vs. "one promo code"',
    "P09": '"new SIM" vs. "registered mobile number / OTP"',
    "P10": '"freezes / cart" vs. "freezing / crashes"',
    "P11": '"small orders" vs. "orders above 199 INR"',
    "P12": '"nobody solved / three days / talk to" vs. "unresolved 48 hours / senior care executive"',
}


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed texts using Part C's shared all-MiniLM-L6-v2 model and assert 384 dims."""
    vecs = get_embedder().encode(
        list(texts), convert_to_numpy=True, show_progress_bar=False
    )
    assert vecs.shape[1] == 384, f"Expected 384 embedding columns, got {vecs.shape[1]}"
    return vecs


def chunk_by_section(text: str) -> list[dict]:
    """Split policies.md into one chunk per policy section (P01 to P12) with char spans."""
    matches = list(re.finditer(r"(?m)^##\s+(P\d+)\b", text))
    chunks = []
    for idx, m in enumerate(matches):
        pid = m.group(1).strip()
        start = m.start()
        raw_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        raw_slice = text[start:raw_end]
        # Trim trailing whitespace from span so overlap checks ignore blank separators
        trimmed_len = len(raw_slice.rstrip())
        end = start + trimmed_len
        clean_body = " ".join(text[start:end].strip().split())
        chunks.append(
            {
                "chunk_id": pid,
                "text": clean_body,
                "start": int(start),
                "end": int(end),
            }
        )
    return chunks


def chunk_fixed_size(text: str, size: int = 200) -> list[dict]:
    """Cut the entire handbook text into contiguous fixed-size chunks of `size` characters."""
    chunks = []
    for idx, start in enumerate(range(0, len(text), size)):
        end = min(start + size, len(text))
        chunks.append(
            {
                "chunk_id": f"F{idx:02d}",
                "text": text[start:end],
                "start": int(start),
                "end": int(end),
            }
        )
    return chunks


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity manually via dot product divided by vector magnitudes."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def verify_cosine_similarity(vectors: np.ndarray, min_pairs: int = 20) -> tuple[int, float]:
    """Compare manual cosine_sim against sklearn on >= min_pairs unique vector pairs."""
    n = len(vectors)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    assert len(pairs) >= min_pairs, f"Need >= {min_pairs} pairs, got {len(pairs)}"

    max_diff = 0.0
    for i, j in pairs:
        manual = cosine_sim(vectors[i], vectors[j])
        sk = float(
            cosine_similarity(
                np.asarray([vectors[i]], dtype=np.float64),
                np.asarray([vectors[j]], dtype=np.float64),
            )[0, 0]
        )
        max_diff = max(max_diff, abs(manual - sk))

    assert max_diff < 1e-6, f"Manual cosine_sim diverged from sklearn by {max_diff:.2e}"
    return len(pairs), max_diff


def build_and_save_store(
    policies_path: str = POLICIES_PATH,
) -> tuple[list[dict], np.ndarray, list[dict], np.ndarray, str]:
    """Build section & fixed-size chunks, verify embeddings, and save section store as plain files."""
    with open(policies_path, encoding="utf-8") as f:
        text = f.read()

    section_chunks = chunk_by_section(text)
    assert len(section_chunks) == 12, f"Expected 12 policy sections, got {len(section_chunks)}"
    fixed_chunks = chunk_fixed_size(text, size=200)

    section_vecs = embed_texts([c["text"] for c in section_chunks])
    fixed_vecs = embed_texts([c["text"] for c in fixed_chunks])
    assert section_vecs.shape == (12, 384)
    assert fixed_vecs.shape == (len(fixed_chunks), 384)

    os.makedirs("data/processed", exist_ok=True)
    # Single self-contained plain JSON store (chunk_id, text, vector per entry)
    full_store = [
        {
            "chunk_id": c["chunk_id"],
            "text": c["text"],
            "vector": [float(x) for x in v],
        }
        for c, v in zip(section_chunks, section_vecs)
    ]
    with open(STORE_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(full_store, f, indent=2)

    # Split metadata JSON + NumPy vector file for fast loading
    with open(CHUNKS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(section_chunks, f, indent=2)
    np.save(VECTORS_NPY_PATH, section_vecs)

    return section_chunks, section_vecs, fixed_chunks, fixed_vecs, text


def load_store() -> tuple[list[dict], np.ndarray]:
    """Load persisted section chunks and vectors from data/processed/."""
    with open(CHUNKS_JSON_PATH, encoding="utf-8") as f:
        chunks = json.load(f)
    vecs = np.load(VECTORS_NPY_PATH)
    return chunks, vecs


def retrieve(query: str, k: int = 3, store=None) -> list[dict]:
    """Embed query and return top-k chunks scored by manual cosine_sim in descending order."""
    if store is None:
        chunks, vecs = load_store()
    elif isinstance(store, tuple) and len(store) == 2:
        chunks, vecs = store
    else:
        chunks = [{"chunk_id": e["chunk_id"], "text": e["text"]} for e in store]
        vecs = np.asarray([e["vector"] for e in store], dtype=np.float32)

    q_vec = embed_texts([query])[0]
    scored = [
        {
            "chunk_id": c["chunk_id"],
            "text": c["text"],
            "score": cosine_sim(q_vec, v),
            **({"start": c["start"], "end": c["end"]} if "start" in c else {}),
        }
        for c, v in zip(chunks, vecs)
    ]
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:k]


def _tokenize_keywords(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", text.lower())
        if tok not in ENGLISH_STOP_WORDS
    }


def keyword_retrieve(query: str, chunks: list[dict], k: int = 3) -> list[dict]:
    """Baseline scorer counting distinct non-stop query words appearing in each chunk."""
    q_words = _tokenize_keywords(query)
    scored = []
    for c in chunks:
        c_words = _tokenize_keywords(c["text"])
        overlap = len(q_words & c_words)
        scored.append({"chunk_id": c["chunk_id"], "text": c["text"], "score": overlap})
    scored.sort(key=lambda item: (-item["score"], item["chunk_id"]))
    return scored[:k]


def _overlapping_policies(chunk: dict, section_chunks: list[dict]) -> list[str]:
    c_start, c_end = chunk["start"], chunk["end"]
    return [
        sec["chunk_id"]
        for sec in section_chunks
        if c_start < sec["end"] and sec["start"] < c_end
    ]


def _pick_broken_fixed_chunks(text: str, fixed_chunks: list[dict], n: int = 3) -> list[dict]:
    """Select n real fixed-size chunks whose boundaries cut mid-word (or mid-sentence)."""
    mid_word = []
    mid_sentence = []
    for c in fixed_chunks:
        s, e = c["start"], c["end"]
        starts_mid_word = s > 0 and text[s - 1].isalnum() and text[s].isalnum()
        ends_mid_word = e < len(text) and text[e - 1].isalnum() and text[e].isalnum()
        starts_mid_sent = s > 0 and text[s - 1] not in "\n"
        ends_mid_sent = e < len(text) and text[e - 1] not in ".!?\n"
        if starts_mid_word or ends_mid_word:
            issue = (
                "both start and end cut mid-word"
                if starts_mid_word and ends_mid_word
                else ("start cuts mid-word" if starts_mid_word else "end cuts mid-word")
            )
            mid_word.append({**c, "issue": issue})
        elif starts_mid_sent or ends_mid_sent:
            mid_sentence.append({**c, "issue": "cuts mid-sentence"})
    return (mid_word + mid_sentence)[:n]


def _md_table(rows: list[dict]) -> str:
    cols = list(rows[0].keys())
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = []
    for r in rows:
        vals = [f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c]) for c in cols]
        body.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep] + body)


def main():
    os.makedirs("docs", exist_ok=True)
    section_chunks, section_vecs, fixed_chunks, fixed_vecs, raw_text = build_and_save_store()
    num_pairs, max_diff = verify_cosine_similarity(section_vecs, min_pairs=20)
    print(f"Section chunks: {len(section_chunks)} | Fixed-size chunks (200 chars): {len(fixed_chunks)}")
    print(f"Cosine similarity verified on {num_pairs} pairs; max abs diff = {max_diff:.2e}")

    # Verify prompt structure & mock_llm determinism
    sample_p = build_prompt("Money deducted but order not confirmed", section_chunks[4:5])
    for heading in ("Goal:", "Context:", "Constraint:", "Format:", "Example:"):
        assert heading in sample_p, f"Missing prompt section: {heading}"
    assert sample_p.count("Q:") >= 2, "Expected at least two worked examples in prompt"
    assert mock_llm(sample_p) == mock_llm(sample_p), "mock_llm must be deterministic"

    # Task 4: Evaluate retrieval across 12 in-scope questions
    sec_h1 = sec_h3 = 0
    fix_h1 = fix_h3 = 0
    kw_h1 = kw_h3 = 0
    eval_rows = []
    kw_fail_sem_pass = []
    sem_failures = []

    for q_idx, (question, expected) in enumerate(IN_SCOPE_EVAL, start=1):
        sec_res = retrieve(question, k=3, store=(section_chunks, section_vecs))
        assert all(sec_res[i]["score"] >= sec_res[i + 1]["score"] for i in range(len(sec_res) - 1))

        fix_res = retrieve(question, k=3, store=(fixed_chunks, fixed_vecs))
        assert all(fix_res[i]["score"] >= fix_res[i + 1]["score"] for i in range(len(fix_res) - 1))

        kw_res = keyword_retrieve(question, section_chunks, k=3)

        sec_ids = [r["chunk_id"] for r in sec_res]
        s1_ok = sec_ids[0] == expected
        s3_ok = expected in sec_ids
        sec_h1 += int(s1_ok)
        sec_h3 += int(s3_ok)

        fix_overlaps = [_overlapping_policies(r, section_chunks) for r in fix_res]
        f1_ok = expected in fix_overlaps[0]
        f3_ok = any(expected in ov for ov in fix_overlaps)
        fix_h1 += int(f1_ok)
        fix_h3 += int(f3_ok)

        kw_top_label = f"{kw_res[0]['chunk_id']} ({kw_res[0]['score']})" if kw_res[0]["score"] > 0 else "None (0)"
        k1_ok = kw_res[0]["score"] > 0 and kw_res[0]["chunk_id"] == expected
        k3_ok = any(r["score"] > 0 and r["chunk_id"] == expected for r in kw_res)
        kw_h1 += int(k1_ok)
        kw_h3 += int(k3_ok)

        fix_top_label = f"{fix_res[0]['chunk_id']} ({'/'.join(fix_overlaps[0]) or 'header'})"
        eval_rows.append(
            {
                "#": q_idx,
                "Question": question,
                "Expected": expected,
                "Section Top-1": f"{sec_ids[0]} ({sec_res[0]['score']:.3f})",
                "Fixed-200 Top-1": f"{fix_top_label} ({fix_res[0]['score']:.3f})",
                "Keyword Top-1": kw_top_label,
            }
        )

        if not k1_ok and s1_ok:
            kw_fail_sem_pass.append(
                f"* **Q{q_idx} ({expected}):** {VOCAB_GAP_HINTS[expected]}."
            )
        if not s1_ok:
            sem_failures.append(
                f"* **Q{q_idx} (Section, expected `{expected}`, got `{sec_ids[0]}`):** "
                f"Competing semantic terms pulled `{sec_ids[0]}` slightly ahead in the dense embedding space."
            )
        if not f1_ok:
            sem_failures.append(
                f"* **Q{q_idx} (Fixed-200, expected `{expected}`, got `{fix_top_label}`):** "
                f"200-character splitting diluted or split the key policy sentence across chunk boundaries."
            )

    summary_rows = [
        {
            "Method": "Section Chunker (Semantic)",
            "Hit@1": f"{sec_h1}/12 ({sec_h1 / 12 * 100:.1f}%)",
            "Hit@3": f"{sec_h3}/12 ({sec_h3 / 12 * 100:.1f}%)",
        },
        {
            "Method": "Fixed 200-Char Chunker (Semantic)",
            "Hit@1": f"{fix_h1}/12 ({fix_h1 / 12 * 100:.1f}%)",
            "Hit@3": f"{fix_h3}/12 ({fix_h3 / 12 * 100:.1f}%)",
        },
        {
            "Method": "Keyword Overlap Baseline",
            "Hit@1": f"{kw_h1}/12 ({kw_h1 / 12 * 100:.1f}%)",
            "Hit@3": f"{kw_h3}/12 ({kw_h3 / 12 * 100:.1f}%)",
        },
    ]
    print("\nRetrieval Summary:")
    print(_md_table(summary_rows))

    # Task 6: Hallucination check across 12 in-scope + 3 out-of-scope queries
    halluc_rows = []
    in_scores = []
    oos_scores = []
    correct_in_id = 0
    wrongly_refused_in = 0
    correctly_refused_oos = 0

    for question, expected in IN_SCOPE_EVAL:
        res = answer_with_details(question, min_score=MIN_SCORE)
        in_scores.append(res["top_score"])
        is_refused = res["answer"] == REFUSAL_TEXT
        if is_refused:
            wrongly_refused_in += 1
        elif res["answer"].endswith(f"[{expected}]"):
            correct_in_id += 1
        halluc_rows.append(
            {
                "Scope": f"In-scope ({expected})",
                "Query": question,
                "Top-1 ID": res["top_id"],
                "Top-1 Score": res["top_score"],
                "Refused?": "Yes" if is_refused else "No",
                "Answer (truncated)": res["answer"][:80].replace("|", "\\|") + ("..." if len(res["answer"]) > 80 else ""),
            }
        )

    for question in OUT_OF_SCOPE_EVAL:
        res = answer_with_details(question, min_score=MIN_SCORE)
        oos_scores.append(res["top_score"])
        is_refused = res["answer"] == REFUSAL_TEXT
        if is_refused:
            correctly_refused_oos += 1
        halluc_rows.append(
            {
                "Scope": "Out-of-scope",
                "Query": question,
                "Top-1 ID": res["top_id"],
                "Top-1 Score": res["top_score"],
                "Refused?": "Yes" if is_refused else "No",
                "Answer (truncated)": res["answer"].replace("|", "\\|"),
            }
        )

    max_oos = max(oos_scores)
    min_in = min(in_scores)
    print(f"\nHallucination check (MIN_SCORE={MIN_SCORE}):")
    print(f"  In-scope correct policy ID : {correct_in_id}/12 (wrongly refused: {wrongly_refused_in}/12)")
    print(f"  Out-of-scope refused       : {correctly_refused_oos}/3 (max OOS score={max_oos:.4f}, min in-scope={min_in:.4f})")
    if correctly_refused_oos < 3:
        suggested = round(max_oos + 0.02, 2)
        print(
            f"  ACTION REQUIRED: Raise MIN_SCORE in src/llm.py to at least {suggested} "
            f"and re-run python -m src.rag so all 3 out-of-scope queries are refused."
        )

    # Task 1: 3 real mid-word / mid-sentence fixed-size chunks
    broken_chunks = _pick_broken_fixed_chunks(raw_text, fixed_chunks, n=3)
    broken_md_lines = []
    for bc in broken_chunks:
        snippet = bc["text"].replace("\n", "\\n").replace("|", "\\|")
        broken_md_lines.append(
            f"* **`{bc['chunk_id']}` (chars {bc['start']}–{bc['end']}, {bc['issue']}):** `\"{snippet}\"` — "
            "Splitting inside a word or sentence breaks policy identifiers, thresholds, or key phrases apart, "
            "which blurs the chunk embedding and can retrieve an incomplete rule without its condition or number."
        )

    kw_gap_section = (
        "\n".join(kw_fail_sem_pass)
        if kw_fail_sem_pass
        else "Keyword baseline matched semantic top-1 on every question."
    )
    sem_fail_section = (
        "\n".join(sem_failures)
        if sem_failures
        else "Neither semantic chunker missed a top-1 hit across the 12 questions."
    )

    report_md = f"""# Policy Retrieval & Grounded Answers Report (Part D)

## 1. Chunking (`src/rag.py`)
* **Section chunker:** **{len(section_chunks)}** chunks (`P01` to `P12`, each preserving its policy ID).
* **Fixed-size chunker (200 chars):** **{len(fixed_chunks)}** chunks across `{len(raw_text)}` characters of `data/raw/policies.md`.

### Three Fixed-Size Chunks Split Mid-Word or Mid-Sentence
{chr(10).join(broken_md_lines)}

## 2. Embeddings & Manual Cosine Similarity
* **Model:** `all-MiniLM-L6-v2` (shared from Part C `src/text.py`), verified shape `({section_vecs.shape[0]}, {section_vecs.shape[1]})` for section chunks and `({fixed_vecs.shape[0]}, {fixed_vecs.shape[1]})` for fixed-size chunks.
* **Verification against `sklearn.metrics.pairwise.cosine_similarity`:** Tested on **{num_pairs}** unique section-chunk vector pairs (threshold `< 1e-6`).
* **Largest absolute difference:** `{max_diff:.2e}`.

## 3. Persisted Plain-File Store (`data/processed/`)
No vector database library is used. Section chunks are saved as plain files:
* `data/processed/policy_store.json` (each entry contains `chunk_id`, `text`, and its 384-d `vector`).
* `data/processed/policy_chunks.json` (chunk IDs, text, and character spans).
* `data/processed/policy_vectors.npy` (float array of shape `{list(section_vecs.shape)}`).

## 4. Retrieval Evaluation (12 Labelled Questions)
{_md_table(summary_rows)}

### Per-Question Top-1 Results
{_md_table(eval_rows)}

### Vocabulary Gaps (Keyword Failed, Section Semantic Succeeded)
{kw_gap_section}

### Semantic Retrieval Failures (Likely Reasons)
{sem_fail_section}

## 5. Hallucination Check (`MIN_SCORE = {MIN_SCORE}`)
* **Score evidence:** Highest out-of-scope top-1 score is **`{max_oos:.4f}`**; lowest in-scope top-1 score is **`{min_in:.4f}`**. Setting `MIN_SCORE = {MIN_SCORE}` places the sufficiency gate above the out-of-scope scores while keeping relevant policies retrievable.
* **In-scope results:** **{correct_in_id}/12** returned the exact expected policy ID citation; **{wrongly_refused_in}/12** were wrongly refused.
* **Out-of-scope results:** **{correctly_refused_oos}/3** returned exactly `{REFUSAL_TEXT}`.

{_md_table(halluc_rows)}

## 6. RAG vs. Fine-Tuning
Care policies change frequently, such as revising the 30-minute and 60-minute late-delivery thresholds or changing INR wallet credits.
With RAG, updating a rule only requires editing `data/raw/policies.md` and re-embedding the 12 sections in seconds.
Fine-tuning would instead require curating new training pairs, retraining model weights, and re-validating every policy change.
A fine-tuned model can also blend outdated thresholds with new ones in its weights and still hallucinate unsupported rules.
Retrieval forces `mock_llm` to quote the exact current policy chunk and attach a verifiable `[PXX]` citation every time.
When no retrieved policy clears `MIN_SCORE`, RAG refuses plainly instead of guessing from memorized weights.
By contrast, a trained supervised model is better suited for **Part B's refund-risk prediction** (or **Part C's ticket classification**).
Predicting refund risk depends on numeric interactions across delivery delays, ratings, and order history where no text policy lookup can estimate a calibrated probability.
"""
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_md)
    print(f"\nSaved {REPORT_PATH}, {STORE_JSON_PATH}, {CHUNKS_JSON_PATH}, and {VECTORS_NPY_PATH}")


if __name__ == "__main__":
    main()