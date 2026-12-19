if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import re
import numpy as np
from src.rag import cosine_sim
from src.text import get_embedder

MAX_CONTEXT_TOKENS = 150

NAME_RE = re.compile(r"\b(?:I am|My name is)\s+([A-Z][a-zA-Z]+)\b")
CITY_RE = re.compile(r"\bfrom\s+([A-Z][a-zA-Z]+)\b")
VALID_ORD_RE = re.compile(r"\b(ORD\d{6})\b")


class Memory:
    """Three-part conversation memory: buffer, key facts, and vector recall."""

    def __init__(self, max_context_tokens: int = MAX_CONTEXT_TOKENS):
        self.max_context_tokens = int(max_context_tokens)
        self.buffer: list[dict] = []
        self.key_facts: dict[str, str] = {}
        self.vector_memory: list[dict] = []
        self.user_turn_count: int = 0

    def add_turn(self, role: str, text: str) -> None:
        """Append a turn to the buffer; extract key facts and embed user turns."""
        clean_text = str(text).strip()
        self.buffer.append({"role": role, "text": clean_text})

        if role == "user":
            self.user_turn_count += 1
            self._update_key_facts(clean_text)
            vec = get_embedder().encode(
                [clean_text], convert_to_numpy=True, show_progress_bar=False
            )[0]
            self.vector_memory.append(
                {
                    "turn": int(self.user_turn_count),
                    "text": clean_text,
                    "vector": np.asarray(vec, dtype=np.float32),
                }
            )

    def _update_key_facts(self, text: str) -> None:
        name_m = NAME_RE.search(text)
        if name_m:
            self.key_facts["name"] = name_m.group(1)

        city_m = CITY_RE.search(text)
        if city_m:
            self.key_facts["city"] = city_m.group(1)

        ord_m = VALID_ORD_RE.search(text)
        if ord_m:
            self.key_facts["last_order_id"] = ord_m.group(1)

    def get_fact(self, key: str, default: str = "not provided") -> str:
        """Safely read a stored fact using dict.get() so missing keys never raise."""
        return self.key_facts.get(key, default)

    def recall(self, query: str, k: int = 2) -> list[dict]:
        """Return the top-k most similar past user turns by cosine similarity."""
        if not self.vector_memory or not str(query).strip():
            return []

        q_vec = get_embedder().encode(
            [str(query).strip()], convert_to_numpy=True, show_progress_bar=False
        )[0]
        scored = [
            {
                "turn": int(entry["turn"]),
                "text": str(entry["text"]),
                "score": round(float(cosine_sim(q_vec, entry["vector"])), 4),
            }
            for entry in self.vector_memory
        ]
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:k]

    def buffer_view_info(self) -> tuple[str, int, bool]:
        """Return (buffer_view_text, token_count, older_turns_dropped) within MAX_CONTEXT_TOKENS."""
        kept_lines: list[str] = []
        used_tokens = 0
        dropped = False

        for turn in reversed(self.buffer):
            line = f"{turn['role']}: {turn['text']}"
            line_tokens = len(line.split())
            if used_tokens + line_tokens <= self.max_context_tokens:
                kept_lines.append(line)
                used_tokens += line_tokens
            else:
                dropped = True
                break

        kept_lines.reverse()
        view_text = "\n".join(kept_lines)
        assert len(view_text.split()) <= self.max_context_tokens
        return view_text, int(used_tokens), bool(dropped)

    def history_for_prompt(self) -> str:
        """Return the most recent conversation turns fitting within MAX_CONTEXT_TOKENS."""
        view_text, _, _ = self.buffer_view_info()
        return view_text


if __name__ == "__main__":
    mem = Memory()
    mem.add_turn("user", "Hi, I am Aarav from Pune.")
    mem.add_turn("AI", "Hello Aarav from Pune! How can I help?")
    mem.add_turn("user", "My order ORD000266 was very late.")
    print("Key facts:", mem.key_facts)
    print("Recall 'late delivery':", mem.recall("late delivery", k=2))
    print("Buffer view:", mem.buffer_view_info())