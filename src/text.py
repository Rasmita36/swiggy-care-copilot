if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import math
import os
import re
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from nltk.stem import PorterStemmer
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
    TfidfVectorizer,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
TFIDF_MODEL_PATH = "models/ticket_tfidf_v1.pkl"
MLP_MODEL_PATH = "models/ticket_mlp_v1.pt"
ROUTER_META_PATH = "models/ticket_router.json"

STEMMER = PorterStemmer()
_EMBEDDER: SentenceTransformer | None = None
_TFIDF_PIPE: Pipeline | None = None
_MLP_BUNDLE: dict | None = None

# Candidate corpus words where Porter stemming differs from base dictionary lemma
LEMMA_REF = {
    "delivery": "delivery",
    "cancellation": "cancellation",
    "updating": "update",
    "vegetables": "vegetable",
    "freezing": "freeze",
    "promised": "promise",
    "application": "application",
    "unhygienic": "unhygienic",
}


def get_embedder() -> SentenceTransformer:
    """Return a cached local SentenceTransformer embedder (reused in Parts D and E)."""
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = SentenceTransformer(EMBED_MODEL_NAME)
    return _EMBEDDER


def embed_texts(texts: list[str]) -> np.ndarray:
    """Encode texts into 384-dimensional vectors using all-MiniLM-L6-v2."""
    vecs = get_embedder().encode(
        list(texts), convert_to_numpy=True, show_progress_bar=False
    )
    assert vecs.shape[1] == 384, f"Expected 384 embedding columns, got {vecs.shape[1]}"
    return vecs


def clean_text(s: str) -> str:
    """Clean ticket text in order: lowercase, strip URLs/mentions/hashtags/order refs,
    strip punctuation and digits, then tokenize into words (returned space-joined)."""
    text = str(s).lower()
    # 1. Remove web addresses
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    # 2. Remove order references (before generic hashtags so 'order' is also stripped)
    text = re.sub(r"\border\s*:?\s*#?\s*ord\d+\b|\bord\d+\b", " ", text)
    # 3. Remove user mentions and hashtags
    text = re.sub(r"@\w+|#\w+", " ", text)
    # 4. Remove punctuation and digits
    text = re.sub(r"[^a-z\s]", " ", text)
    # 5. Tokenize into words
    tokens = text.split()
    return " ".join(tokens)


def preprocess(s: str) -> str:
    """Clean text, remove English stop words, and apply Porter stemming."""
    tokens = [w for w in clean_text(s).split() if w not in ENGLISH_STOP_WORDS]
    stemmed = [STEMMER.stem(w) for w in tokens]
    return " ".join(stemmed)


def tfidf_manual(corpus: list[str], doc_index: int, term: str) -> float:
    """Compute TF-IDF manually using:
    TF = count(term in doc) / total terms in doc
    IDF = ln(total documents / documents containing term)
    """
    doc = corpus[doc_index]
    doc_tokens = doc.split() if isinstance(doc, str) else list(doc)
    if not doc_tokens:
        return 0.0
    tf = doc_tokens.count(term) / len(doc_tokens)
    docs_with_term = sum(
        1
        for d in corpus
        if term in (d.split() if isinstance(d, str) else d)
    )
    if docs_with_term == 0:
        return 0.0
    idf = math.log(len(corpus) / docs_with_term)
    return tf * idf


class TicketMLP(nn.Module):
    """Two-layer MLP over 384-d sentence embeddings returning raw logits."""

    def __init__(
        self,
        in_dim: int = 384,
        hidden_dim: int = 128,
        num_classes: int = 6,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _md_table(rows: list[dict]) -> str:
    cols = list(rows[0].keys())
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = []
    for r in rows:
        vals = [f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c]) for c in cols]
        body.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep] + body)


def _class_metrics_table(report_dict: dict, labels: list[str]) -> str:
    rows = [
        {
            "Category": lbl,
            "Precision": float(report_dict[lbl]["precision"]),
            "Recall": float(report_dict[lbl]["recall"]),
            "F1": float(report_dict[lbl]["f1-score"]),
            "Support": int(report_dict[lbl]["support"]),
        }
        for lbl in labels
    ]
    rows.append(
        {
            "Category": "**Macro Avg**",
            "Precision": float(report_dict["macro avg"]["precision"]),
            "Recall": float(report_dict["macro avg"]["recall"]),
            "F1": float(report_dict["macro avg"]["f1-score"]),
            "Support": int(report_dict["macro avg"]["support"]),
        }
    )
    return _md_table(rows)


def _confusion_table(cm: np.ndarray, labels: list[str]) -> str:
    rows = []
    for i, true_lbl in enumerate(labels):
        row = {"True \\ Pred": true_lbl}
        for j, pred_lbl in enumerate(labels):
            row[pred_lbl] = int(cm[i, j])
        rows.append(row)
    return _md_table(rows)


def _guess_error_cause(text: str, true_lbl: str, pred_lbl: str) -> str:
    lower = text.lower()
    notes = []
    if ", also " in lower:
        notes.append("a second distracting complaint appended after 'also'")
    if any(k in lower for k in ("http", "@", "#")) or text.isupper():
        notes.append("noise tokens / all-caps formatting")
    overlap_pairs = {
        frozenset(("refund_status", "payment_failure")): "vocabulary overlap around bank, money, and account debits",
        frozenset(("late_delivery", "wrong_or_missing_item")): "shared delivery/order phrasing across both queues",
        frozenset(("food_quality", "wrong_or_missing_item")): "shared item names and complaint wording",
        frozenset(("app_or_account", "payment_failure")): "shared payment-page / app-checkout terminology",
    }
    pair_note = overlap_pairs.get(frozenset((true_lbl, pred_lbl)))
    if pair_note:
        notes.append(pair_note)
    if not notes:
        notes.append("ambiguity between generic complaint terms shared across ticket categories")
    return "; ".join(notes).capitalize() + "."


def _load_router_type() -> str:
    if os.path.exists(ROUTER_META_PATH):
        with open(ROUTER_META_PATH, encoding="utf-8") as f:
            return json.load(f).get("chosen_router", "tfidf")
    return "tfidf"


def classify_ticket(text: str) -> tuple[str, float]:
    """Classify a ticket message using the chosen router model.
    Returns (category, confidence).
    """
    global _TFIDF_PIPE, _MLP_BUNDLE
    router = _load_router_type()

    if router == "mlp" and os.path.exists(MLP_MODEL_PATH):
        if _MLP_BUNDLE is None:
            ckpt = torch.load(MLP_MODEL_PATH, map_location="cpu", weights_only=False)
            model = TicketMLP(
                in_dim=ckpt["in_dim"],
                hidden_dim=ckpt["hidden_dim"],
                num_classes=len(ckpt["labels"]),
                dropout=ckpt["dropout"],
            )
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            _MLP_BUNDLE = {"model": model, "labels": ckpt["labels"]}
        vec = embed_texts([clean_text(text)])
        with torch.no_grad():
            probs = torch.softmax(
                _MLP_BUNDLE["model"](torch.tensor(vec, dtype=torch.float32)), dim=1
            )[0].numpy()
        idx = int(np.argmax(probs))
        return str(_MLP_BUNDLE["labels"][idx]), float(probs[idx])

    if _TFIDF_PIPE is None:
        _TFIDF_PIPE = joblib.load(TFIDF_MODEL_PATH)
    probs = _TFIDF_PIPE.predict_proba([preprocess(text)])[0]
    idx = int(np.argmax(probs))
    return str(_TFIDF_PIPE.classes_[idx]), float(probs[idx])


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("docs", exist_ok=True)
    np.random.seed(42)
    torch.manual_seed(42)

    df = pd.read_csv("data/processed/tickets_modified.csv")
    df["clean"] = df["ticket_text"].apply(clean_text)
    df["prep"] = df["ticket_text"].apply(preprocess)

    # Verify clean_text leaves no URLs, mentions, hashtags, order refs, punct, or digits
    for raw_t, cleaned_t in zip(df["ticket_text"], df["clean"]):
        assert not re.search(
            r"https?://|www\.|@|#|ord\d|\d|[^a-z\s]", cleaned_t
        ), f"clean_text left unwanted characters: {raw_t!r} -> {cleaned_t!r}"
    print(f"Verified clean_text on all {len(df)} tickets.")

    # Task 1: 5 cleaning examples & 3 stemming-vs-lemmatization corpus words
    sample_idx = list(range(5))
    clean_examples_rows = [
        {
            "Ticket ID": df.loc[i, "ticket_id"],
            "Original Text": df.loc[i, "ticket_text"].replace("|", "\\|"),
            "Cleaned Text (`clean_text`)": df.loc[i, "clean"],
        }
        for i in sample_idx
    ]
    all_clean_tokens = set(" ".join(df["clean"]).split())
    morph_rows = []
    for word, lemma in LEMMA_REF.items():
        stem = STEMMER.stem(word)
        if word in all_clean_tokens and stem != lemma:
            morph_rows.append(
                {
                    "Corpus Word": word,
                    "Porter Stem (Chosen)": stem,
                    "Lemmatization": lemma,
                }
            )
        if len(morph_rows) == 3:
            break

    # Task 2: Bag of Words, TF-IDF matrices & manual TF-IDF arithmetic
    corpus = df["prep"].tolist()
    count_vec = CountVectorizer()
    bow_mat = count_vec.fit_transform(corpus)
    tfidf_vec = TfidfVectorizer()
    tfidf_mat = tfidf_vec.fit_transform(corpus)

    bow_total = bow_mat.shape[0] * bow_mat.shape[1]
    tfidf_total = tfidf_mat.shape[0] * tfidf_mat.shape[1]
    bow_zero_pct = (1.0 - bow_mat.nnz / bow_total) * 100.0
    tfidf_zero_pct = (1.0 - tfidf_mat.nnz / tfidf_total) * 100.0

    matrix_rows = [
        {
            "Matrix": "Bag of Words (`CountVectorizer`)",
            "Vocabulary Size": len(count_vec.vocabulary_),
            "Shape": f"{bow_mat.shape[0]} x {bow_mat.shape[1]}",
            "Zero Cells (%)": f"{bow_zero_pct:.2f}%",
        },
        {
            "Matrix": "TF-IDF (`TfidfVectorizer`)",
            "Vocabulary Size": len(tfidf_vec.vocabulary_),
            "Shape": f"{tfidf_mat.shape[0]} x {tfidf_mat.shape[1]}",
            "Zero Cells (%)": f"{tfidf_zero_pct:.2f}%",
        },
    ]

    # Pick first ticket containing 'refund' in preprocessed form
    target_term = "refund"
    doc_idx = next(
        (i for i, doc in enumerate(corpus) if target_term in doc.split()),
        0,
    )
    doc_tokens = corpus[doc_idx].split()
    if target_term not in doc_tokens:
        target_term = doc_tokens[0]
    term_count = doc_tokens.count(target_term)
    total_terms = len(doc_tokens)
    n_docs = len(corpus)
    docs_with_term = sum(1 for d in corpus if target_term in d.split())
    tf_val = term_count / total_terms
    idf_val = math.log(n_docs / docs_with_term)
    manual_score = tfidf_manual(corpus, doc_idx, target_term)
    assert abs(tf_val * idf_val - manual_score) < 1e-12

    top5 = sorted(
        [(t, tfidf_manual(corpus, doc_idx, t)) for t in set(doc_tokens)],
        key=lambda x: (-x[1], x[0]),
    )[:5]
    top5_rows = [{"Rank": r + 1, "Term": t, "Manual TF-IDF": round(s, 6)} for r, (t, s) in enumerate(top5)]

    # Task 3: Class balance
    labels = sorted(df["category"].unique())
    lbl2idx = {l: i for i, l in enumerate(labels)}
    balance_rows = [
        {"Category": lbl, "Ticket Count": int((df["category"] == lbl).sum())}
        for lbl in labels
    ]

    # Shared 80/20 stratified split (random_state=42)
    indices = np.arange(len(df))
    y_all_str = df["category"].to_numpy()
    tr_idx, te_idx = train_test_split(
        indices, test_size=0.2, stratify=y_all_str, random_state=42
    )

    # Task 4: Classifier 1 — TF-IDF + Logistic Regression
    X1_tr = df["prep"].iloc[tr_idx]
    X1_te = df["prep"].iloc[te_idx]
    y1_tr = df["category"].iloc[tr_idx]
    y1_te = df["category"].iloc[te_idx]

    tfidf_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    tfidf_pipe.fit(X1_tr, y1_tr)
    pred1_tr = tfidf_pipe.predict(X1_tr)
    pred1_te = tfidf_pipe.predict(X1_te)
    rep1 = classification_report(y1_te, pred1_te, labels=labels, output_dict=True, zero_division=0)
    cm1 = confusion_matrix(y1_te, pred1_te, labels=labels)
    macro1_tr = float(f1_score(y1_tr, pred1_tr, average="macro"))
    macro1_te = float(rep1["macro avg"]["f1-score"])
    assert macro1_te >= 0.85, f"Classifier 1 macro-F1 {macro1_te:.4f} is below 0.85"
    assert list(cm1.sum(axis=1)) == [30] * len(labels), f"Unexpected row sums: {cm1.sum(axis=1)}"
    joblib.dump(tfidf_pipe, TFIDF_MODEL_PATH)
    print(f"Classifier 1 (TF-IDF + LogReg) | Train macro-F1: {macro1_tr:.4f} | Test macro-F1: {macro1_te:.4f}")

    # Task 5: Classifier 2 — Sentence Embeddings (all-MiniLM-L6-v2) + PyTorch MLP
    print("Encoding tickets with all-MiniLM-L6-v2...")
    embs = embed_texts(df["clean"].tolist())
    assert embs.shape == (len(df), 384), f"Unexpected embedding shape: {embs.shape}"

    y_all_int = df["category"].map(lbl2idx).to_numpy()
    X2_tr = torch.tensor(embs[tr_idx], dtype=torch.float32)
    X2_te = torch.tensor(embs[te_idx], dtype=torch.float32)
    y2_tr_t = torch.tensor(y_all_int[tr_idx], dtype=torch.long)
    y2_te_np = y_all_int[te_idx]

    hidden_dim, dropout_p, lr, weight_decay, epochs = 128, 0.3, 1e-3, 1e-4, 120
    torch.manual_seed(42)
    mlp = TicketMLP(in_dim=384, hidden_dim=hidden_dim, num_classes=len(labels), dropout=dropout_p)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(mlp.parameters(), lr=lr, weight_decay=weight_decay)

    loss_rows = []
    for epoch in range(1, epochs + 1):
        mlp.train()
        # 5-step training loop in exact order
        optimizer.zero_grad()              # 1. Clear gradients
        logits = mlp(X2_tr)                # 2. Forward pass (raw logits)
        loss = criterion(logits, y2_tr_t)  # 3. Compute loss
        loss.backward()                    # 4. Backward pass
        optimizer.step()                   # 5. Update parameters

        if epoch % 10 == 0:
            loss_rows.append({"Epoch": epoch, "Training Loss": round(float(loss.item()), 4)})
            print(f"Epoch {epoch:3d}/{epochs} | Train Loss: {loss.item():.4f}")

    mlp.eval()
    with torch.no_grad():
        pred2_tr_idx = mlp(X2_tr).argmax(dim=1).numpy()
        pred2_te_idx = mlp(X2_te).argmax(dim=1).numpy()

    pred2_tr = [labels[i] for i in pred2_tr_idx]
    pred2_te = [labels[i] for i in pred2_te_idx]
    y2_te_str = [labels[i] for i in y2_te_np]

    rep2 = classification_report(y2_te_str, pred2_te, labels=labels, output_dict=True, zero_division=0)
    cm2 = confusion_matrix(y2_te_str, pred2_te, labels=labels)
    macro2_tr = float(f1_score(y1_tr, pred2_tr, average="macro"))
    macro2_te = float(rep2["macro avg"]["f1-score"])
    assert list(cm2.sum(axis=1)) == [30] * len(labels)

    torch.save(
        {
            "state_dict": mlp.state_dict(),
            "labels": labels,
            "in_dim": 384,
            "hidden_dim": hidden_dim,
            "dropout": dropout_p,
        },
        MLP_MODEL_PATH,
    )
    print(f"Classifier 2 (MiniLM + MLP)    | Train macro-F1: {macro2_tr:.4f} | Test macro-F1: {macro2_te:.4f}")

    # Task 6: Comparison table & error analysis
    comp_rows = [
        {
            "Metric / Category": lbl,
            "TF-IDF + LogReg F1": float(rep1[lbl]["f1-score"]),
            "MiniLM + PyTorch MLP F1": float(rep2[lbl]["f1-score"]),
        }
        for lbl in labels
    ]
    comp_rows.append(
        {
            "Metric / Category": "**Macro-F1**",
            "TF-IDF + LogReg F1": macro1_te,
            "MiniLM + PyTorch MLP F1": macro2_te,
        }
    )

    # Choose routing classifier (tie-break to TF-IDF for lower latency & simplicity)
    if macro2_te > macro1_te:
        chosen_router = "mlp"
        chosen_name = "Classifier 2 (all-MiniLM-L6-v2 + PyTorch MLP)"
        chosen_reason = (
            f"It achieved the higher test macro-F1 ({macro2_te:.4f} vs {macro1_te:.4f}) "
            "and captures semantic phrasing beyond exact stemmed keyword matches."
        )
        better_label, better_preds = "MiniLM + MLP", pred2_te
        other_label, other_preds = "TF-IDF + LogReg", pred1_te
    else:
        chosen_router = "tfidf"
        chosen_name = "Classifier 1 (TF-IDF + Logistic Regression)"
        chosen_reason = (
            f"It achieved equal or higher test macro-F1 ({macro1_te:.4f} vs {macro2_te:.4f}), "
            "runs in milliseconds without loading a neural transformer, and is straightforward to inspect."
        )
        better_label, better_preds = "TF-IDF + LogReg", pred1_te
        other_label, other_preds = "MiniLM + MLP", pred2_te

    with open(ROUTER_META_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {"chosen_router": chosen_router, "macro_f1_tfidf": macro1_te, "macro_f1_mlp": macro2_te},
            f,
            indent=2,
        )

    # Collect >= 5 distinct misclassified test tickets starting from the better classifier
    err_rows = []
    seen_ids = set()
    for clf_name, preds in [(better_label, better_preds), (other_label, other_preds)]:
        for orig_i, true_lbl, pred_lbl in zip(te_idx, y1_te.tolist(), list(preds)):
            if true_lbl != pred_lbl and orig_i not in seen_ids:
                raw_txt = df.loc[orig_i, "ticket_text"]
                err_rows.append(
                    {
                        "Ticket ID": df.loc[orig_i, "ticket_id"],
                        "Classifier": clf_name,
                        "Ticket Text": raw_txt.replace("|", "\\|"),
                        "True": true_lbl,
                        "Predicted": pred_lbl,
                        "Likely Cause": _guess_error_cause(raw_txt, true_lbl, pred_lbl),
                    }
                )
                seen_ids.add(orig_i)
                if len(err_rows) >= 6:
                    break
        if len(err_rows) >= 6:
            break

    err_section = (
        _md_table(err_rows)
        if err_rows
        else "No misclassifications occurred on the test split for either classifier."
    )

    first_loss = loss_rows[0]["Training Loss"]
    last_loss = loss_rows[-1]["Training Loss"]
    gap2 = macro2_tr - macro2_te
    overfit_msg = (
        f"Training loss drops steadily from `{first_loss:.4f}` (epoch 10) to `{last_loss:.4f}` (epoch {epochs}), "
        f"showing the network fits the 720 training tickets cleanly. "
        f"Comparing train macro-F1 (`{macro2_tr:.4f}`) against test macro-F1 (`{macro2_te:.4f}`, gap = `{gap2:.4f}`) "
        f"indicates {'noticeable overfitting despite dropout and weight decay' if gap2 > 0.05 else 'limited overfitting and solid generalization on unseen tickets'}."
    )

    # Reset cache and verify required acceptance phrase
    global _TFIDF_PIPE, _MLP_BUNDLE
    _TFIDF_PIPE, _MLP_BUNDLE = None, None
    smoke_cat, smoke_conf = classify_ticket("my order has not arrived and it is late")
    print(f"classify_ticket check -> category={smoke_cat}, confidence={smoke_conf:.4f}")
    assert smoke_cat == "late_delivery", f"Expected late_delivery, got {smoke_cat}"

    report_md = f"""# Ticket Text Classification Report (Part C)

## 1. Text Cleaning & Preprocessing (`src/text.py`)
`clean_text(s)` runs in order: (1) lowercase, (2) remove URLs, order references (`order #ORD000123`), mentions (`@user`), and hashtags (`#tag`) with regex, (3) remove punctuation and digits, and (4) tokenize into words (returned space-joined). `preprocess(s)` additionally removes scikit-learn's `ENGLISH_STOP_WORDS` and applies **Porter stemming** (`nltk.stem.PorterStemmer`).

*Why stemming suits care routing:* Stemming runs fast with no external POS-tagger or lexical dictionary, and aggressively collapses morphological variants of complaint keywords (such as `cancelled`/`cancellation` or `delivered`/`delivery`) into shared stems, which reduces sparsity on a small 900-ticket support corpus.

### Five Original vs. Cleaned Tickets
{_md_table(clean_examples_rows)}

### Three Corpus Words: Porter Stemming vs. Lemmatization
{_md_table(morph_rows)}

## 2. Bag of Words, TF-IDF & Manual Calculation
{_md_table(matrix_rows)}

### Step-by-Step `tfidf_manual` Check
* **Selected ticket:** `{df.loc[doc_idx, 'ticket_id']}` (`doc_index = {doc_idx}`)
* **Preprocessed document:** `{corpus[doc_idx]}`
* **Term:** `{target_term}`
* **Count of `{target_term}` in doc:** `{term_count}`
* **Total terms in doc:** `{total_terms}`
* **TF:** `{term_count} / {total_terms} = {tf_val:.6f}`
* **Total documents (N):** `{n_docs}`
* **Documents containing `{target_term}` (df):** `{docs_with_term}`
* **IDF:** `ln({n_docs} / {docs_with_term}) = {idf_val:.6f}`
* **TF-IDF:** `{tf_val:.6f} x {idf_val:.6f} = {manual_score:.6f}`
* **`tfidf_manual(corpus, {doc_idx}, "{target_term}")` output:** `{manual_score:.6f}`

### Top 5 Highest-Scoring Terms in `{df.loc[doc_idx, 'ticket_id']}`
{_md_table(top5_rows)}

## 3. Class Balance
{_md_table(balance_rows)}

## 4. Classifier 1: TF-IDF + Logistic Regression
* **Split:** 80/20 stratified (`random_state=42`) — 720 train, 180 test (30 per class); vectorizer fitted on training tickets only.
* **Train Macro-F1:** `{macro1_tr:.4f}` | **Test Macro-F1:** `{macro1_te:.4f}`
* **Saved model:** `{TFIDF_MODEL_PATH}`

### Per-Class Metrics (Test Set)
{_class_metrics_table(rep1, labels)}

### 6 x 6 Confusion Matrix (Test Set)
{_confusion_table(cm1, labels)}
Row sums: `{cm1.sum(axis=1).tolist()}`

## 5. Classifier 2: `all-MiniLM-L6-v2` Embeddings + PyTorch MLP
* **Input text:** Lightly cleaned (`clean_text`), not stemmed; verified embedding matrix shape `({embs.shape[0]}, {embs.shape[1]})`.
* **Architecture:** `Linear(384, {hidden_dim}) -> ReLU -> Dropout({dropout_p}) -> Linear({hidden_dim}, {len(labels)})` outputting raw logits.
* **Loss & Optimizer:** `nn.CrossEntropyLoss()` on raw logits and integer class indices; `Adam(lr={lr}, weight_decay={weight_decay})`; `{epochs}` epochs using the 5-step loop (`zero_grad`, forward, loss, `backward`, `step`).
* **Regularization:** Both **Dropout ({dropout_p})** and **L2 Weight Decay ({weight_decay})** to limit neuron co-adaptation and weight growth given 384 embedding features on 720 training tickets.
* **Saved weights:** `{MLP_MODEL_PATH}`
* **Evaluation mode:** `mlp.eval()` inside `with torch.no_grad():`.
* **Train Macro-F1:** `{macro2_tr:.4f}` | **Test Macro-F1:** `{macro2_te:.4f}`

### Training Loss (Every 10 Epochs)
{_md_table(loss_rows)}

{overfit_msg}

### Per-Class Metrics (Test Set)
{_class_metrics_table(rep2, labels)}

### 6 x 6 Confusion Matrix (Test Set)
{_confusion_table(cm2, labels)}
Row sums: `{cm2.sum(axis=1).tolist()}`

## 6. Comparison, Error Analysis & Router Selection
{_md_table(comp_rows)}

### Misclassified Test Tickets
*(Collected starting with `{better_label}`, then distinct errors from `{other_label}`; review and adjust wording if desired.)*

{err_section}

### Chosen Routing Classifier
* **Selected for Parts E & F:** **{chosen_name}**
* **Rationale:** {chosen_reason}
* **Limitation:** Selecting between the two routing classifiers using test-set macro-F1 is explicitly made on the test set (as specified in the brief), so the winning score may be slightly optimistic.
* **Smoke test:** `classify_ticket("my order has not arrived and it is late")` -> `("{smoke_cat}", {smoke_conf:.4f})`.
"""
    with open("docs/text_report.md", "w", encoding="utf-8") as f:
        f.write(report_md)
    print(f"Saved docs/text_report.md, {TFIDF_MODEL_PATH}, {MLP_MODEL_PATH}, and {ROUTER_META_PATH}")


if __name__ == "__main__":
    main()