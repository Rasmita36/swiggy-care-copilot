# Policy Retrieval & Grounded Answers Report (Part D)

## 1. Chunking (`src/rag.py`)
* **Section chunker:** **12** chunks (`P01` to `P12`, each preserving its policy ID).
* **Fixed-size chunker (200 chars):** **15** chunks across `2964` characters of `data/raw/policies.md`.

### Three Fixed-Size Chunks Split Mid-Word or Mid-Sentence
* **`F01` (chars 200–400, end cuts mid-word):** `"more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.\n## P02 - Refund Timelines\nApproved refunds go back to the original paymen"` — Splitting inside a word or sentence breaks policy identifiers, thresholds, or key phrases apart, which blurs the chunk embedding and can retrieve an incomplete rule without its condition or number.
* **`F02` (chars 400–600, both start and end cut mid-word):** `"t method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was plac"` — Splitting inside a word or sentence breaks policy identifiers, thresholds, or key phrases apart, which blurs the chunk embedding and can retrieve an incomplete rule without its condition or number.
* **`F03` (chars 600–800, both start and end cut mid-word):** `"ed.\n## P03 - Missing or Wrong Items\nA missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, w"` — Splitting inside a word or sentence breaks policy identifiers, thresholds, or key phrases apart, which blurs the chunk embedding and can retrieve an incomplete rule without its condition or number.

## 2. Embeddings & Manual Cosine Similarity
* **Model:** `all-MiniLM-L6-v2` (shared from Part C `src/text.py`), verified shape `(12, 384)` for section chunks and `(15, 384)` for fixed-size chunks.
* **Verification against `sklearn.metrics.pairwise.cosine_similarity`:** Tested on **66** unique section-chunk vector pairs (threshold `< 1e-6`).
* **Largest absolute difference:** `4.44e-16`.

## 3. Persisted Plain-File Store (`data/processed/`)
No vector database library is used. Section chunks are saved as plain files:
* `data/processed/policy_store.json` (each entry contains `chunk_id`, `text`, and its 384-d `vector`).
* `data/processed/policy_chunks.json` (chunk IDs, text, and character spans).
* `data/processed/policy_vectors.npy` (float array of shape `[12, 384]`).

## 4. Retrieval Evaluation (12 Labelled Questions)
| Method | Hit@1 | Hit@3 |
| --- | --- | --- |
| Section Chunker (Semantic) | 10/12 (83.3%) | 11/12 (91.7%) |
| Fixed 200-Char Chunker (Semantic) | 9/12 (75.0%) | 12/12 (100.0%) |
| Keyword Overlap Baseline | 5/12 (41.7%) | 6/12 (50.0%) |

### Per-Question Top-1 Results
| # | Question | Expected | Section Top-1 | Fixed-200 Top-1 | Keyword Top-1 |
| --- | --- | --- | --- | --- | --- |
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 (0.446) | F04 (P03/P04) (0.416) | P04 (2) |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 (0.534) | F06 (P05/P06) (0.495) | P05 (1) |
| 3 | They forgot to include my raita | P03 | P03 (0.308) | F03 (P02/P03) (0.303) | None (0) |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 (0.276) | F04 (P03/P04) (0.261) | P04 (1) |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 (0.519) | F05 (P04/P05) (0.456) | P02 (2) |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 (0.551) | F07 (P06/P07) (0.462) | P01 (1) |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 (0.409) | F08 (P07) (0.426) | P07 (3) |
| 8 | Can I use two coupons together? | P08 | P08 (0.425) | F09 (P07/P08) (0.388) | None (0) |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 (0.491) | F10 (P08/P09) (0.459) | P09 (2) |
| 10 | The app freezes whenever I open the cart | P10 | P10 (0.531) | F11 (P09/P10) (0.361) | P10 (1) |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 (0.662) | F12 (P10/P11) (0.523) | P11 (4) |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 (0.332) | F03 (P02/P03) (0.331) | P02 (1) |

### Vocabulary Gaps (Keyword Failed, Section Semantic Succeeded)
* **Q2 (P02):** "money back in my bank account" vs. "refund timelines / business days".
* **Q3 (P03):** "forgot to include" vs. "missing or incorrect item".
* **Q5 (P05):** "UPI / go through" vs. "payment deducted / order not confirmed".
* **Q6 (P06):** "pay by cash / 3000 rupee" vs. "Cash on Delivery / 2000 INR".
* **Q8 (P08):** "two coupons" vs. "one promo code".

### Semantic Retrieval Failures (Likely Reasons)
* **Q1 (Section, expected `P01`, got `P04`):** Competing semantic terms pulled `P04` slightly ahead in the dense embedding space.
* **Q1 (Fixed-200, expected `P01`, got `F04 (P03/P04)`):** 200-character splitting diluted or split the key policy sentence across chunk boundaries.
* **Q2 (Fixed-200, expected `P02`, got `F06 (P05/P06)`):** 200-character splitting diluted or split the key policy sentence across chunk boundaries.
* **Q12 (Section, expected `P12`, got `P03`):** Competing semantic terms pulled `P03` slightly ahead in the dense embedding space.
* **Q12 (Fixed-200, expected `P12`, got `F03 (P02/P03)`):** 200-character splitting diluted or split the key policy sentence across chunk boundaries.

## 5. Hallucination Check (`MIN_SCORE = 0.35`)
* **Score evidence:** Highest out-of-scope top-1 score is **`0.1381`**; lowest in-scope top-1 score is **`0.2763`**. Setting `MIN_SCORE = 0.35` places the sufficiency gate above the out-of-scope scores while keeping relevant policies retrievable.
* **In-scope results:** **8/12** returned the exact expected policy ID citation; **3/12** were wrongly refused.
* **Out-of-scope results:** **3/3** returned exactly `No policy found for this question.`.

| Scope | Query | Top-1 ID | Top-1 Score | Refused? | Answer (truncated) |
| --- | --- | --- | --- | --- | --- |
| In-scope (P01) | My food reached after an hour, do I get anything for the wait? | P04 | 0.4460 | No | Food Quality Complaints Complaints about cold, stale, spilled or unhygienic food... |
| In-scope (P02) | How long until the money is back in my bank account after cancelling? | P02 | 0.5340 | No | Refund Timelines Approved refunds go back to the original payment method. Wallet... |
| In-scope (P03) | They forgot to include my raita | P03 | 0.3080 | Yes | No policy found for this question. |
| In-scope (P04) | The biryani was stone cold and soggy when it arrived | P04 | 0.2763 | Yes | No policy found for this question. |
| In-scope (P05) | Amount debited from my UPI but the order did not go through | P05 | 0.5190 | No | Failed Payments with Amount Deducted If money is deducted but the order is not c... |
| In-scope (P06) | Can I pay by cash for a 3000 rupee order? | P06 | 0.5507 | No | Cash on Delivery Rules Cash on Delivery is available only for orders up to 2000 ... |
| In-scope (P07) | I changed my mind right after placing the order, any charge? | P07 | 0.4088 | No | Order Cancellation An order can be cancelled free of charge within 60 seconds of... |
| In-scope (P08) | Can I use two coupons together? | P08 | 0.4246 | No | Promo Codes and Discounts Only one promo code can be applied to an order. Expire... |
| In-scope (P09) | I got a new SIM and need to update my registered number | P09 | 0.4905 | No | Account and Mobile Number Changes The registered mobile number can be changed fr... |
| In-scope (P10) | The app freezes whenever I open the cart | P10 | 0.5306 | No | App Problems For crashes, freezing or blank screens, customers should update the... |
| In-scope (P11) | Do Gold members pay delivery fee on small orders? | P11 | 0.6623 | No | Gold Membership Benefits Gold members get free delivery on orders above 199 INR ... |
| In-scope (P12) | Nobody solved my issue for three days, who do I talk to? | P03 | 0.3322 | Yes | No policy found for this question. |
| Out-of-scope | What is the capital of Australia? | P11 | 0.0207 | Yes | No policy found for this question. |
| Out-of-scope | Recommend a good laptop under 60000 rupees | P10 | 0.1381 | Yes | No policy found for this question. |
| Out-of-scope | How do I invest in mutual funds? | P02 | 0.0462 | Yes | No policy found for this question. |

## 6. RAG vs. Fine-Tuning
Care policies change frequently, such as revising the 30-minute and 60-minute late-delivery thresholds or changing INR wallet credits.
With RAG, updating a rule only requires editing `data/raw/policies.md` and re-embedding the 12 sections in seconds.
Fine-tuning would instead require curating new training pairs, retraining model weights, and re-validating every policy change.
A fine-tuned model can also blend outdated thresholds with new ones in its weights and still hallucinate unsupported rules.
Retrieval forces `mock_llm` to quote the exact current policy chunk and attach a verifiable `[PXX]` citation every time.
When no retrieved policy clears `MIN_SCORE`, RAG refuses plainly instead of guessing from memorized weights.
By contrast, a trained supervised model is better suited for **Part B's refund-risk prediction** (or **Part C's ticket classification**).
Predicting refund risk depends on numeric interactions across delivery delays, ratings, and order history where no text policy lookup can estimate a calibrated probability.
