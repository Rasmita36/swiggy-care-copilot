# Ticket Text Classification Report (Part C)

## 1. Text Cleaning & Preprocessing (`src/text.py`)
`clean_text(s)` runs in order: (1) lowercase, (2) remove URLs, order references (`order #ORD000123`), mentions (`@user`), and hashtags (`#tag`) with regex, (3) remove punctuation and digits, and (4) tokenize into words (returned space-joined). `preprocess(s)` additionally removes scikit-learn's `ENGLISH_STOP_WORDS` and applies **Porter stemming** (`nltk.stem.PorterStemmer`).

*Why stemming suits care routing:* Stemming runs fast with no external POS-tagger or lexical dictionary, and aggressively collapses morphological variants of complaint keywords (such as `cancelled`/`cancellation` or `delivered`/`delivery`) into shared stems, which reduces sparsity on a small 900-ticket support corpus.

### Five Original vs. Cleaned Tickets
| Ticket ID | Original Text | Cleaned Text (`clean_text`) |
| --- | --- | --- |
| T0545 | how many more days will the refund take to reflect, thanks | how many more days will the refund take to reflect thanks |
| T0161 | INCOMPLETE ORDER DELIVERED, THE RAITA IS ABSENT | incomplete order delivered the raita is absent |
| T0439 | payment failed twice and the amount was still deducted | payment failed twice and the amount was still deducted |
| T0261 | got paneer instead of chicken, wrong item delivered, please help | got paneer instead of chicken wrong item delivered please help |
| T0033 | food still has not reached me after waiting so long | food still has not reached me after waiting so long |

### Three Corpus Words: Porter Stemming vs. Lemmatization
| Corpus Word | Porter Stem (Chosen) | Lemmatization |
| --- | --- | --- |
| delivery | deliveri | delivery |
| cancellation | cancel | cancellation |
| updating | updat | update |

## 2. Bag of Words, TF-IDF & Manual Calculation
| Matrix | Vocabulary Size | Shape | Zero Cells (%) |
| --- | --- | --- | --- |
| Bag of Words (`CountVectorizer`) | 170 | 900 x 170 | 96.14% |
| TF-IDF (`TfidfVectorizer`) | 170 | 900 x 170 | 96.14% |

### Step-by-Step `tfidf_manual` Check
* **Selected ticket:** `T0545` (`doc_index = 0`)
* **Preprocessed document:** `day refund reflect thank`
* **Term:** `refund`
* **Count of `refund` in doc:** `1`
* **Total terms in doc:** `4`
* **TF:** `1 / 4 = 0.250000`
* **Total documents (N):** `900`
* **Documents containing `refund` (df):** `134`
* **IDF:** `ln(900 / 134) = 1.904555`
* **TF-IDF:** `0.250000 x 1.904555 = 0.476139`
* **`tfidf_manual(corpus, 0, "refund")` output:** `0.476139`

### Top 5 Highest-Scoring Terms in `T0545`
| Rank | Term | Manual TF-IDF |
| --- | --- | --- |
| 1 | reflect | 0.9167 |
| 2 | day | 0.7847 |
| 3 | thank | 0.5959 |
| 4 | refund | 0.4761 |

## 3. Class Balance
| Category | Ticket Count |
| --- | --- |
| app_or_account | 150 |
| food_quality | 150 |
| late_delivery | 150 |
| payment_failure | 150 |
| refund_status | 150 |
| wrong_or_missing_item | 150 |

## 4. Classifier 1: TF-IDF + Logistic Regression
* **Split:** 80/20 stratified (`random_state=42`) — 720 train, 180 test (30 per class); vectorizer fitted on training tickets only.
* **Train Macro-F1:** `0.9861` | **Test Macro-F1:** `0.9443`
* **Saved model:** `models/ticket_tfidf_v1.pkl`

### Per-Class Metrics (Test Set)
| Category | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| app_or_account | 0.9062 | 0.9667 | 0.9355 | 30 |
| food_quality | 1.0000 | 1.0000 | 1.0000 | 30 |
| late_delivery | 0.8824 | 1.0000 | 0.9375 | 30 |
| payment_failure | 1.0000 | 0.8667 | 0.9286 | 30 |
| refund_status | 0.9655 | 0.9333 | 0.9492 | 30 |
| wrong_or_missing_item | 0.9310 | 0.9000 | 0.9153 | 30 |
| **Macro Avg** | 0.9475 | 0.9444 | 0.9443 | 180 |

### 6 x 6 Confusion Matrix (Test Set)
| True \ Pred | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
| --- | --- | --- | --- | --- | --- | --- |
| app_or_account | 29 | 0 | 1 | 0 | 0 | 0 |
| food_quality | 0 | 30 | 0 | 0 | 0 | 0 |
| late_delivery | 0 | 0 | 30 | 0 | 0 | 0 |
| payment_failure | 1 | 0 | 1 | 26 | 0 | 2 |
| refund_status | 1 | 0 | 1 | 0 | 28 | 0 |
| wrong_or_missing_item | 1 | 0 | 1 | 0 | 1 | 27 |
Row sums: `[30, 30, 30, 30, 30, 30]`

## 5. Classifier 2: `all-MiniLM-L6-v2` Embeddings + PyTorch MLP
* **Input text:** Lightly cleaned (`clean_text`), not stemmed; verified embedding matrix shape `(900, 384)`.
* **Architecture:** `Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 6)` outputting raw logits.
* **Loss & Optimizer:** `nn.CrossEntropyLoss()` on raw logits and integer class indices; `Adam(lr=0.001, weight_decay=0.0001)`; `120` epochs using the 5-step loop (`zero_grad`, forward, loss, `backward`, `step`).
* **Regularization:** Both **Dropout (0.3)** and **L2 Weight Decay (0.0001)** to limit neuron co-adaptation and weight growth given 384 embedding features on 720 training tickets.
* **Saved weights:** `models/ticket_mlp_v1.pt`
* **Evaluation mode:** `mlp.eval()` inside `with torch.no_grad():`.
* **Train Macro-F1:** `0.9889` | **Test Macro-F1:** `0.9889`

### Training Loss (Every 10 Epochs)
| Epoch | Training Loss |
| --- | --- |
| 10 | 1.6896 |
| 20 | 1.5155 |
| 30 | 1.2876 |
| 40 | 1.0260 |
| 50 | 0.7598 |
| 60 | 0.5477 |
| 70 | 0.3877 |
| 80 | 0.2886 |
| 90 | 0.2227 |
| 100 | 0.1789 |
| 110 | 0.1480 |
| 120 | 0.1229 |

Training loss drops steadily from `1.6896` (epoch 10) to `0.1229` (epoch 120), showing the network fits the 720 training tickets cleanly. Comparing train macro-F1 (`0.9889`) against test macro-F1 (`0.9889`, gap = `-0.0000`) indicates limited overfitting and solid generalization on unseen tickets.

### Per-Class Metrics (Test Set)
| Category | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| app_or_account | 1.0000 | 1.0000 | 1.0000 | 30 |
| food_quality | 1.0000 | 1.0000 | 1.0000 | 30 |
| late_delivery | 0.9667 | 0.9667 | 0.9667 | 30 |
| payment_failure | 1.0000 | 0.9667 | 0.9831 | 30 |
| refund_status | 0.9677 | 1.0000 | 0.9836 | 30 |
| wrong_or_missing_item | 1.0000 | 1.0000 | 1.0000 | 30 |
| **Macro Avg** | 0.9891 | 0.9889 | 0.9889 | 180 |

### 6 x 6 Confusion Matrix (Test Set)
| True \ Pred | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
| --- | --- | --- | --- | --- | --- | --- |
| app_or_account | 30 | 0 | 0 | 0 | 0 | 0 |
| food_quality | 0 | 30 | 0 | 0 | 0 | 0 |
| late_delivery | 0 | 0 | 29 | 0 | 1 | 0 |
| payment_failure | 0 | 0 | 1 | 29 | 0 | 0 |
| refund_status | 0 | 0 | 0 | 0 | 30 | 0 |
| wrong_or_missing_item | 0 | 0 | 0 | 0 | 0 | 30 |
Row sums: `[30, 30, 30, 30, 30, 30]`

## 6. Comparison, Error Analysis & Router Selection
| Metric / Category | TF-IDF + LogReg F1 | MiniLM + PyTorch MLP F1 |
| --- | --- | --- |
| app_or_account | 0.9355 | 1.0000 |
| food_quality | 1.0000 | 1.0000 |
| late_delivery | 0.9375 | 0.9667 |
| payment_failure | 0.9286 | 0.9831 |
| refund_status | 0.9492 | 0.9836 |
| wrong_or_missing_item | 0.9153 | 1.0000 |
| **Macro-F1** | 0.9443 | 0.9889 |

### Misclassified Test Tickets
*(Collected starting with `MiniLM + MLP`, then distinct errors from `TF-IDF + LogReg`; review and adjust wording if desired.)*

| Ticket ID | Classifier | Ticket Text | True | Predicted | Likely Cause |
| --- | --- | --- | --- | --- | --- |
| T0316 | MiniLM + MLP | the wallet payment did not go through yet money is gone, also the delivery partner is taking forever and the tracker is stuck https://help.example.com/t/5152 | payment_failure | late_delivery | A second distracting complaint appended after 'also'; noise tokens / all-caps formatting. |
| T0066 | MiniLM + MLP | ORDER DELAYED BY ALMOST AN HOUR, NOBODY IS UPDATING ME, ALSO REFUND STILL NOT CREDITED | late_delivery | refund_status | A second distracting complaint appended after 'also'; noise tokens / all-caps formatting. |
| T0273 | TF-IDF + LogReg | they packed the wrong item and forgot the extra side, also kyc verification is stuck and I cannot continue | wrong_or_missing_item | app_or_account | A second distracting complaint appended after 'also'. |
| T0478 | TF-IDF + LogReg | refund shows processed but I have not received it in my bank, also kyc verification is stuck and I cannot continue order #ORD002710 | refund_status | app_or_account | A second distracting complaint appended after 'also'; noise tokens / all-caps formatting. |
| T0370 | TF-IDF + LogReg | the wallet payment did not go through yet money is gone, also one item is missing from my bag, thanks | payment_failure | wrong_or_missing_item | A second distracting complaint appended after 'also'. |
| T0438 | TF-IDF + LogReg | payment failed twice and the amount was still deducted, also my account got locked after a password reset attempt, thanks | payment_failure | app_or_account | A second distracting complaint appended after 'also'; shared payment-page / app-checkout terminology. |

### Chosen Routing Classifier
* **Selected for Parts E & F:** **Classifier 2 (all-MiniLM-L6-v2 + PyTorch MLP)**
* **Rationale:** It achieved the higher test macro-F1 (0.9889 vs 0.9443) and captures semantic phrasing beyond exact stemmed keyword matches.
* **Limitation:** Selecting between the two routing classifiers using test-set macro-F1 is explicitly made on the test set (as specified in the brief), so the winning score may be slightly optimistic.
* **Smoke test:** `classify_ticket("my order has not arrived and it is late")` -> `("late_delivery", 0.8941)`.
