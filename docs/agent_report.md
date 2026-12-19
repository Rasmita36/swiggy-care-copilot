# Care Agent with Tools and Memory Report (Part E)

## 1. Explicit Tool-Routing Rule Table (`src/agent.py`)
`run_agent(message, session)` executes **Perceive → Reason → Act → Observe** in order and logs every step as `{thought, action, action_input, observation}`.

| Priority | Condition | Tools Called | Output Tag / Behaviour |
| --- | --- | --- | --- |
| 1 | Empty or whitespace-only message | None | Polite refusal; no tool called |
| 2 | Malformed order ID (matches ORD+digits but not ^ORD\d{6}$) | None | Polite refusal; no tool called |
| 3 | Question about an earlier turn ('what did I ask earlier', etc.) | None (vector memory recall) | First Context chunk tagged [MEMORY] |
| 4 | Question about saved customer facts ('my name', 'which order', 'remind me') | None (key_facts .get() lookup) | First Context chunk tagged [MEMORY] |
| 5 | Pure greeting / self-introduction (no question, no order ID) | None (key_facts updated) | Polite welcome tagged [MEMORY] |
| 6 | Valid order ID in message OR remembered order ID with lateness/compensation query (any ticket class) | get_order_details -> if found: check_delay_compensation, predict_refund_risk | Not found: stop after get_order_details & refuse; Found: answer via mock_llm [P01] |
| 7 | All other messages (policy / care questions routed by classify_ticket) | search_policy | Grounded answer via mock_llm [PXX] if top score >= MIN_SCORE else refusal |

## 2. Validation & Refusal Behaviour
| Case | Input | Tools Called | Agent Answer |
| --- | --- | --- | --- |
| Malformed order ID | 'Where is ORD00026?' | None | Sorry, 'ORD00026' is not a valid order ID. Order IDs must start with 'ORD' followed by exactly six digits (for example, ORD000266). |
| Empty / whitespace message | '   ' | None | I didn't receive a message. Please share your order ID or care question so I can help. |
| Unknown valid order ID | 'ORD999999 never reached me' | get_order_details | Sorry, I could not find order ORD999999 in our records. Please double-check your order ID and try again. |

## 3. Scripted 12-Turn Conversation Transcript
Context-window guard: `MAX_CONTEXT_TOKENS = 150` (whitespace-separated words). Older turns are trimmed from `history_for_prompt()` once the buffer exceeds 150 words while remaining intact in `key_facts` and `vector_memory`.

| Turn | User Text | Tools Called | Memory Source | Buffer Tokens | Older Dropped? | Recalled Turns | Agent Answer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Hi, I am Aarav from Pune. | None | key_facts | 7 | No | None | Hello Aarav! Noted that you are from Pune. How can I assist you with your Swiggy order or care policy question today? [MEMORY] |
| 2 | My order ORD000266 was very late. | get_order_details, check_delay_compensation, predict_refund_risk | none | 38 | No | T1 (0.152) | Order ORD000266 had a delay of 19 minutes (promised 38 min, actual 57 min), which is under 30 minutes, so compensation is INR 0 (refund risk probability: 0.06). [P01] |
| 3 | Will I get any compensation for it? | get_order_details, check_delay_compensation, predict_refund_risk | key_facts | 76 | No | T2 (0.113); T1 (0.045) | Order ORD000266 had a delay of 19 minutes (promised 38 min, actual 57 min), which is under 30 minutes, so compensation is INR 0 (refund risk probability: 0.06). [P01] |
| 4 | Also what is the refund timeline for UPI? | search_policy | none | 115 | No | T2 (0.271); T3 (0.218) | Refund Timelines Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] |
| 5 | Can I use two promo codes next time? | search_policy | none | 141 | Yes | T2 (0.240); T3 (0.153) | Promo Codes and Discounts Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] |
| 6 | How do I change my registered mobile number? | search_policy | none | 145 | Yes | T5 (0.220); T2 (0.135) | Account and Mobile Number Changes The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] |
| 7 | Do Gold members get free delivery? | search_policy | none | 145 | Yes | T2 (0.192); T3 (0.188) | Gold Membership Benefits Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] |
| 8 | The app freezes on the cart page. | search_policy | none | 141 | Yes | T2 (0.188); T7 (0.130) | App Problems For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] |
| 9 | What is the cancellation fee after the restaurant accepts? | search_policy | none | 147 | Yes | T4 (0.324); T7 (0.306) | Order Cancellation An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | search_policy | none | 148 | Yes | T7 (0.420); T9 (0.230) | Cash on Delivery Rules Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] |
| 11 | Remind me which order I complained about and what is my name? | None | key_facts | 116 | Yes | T2 (0.492); T3 (0.188) | Your name is Aarav (city: Pune) and the order you complained about is ORD000266. [MEMORY] |
| 12 | What did I ask earlier about changing my number? | None | vector_memory | 142 | Yes | T6 (0.555); T11 (0.306) | From conversation vector memory, in turn 6 (similarity 0.5552) you asked: "How do I change my registered mobile number?" [MEMORY] |

### Memory Verification Summary
* **Turn 3 (`Will I get any compensation for it?`):** Supplied by **`key_facts`** (`last_order_id = ORD000266`), returning delay `19` minutes and `INR 0` under `P01` based on the active order record.
* **Turn 11 (`Remind me which order I complained about and what is my name?`):** Older turns were already dropped from the 150-token buffer view (`Older Dropped? = Yes`); supplied by **`key_facts`**, returning `Aarav` and `ORD000266` tagged `[MEMORY]`.
* **Turn 12 (`What did I ask earlier about changing my number?`):** Supplied by **`vector_memory`** (`recall`), retrieving **Turn 6** (`"How do I change my registered mobile number?"`) with cosine similarity **`0.5552`**, tagged `[MEMORY]`.

## 4. Eight Single-Message Scenarios (Fresh Session Each)
| # | Message | Tools Called | Delay / Compensation | Expected | Matches? | Answer (preview) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation, predict_refund_risk | delay 19, INR 0 (P01) | promised 38, actual 57, delay 19, INR 0, policy P01 | Yes | Order ORD000266 had a delay of 19 minutes (promised 38 min, actual 57 min), which is ... |
| 2 | Order ORD000047 arrived late | get_order_details, check_delay_compensation, predict_refund_risk | delay 9, INR 0 (P01) | promised 33, actual 42, delay 9, INR 0, policy P01 | Yes | Order ORD000047 had a delay of 9 minutes (promised 33 min, actual 42 min), which is u... |
| 3 | ORD000009 reached after a long wait | get_order_details, check_delay_compensation, predict_refund_risk | delay 10, INR 0 (P01) | promised 45, actual 55, delay 10, INR 0, policy P01 | Yes | Order ORD000009 had a delay of 10 minutes (promised 45 min, actual 55 min), which is ... |
| 4 | ORD000001 was a bit late | get_order_details, check_delay_compensation, predict_refund_risk | delay 10, INR 0 (P01) | promised 38, actual 48, delay 10, INR 0, policy P01 | Yes | Order ORD000001 had a delay of 10 minutes (promised 38 min, actual 48 min), which is ... |
| 5 | ORD000002 was fine, just checking the status | get_order_details, check_delay_compensation, predict_refund_risk | delay 11, INR 0 (P01) | promised 39, actual 50, delay 11, INR 0, policy P01 | Yes | Order ORD000002 had a delay of 11 minutes (promised 39 min, actual 50 min), which is ... |
| 6 | ORD999999 never reached me | get_order_details | N/A | order not found: only get_order_details called, polite refusal | Yes | Sorry, I could not find order ORD999999 in our records. Please double-check your orde... |
| 7 | Where is ORD00026? | None | N/A | malformed ID rejected, no tool called at all | Yes | Sorry, 'ORD00026' is not a valid order ID. Order IDs must start with 'ORD' followed b... |
| 8 | How long does a card refund take? | search_policy | N/A | no order ID, search_policy used, policy P02 cited | Yes | Refund Timelines Approved refunds go back to the original payment method. Wallet refu... |

## 5. Single Agent vs. Several Agents
A single agent is the right fit here because this care workflow has only four lightweight, local tools, deterministic routing rules, and a single shared conversation memory.
Keeping all orchestration in one loop avoids inter-agent latency, keeps Thought–Action–Observation traces unified for auditing, and simplifies testing on a single laptop CPU.
I would split this into multiple agents once tool counts grow large, live external APIs introduce independent failure modes, or strict permission boundaries require isolating write actions (like issuing real refunds) from read-only policy lookup.
In a multi-agent design, a **Triage & Router Agent** would classify incoming tickets, extract entities, and hand off `(intent, order_id, user_facts)` to specialized workers.
An **Order & Refund Ops Agent** would query live order status, calculate P01 compensation, and run the refund-risk model, passing `(order_facts, eligibility, risk_flag)` forward.
A **Policy RAG Agent** would retrieve verified handbook sections and citations, while an **Escalation / Review Agent** would receive high-risk orders or unresolved 48-hour tickets (`P12`) for human handoff.
