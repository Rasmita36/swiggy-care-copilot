import os
import numpy as np
import pandas as pd

DISTANCE_BINS = [0.0, 2.0, 5.0, 8.0, 15.0]
DISTANCE_LABELS = ["0-2km", "2-5km", "5-8km", "8-15km"]
MEMBERSHIP_MAP = {"Basic": 0, "Silver": 1, "Gold": 2}
NOMINAL_COLS = ["city_tier", "cuisine_category", "payment_mode", "weather"]

SEED = 2604
N_ORD = 4000

CATS = {
    "late_delivery": [
        "my order is very late, it was supposed to arrive {m} minutes ago",
        "food still has not reached me after waiting so long",
        "the delivery partner is taking forever and the tracker is stuck",
        "order delayed by almost an hour, nobody is updating me",
        "I have been waiting since {m} minutes beyond the promised time",
        "delivery time showed 30 minutes but it has already been much longer",
        "rider keeps circling and my order has not arrived yet",
        "why is my dinner so delayed, the eta keeps increasing",
    ],
    "wrong_or_missing_item": [
        "one item is missing from my bag, I ordered {i} but it was not there",
        "you sent the wrong dish, I asked for {i} and received something else",
        "my {i} was not in the package at all",
        "received a different order, half of the items are not mine",
        "the {i} I paid for is missing in the delivery",
        "they packed the wrong item and forgot the extra side",
        "incomplete order delivered, the {i} is absent",
        "got paneer instead of chicken, wrong item delivered",
    ],
    "payment_failure": [
        "money got debited from my account but the order was not confirmed",
        "payment failed twice and the amount was still deducted",
        "upi transaction stuck, the order shows unpaid but my bank charged me",
        "card was charged and the app says payment pending",
        "double payment taken for a single order",
        "transaction declined error but balance reduced",
        "the wallet payment did not go through yet money is gone",
        "paid {a} rupees online and no order was placed",
    ],
    "refund_status": [
        "where is my refund, it has been {d} days since the cancellation",
        "I was promised a refund but nothing has come back to my account",
        "refund still not credited, please check the status",
        "cancelled my order last week and the money has not returned",
        "how many more days will the refund take to reflect",
        "waiting for my money back from a cancelled order",
        "refund shows processed but I have not received it in my bank",
        "please share the refund reference, amount not received",
    ],
    "food_quality": [
        "the food was cold and tasted stale when it arrived",
        "found a hair in my {i}, this is unhygienic",
        "the {i} was spilled everywhere and the packing was leaking",
        "food quality was terrible, soggy and undercooked",
        "the biryani smelled bad and the rice was not fresh",
        "portion size was tiny and the taste was awful",
        "the {i} was burnt and inedible",
        "quality is bad, vegetables were rotten in the curry",
    ],
    "app_or_account": [
        "the app crashes every time I open the cart",
        "cannot log in, the otp never arrives on my phone",
        "I want to change my registered mobile number",
        "the app keeps freezing on the payment page",
        "my account got locked after a password reset attempt",
        "kyc verification is stuck and I cannot continue",
        "the promo code field does not load and the screen goes blank",
        "unable to update my delivery address in the application",
    ],
}

ITEMS = [
    "raita",
    "butter naan",
    "veg biryani",
    "masala dosa",
    "gulab jamun",
    "fried rice",
    "paneer tikka",
    "cold coffee",
]
NOISE = [
    "thanks",
    "please help",
    "this is urgent",
    "very disappointed",
    "need a quick solution",
    "kindly resolve",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    feat = df.copy()
    dt = pd.to_datetime(feat["order_date"])

    # Date-time features
    feat["order_month"] = dt.dt.month
    feat["order_dayofweek"] = dt.dt.dayofweek
    feat["is_weekend"] = (feat["order_dayofweek"] >= 5).astype(int)

    # Derived features
    feat["delay_min"] = feat["actual_delivery_min"] - feat["promised_eta_min"]
    feat["delay_ratio"] = feat["delay_min"] / feat["promised_eta_min"]
    feat["value_per_item"] = feat["order_value_inr"] / feat["items_count"]

    # Binned distance_band
    feat["distance_band"] = pd.cut(
        feat["delivery_distance_km"],
        bins=DISTANCE_BINS,
        labels=DISTANCE_LABELS,
        include_lowest=True,
    )
    assert feat["distance_band"].isna().sum() == 0, "Missing values in distance_band"

    # Ordinal encoding: Basic < Silver < Gold
    feat["membership_level_code"] = feat["membership_level"].map(MEMBERSHIP_MAP)
    assert feat["membership_level_code"].isna().sum() == 0, "Unmapped membership level"

    # One-hot encoding for nominal columns (no scaling here)
    feat = pd.get_dummies(feat, columns=NOMINAL_COLS, dtype=int)

    return feat


def build_tickets_modified(seed: int = SEED) -> pd.DataFrame:
    """Generate the 900-row synthetic tickets dataset (150 per category)."""
    rng = np.random.default_rng(seed)
    cat_names = list(CATS)
    rows = []
    tid = 1

    for c in cat_names:
        for _ in range(150):
            t = CATS[c][rng.integers(len(CATS[c]))].format(
                m=int(rng.integers(20, 90)),
                i=ITEMS[rng.integers(len(ITEMS))],
                a=int(rng.integers(150, 900)),
                d=int(rng.integers(3, 12)),
            )
            if rng.random() < 0.25:
                # cross-category distractor clause
                oc = cat_names[rng.integers(len(cat_names))]
                if oc != c:
                    t += ", also " + CATS[oc][rng.integers(len(CATS[oc]))].split(",")[0].format(
                        m=30, i="item", a=300, d=5
                    )
            if rng.random() < 0.5:
                t += ", " + NOISE[rng.integers(len(NOISE))]
            r = rng.random()
            if r < 0.10:
                t = t.upper()
            elif r < 0.22:
                t = t.capitalize() + "!!!"
            if rng.random() < 0.10:
                t += " order #ORD%06d" % int(rng.integers(1, N_ORD + 1))
            if rng.random() < 0.05:
                t += " https://help.example.com/t/%d" % int(rng.integers(1000, 9999))
            if rng.random() < 0.05:
                t += " @support #worstservice"
            rows.append((f"T{tid:04d}", f"ORD{int(rng.integers(1, N_ORD + 1)):06d}", t, c))
            tid += 1

    tk = pd.DataFrame(rows, columns=["ticket_id", "order_id", "ticket_text", "category"])
    tk = tk.sample(frac=1, random_state=seed).reset_index(drop=True)
    assert len(tk) == 900, f"Expected 900 tickets, got {len(tk)}"
    return tk


if __name__ == "__main__":
    os.makedirs("data/processed", exist_ok=True)

    clean = pd.read_csv("data/processed/orders_clean.csv")
    features = build_features(clean)
    features.to_csv("data/processed/orders_features.csv", index=False)
    print("Saved data/processed/orders_features.csv:", features.shape)

    tickets_mod = build_tickets_modified()
    tickets_mod.to_csv("data/processed/tickets_modified.csv", index=False)
    print("Saved data/processed/tickets_modified.csv:", tickets_mod.shape)
    print("Ticket counts:", tickets_mod["category"].value_counts().sort_index().to_dict())