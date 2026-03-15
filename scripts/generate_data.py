"""
Generate realistic mock data for a Retention Prediction project.

Output files:
- users.csv
- onboarding_events.csv
- dim_merchants.csv
- transactions_enriched.csv

Key target definition:
A user is retained if they make a 2nd SUCCESSFUL transaction within 30 days
strictly after their 1st successful transaction.

Design notes:
- User acquisition grows steadily month over month from Jan-2023 to Dec-2024
- Hidden retention probability is explicitly driven by:
    * acquisition_channel
    * onboarding friction
    * first transaction category
    * first transaction amount bucket
- Nov/Dec 2024 users are still observable by extending transaction generation
  into Jan-2025
"""

import os
from collections import defaultdict

import numpy as np
import pandas as pd


# =========================================================
# Config
# =========================================================
SEED = 345
N_USERS = 25_000

START_DATE = pd.Timestamp("2023-01-01")
END_DATE = pd.Timestamp("2024-12-31 23:59:59")
RETENTION_CUTOFF = pd.Timestamp("2024-12-01 23:59:59")  # guarantees 1..30-day retained tx stays within 2024

OUTPUT_DIR = r"D:\Python Projects\projects\ewallet-funnel-retention-analysis\data\processed"

CHANNELS = ["Organic", "Referral", "Paid Ads", "Affiliate"]
CHANNEL_WEIGHTS = np.array([0.28, 0.18, 0.42, 0.12])  # Paid Ads has higher volume

CATEGORIES = [
    "Bill Payment",
    "Mobile Topup",
    "E-commerce",
    "Gaming",
    "Transport",
    "Groceries",
]

# Exact targets derived from your "~" requirements
FUNNEL_TARGETS = {
    "kyc_started": 21_250,     # 85% of 25,000
    "kyc_completed": 18_750,   # 75%
    "bank_linked": 15_000,     # 60%
    "activated": 12_500,       # 50%
}
RETAINED_TARGET = 3_125         # 25% of activated


# =========================================================
# Utility helpers
# =========================================================
def choose_top_n(scores, eligible_mask, n):
    """
    Select exactly n users from the eligible population using the highest scores.
    This enforces exact cohort sizes while still preserving realistic correlations.
    """
    scores = np.asarray(scores)
    eligible_mask = np.asarray(eligible_mask)
    idx = np.flatnonzero(eligible_mask)
    if len(idx) < n:
        raise ValueError(f"Need {n} eligible rows but only found {len(idx)}.")
    return idx[np.argpartition(scores[idx], -n)[-n:]]


def build_signup_dates(n, rng):
    """
    Create realistic daily signup dates over 2023-01-01 to 2024-12-31
    with mild growth and seasonality.
    """
    calendar = pd.date_range(START_DATE.normalize(), END_DATE.normalize(), freq="D")
    t = np.linspace(0, 1, len(calendar))

    growth = 0.85 + 0.35 * t
    weekday_weight = np.where(calendar.weekday < 5, 1.05, 0.92)
    seasonality = np.where(np.isin(calendar.month, [3, 4, 5, 10, 11]), 1.15, 1.0)

    weights = growth * weekday_weight * seasonality
    probs = weights / weights.sum()

    chosen = rng.choice(calendar.values, size=n, p=probs)
    return pd.to_datetime(chosen)


def add_random_time_within_day(dates, rng):
    secs = rng.integers(0, 24 * 60 * 60, size=len(dates))
    return pd.to_datetime(dates) + pd.to_timedelta(secs, unit="s")


def assign_delay(base_ts, lo_min, hi_min, rng):
    """
    Assign a timestamp after base_ts while keeping it inside the dataset end boundary.
    """
    available_minutes = int((END_DATE - base_ts).total_seconds() // 60)
    if available_minutes <= 0:
        return pd.NaT

    hi_eff = min(hi_min, available_minutes)
    lo_eff = min(lo_min, hi_eff)

    delay = int(rng.integers(lo_eff, hi_eff + 1))
    return base_ts + pd.Timedelta(minutes=delay)


def draw_amount(category, rng):
    """
    Category-specific amount distributions.
    """
    params = {
        "Bill Payment": (3.2, 18.0),
        "Mobile Topup": (2.2, 7.0),
        "E-commerce": (2.7, 28.0),
        "Gaming": (2.3, 16.0),
        "Transport": (2.1, 6.5),
        "Groceries": (2.8, 20.0),
    }
    shape, scale = params[category]
    amt = rng.gamma(shape, scale)
    return round(float(np.clip(amt, 2, 500)), 2)


def failure_prob(channel, category):
    p = 0.10
    if channel == "Paid Ads":
        p += 0.05
    if category in {"Gaming", "E-commerce"}:
        p += 0.03
    return min(p, 0.22)


# =========================================================
# Reference dimensions
# =========================================================
def build_dim_merchants():
    merchant_names = {
        "Bill Payment": [
            "City Power", "Metro Water", "Home Internet", "FastFiber",
            "State Gas", "EduFees", "HealthInsure", "TaxEasy"
        ],
        "Mobile Topup": [
            "TopupHub", "MobileMax", "AirTimeNow", "QuickReload",
            "DataBoost", "PhoneCredit", "TelcoExpress", "TapTopup"
        ],
        "E-commerce": [
            "ShopSquare", "MegaMart Online", "DailyDeals", "CartWave",
            "BuyBasket", "ClickNShip", "UrbanCart", "FlashMarket"
        ],
        "Gaming": [
            "GameVault", "XP Store", "LootPass", "GG Arena",
            "SkinMarket", "PlayCoins", "QuestTopup", "BattleHub"
        ],
        "Transport": [
            "RideGo", "MetroTransit", "SwiftCab", "FuelFast",
            "TollLink", "ParkingPro", "BusEasy", "RailConnect"
        ],
        "Groceries": [
            "FreshBasket", "DailyMart", "GreenCart", "QuickGrocer",
            "FamilyFoods", "LocalHarvest", "EasySuper", "MarketOne"
        ],
    }

    rows = []
    merchant_id_map = defaultdict(list)
    counter = 1

    for category, names in merchant_names.items():
        for name in names:
            merchant_id = f"M{counter:04d}"
            rows.append(
                {
                    "merchant_id": merchant_id,
                    "merchant_name": name,
                    "merchant_category": category,
                }
            )
            merchant_id_map[category].append(merchant_id)
            counter += 1

    dim_merchants = pd.DataFrame(rows)
    return dim_merchants, merchant_id_map


# =========================================================
# Core generator
# =========================================================
def generate_fintech_mock_data(output_dir=OUTPUT_DIR, seed=SEED):
    rng = np.random.default_rng(seed)

    # -----------------------------
    # Merchant dimension
    # -----------------------------
    dim_merchants, merchant_id_map = build_dim_merchants()

    payment_method_probs = {
        "Bill Payment": (
            ["Bank Transfer", "Wallet Balance", "Debit Card", "QR Pay"],
            [0.46, 0.30, 0.18, 0.06],
        ),
        "Mobile Topup": (
            ["Wallet Balance", "Bank Transfer", "Debit Card", "QR Pay"],
            [0.44, 0.30, 0.12, 0.14],
        ),
        "E-commerce": (
            ["Debit Card", "Bank Transfer", "Wallet Balance", "QR Pay"],
            [0.36, 0.28, 0.18, 0.18],
        ),
        "Gaming": (
            ["Wallet Balance", "Debit Card", "QR Pay", "Bank Transfer"],
            [0.42, 0.24, 0.20, 0.14],
        ),
        "Transport": (
            ["QR Pay", "Wallet Balance", "Bank Transfer", "Debit Card"],
            [0.46, 0.26, 0.18, 0.10],
        ),
        "Groceries": (
            ["QR Pay", "Debit Card", "Wallet Balance", "Bank Transfer"],
            [0.38, 0.28, 0.22, 0.12],
        ),
    }

    transition_probs = {
        "Bill Payment": np.array([0.44, 0.20, 0.08, 0.04, 0.10, 0.14]),
        "Mobile Topup": np.array([0.22, 0.42, 0.08, 0.08, 0.08, 0.12]),
        "E-commerce": np.array([0.12, 0.10, 0.40, 0.12, 0.10, 0.16]),
        "Gaming": np.array([0.08, 0.10, 0.18, 0.42, 0.08, 0.14]),
        "Transport": np.array([0.14, 0.08, 0.10, 0.06, 0.46, 0.16]),
        "Groceries": np.array([0.16, 0.10, 0.16, 0.06, 0.10, 0.42]),
    }

    channel_category_probs = {
        "Organic":   np.array([0.24, 0.22, 0.18, 0.10, 0.10, 0.16]),
        "Referral":  np.array([0.28, 0.24, 0.14, 0.08, 0.10, 0.16]),
        "Paid Ads":  np.array([0.14, 0.14, 0.28, 0.18, 0.10, 0.16]),
        "Affiliate": np.array([0.18, 0.18, 0.22, 0.14, 0.10, 0.18]),
    }

    def draw_payment_method(category):
        methods, probs = payment_method_probs[category]
        return rng.choice(methods, p=probs)

    def pick_merchant(category):
        return rng.choice(merchant_id_map[category])

    def next_category(prev_category):
        return rng.choice(CATEGORIES, p=transition_probs[prev_category])

    # -----------------------------
    # Users table
    # -----------------------------
    signup_dates = build_signup_dates(N_USERS, rng)
    acquisition_channels = rng.choice(CHANNELS, size=N_USERS, p=CHANNEL_WEIGHTS)

    users = (
        pd.DataFrame(
            {
                "signup_date": signup_dates.normalize(),
                "acquisition_channel": acquisition_channels,
            }
        )
        .sort_values("signup_date")
        .reset_index(drop=True)
    )

    users.insert(0, "user_id", [f"U{i:06d}" for i in range(1, N_USERS + 1)])
    users["signup_completed_at"] = add_random_time_within_day(users["signup_date"], rng)

    # Latent quality:
    # Referral + Organic better, Paid Ads worse.
    channel_quality = users["acquisition_channel"].map(
        {"Referral": 0.90, "Organic": 0.55, "Affiliate": 0.10, "Paid Ads": -0.55}
    ).to_numpy()

    weekday_bonus = np.where(users["signup_date"].dt.weekday < 5, 0.08, -0.12)
    time_left_days = (END_DATE.normalize() - users["signup_date"]).dt.days.to_numpy()
    recency_bonus = np.clip(time_left_days / 365.0, 0, 2) * 0.15

    latent = rng.normal(0, 1, N_USERS) + channel_quality + weekday_bonus + recency_bonus

    # -----------------------------
    # Funnel step 1: KYC Started
    # -----------------------------
    eligible = (users["signup_completed_at"] <= END_DATE - pd.Timedelta(minutes=1)).to_numpy()
    start_score = (
        latent
        + np.where(users["acquisition_channel"].isin(["Referral", "Organic"]), 0.18, -0.05)
        + rng.normal(0, 0.7, N_USERS)
    )
    start_idx = choose_top_n(start_score, eligible, FUNNEL_TARGETS["kyc_started"])

    users["kyc_started"] = False
    users.loc[start_idx, "kyc_started"] = True
    users["kyc_started_at"] = pd.NaT

    for i in start_idx:
        lo = 5 if users.at[i, "acquisition_channel"] in ["Referral", "Organic"] else 15
        hi = 36 * 60 if users.at[i, "acquisition_channel"] != "Paid Ads" else 3 * 24 * 60
        users.at[i, "kyc_started_at"] = assign_delay(users.at[i, "signup_completed_at"], lo, hi, rng)

    # -----------------------------
    # Funnel step 2: KYC Completed
    # -----------------------------
    eligible = (
        users["kyc_started_at"].notna()
        & (users["kyc_started_at"] <= END_DATE - pd.Timedelta(minutes=1))
    ).to_numpy()

    complete_score = (
        latent
        + np.where(users["acquisition_channel"].isin(["Referral", "Organic"]), 0.22, -0.08)
        + rng.normal(0, 0.8, N_USERS)
    )
    complete_idx = choose_top_n(complete_score, eligible, FUNNEL_TARGETS["kyc_completed"])

    users["kyc_completed"] = False
    users.loc[complete_idx, "kyc_completed"] = True
    users["kyc_completed_at"] = pd.NaT

    for i in complete_idx:
        hi = 4 * 24 * 60 if users.at[i, "acquisition_channel"] != "Paid Ads" else 6 * 24 * 60
        users.at[i, "kyc_completed_at"] = assign_delay(users.at[i, "kyc_started_at"], 10, hi, rng)

    # -----------------------------
    # Funnel step 3: Bank Linked
    # -----------------------------
    eligible = (
        users["kyc_completed_at"].notna()
        & (users["kyc_completed_at"] <= END_DATE - pd.Timedelta(minutes=1))
    ).to_numpy()

    bank_score = (
        latent
        + np.where(users["acquisition_channel"].isin(["Referral", "Organic"]), 0.28, -0.12)
        + rng.normal(0, 0.85, N_USERS)
    )
    bank_idx = choose_top_n(bank_score, eligible, FUNNEL_TARGETS["bank_linked"])

    users["bank_linked"] = False
    users.loc[bank_idx, "bank_linked"] = True
    users["bank_linked_at"] = pd.NaT

    for i in bank_idx:
        hi = 3 * 24 * 60 if users.at[i, "acquisition_channel"] != "Paid Ads" else 5 * 24 * 60
        users.at[i, "bank_linked_at"] = assign_delay(users.at[i, "kyc_completed_at"], 10, hi, rng)

    # -----------------------------
    # Planned category for activation scoring
    # -----------------------------
    planned_first_category = pd.Series([None] * N_USERS, dtype="object")
    for i in np.flatnonzero(users["bank_linked"].to_numpy()):
        planned_first_category.iloc[i] = rng.choice(
            CATEGORIES,
            p=channel_category_probs[users.at[i, "acquisition_channel"]],
        )

    # -----------------------------
    # Funnel step 4: Activated = First Transaction
    # -----------------------------
    eligible = (
        users["bank_linked_at"].notna()
        & (users["bank_linked_at"] <= END_DATE - pd.Timedelta(minutes=1))
    ).to_numpy()

    activation_score = (
        latent
        + np.where(users["acquisition_channel"].isin(["Referral", "Organic"]), 0.45, 0.0)
        + np.where(users["acquisition_channel"].eq("Paid Ads"), -0.45, 0.0)
        + np.where(planned_first_category.isin(["Bill Payment", "Mobile Topup"]), 0.25, -0.05)
        + rng.normal(0, 0.9, N_USERS)
    )
    activated_idx = choose_top_n(activation_score, eligible, FUNNEL_TARGETS["activated"])

    users["activated"] = False
    users.loc[activated_idx, "activated"] = True
    users["fast_activation"] = False
    users["first_transaction_at"] = pd.NaT

    activated_positions = np.flatnonzero(users["activated"].to_numpy())
    available_minutes = (
        (END_DATE - users.loc[activated_positions, "bank_linked_at"]).dt.total_seconds() // 60
    ).astype(int).to_numpy()

    must_be_fast = available_minutes < 24 * 60

    # Fast onboarding is more common for Referral / Organic
    fast_score = (
        latent[activated_positions]
        + np.where(
            users.loc[activated_positions, "acquisition_channel"].isin(["Referral", "Organic"]),
            0.7,
            -0.2,
        )
        + rng.normal(0, 0.8, len(activated_positions))
    )

    desired_fast = int(round(len(activated_positions) * 0.38))
    fast_flags = np.zeros(len(activated_positions), dtype=bool)
    fast_flags[must_be_fast] = True

    remaining = max(desired_fast - fast_flags.sum(), 0)
    candidate_local = np.flatnonzero(~fast_flags & (available_minutes >= 24 * 60))
    if remaining > 0 and len(candidate_local) > 0:
        remaining = min(remaining, len(candidate_local))
        chosen_local = candidate_local[np.argpartition(fast_score[candidate_local], -remaining)[-remaining:]]
        fast_flags[chosen_local] = True

    users.loc[activated_positions, "fast_activation"] = fast_flags

    for local_pos, i in enumerate(activated_positions):
        if fast_flags[local_pos]:
            users.at[i, "first_transaction_at"] = assign_delay(
                users.at[i, "bank_linked_at"], 5, 23 * 60, rng
            )
        else:
            users.at[i, "first_transaction_at"] = assign_delay(
                users.at[i, "bank_linked_at"], 24 * 60, 45 * 24 * 60, rng
            )

    # -----------------------------
    # Actual first product category
    # Fast users are more likely to use Bill Payment / Mobile Topup.
    # -----------------------------
    first_product_category = pd.Series([None] * N_USERS, dtype="object")

    for i in activated_positions:
        probs = channel_category_probs[users.at[i, "acquisition_channel"]].copy()

        if users.at[i, "fast_activation"]:
            probs = probs + np.array([0.06, 0.06, -0.03, -0.03, -0.03, -0.03])
            probs = np.clip(probs, 0.01, None)
            probs = probs / probs.sum()

        first_product_category.iloc[i] = rng.choice(CATEGORIES, p=probs)

    # -----------------------------
    # Retained users
    # Strict definition: a 2nd successful tx in 1..30 days after first tx.
    # We choose exactly 3,125 retained users.
    # -----------------------------
    eligible = (
        users["first_transaction_at"].notna()
        & (users["first_transaction_at"] <= RETENTION_CUTOFF)
    ).to_numpy()

    retention_score = (
        latent
        + np.where(users["acquisition_channel"].eq("Referral"), 0.75, 0.0)
        + np.where(users["acquisition_channel"].eq("Organic"), 0.45, 0.0)
        + np.where(users["acquisition_channel"].eq("Paid Ads"), -0.65, 0.0)
        + np.where(first_product_category.eq("Bill Payment"), 0.95, 0.0)
        + np.where(first_product_category.eq("Mobile Topup"), 0.85, 0.0)
        + np.where(first_product_category.eq("Gaming"), -0.25, 0.0)
        + np.where(first_product_category.eq("E-commerce"), -0.10, 0.0)
        + np.where(users["fast_activation"], 1.15, -0.10)
        + rng.normal(0, 0.9, N_USERS)
    )

    retained_idx = choose_top_n(retention_score, eligible, RETAINED_TARGET)

    users["retained"] = False
    users.loc[retained_idx, "retained"] = True

    # -----------------------------
    # onboarding_events output
    # -----------------------------
    onboarding_events = pd.DataFrame(
        {
            "user_id": users["user_id"],
            "signup_completed_at": users["signup_completed_at"],
            "kyc_started_at": users["kyc_started_at"].where(users["kyc_started"], pd.NaT),
            "kyc_completed_at": users["kyc_completed_at"].where(users["kyc_completed"], pd.NaT),
            "bank_linked_at": users["bank_linked_at"].where(users["bank_linked"], pd.NaT),
            "first_transaction_at": users["first_transaction_at"].where(users["activated"], pd.NaT),
        }
    )

    # Strict NaT cascade for incomplete funnel steps
    onboarding_events.loc[
        onboarding_events["kyc_started_at"].isna(),
        ["kyc_completed_at", "bank_linked_at", "first_transaction_at"],
    ] = pd.NaT

    onboarding_events.loc[
        onboarding_events["kyc_completed_at"].isna(),
        ["bank_linked_at", "first_transaction_at"],
    ] = pd.NaT

    onboarding_events.loc[
        onboarding_events["bank_linked_at"].isna(),
        ["first_transaction_at"],
    ] = pd.NaT

    # -----------------------------
    # transactions_enriched output
    # -----------------------------
    transaction_rows = []
    tx_counter = 1

    for i in activated_positions:
        user_id = users.at[i, "user_id"]
        channel = users.at[i, "acquisition_channel"]
        first_tx = users.at[i, "first_transaction_at"]
        first_cat = first_product_category.iloc[i]

        # First successful transaction
        transaction_rows.append(
            {
                "transaction_id": f"T{tx_counter:08d}",
                "user_id": user_id,
                "transaction_date": first_tx,
                "amount": draw_amount(first_cat, rng),
                "transaction_status": "Successful",
                "product_category": first_cat,
                "payment_method": draw_payment_method(first_cat),
                "merchant_id": pick_merchant(first_cat),
            }
        )
        tx_counter += 1

        max_extra_days = int((END_DATE.normalize() - first_tx.normalize()).days)

        if users.at[i, "retained"]:
            # Mandatory successful retained transaction within 1..30 days
            retained_offset = int(rng.integers(1, min(30, max_extra_days) + 1))
            second_cat = next_category(first_cat)
            second_tx_date = first_tx + pd.Timedelta(days=retained_offset)

            transaction_rows.append(
                {
                    "transaction_id": f"T{tx_counter:08d}",
                    "user_id": user_id,
                    "transaction_date": second_tx_date,
                    "amount": draw_amount(second_cat, rng),
                    "transaction_status": "Successful",
                    "product_category": second_cat,
                    "payment_method": draw_payment_method(second_cat),
                    "merchant_id": pick_merchant(second_cat),
                }
            )
            tx_counter += 1

            # Additional transactions only after day 31 to keep logic clean
            extra_n = int(np.clip(rng.poisson(1.6), 0, 5))
            for _ in range(extra_n):
                if max_extra_days <= 31:
                    break

                offset = int(rng.integers(31, max_extra_days + 1))
                cat = next_category(second_cat)
                tx_dt = first_tx + pd.Timedelta(days=offset, hours=int(rng.integers(0, 24)))
                if tx_dt > END_DATE:
                    tx_dt = END_DATE

                transaction_rows.append(
                    {
                        "transaction_id": f"T{tx_counter:08d}",
                        "user_id": user_id,
                        "transaction_date": tx_dt,
                        "amount": draw_amount(cat, rng),
                        "transaction_status": "Failed" if rng.random() < failure_prob(channel, cat) else "Successful",
                        "product_category": cat,
                        "payment_method": draw_payment_method(cat),
                        "merchant_id": pick_merchant(cat),
                    }
                )
                tx_counter += 1

        else:
            # Churned users: either only one tx, or all extra txs strictly after day 30
            if max_extra_days > 30:
                extra_n = rng.choice([0, 1, 2, 3], p=[0.66, 0.22, 0.09, 0.03])

                for _ in range(int(extra_n)):
                    offset = int(rng.integers(31, max_extra_days + 1))
                    cat = next_category(first_cat)
                    tx_dt = first_tx + pd.Timedelta(days=offset, hours=int(rng.integers(0, 24)))
                    if tx_dt > END_DATE:
                        tx_dt = END_DATE

                    transaction_rows.append(
                        {
                            "transaction_id": f"T{tx_counter:08d}",
                            "user_id": user_id,
                            "transaction_date": tx_dt,
                            "amount": draw_amount(cat, rng),
                            "transaction_status": "Failed" if rng.random() < failure_prob(channel, cat) else "Successful",
                            "product_category": cat,
                            "payment_method": draw_payment_method(cat),
                            "merchant_id": pick_merchant(cat),
                        }
                    )
                    tx_counter += 1

    transactions_enriched = (
        pd.DataFrame(transaction_rows)
        .sort_values(["transaction_date", "transaction_id"])
        .reset_index(drop=True)
    )

    # Guarantee the dataset reaches Dec 31, 2024
    if transactions_enriched["transaction_date"].max().normalize() < END_DATE.normalize():
        candidate = users.loc[
            users["activated"] & (users["first_transaction_at"] <= END_DATE - pd.Timedelta(days=31))
        ].iloc[0]
        extra_cat = next_category(first_product_category.iloc[candidate.name])

        transactions_enriched.loc[len(transactions_enriched)] = {
            "transaction_id": f"T{tx_counter:08d}",
            "user_id": candidate["user_id"],
            "transaction_date": pd.Timestamp("2024-12-31 12:00:00"),
            "amount": draw_amount(extra_cat, rng),
            "transaction_status": "Successful",
            "product_category": extra_cat,
            "payment_method": draw_payment_method(extra_cat),
            "merchant_id": pick_merchant(extra_cat),
        }

        transactions_enriched = (
            transactions_enriched
            .sort_values(["transaction_date", "transaction_id"])
            .reset_index(drop=True)
        )

    # -----------------------------
    # Final exported users table
    # -----------------------------
    users_csv = users[["user_id", "signup_date", "acquisition_channel"]].copy()

    # -----------------------------
    # Validation checks
    # -----------------------------
    assert len(users_csv) == 25_000
    assert users_csv["user_id"].nunique() == 25_000

    assert onboarding_events["kyc_started_at"].notna().sum() == FUNNEL_TARGETS["kyc_started"]
    assert onboarding_events["kyc_completed_at"].notna().sum() == FUNNEL_TARGETS["kyc_completed"]
    assert onboarding_events["bank_linked_at"].notna().sum() == FUNNEL_TARGETS["bank_linked"]
    assert onboarding_events["first_transaction_at"].notna().sum() == FUNNEL_TARGETS["activated"]

    # NaT cascade validation
    assert onboarding_events.loc[
        onboarding_events["kyc_started_at"].isna(),
        ["kyc_completed_at", "bank_linked_at", "first_transaction_at"],
    ].isna().all().all()

    assert onboarding_events.loc[
        onboarding_events["kyc_completed_at"].isna(),
        ["bank_linked_at", "first_transaction_at"],
    ].isna().all().all()

    assert onboarding_events.loc[
        onboarding_events["bank_linked_at"].isna(),
        ["first_transaction_at"],
    ].isna().all().all()

    # First transaction in onboarding_events must match first tx row and be successful
    first_tx_rows = (
        transactions_enriched
        .groupby("user_id", as_index=False)
        .first()[["user_id", "transaction_date", "transaction_status"]]
    )

    first_tx_check = onboarding_events[["user_id", "first_transaction_at"]].dropna().merge(
        first_tx_rows,
        on="user_id",
        how="left",
    )

    assert (first_tx_check["first_transaction_at"].values == first_tx_check["transaction_date"].values).all()
    assert (first_tx_check["transaction_status"] == "Successful").all()

    # Retained users from transactions must be exactly 3,125
    successful = transactions_enriched.loc[
        transactions_enriched["transaction_status"] == "Successful",
        ["user_id", "transaction_date"],
    ].copy()

    first_success = (
        successful.groupby("user_id", as_index=False)["transaction_date"]
        .min()
        .rename(columns={"transaction_date": "first_success_at"})
    )

    successful_with_first = successful.merge(first_success, on="user_id", how="left")
    delta_days = (
        successful_with_first["transaction_date"] - successful_with_first["first_success_at"]
    ).dt.total_seconds() / (24 * 3600)

    retained_actual = successful_with_first.loc[
        (delta_days >= 1) & (delta_days <= 30),
        "user_id",
    ].nunique()

    assert retained_actual == RETAINED_TARGET

    # Churned users must not have extra txs in day 1..30 after first tx
    retained_users = set(users.loc[users["retained"], "user_id"])
    non_retained_tx = transactions_enriched.loc[
        ~transactions_enriched["user_id"].isin(retained_users)
    ].merge(
        onboarding_events[["user_id", "first_transaction_at"]].dropna(),
        on="user_id",
        how="left",
    )

    delta_non_retained = (
        non_retained_tx["transaction_date"] - non_retained_tx["first_transaction_at"]
    ).dt.total_seconds() / (24 * 3600)

    violations = non_retained_tx.loc[
        (delta_non_retained > 0) & (delta_non_retained <= 30)
    ]
    assert violations.empty

    assert transactions_enriched["transaction_date"].max().normalize() == END_DATE.normalize()

    # -----------------------------
    # Save CSVs
    # -----------------------------
    os.makedirs(output_dir, exist_ok=True)

    users_csv.to_csv(os.path.join(output_dir, "users.csv"), index=False)
    onboarding_events.to_csv(os.path.join(output_dir, "onboarding_events.csv"), index=False)
    dim_merchants.to_csv(os.path.join(output_dir, "dim_merchants.csv"), index=False)
    transactions_enriched.to_csv(os.path.join(output_dir, "transactions_enriched.csv"), index=False)

    # -----------------------------
    # Summary prints
    # -----------------------------
    activated_mask = users["activated"]

    print("\n=== Files saved ===")
    print(os.path.abspath(os.path.join(output_dir, "users.csv")))
    print(os.path.abspath(os.path.join(output_dir, "onboarding_events.csv")))
    print(os.path.abspath(os.path.join(output_dir, "dim_merchants.csv")))
    print(os.path.abspath(os.path.join(output_dir, "transactions_enriched.csv")))

    print("\n=== Funnel counts ===")
    print(f"Signups         : {len(users_csv):,}")
    print(f"KYC Started     : {onboarding_events['kyc_started_at'].notna().sum():,}")
    print(f"KYC Completed   : {onboarding_events['kyc_completed_at'].notna().sum():,}")
    print(f"Bank Linked     : {onboarding_events['bank_linked_at'].notna().sum():,}")
    print(f"Activated       : {onboarding_events['first_transaction_at'].notna().sum():,}")
    print(f"Retained        : {retained_actual:,}")

    print("\n=== Activated retention by acquisition channel ===")
    print(
        users.loc[activated_mask]
        .groupby("acquisition_channel")["retained"]
        .mean()
        .sort_values(ascending=False)
        .round(3)
    )

    print("\n=== Activated retention by first product category ===")
    print(
        pd.crosstab(
            first_product_category[activated_mask],
            users.loc[activated_mask, "retained"],
            normalize="index",
        ).round(3)
    )

    return users_csv, onboarding_events, dim_merchants, transactions_enriched


if __name__ == "__main__":
    generate_fintech_mock_data(output_dir=OUTPUT_DIR, seed=SEED)