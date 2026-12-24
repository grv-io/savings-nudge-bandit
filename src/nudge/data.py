"""Step 2a: turn the raw Kaggle card transactions into clean "spending moments".

Raw data: Kaggle "kartik2112/fraud-detection" (fraudTrain.csv + fraudTest.csv),
a simulated (not real-people) card-transaction dataset: 999 customers, Jan 2019 - Dec 2020.

What this file does, in order:
  1. load both CSVs and stack them
  2. drop fraud rows (a thief's spending is not the customer's real behaviour)
  3. drop personal columns we don't need (names, street, card number -> a plain customer id)
  4. convert dollars to rupee-like amounts so the demo feels Indian
  5. compute the "situation" (context) the app sees at each purchase:
        what kind of purchase  x  how big  x  weekday or weekend
  6. save to data/processed/transactions.parquet

Run:  python -m nudge.data      (from the project root, with src on the path)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed" / "transactions.parquet"

# The dataset is in US dollars. We multiply by a purchasing-power style rate
# (about 22 rupees buy in India what 1 dollar buys in the US), NOT the market
# exchange rate (~85), so that a $5 coffee becomes a ~110 rupee chai-and-snack,
# which is what the purchase "feels like". Only used for display and rupee savings.
INR_PER_USD = 22.0

# 14 raw categories -> 5 groups a savings app would care about
CATEGORY_GROUP = {
    "food_dining": "food",
    "grocery_pos": "food",
    "grocery_net": "food",
    "shopping_pos": "shopping",
    "shopping_net": "shopping",
    "misc_pos": "shopping",
    "misc_net": "shopping",
    "gas_transport": "travel",
    "travel": "travel",
    "entertainment": "lifestyle",
    "personal_care": "lifestyle",
    "health_fitness": "lifestyle",
    "home": "home",
    "kids_pets": "home",
}
GROUPS = ["food", "shopping", "travel", "lifestyle", "home"]

# amount bands in rupees: small (< 400), medium (400 - 2000), big (> 2000)
AMOUNT_BANDS = ["small", "medium", "big"]
BAND_EDGES_INR = (400.0, 2000.0)

AGE_GROUPS = ["young", "middle", "senior"]  # < 30, 30-55, > 55

N_CONTEXTS = len(GROUPS) * len(AMOUNT_BANDS) * 2  # 5 x 3 x 2 = 30


def context_id(group_idx, band_idx, weekend) -> np.ndarray:
    """Give every (group, amount band, weekday/weekend) combination a number 0..29."""
    return np.asarray(group_idx) * 6 + np.asarray(band_idx) * 2 + np.asarray(weekend, dtype=int)


def describe_context(cid: int) -> str:
    """Human-readable name for a context number, e.g. 7 -> 'shopping / small / weekend'."""
    g, rest = divmod(int(cid), 6)
    b, w = divmod(rest, 2)
    return f"{GROUPS[g]} / {AMOUNT_BANDS[b]} / {'weekend' if w else 'weekday'}"


def amount_band(amt_inr: pd.Series) -> np.ndarray:
    return np.digitize(amt_inr.to_numpy(), BAND_EDGES_INR)  # 0 small, 1 medium, 2 big


def age_group(age: pd.Series) -> np.ndarray:
    return np.digitize(age.to_numpy(), (30, 55))  # 0 young, 1 middle, 2 senior


def build(raw_dir: Path = RAW_DIR, out: Path = PROCESSED) -> pd.DataFrame:
    cols = ["trans_date_trans_time", "cc_num", "category", "amt", "gender", "dob", "is_fraud"]
    raw = pd.concat(
        [pd.read_csv(raw_dir / f, usecols=cols) for f in ("fraudTrain.csv", "fraudTest.csv")],
        ignore_index=True,
    )

    df = raw[raw["is_fraud"] == 0].drop(columns="is_fraud").copy()

    # card number -> small anonymous id 0..998
    df["customer_id"] = df["cc_num"].astype("category").cat.codes.astype("int32")
    df = df.drop(columns="cc_num")

    df["ts"] = pd.to_datetime(df.pop("trans_date_trans_time"))
    dob = pd.to_datetime(df.pop("dob"))
    df["age"] = ((df["ts"] - dob).dt.days // 365).astype("int16")
    df["age_group"] = age_group(df["age"]).astype("int8")
    df["is_female"] = (df.pop("gender") == "F").astype("int8")

    df["amt_inr"] = (df.pop("amt") * INR_PER_USD).round(2)
    df["group"] = df["category"].map(CATEGORY_GROUP)
    df["group_idx"] = df["group"].map({g: i for i, g in enumerate(GROUPS)}).astype("int8")
    df["band_idx"] = amount_band(df["amt_inr"]).astype("int8")
    df["is_weekend"] = (df["ts"].dt.day_of_week >= 5).astype("int8")
    df["context"] = context_id(df["group_idx"], df["band_idx"], df["is_weekend"]).astype("int8")

    # each customer's purchases in time order: this is the stream the app "lives through"
    df = df.sort_values(["customer_id", "ts"]).reset_index(drop=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df


def load(path: Path = PROCESSED) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run `python -m nudge.data` first")
    return pd.read_parquet(path)


if __name__ == "__main__":
    d = build()
    print(f"saved {len(d):,} purchases from {d.customer_id.nunique()} customers -> {PROCESSED}")
    print("\npurchases per group:\n", d["group"].value_counts().to_string())
    print("\npurchases per amount band:\n", d["band_idx"].map(dict(enumerate(AMOUNT_BANDS))).value_counts().to_string())
    print("\nweekend share:", round(d["is_weekend"].mean(), 3))
    print("age groups:", d.groupby("customer_id")["age_group"].first().map(dict(enumerate(AGE_GROUPS))).value_counts().to_dict())
