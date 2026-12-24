"""Step 2b: simulated people who say YES or NO to nudges.

No public dataset records "person was shown a savings nudge and accepted it", so we
invent people with HIDDEN preferences. The bandit never sees these numbers; it only
sees yes/no answers. Because WE know the hidden truth, we can measure exactly how
fast each strategy discovers it (that measurement is called regret).

How a person's chance of saying yes is decided (a "logit" score, turned into a
probability with the sigmoid function 1 / (1 + e^-score)):

    score = base appeal of the nudge
          + effect of the purchase type      (round-ups after food feel natural)
          + effect of the purchase size      (5% of a big bill is meaningful, of a tiny one isn't)
          + effect of weekday vs weekend     (challenges land better on weekends)
          + effect of the person's age group (young people like challenges more)
          + this person's own taste          (random, different for every person)

The first five parts are shared by everyone with the same visible features, so a
model trained on many past users (step 5, XGBoost) can learn them. The last part
is personal and can only be learnt by watching THIS person's answers (the bandit's job).
That split is deliberate: it is what lets step 6 test whether the XGBoost head start helps.

All numbers below are assumptions chosen to be plausible (acceptance roughly 5-40%),
not measured facts. They are listed here openly so anyone can change them and re-run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .nudges import N_ARMS

# rows = nudges in NUDGES order: round_up, save_20, save_5_percent, weekly_challenge, skip_next
BASE = np.array([-1.6, -1.9, -2.1, -2.3, -2.4])

#                      food  shop  travel life  home
GROUP_EFFECT = np.array([
    [+0.5,  0.0, -0.2, +0.2, -0.1],   # round_up
    [ 0.0, +0.2,  0.0, +0.1,  0.0],   # save_20
    [-0.3, +0.5, +0.3,  0.0, +0.2],   # save_5_percent
    [ 0.0, -0.1, +0.3, +0.2,  0.0],   # weekly_challenge
    [+0.3, +0.2, -0.5, +0.4, -0.3],   # skip_next
])

#                     small medium big
BAND_EFFECT = np.array([
    [+0.4,  0.0, -0.5],   # round_up: natural on small amounts
    [-0.2, +0.2,  0.0],   # save_20
    [-0.6,  0.0, +0.6],   # save_5_percent: only worth it on big bills
    [ 0.0,  0.0,  0.0],   # weekly_challenge: not tied to this purchase
    [+0.4,  0.0, -0.6],   # skip_next: easy to skip a small treat, not a big need
])

#                        weekday weekend
WEEKEND_EFFECT = np.array([
    [ 0.0,  0.0],
    [ 0.0, +0.1],
    [ 0.0,  0.0],
    [-0.2, +0.5],   # weekly_challenge
    [+0.1, -0.3],   # skip_next: harder to skip things on a weekend
])

#                    young middle senior
AGE_EFFECT = np.array([
    [-0.1,  0.0, +0.4],   # round_up: older people like simple and automatic
    [ 0.0, +0.1,  0.0],
    [+0.1, +0.1, -0.2],
    [+0.6,  0.0, -0.5],   # weekly_challenge: young people like games
    [+0.4,  0.0, -0.3],
])

TASTE_SD = 0.6  # how much individuals differ from their "type" (std of the personal part)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class Population:
    """The hidden truth about every customer. Fixed by `world_seed`."""

    def __init__(self, n_customers: int, world_seed: int = 0, taste_sd: float = TASTE_SD):
        rng = np.random.default_rng(world_seed)
        self.taste = rng.normal(0.0, taste_sd, size=(n_customers, N_ARMS))

    def accept_prob(self, customer_id: int, group_idx, band_idx, is_weekend, age_group) -> np.ndarray:
        """True chance of YES for every purchase (rows) and every nudge (columns): shape (T, 5)."""
        g = np.asarray(group_idx)
        b = np.asarray(band_idx)
        w = np.asarray(is_weekend)
        a = np.asarray(age_group)
        score = (
            BASE[None, :]
            + GROUP_EFFECT[:, g].T
            + BAND_EFFECT[:, b].T
            + WEEKEND_EFFECT[:, w].T
            + AGE_EFFECT[:, a].T
            + self.taste[customer_id][None, :]
        )
        return sigmoid(score)

    def stream(self, df_customer: pd.DataFrame) -> np.ndarray:
        """Convenience: accept probabilities for one customer's purchase history."""
        c = int(df_customer["customer_id"].iat[0])
        return self.accept_prob(
            c,
            df_customer["group_idx"].to_numpy(),
            df_customer["band_idx"].to_numpy(),
            df_customer["is_weekend"].to_numpy(),
            df_customer["age_group"].to_numpy(),
        )
