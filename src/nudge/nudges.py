"""The 5 nudges (the "arms" of the bandit) and how many rupees each one saves if accepted."""

from __future__ import annotations

import numpy as np

NUDGES = [
    "round_up",          # "Round Rs 180 up to Rs 200 and save the Rs 20?"
    "save_20",           # "Save Rs 20 right now?"
    "save_5_percent",    # "Save 5% of this purchase?"
    "weekly_challenge",  # "Join this week's Rs 200 savings challenge?"
    "skip_next",         # "Skip the next one like this and save it instead?"
]
N_ARMS = len(NUDGES)


def rupees_saved(arm: int, amt_inr: float) -> float:
    """Money that goes into savings if the person says YES to this nudge."""
    if arm == 0:  # round up to the next Rs 50; an exact multiple still saves Rs 10
        gap = np.ceil(amt_inr / 50.0) * 50.0 - amt_inr
        return float(gap if gap >= 1.0 else 10.0)
    if arm == 1:
        return 20.0
    if arm == 2:
        return float(np.clip(0.05 * amt_inr, 5.0, 500.0))
    if arm == 3:
        return 200.0
    if arm == 4:  # "skip the next similar purchase": saves roughly this purchase, capped
        return float(min(amt_inr, 300.0))
    raise ValueError(f"unknown arm {arm}")


def rupees_saved_all(amt_inr: np.ndarray) -> np.ndarray:
    """Same rules as rupees_saved, for many purchases at once: shape (T, 5).
    Known BEFORE the nudge is shown (only the yes/no is uncertain), which is what money mode uses."""
    amt = np.asarray(amt_inr, dtype=float)
    gap = np.ceil(amt / 50.0) * 50.0 - amt
    return np.column_stack([
        np.where(gap >= 1.0, gap, 10.0),
        np.full_like(amt, 20.0),
        np.clip(0.05 * amt, 5.0, 500.0),
        np.full_like(amt, 200.0),
        np.minimum(amt, 300.0),
    ])
