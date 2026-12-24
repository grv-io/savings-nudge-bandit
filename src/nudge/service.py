"""Step 7: the live service. Plain Python (no web code), so it can be tested on its own;
api/app.py is a thin web wrapper around it.

What it does:
  create_user  -> new person: predict P(yes) for all 30 situations x 5 nudges from sign-up info
                  (age, gender) with the saved XGBoost model; start Thompson Sampling there (k = 200)
  recommend    -> a purchase comes in: work out the situation, let Thompson Sampling pick a nudge,
                  return it with a ready-to-show message and the current beliefs
  feedback     -> the person tapped yes/no: update the beliefs, add rupees to savings
  simulate     -> demo: run a simulated person through a real purchase history with three
                  strategies (smart, model-only, always round-up) and return the savings curves

State is kept in memory (fine for a demo). Per person it is only 2 x 150 numbers (alpha, beta),
so a real deployment would store it in any database or Redis.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from xgboost import XGBClassifier

from .data import AMOUNT_BANDS, GROUPS, amount_band, context_id, describe_context
from .head_start import beta_prior, predict_table
from .nudges import NUDGES, rupees_saved_all
from .policies import AlwaysRoundUp, ModelGreedy, ThompsonSampling
from .runner import run
from .simulator import Population

NUDGE_LABELS = {
    "round_up": "Round up",
    "save_20": "Save ₹20",
    "save_5_percent": "Save 5%",
    "weekly_challenge": "Weekly challenge",
    "skip_next": "Skip the next one",
}


def nudge_message(arm: int, amount_inr: float, rupees: float, group: str) -> str:
    name = NUDGES[arm]
    if name == "round_up":
        return f"Round ₹{amount_inr:,.0f} up to ₹{amount_inr + rupees:,.0f} and save ₹{rupees:,.0f}?"
    if name == "save_20":
        return "Put ₹20 into savings right now?"
    if name == "save_5_percent":
        return f"Save 5% of this purchase: ₹{rupees:,.0f}?"
    if name == "weekly_challenge":
        return "Join this week's ₹200 savings challenge?"
    return f"Skip your next {group} purchase like this one and save ₹{rupees:,.0f} instead?"


@dataclass
class UserState:
    user_id: str
    age: int
    is_female: int
    mode: str
    policy: ThompsonSampling
    p_table: np.ndarray                    # model's P(yes), shape (30, 5)
    pending: dict = field(default_factory=dict)
    steps: int = 0
    shown: int = 0
    accepted: int = 0
    saved_inr: float = 0.0


class NudgeService:
    def __init__(self, model_dir: Path, seed: int | None = None):
        model_dir = Path(model_dir)
        self.model = XGBClassifier()
        self.model.load_model(model_dir / "xgb_acceptance.json")
        self.config = json.loads((model_dir / "config.json").read_text())
        demo_path = model_dir / "demo_purchases.parquet"
        self.demo = pd.read_parquet(demo_path) if demo_path.exists() else None
        self.rng = np.random.default_rng(seed)
        self.users: dict[str, UserState] = {}

    # ---------- live use ----------
    def create_user(self, age: int, is_female: bool, mode: str = "money") -> dict:
        if mode not in ("habit", "money"):
            raise ValueError("mode must be 'habit' or 'money'")
        p = predict_table(self.model, int(age), int(is_female))
        k = self.config["k_money"] if mode == "money" else self.config["k_habit"]
        a, b = beta_prior(p, k)
        uid = uuid.uuid4().hex[:12]
        self.users[uid] = UserState(uid, int(age), int(is_female), mode,
                                    ThompsonSampling(self.rng, mode=mode, prior_yes=a, prior_no=b), p)
        return {"user_id": uid, "mode": mode, "head_start_k": k}

    def _user(self, user_id: str) -> UserState:
        if user_id not in self.users:
            raise KeyError(f"unknown user {user_id}")
        return self.users[user_id]

    def recommend(self, user_id: str, amount_inr: float, category: str, is_weekend: bool) -> dict:
        u = self._user(user_id)
        if category not in GROUPS:
            raise ValueError(f"category must be one of {GROUPS}")
        if amount_inr <= 0:
            raise ValueError("amount must be positive")
        g = GROUPS.index(category)
        band = int(amount_band(pd.Series([float(amount_inr)]))[0])
        ctx = int(context_id(g, band, bool(is_weekend)))
        values = rupees_saved_all(np.array([float(amount_inr)]))[0]
        arm = u.policy.select(ctx, u.steps, values)
        u.steps += 1
        u.shown += 1
        nid = uuid.uuid4().hex[:12]
        u.pending[nid] = (ctx, arm, float(values[arm]))
        return {
            "nudge_id": nid,
            "nudge": NUDGES[arm],
            "label": NUDGE_LABELS[NUDGES[arm]],
            "message": nudge_message(arm, float(amount_inr), float(values[arm]), category),
            "rupees_if_yes": round(float(values[arm]), 2),
            "situation": describe_context(ctx),
            "amount_band": AMOUNT_BANDS[band],
            "beliefs": self.beliefs(u, ctx, values),
        }

    def feedback(self, user_id: str, nudge_id: str, accepted: bool) -> dict:
        u = self._user(user_id)
        if nudge_id not in u.pending:
            raise KeyError(f"unknown or already answered nudge {nudge_id}")
        ctx, arm, rupees = u.pending.pop(nudge_id)
        u.policy.update(ctx, arm, bool(accepted))
        if accepted:
            u.accepted += 1
            u.saved_inr += rupees
        return {"saved_now": rupees if accepted else 0.0, **self.summary(user_id),
                "beliefs": self.beliefs(u, ctx, None)}

    def summary(self, user_id: str) -> dict:
        u = self._user(user_id)
        return {"user_id": u.user_id, "mode": u.mode, "nudges_shown": u.shown,
                "nudges_accepted": u.accepted, "total_saved_inr": round(u.saved_inr, 2)}

    def beliefs(self, u: UserState, ctx: int, values) -> list[dict]:
        """For each nudge in this situation: the belief curve's mean and 90% range, the evidence so far,
        and what the model predicted before any evidence."""
        a, b = u.policy.beliefs(ctx)
        out = []
        for i, name in enumerate(NUDGES):
            row = {
                "nudge": name, "label": NUDGE_LABELS[name],
                "mean": round(float(a[i] / (a[i] + b[i])), 4),
                "low90": round(float(beta_dist.ppf(0.05, a[i], b[i])), 4),
                "high90": round(float(beta_dist.ppf(0.95, a[i], b[i])), 4),
                "model_prediction": round(float(u.p_table[ctx, i]), 4),
                "shown": int(u.policy.shows[ctx, i]),
                "accepted": int(u.policy.accepts[ctx, i]),
            }
            if values is not None:
                row["rupees_if_yes"] = round(float(values[i]), 2)
                row["expected_rupees"] = round(float(values[i]) * row["mean"], 2)
            out.append(row)
        return out

    # ---------- demo simulation ----------
    def demo_people(self) -> list[dict]:
        if self.demo is None:
            return []
        first = self.demo.groupby("customer_id").first()
        n = self.demo.groupby("customer_id").size()
        return [{"index": i, "age": int(r.age), "is_female": int(r.is_female), "purchases": int(n[c])}
                for i, (c, r) in enumerate(first.iterrows())]

    def simulate(self, person_index: int, mode: str = "money", seed: int = 0, points: int = 120) -> dict:
        if self.demo is None:
            raise RuntimeError("no demo data")
        ids = sorted(self.demo["customer_id"].unique())
        if not 0 <= person_index < len(ids):
            raise ValueError(f"person_index must be 0..{len(ids) - 1}")
        g = self.demo[self.demo["customer_id"] == ids[person_index]].sort_values("ts")
        pop = Population(int(self.demo["customer_id"].max()) + 1, world_seed=self.config.get("world_seed", 0))
        probs = pop.stream(g)
        rng = np.random.default_rng(seed)
        flips = rng.random(probs.shape)
        ctx = g["context"].to_numpy()
        amt = g["amt_inr"].to_numpy()
        p = predict_table(self.model, int(g["age"].iat[0]), int(g["is_female"].iat[0]))
        k = self.config["k_money"] if mode == "money" else self.config["k_habit"]
        a, b = beta_prior(p, k)
        strategies = {
            "smart (Thompson + head start)": ThompsonSampling(np.random.default_rng(seed + 1), mode=mode,
                                                             prior_yes=a, prior_no=b),
            "model only (never learns)": ModelGreedy(np.random.default_rng(seed + 2), p, mode=mode),
            "always round-up": AlwaysRoundUp(np.random.default_rng(seed + 3)),
        }
        T = len(g)
        idx = np.unique(np.linspace(0, T - 1, min(points, T)).astype(int))
        out = {"purchases": T, "dates": g["ts"].dt.strftime("%Y-%m-%d").to_numpy()[idx].tolist(), "series": {}}
        for name, pol in strategies.items():
            r = run(pol, ctx, probs, flips, amt)
            out["series"][name] = {
                "cumulative_saved": np.cumsum(r.saved_inr)[idx].round(0).tolist(),
                "total_saved_inr": round(float(r.saved_inr.sum()), 0),
                "accept_rate": round(float(r.accepted.mean()), 4),
                "nudge_mix": {NUDGES[i]: round(float(np.mean(r.arms == i)), 3) for i in range(len(NUDGES))},
            }
        return out
