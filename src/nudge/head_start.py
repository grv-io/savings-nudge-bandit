"""Step 5: the XGBoost head start (fixing the cold-start problem).

Problem from step 4: every new person starts with flat beliefs Beta(1,1) for all
30 situations x 5 nudges, so the bandit wastes many chances re-learning things that
other people's answers already show (e.g. "round-ups suit small food purchases").

Fix, in 4 parts:
  1. SPLIT customers into train / validation / test. They never overlap, so the model
     is always judged on people it has never seen.
  2. LOGS: imagine the app ran a simple random policy on the TRAIN customers for their
     whole history (show a random nudge, record yes/no). That is our "past users" data.
     Random logging is the standard choice because it shows every nudge in every situation.
  3. MODEL: XGBoost learns P(yes | nudge, purchase type, size, weekend, age, gender)
     from the logs. It can learn the SHARED part of people's preferences, never the
     personal taste (that is invisible from features - by design).
  4. PRIOR: for a new person, predict P(yes) for all 30 x 5 (situation, nudge) pairs
     from what is known at sign-up (age, gender) and start Thompson Sampling there:
         Beta(k * p_hat, k * (1 - p_hat))
     k = "how many imaginary answers the head start is worth". Small k = weak hint,
     easily overridden by the person's real answers. k is chosen on VALIDATION customers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from .data import N_CONTEXTS
from .nudges import N_ARMS
from .simulator import Population

FEATURES = ["arm", "group_idx", "band_idx", "is_weekend", "age", "is_female"]


def split_customers(customer_ids, seed: int = 42, n_train: int = 300, n_val: int = 150):
    """Shuffle once with a fixed seed: 300 train, 150 validation, the rest (458) test."""
    ids = np.array(sorted(customer_ids))
    np.random.default_rng(seed).shuffle(ids)
    return ids[:n_train], ids[n_train:n_train + n_val], ids[n_train + n_val:]


def make_logs(df: pd.DataFrame, customers, pop: Population, seed: int = 0) -> pd.DataFrame:
    """Random-policy logs: every purchase of these customers gets a random nudge and a yes/no."""
    rng = np.random.default_rng(seed)
    sub = df[df["customer_id"].isin(set(customers))]
    parts = []
    for c, g in sub.groupby("customer_id", sort=True):
        p = pop.stream(g)                                   # (T, 5) hidden chances
        arm = rng.integers(N_ARMS, size=len(g))
        yes = rng.random(len(g)) < p[np.arange(len(g)), arm]
        part = g[["customer_id", "group_idx", "band_idx", "is_weekend", "age", "is_female", "context"]].copy()
        part["arm"] = arm
        part["accepted"] = yes.astype(np.int8)
        part["true_p"] = p[np.arange(len(g)), arm]          # kept ONLY to measure the best possible AUC
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def train_model(logs: pd.DataFrame, seed: int = 0) -> XGBClassifier:
    model = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=1.0, min_child_weight=50,
        eval_metric="logloss", random_state=seed, n_jobs=4,
    )
    model.fit(logs[FEATURES], logs["accepted"])
    return model


def lookup_table(logs: pd.DataFrame) -> pd.Series:
    """Simplest alternative to XGBoost: average yes-rate per (nudge, situation, age group) cell."""
    t = logs.assign(age_group=np.digitize(logs["age"], (30, 55)))
    return t.groupby(["arm", "context", "age_group"])["accepted"].mean()


def evaluate_model(model, logs_eval: pd.DataFrame, table: pd.Series | None = None) -> dict:
    """AUC = how well predictions rank yeses above nos (0.5 = coin flip, 1.0 = perfect).
    'ceiling' = AUC of the TRUE hidden chances: the best ANY model could do, because
    personal taste and coin-flip luck can't be predicted from features."""
    y = logs_eval["accepted"].to_numpy()
    p = model.predict_proba(logs_eval[FEATURES])[:, 1]
    out = {
        "auc_xgboost": roc_auc_score(y, p),
        "auc_ceiling_true_probs": roc_auc_score(y, logs_eval["true_p"]),
        "mean_predicted": float(p.mean()),
        "mean_actual": float(y.mean()),
        "brier_xgboost": float(np.mean((p - y) ** 2)),
    }
    if table is not None:
        keys = pd.MultiIndex.from_arrays([logs_eval["arm"], logs_eval["context"],
                                          np.digitize(logs_eval["age"], (30, 55))])
        pt = table.reindex(keys).fillna(y.mean()).to_numpy()
        out["auc_lookup_table"] = roc_auc_score(y, pt)
    return out


def predict_table(model, age: int, is_female: int) -> np.ndarray:
    """P(yes) for all 30 situations x 5 nudges for one person, from sign-up info: shape (30, 5)."""
    ctx = np.arange(N_CONTEXTS)
    g, rest = np.divmod(ctx, 6)
    b, w = np.divmod(rest, 2)
    rows = pd.DataFrame({
        "arm": np.repeat(np.arange(N_ARMS), N_CONTEXTS),
        "group_idx": np.tile(g, N_ARMS), "band_idx": np.tile(b, N_ARMS),
        "is_weekend": np.tile(w, N_ARMS), "age": age, "is_female": is_female,
    })[FEATURES]
    p = model.predict_proba(rows)[:, 1].reshape(N_ARMS, N_CONTEXTS).T
    return np.clip(p, 1e-3, 1 - 1e-3)


def beta_prior(p_hat: np.ndarray, k: float):
    """Turn a predicted yes-rate into a starting belief worth k imaginary answers."""
    return k * p_hat, k * (1.0 - p_hat)
