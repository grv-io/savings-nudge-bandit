"""Play one strategy through one person's purchase history and score it.

For every purchase, in time order:
  1. the strategy sees only the situation (context) and picks a nudge
  2. the simulated person answers yes/no (using their hidden acceptance chance)
  3. the strategy learns from the answer
  4. we record: was it accepted, rupees saved, and the regret of this choice

Regret of one choice = (true yes-chance of the best nudge here) - (true yes-chance of the
nudge actually shown). It is 0 when the strategy picked the best nudge. Adding it up over
time shows how much a strategy "paid" while learning. Lower total regret = better.

Fair comparison trick ("common random numbers"): the person's coin flips are drawn ONCE
per purchase per nudge (`uniforms`), and every strategy uses the same flips. If two
strategies show the same nudge at the same moment, they get the same answer, so the
differences we measure come from the strategies, not from luck.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .nudges import rupees_saved_all


@dataclass
class RunResult:
    arms: np.ndarray        # nudge shown at each purchase
    accepted: np.ndarray    # yes (True) / no (False)
    regret: np.ndarray      # habit regret: best yes-chance minus yes-chance of the shown nudge
    regret_inr: np.ndarray  # money regret: best expected Rs minus expected Rs of the shown nudge
    saved_inr: np.ndarray   # rupees saved at each purchase (0 if declined)


def run(policy, contexts: np.ndarray, true_probs: np.ndarray, uniforms: np.ndarray,
        amounts_inr: np.ndarray) -> RunResult:
    T = len(contexts)
    values = rupees_saved_all(amounts_inr)  # (T, 5): rupees each nudge would save if accepted
    arms = np.empty(T, dtype=np.int8)
    accepted = np.empty(T, dtype=bool)
    for t in range(T):
        c = int(contexts[t])
        arm = policy.select(c, t, values[t])
        yes = bool(uniforms[t, arm] < true_probs[t, arm])
        policy.update(c, arm, yes)
        arms[t] = arm
        accepted[t] = yes
    idx = np.arange(T)
    regret = true_probs.max(axis=1) - true_probs[idx, arms]
    expected_inr = true_probs * values
    regret_inr = expected_inr.max(axis=1) - expected_inr[idx, arms]
    saved = np.where(accepted, values[idx, arms], 0.0)
    return RunResult(arms, accepted, regret, regret_inr, saved)
