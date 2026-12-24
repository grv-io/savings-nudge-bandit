"""Strategies for choosing which nudge to show (the "policies").

Every strategy has the same two methods, so the experiment code can treat them alike:
    select(context, step, values) -> which nudge (0..4) to show in this situation
                                     (values = rupees each nudge would save; only money mode uses it)
    update(context, arm, accepted)  -> learn from the person's yes/no answer

Each strategy keeps a SEPARATE scoreboard per context (30 situations x 5 nudges),
because the best nudge after a small weekend food purchase need not be the best
after a big weekday shopping bill. One strategy object = one person (personalised).

Step 3: baselines - Random, AlwaysRoundUp, EpsilonGreedy, UCB1, plus the
Oracle (cheats by knowing the hidden truth; it only exists to define "perfect").
Step 4: ThompsonSampling (habit mode and money mode).
"""

from __future__ import annotations

import numpy as np

from .data import N_CONTEXTS
from .nudges import N_ARMS


class Policy:
    name = "base"

    def __init__(self, rng: np.random.Generator, n_contexts: int = N_CONTEXTS, n_arms: int = N_ARMS):
        self.rng = rng
        self.n_arms = n_arms
        self.shows = np.zeros((n_contexts, n_arms))    # how many times each nudge was shown, per context
        self.accepts = np.zeros((n_contexts, n_arms))  # how many times it was accepted

    def select(self, context: int, step: int, values=None) -> int:
        raise NotImplementedError

    def update(self, context: int, arm: int, accepted: bool) -> None:
        self.shows[context, arm] += 1
        self.accepts[context, arm] += accepted

    # helper: index of the largest value, breaking ties randomly (not always the first)
    def _argmax(self, values: np.ndarray) -> int:
        best = np.flatnonzero(values == values.max())
        return int(best[0]) if len(best) == 1 else int(self.rng.choice(best))


class RandomPolicy(Policy):
    """Pick any nudge with equal chance. Never learns. The floor every method must beat."""
    name = "random"

    def select(self, context, step, values=None):
        return int(self.rng.integers(self.n_arms))


class AlwaysRoundUp(Policy):
    """What most real savings apps do: the same nudge (round-up) for everyone, always."""
    name = "always_round_up"

    def select(self, context, step, values=None):
        return 0


class EpsilonGreedy(Policy):
    """Mostly show the nudge with the best acceptance rate so far; explore at random epsilon of the time.

    Untried nudges are tried once first (otherwise the first nudge that ever gets a
    yes would win forever). Weakness: it keeps exploring at the same rate forever,
    even after it is sure, so it keeps wasting about epsilon of all chances.
    """

    def __init__(self, rng, epsilon: float = 0.1, mode: str = "habit", **kw):
        super().__init__(rng, **kw)
        self.epsilon = epsilon
        self.mode = mode
        self.name = f"eps_greedy_{epsilon:g}" + ("_money" if mode == "money" else "")

    def select(self, context, step, values=None):
        shows = self.shows[context]
        untried = np.flatnonzero(shows == 0)
        if len(untried):
            return int(self.rng.choice(untried))
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_arms))
        rate = self.accepts[context] / shows
        return self._argmax(rate * values if self.mode == "money" else rate)


class UCB1(Policy):
    """Upper Confidence Bound: "be optimistic about what you are unsure of".

    score = acceptance rate so far + bonus, where bonus = sqrt(2 * ln(total shows) / shows of this nudge).
    A nudge shown only a few times has a big bonus, so it gets tried again; as evidence
    piles up the bonus shrinks and the truly best nudge wins. No randomness needed.
    Money mode: (optimistic yes-rate, capped at 1) x rupees.
    """

    def __init__(self, rng, mode: str = "habit", **kw):
        super().__init__(rng, **kw)
        self.mode = mode
        self.name = "ucb1" + ("_money" if mode == "money" else "")

    def select(self, context, step, values=None):
        shows = self.shows[context]
        untried = np.flatnonzero(shows == 0)
        if len(untried):
            return int(self.rng.choice(untried))
        rate = self.accepts[context] / shows
        bonus = np.sqrt(2.0 * np.log(shows.sum()) / shows)
        optimistic = rate + bonus
        if self.mode == "money":
            return self._argmax(np.minimum(optimistic, 1.0) * values)
        return self._argmax(optimistic)


class Oracle(Policy):
    """Knows each person's hidden true acceptance chances. Impossible in real life;
    it defines "perfect", so regret = how far a strategy falls short of it.
    habit mode: best = highest yes-chance.  money mode: best = highest yes-chance x rupees."""

    def __init__(self, rng, true_probs: np.ndarray, values: np.ndarray | None = None, **kw):
        super().__init__(rng, **kw)
        self.name = "oracle" if values is None else "oracle_money"
        score = true_probs if values is None else true_probs * values
        self.best = score.argmax(axis=1)

    def select(self, context, step, values=None):
        return int(self.best[step])


class ThompsonSampling(Policy):
    """Step 4: contextual Thompson Sampling with Beta-Bernoulli beliefs.

    For every (context, nudge) we hold a belief about its yes-rate: a Beta(alpha, beta) curve.
        alpha = prior_yes + yeses seen,   beta = prior_no + nos seen
    Start (no prior): Beta(1, 1) = flat = "anything from 0% to 100% is equally likely".

    select: draw ONE random guess from each nudge's curve in this context, show the highest.
            Unsure nudges have wide curves -> sometimes a high guess -> get tried (exploration).
            Proven-bad nudges have narrow low curves -> almost never win (no wasted shows).
    update: nothing extra - the base class counts yeses and shows, which ARE alpha and beta.

    mode="habit": maximise the chance of a YES            -> pick argmax(guess)
    mode="money": maximise expected rupees = P(yes) x Rs  -> pick argmax(guess x rupees_if_yes)
                  (rupees are known before showing; only P(yes) is uncertain, so same beliefs)

    prior_yes / prior_no (shape contexts x nudges) let step 5 start each belief at a
    prediction from past users instead of flat. Left as None = Beta(1, 1).
    """

    def __init__(self, rng, mode: str = "habit", prior_yes=None, prior_no=None, **kw):
        super().__init__(rng, **kw)
        if mode not in ("habit", "money"):
            raise ValueError(mode)
        self.mode = mode
        shape = self.shows.shape
        self.prior_yes = np.ones(shape) if prior_yes is None else np.asarray(prior_yes, float)
        self.prior_no = np.ones(shape) if prior_no is None else np.asarray(prior_no, float)
        self.name = f"thompson_{mode}"

    def beliefs(self, context: int):
        """(alpha, beta) for every nudge in this context."""
        alpha = self.prior_yes[context] + self.accepts[context]
        beta = self.prior_no[context] + (self.shows[context] - self.accepts[context])
        return alpha, beta

    def select(self, context, step, values=None):
        alpha, beta = self.beliefs(context)
        guesses = self.rng.beta(alpha, beta)          # one random guess per nudge
        if self.mode == "money":
            guesses = guesses * values                # expected rupees if we trust this guess
        return self._argmax(guesses)


class ModelGreedy(Policy):
    """Step 5 comparison: trust the population model completely and never learn.

    Always shows the nudge the XGBoost model predicts is best for this kind of person in
    this situation (habit: highest P(yes); money: highest P(yes) x rupees). It answers the
    question "does the bandit add anything on top of the model?" - it can't learn a
    person's own taste, so any gap between this and the bandit is personalisation.
    """

    def __init__(self, rng, p_table: np.ndarray, mode: str = "habit", **kw):
        super().__init__(rng, **kw)
        self.p_table = p_table
        self.mode = mode
        self.name = "model_greedy" + ("_money" if mode == "money" else "")

    def select(self, context, step, values=None):
        p = self.p_table[context]
        return self._argmax(p * values if self.mode == "money" else p)
