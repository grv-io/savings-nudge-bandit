"""Small checks that the building blocks behave as described. Run: .venv/Scripts/python -m pytest"""

import numpy as np
import pytest

from nudge.data import N_CONTEXTS, context_id, describe_context
from nudge.nudges import N_ARMS, rupees_saved
from nudge.policies import UCB1, AlwaysRoundUp, EpsilonGreedy, Oracle, RandomPolicy
from nudge.runner import run
from nudge.simulator import Population


# ---------- data ----------
def test_context_ids_cover_0_to_29_exactly_once():
    ids = [int(context_id(g, b, w)) for g in range(5) for b in range(3) for w in (0, 1)]
    assert sorted(ids) == list(range(N_CONTEXTS))


def test_describe_context():
    assert describe_context(int(context_id(1, 0, 1))) == "shopping / small / weekend"


# ---------- nudges ----------
@pytest.mark.parametrize("arm, amt, expected", [
    (0, 180.0, 20.0),    # round 180 up to 200
    (0, 200.0, 10.0),    # exact multiple of 50 still saves 10
    (1, 999.0, 20.0),
    (2, 1000.0, 50.0),   # 5% of 1000
    (2, 20.0, 5.0),      # floor of Rs 5
    (3, 50.0, 200.0),
    (4, 1000.0, 300.0),  # capped at 300
])
def test_rupees_saved(arm, amt, expected):
    assert rupees_saved(arm, amt) == pytest.approx(expected)


# ---------- simulator ----------
def test_probabilities_are_valid_and_reproducible():
    g, b, w, a = np.array([0, 1, 2]), np.array([0, 1, 2]), np.array([0, 1, 0]), np.array([0, 1, 2])
    p1 = Population(10, world_seed=7).accept_prob(3, g, b, w, a)
    p2 = Population(10, world_seed=7).accept_prob(3, g, b, w, a)
    assert p1.shape == (3, N_ARMS)
    assert np.all((p1 > 0) & (p1 < 1))
    assert np.array_equal(p1, p2)  # same world seed -> same hidden truth


def test_people_differ():
    pop = Population(10, world_seed=0)
    args = (np.array([0]), np.array([1]), np.array([0]), np.array([1]))
    assert not np.allclose(pop.accept_prob(0, *args), pop.accept_prob(1, *args))


# ---------- policies + runner ----------
def _toy_world(T=3000, seed=0):
    """One context, nudge 2 clearly best (40% vs 10%)."""
    rng = np.random.default_rng(seed)
    probs = np.tile([0.1, 0.1, 0.4, 0.1, 0.1], (T, 1))
    return np.zeros(T, dtype=int), probs, rng.random((T, N_ARMS)), np.full(T, 180.0)


def test_oracle_has_zero_regret():
    ctx, probs, flips, amt = _toy_world()
    r = run(Oracle(np.random.default_rng(0), probs), ctx, probs, flips, amt)
    assert r.regret.sum() == 0


@pytest.mark.parametrize("make", [lambda r: EpsilonGreedy(r, 0.1), UCB1])
def test_learners_find_the_best_nudge(make):
    ctx, probs, flips, amt = _toy_world()
    r = run(make(np.random.default_rng(0)), ctx, probs, flips, amt)
    assert np.mean(r.arms[-500:] == 2) > 0.8  # mostly showing the best nudge by the end


def test_every_nudge_tried_before_exploiting():
    pol = EpsilonGreedy(np.random.default_rng(0), 0.0)
    first = []
    for _ in range(N_ARMS):
        a = pol.select(0, 0)
        first.append(a)
        pol.update(0, a, False)
    assert sorted(first) == list(range(N_ARMS))


def test_same_flips_same_answers():
    """Common random numbers: two strategies showing the same nudge get the same answer."""
    ctx, probs, flips, amt = _toy_world(T=200)
    r1 = run(AlwaysRoundUp(np.random.default_rng(1)), ctx, probs, flips, amt)
    r2 = run(AlwaysRoundUp(np.random.default_rng(2)), ctx, probs, flips, amt)
    assert np.array_equal(r1.accepted, r2.accepted)


def test_random_beats_nothing_and_learners_beat_random():
    ctx, probs, flips, amt = _toy_world()
    reg = {p.name: run(p, ctx, probs, flips, amt).regret.sum()
           for p in (RandomPolicy(np.random.default_rng(0)), UCB1(np.random.default_rng(0)))}
    assert reg["ucb1"] < reg["random"]


# ---------- step 4: Thompson Sampling ----------
from nudge.nudges import rupees_saved_all  # noqa: E402
from nudge.policies import ThompsonSampling  # noqa: E402


def test_vector_rupees_match_scalar_rules():
    amts = np.array([180.0, 200.0, 20.0, 1000.0, 5000.0])
    vec = rupees_saved_all(amts)
    for i, a in enumerate(amts):
        assert [rupees_saved(arm, a) for arm in range(N_ARMS)] == pytest.approx(vec[i])


def test_beliefs_start_flat_and_count_answers():
    ts = ThompsonSampling(np.random.default_rng(0))
    a, b = ts.beliefs(0)
    assert np.all(a == 1) and np.all(b == 1)          # Beta(1,1) = no idea
    ts.update(0, 2, True); ts.update(0, 2, False); ts.update(0, 2, False)
    a, b = ts.beliefs(0)
    assert (a[2], b[2]) == (2, 3)                      # 1 yes -> alpha 2, 2 nos -> beta 3
    assert ts.beliefs(1)[0].sum() == N_ARMS            # other contexts untouched


def test_thompson_finds_the_best_nudge_and_beats_eps_greedy():
    ctx, probs, flips, amt = _toy_world()
    r_ts = run(ThompsonSampling(np.random.default_rng(0)), ctx, probs, flips, amt)
    r_eg = run(EpsilonGreedy(np.random.default_rng(0), 0.1), ctx, probs, flips, amt)
    assert np.mean(r_ts.arms[-500:] == 2) > 0.95
    assert r_ts.regret.sum() < r_eg.regret.sum()


def test_money_mode_prefers_rupees_over_yes_rate():
    """Nudge 0: 40% yes but saves Rs 20 (exp Rs 8). Nudge 4: 20% yes but saves Rs 300 (exp Rs 60)."""
    T = 3000
    probs = np.tile([0.4, 0.1, 0.1, 0.1, 0.2], (T, 1))
    flips = np.random.default_rng(1).random((T, N_ARMS))
    amt = np.full(T, 980.0)   # round-up gap = 20, skip_next = min(980, 300) = 300
    ctx = np.zeros(T, dtype=int)
    habit = run(ThompsonSampling(np.random.default_rng(0), mode="habit"), ctx, probs, flips, amt)
    money = run(ThompsonSampling(np.random.default_rng(0), mode="money"), ctx, probs, flips, amt)
    assert np.mean(habit.arms[-500:] == 0) > 0.9
    assert np.mean(money.arms[-500:] == 4) > 0.9
    assert money.saved_inr.sum() > habit.saved_inr.sum()


def test_prior_shifts_starting_belief():
    prior_yes = np.full((N_CONTEXTS, N_ARMS), 3.0)
    prior_no = np.full((N_CONTEXTS, N_ARMS), 9.0)
    a, b = ThompsonSampling(np.random.default_rng(0), prior_yes=prior_yes, prior_no=prior_no).beliefs(5)
    assert np.all(a == 3) and np.all(b == 9)


# ---------- step 5: head start ----------
from nudge.head_start import beta_prior, split_customers  # noqa: E402
from nudge.policies import ModelGreedy  # noqa: E402


def test_split_is_disjoint_and_complete():
    tr, va, te = split_customers(range(908))
    assert (len(tr), len(va), len(te)) == (300, 150, 458)
    assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))
    assert set(tr) | set(va) | set(te) == set(range(908))


def test_beta_prior_has_right_mean_and_strength():
    a, b = beta_prior(np.array([0.2, 0.5]), k=10)
    assert a == pytest.approx([2, 5]) and b == pytest.approx([8, 5])
    assert (a / (a + b)) == pytest.approx([0.2, 0.5])      # mean = prediction
    assert (a + b) == pytest.approx([10, 10])               # worth k imaginary answers


def test_good_prior_cuts_regret_in_toy_world():
    ctx, probs, flips, amt = _toy_world(T=600)
    good = np.tile([0.1, 0.1, 0.4, 0.1, 0.1], (N_CONTEXTS, 1))
    a, b = beta_prior(good, k=10)
    flat = run(ThompsonSampling(np.random.default_rng(0)), ctx, probs, flips, amt).regret.sum()
    head = run(ThompsonSampling(np.random.default_rng(0), prior_yes=a, prior_no=b), ctx, probs, flips, amt).regret.sum()
    assert head < flat


def test_model_greedy_never_learns():
    table = np.tile([0.3, 0.1, 0.1, 0.1, 0.1], (N_CONTEXTS, 1))   # model wrongly believes nudge 0 is best
    ctx, probs, flips, amt = _toy_world(T=500)                       # truth: nudge 2 is best
    r = run(ModelGreedy(np.random.default_rng(0), table), ctx, probs, flips, amt)
    assert np.all(r.arms == 0)


# ---------- step 6: growth ----------
from nudge.growth import market_values, steady_value  # noqa: E402


def test_steady_growth_one_year():
    dep = np.zeros(366); dep[0] = 1000.0               # Rs 1000 invested for 365 days at 7%
    assert steady_value(dep, 0.07) == pytest.approx(1070.0, rel=1e-3)


def test_last_day_deposit_does_not_grow():
    dep = np.zeros(10); dep[-1] = 500.0
    assert steady_value(dep, 0.07) == pytest.approx(500.0)
    assert np.allclose(market_values(dep, n_paths=50), 500.0)


def test_market_paths_average_near_expected():
    dep = np.zeros(366); dep[0] = 1000.0
    v = market_values(dep, n_paths=4000, annual_mean=0.12, annual_vol=0.15)
    assert 1080 < v.mean() < 1180 and v.std() > 50          # grows ~12% on average, with spread
