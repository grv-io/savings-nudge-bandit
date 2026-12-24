# Step 4: Thompson Sampling (habit mode + money mode)

## The code, line by line (`src/nudge/policies.py`, class `ThompsonSampling`)

```python
def beliefs(self, context):
    alpha = self.prior_yes[context] + self.accepts[context]
    beta  = self.prior_no[context]  + (self.shows[context] - self.accepts[context])
    return alpha, beta

def select(self, context, step, values=None):
    alpha, beta = self.beliefs(context)
    guesses = self.rng.beta(alpha, beta)      # one random guess per nudge
    if self.mode == "money":
        guesses = guesses * values            # expected rupees if we trust this guess
    return self._argmax(guesses)
```

| Line | What it means |
|---|---|
| `alpha = prior_yes + accepts` | Belief curve parameter α = 1 + yeses seen in this situation (prior_yes is 1 by default) |
| `beta = prior_no + (shows − accepts)` | β = 1 + nos seen. Together, Beta(α, β) is our belief about this nudge's yes-rate |
| `rng.beta(alpha, beta)` | Draw one random plausible yes-rate per nudge from its curve (5 numbers) |
| `guesses * values` | Money mode only: turn "chance of yes" into "expected rupees" by multiplying by the rupees each nudge would save. The rupees are known before showing; only the chance is uncertain |
| `_argmax(guesses)` | Show the nudge with the highest guess (ties broken randomly) |

**Update step:** nothing new to write. The base class already counts `shows` and `accepts` after every answer, and those counts are α and β. A yes adds 1 to α; a no adds 1 to β.

`prior_yes` / `prior_no` let us start the curves somewhere other than flat. Step 5 will set them from an XGBoost prediction.

**Tests** (`tests/test_core.py`, 22 passing):

- the curves start flat and count answers correctly
- TS finds the best nudge in a toy world and beats ε-greedy there
- money mode picks the high-rupee nudge while habit mode picks the high-yes nudge
- a prior shifts the starting belief

## Results (150 customers × 5 seeds, full 2-year histories)

To be fair, every learning strategy now has a **money version** too (ε-greedy and UCB1 multiply their estimate by the rupees), so each mode is compared like with like.

### Habit mode (goal: most yeses)
| Strategy | Yes-rate | Regret / 100 nudges ↓ |
|---|---|---|
| always_round_up | 22.1% | **6.51** ± 0.94 |
| eps_greedy_0.1 | 21.0% | 7.56 ± 0.16 |
| **thompson_habit** | 20.0% | 8.70 ± 0.18 |
| ucb1 | 17.5% | 11.09 ± 0.20 |
| random | 14.9% | 13.73 ± 0.28 |

### Money mode (goal: most rupees saved)
| Strategy | ₹ saved / person / year | % of best possible | Money regret / 100 nudges ↓ |
|---|---|---|---|
| oracle_money (perfect) | ₹38,825 | 100% | 0 |
| **thompson_money** | **₹32,111** | **82.7%** | **₹697** ± 11 |
| ucb1_money | ₹30,553 | 78.7% | ₹845 ± 24 |
| eps_greedy_0.1_money | ₹22,383 | 57.7% | ₹1,639 ± 23 |
| random | ₹14,353 | 37.0% | ₹2,302 ± 29 |
| always_round_up | ₹5,571 | 14.3% | ₹3,115 ± 45 |

Plots: `outputs/step4_regret_habit.png`, `outputs/step4_regret_money.png`. Full table: `outputs/step4_summary.csv`.

## What it means

**1. Money mode: Thompson Sampling wins clearly.**

- It misses 18% fewer expected rupees than the next best (UCB1-money) and 57% fewer than ε-greedy-money.
- It saves ₹32k per person per year, which is **5.8× what "always round-up" saves** (the strategy most real apps use).
- The spread across seeds is tiny (±₹11), so this isn't luck.
- Why money mode suits TS: the rupee gaps between nudges are big (₹25 vs ₹250), so the right choice becomes clear quickly. TS's sampling then concentrates on it smoothly, while ε-greedy keeps wasting 10% of chances at random forever.

**2. Habit mode: Thompson Sampling loses, and we found out why.**

- **The cause:** TS starts every nudge at Beta(1,1), whose average is 50%. Real yes-rates are about 15%, so every unexplored nudge looks far better than it is.
- **The effect:** in each of the 30 situations TS keeps re-checking all 5 nudges until enough nos pile up. With only ~73 purchases per situation, that checking is never paid back. Gaps between nudges in habit mode are also small (~10 points), so they're hard to tell apart.
- **Evidence** (`experiments/diagnose_ts_prior.py`, 60 customers × 3 seeds): give TS a weak, realistic starting belief, "nudges usually get ~15% yes", worth just 2 imaginary answers. It contains no information about the person or the situation.

| Strategy | Regret / 100 ↓ |
|---|---|
| always_round_up | 6.32 |
| TS, realistic prior Beta(0.3, 1.7) | **7.39** |
| ε-greedy | 7.44 |
| TS, realistic prior ×5 | 7.61 |
| TS, flat prior Beta(1,1) | 8.49 |

One sensible number cut TS regret by 13% and brought it level with ε-greedy.

**3. Nobody beats "always round-up" in habit mode yet, and the reason points to step 5.**

- Every learner here learns each situation **from scratch, separately, for each person**. That's 150 beliefs to fill from ~2,000 answers.
- Round-up is the best nudge in 46% of situations, a strong default that needs no learning.
- To beat it, the learner must **start smarter**, using what other people's answers already show about each situation. That's exactly the step 5 XGBoost head start: the starting belief for each (situation, nudge) comes from a model of past users, and the bandit only learns how this person differs.

**The bar for step 5:** beat 6.5 habit regret and push money mode above 82.7% of the best possible.

## Interview questions you should be able to answer

1. **Why Beta?** It's the "conjugate prior" for yes/no data: start with a Beta, observe yes/no, and you still have a Beta. Updating is just adding 1 to α or β.
2. **Why did TS lose in habit mode?** Over-optimism from the flat prior (mean 50% vs true ~15%), plus 150 separate beliefs per person with small gaps. A realistic prior fixes most of it.
3. **Why does money mode favour TS?** Larger, clearer differences between nudges. TS then concentrates quickly, while ε-greedy wastes a fixed 10% forever.
4. **Is money mode "fair" to the baselines?** Yes. Every strategy got a money version, and they're compared within the same goal.
5. **Habit or money mode in a real product?** It's a product choice. Habit mode builds engagement and money mode builds savings; you could also blend them (e.g. maximise rupees but require a minimum yes-rate).
