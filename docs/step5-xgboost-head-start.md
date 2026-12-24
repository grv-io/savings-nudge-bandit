# Step 5: the XGBoost head start (fixing cold start)

## The problem from Step 4

Every new person started with **flat beliefs**, Beta(1,1), for all 30 situations × 5 nudges = 150 beliefs. The bandit then wasted many chances re-learning what other people's answers already show (e.g. "round-ups suit small food purchases"). That's why nothing beat "always round-up" in habit mode.

## The fix, in 4 parts (`src/nudge/head_start.py`)

**1. Split customers three ways (never overlapping).**

| Group | Customers | Used for |
|---|---|---|
| Train | 300 | Their logged answers teach XGBoost |
| Validation | 150 | Measure the model (AUC) and **choose settings** (k) |
| Test | 458 | **Final scores only**, never used for anything else |

This prevents fooling ourselves: the model and the settings are always judged on people they've never seen.

**2. Logs from "past users".** Imagine the app had run a random strategy on the train customers for their whole history: random nudge, record yes/no. That gives **620,402 logged answers**.

Random logging is standard because it shows every nudge in every situation. A smart strategy would mostly log its own favourites, which biases the data.

**3. The model.** XGBoost (gradient-boosted decision trees) predicts **P(yes)** from:

- nudge
- purchase type
- size band
- weekday/weekend
- age
- gender

It can learn only the **shared** part of people's preferences. Personal taste is invisible from these features, by design.

**4. The head start.** For a new person we predict P(yes) for all 150 (situation, nudge) pairs from **sign-up info only** (age, gender), then start Thompson Sampling at:

**Beta(k × p̂, k × (1 − p̂))**

- The mean is the model's prediction p̂.
- **k = how many imaginary answers the prediction is worth.**
- Small k is a weak hint, quickly overridden by the person's real answers. Large k means "trust the model a lot".

## Result 1: how good is the model? (on the 150 validation customers, 309,352 answers)

| Measure | Value | Meaning |
|---|---|---|
| **AUC, XGBoost** | **0.633** | How well it ranks yeses above nos (0.5 = coin flip, 1.0 = perfect) |
| AUC ceiling (true hidden chances) | 0.707 | The best **any** model could reach: personal taste and coin-flip luck are unpredictable |
| AUC, simple lookup table | 0.638 | Average yes-rate per (nudge, situation, age group); see below |
| Mean predicted vs actual yes-rate | 15.2% vs 15.1% | Well calibrated: predictions are the right size, not just the right order |
| Brier score | 0.124 | Average squared error of the probabilities (lower = better) |

**How to read 0.633:** it sounds low, but the ceiling is only 0.707, because no model can see personal taste. The model closes **64% of the gap** between a coin flip (0.5) and the best possible (0.707).

**Honest finding: a lookup table did just as well (0.638).** The simulated preferences are built from simple categories (Appendix A of the guide), and with 620k rows every table cell has plenty of data, so a table is enough. XGBoost's advantages appear when there are many features, continuous values, interactions, or sparse data. Real-world data would have those; our simulator doesn't. We keep XGBoost because it's the scalable choice, and we say openly that the simulator doesn't need it.

**Feature importance** (`outputs/step5_feature_importance.png`):

- Size band and nudge matter most, then purchase type, weekend and age.
- Gender gets the **least** weight (4%). That's correct, because the simulator gives gender no effect. The leftover 4% is the model fitting noise.

## Result 2: choosing k (on validation customers only)

Tried k = 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000:

| k | 1 | 5 | 20 | 50 | 100 | **200** | 500 | 1000 |
|---|---|---|---|---|---|---|---|---|
| Habit regret / 100 | 6.03 | 5.87 | 4.60 | 3.85 | 3.54 | **3.51** | 3.60 | 3.70 |
| Money regret / 100 (₹) | 826 | 559 | 421 | 368 | 347 | **342** | 354 | 361 |

- **k = 200 is best in both modes.** Our first grid stopped at 50 and picked its edge, so we widened it. Picking the edge of a grid means the true best might lie beyond it.
- Regret rises again above 200: trusting the model too much makes it slow to learn how each person differs.
- A high k makes sense here because each person has thousands of purchases, so even 200 imaginary answers get outweighed in their frequent situations.

## Result 3: the final test (458 test customers; 150 per seed × 5 seeds)

### Habit mode (most yeses). Target: beat always-round-up's 6.5
| Strategy | Yes-rate | Habit regret / 100 ↓ |
|---|---|---|
| oracle | 29.0% | 0 |
| **thompson_xgb (k = 200)** | **24.7%** | **4.37** ± 0.22 |
| model_greedy (model only, never learns) | 24.1% | 4.94 ± 0.31 |
| always_round_up | 22.5% | 6.57 ± 0.43 |
| thompson_global_prior (realistic but generic start) | 21.6% | 7.41 ± 0.19 |
| eps_greedy_0.1 | 21.5% | 7.48 ± 0.17 |
| thompson_habit (flat start) | 20.4% | 8.68 ± 0.21 |

### Money mode (most rupees)
| Strategy | ₹ saved / person / yr | % of best possible | Money regret / 100 ↓ |
|---|---|---|---|
| oracle_money | ₹37,566 | 100% | 0 |
| **thompson_xgb_money (k = 200)** | **₹34,523** | **91.9%** | **₹315** ± 12 |
| model_greedy_money | ₹34,322 | 91.4% | ₹326 ± 14 |
| thompson_money (flat start) | ₹31,060 | 82.7% | ₹699 ± 14 |
| thompson_global_prior_money | ₹30,840 | 82.1% | ₹734 ± 9 |
| ucb1_money | ₹29,895 | 79.6% | ₹821 ± 18 |
| eps_greedy_0.1_money | ₹21,382 | 56.9% | ₹1,671 ± 36 |
| always_round_up | ₹5,619 | 15.0% | ₹3,136 ± 50 |

Plots: `outputs/step5_regret_habit.png`, `outputs/step5_regret_money.png`.

## What it means

**1. The head start fixed cold start; the target is beaten.**

- Habit regret fell from 8.68 (flat start) to **4.37: 50% lower**, and **34% below always-round-up**.
- Money mode went from 82.7% to **91.9%** of the best possible savings, and money regret fell by 55%.

**2. It's the model's knowledge, not just a "realistic number".** The generic prior (same ~15% everywhere) only reached 7.41 in habit mode. Knowing *which* nudge suits *which* situation and age is what matters.

**3. Does the bandit add anything on top of the model?** We tested this with `model_greedy`, which trusts the model forever and never learns:

- **Habit mode: yes.** Thompson + head start is **12% better** (4.37 vs 4.94). The gain comes from learning each person's own taste, so it builds over time. In the first 700 purchases the curves overlap (see the plot).
- **Money mode: barely.** 91.9% vs 91.4%, and money regret ₹315 vs ₹326. The difference is within seed-to-seed noise (± ₹12–14). Rupee gaps between nudges (₹25 vs ₹250) are so large that personal taste rarely changes which nudge is best for money, so the model alone already gets it right.
- **This is the key honest result.** Personalisation pays when the options are close (habit mode), not when one option dominates (money mode).

**4. Why the head start is fair.**

- The model never saw test customers.
- k was picked on validation customers.
- The prior uses only sign-up info (age, gender), nothing from the person's future.

## Interview questions for this step

1. **What is cold start and how did you fix it?** A new user has no history, so the bandit explores blindly. I trained XGBoost on other users' logged answers and turned its prediction into a Beta prior worth k imaginary answers.
2. **Why log with a random policy?** It covers every nudge in every situation, so the model isn't biased towards whatever an earlier strategy preferred.
3. **AUC is only 0.633. Is that bad?** The ceiling is 0.707 because personal taste and randomness are unpredictable from features. 0.633 closes 64% of the gap from a coin flip to the best possible, and predictions are well calibrated (15.2% vs 15.1%).
4. **Why XGBoost if a table did as well?** In this simulator the shared preferences are categorical and the data plentiful, so a table suffices, and I report that. With real data (more features, continuous values, interactions, sparse cells) a model generalises where a table can't.
5. **How did you choose k without cheating?** On a separate validation group, then reported on untouched test customers. When the first grid's best value was at its edge, I widened the grid.
6. **What does k = 200 mean?** The model's prediction counts as 200 imaginary answers: strong, but outweighed in situations where the person has hundreds of real answers.
7. **Does the bandit still matter if the model is good?** In habit mode yes (12% better than model-only, from personal taste). In money mode it's a tie, because one nudge dominates on rupees and personalisation rarely changes the answer.
8. **Any leakage?** No. Customers are split before anything is trained, the prior uses only sign-up features, and the simulator's true probabilities are stored in the logs only to compute the AUC ceiling, never used as a feature.
