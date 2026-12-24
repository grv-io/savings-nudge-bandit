# Step 6: final experiments

Three questions:

1. **Final scoreboard:** with more data (10 seeds), on test customers only, which strategy is best, and does it improve while learning?
2. **Savings growth:** what are the saved rupees worth after 2 years if invested?
3. **Robustness:** does the conclusion survive if people differ from their "type" more or less than we assumed?

Scripts: `experiments/run_step6.py` (~15 min), `experiments/retune_k_high_diversity.py` (~4 min). Head-start strength k = 200, chosen on validation customers in Step 5. Nothing here was tuned on test customers.

## Part 1: final scoreboard (458 test customers; 150 per seed × 10 seeds)

### Habit mode (most yeses)
| Strategy | Yes-rate | Regret / 100 ↓ | First 100 purchases | Last quarter of history |
|---|---|---|---|---|
| oracle | 29.1% | 0 | 0 | 0 |
| **thompson_xgb** | **24.7%** | **4.34** ± 0.21 | 5.33 | **3.74** |
| model_greedy (model only) | 24.2% | 4.90 ± 0.30 | **4.97** | 4.87 |
| always_round_up | 22.4% | 6.67 ± 0.41 | 6.76 | 6.55 |
| eps_greedy_0.1 | 21.4% | 7.68 ± 0.20 | 12.93 | 6.04 |
| thompson_habit (cold start) | 20.3% | 8.78 ± 0.19 | 13.25 | 6.59 |
| ucb1 | 17.8% | 11.24 ± 0.22 | 13.59 | 10.18 |
| random | 15.0% | 14.08 ± 0.35 | 14.04 | 14.15 |

**Learning over time** (the last two columns):

- **Model-only stays flat** (4.97 → 4.87). It never learns, so it never improves.
- **Thompson + head start pays a small price early** (5.33 in the first 100 purchases, 7% worse than model-only) because it's checking the model's advice against the person's real answers. It ends **23% better** than model-only (3.74 vs 4.87) and **43% better** than always-round-up (3.74 vs 6.55).
- Cold-start learners start very badly (~13) and only catch up with always-round-up by the end of 2 years. That's the cold-start problem, measured.

### Money mode (most rupees)
| Strategy | ₹ saved / person / yr | % of best possible | Money regret / 100 ↓ |
|---|---|---|---|
| oracle_money | ₹37,178 | 100% | 0 |
| **thompson_xgb_money** | **₹34,160** | **91.9%** | **₹317** ± 21 |
| model_greedy_money | ₹33,910 | 91.2% | ₹331 ± 29 |
| thompson_money (cold start) | ₹30,704 | 82.6% | ₹699 ± 12 |
| ucb1_money | ₹29,344 | 78.9% | ₹831 ± 22 |
| eps_greedy_0.1_money | ₹21,185 | 57.0% | ₹1,679 ± 26 |
| always_round_up | ₹5,543 | 14.9% | ₹3,131 ± 62 |

Thompson + head start saves **6.2× what always-round-up saves**. Against model-only, the gap (₹317 vs ₹331) is smaller than the seed-to-seed spread, so in money mode they're **tied**. That confirms Step 5 with twice the data.

Plots: `outputs/step6_regret_habit.png`, `outputs/step6_regret_money.png`.

## Part 2: what the savings grow into

Every accepted nudge is invested on that purchase's date and left until the end of the 2-year history. There are two views:

- **Steady:** 7% a year, like a conservative fund.
- **Market:** 1,000 simulated markets with 12% average yearly return and 15% yearly volatility, roughly a broad equity index fund. We show the median and the 10–90% range.

These returns are **illustrative assumptions, not forecasts or advice**.

| Strategy | Saved over 2 years | At 7% steady | Market median | Market 10%–90% range |
|---|---|---|---|---|
| oracle_money | ₹74,305 | ₹79,311 | ₹82,809 | ₹71,024 – ₹96,334 |
| **thompson_xgb_money** | **₹68,273** | **₹72,842** | **₹76,026** | ₹65,242 – ₹88,400 |
| model_greedy_money | ₹67,773 | ₹72,336 | ₹75,525 | ₹64,777 – ₹87,856 |
| thompson_money (cold start) | ₹61,366 | ₹65,358 | ₹68,112 | ₹58,576 – ₹79,023 |
| ucb1_money | ₹58,648 | ₹62,414 | ₹65,008 | ₹55,930 – ₹75,368 |
| thompson_habit | ₹32,072 | ₹34,168 | ₹35,618 | ₹30,611 – ₹41,344 |
| always_round_up | ₹11,079 | ₹11,820 | ₹12,336 | ₹10,588 – ₹14,343 |

**In plain words:** over 2 years, the person using the smart nudges ends up with about **₹76k** (median, if invested in the market), against about **₹12k** with always-round-up. That's **₹64k more**, from the same purchases, just by choosing the right nudge at the right moment.

Plot: `outputs/step6_savings_growth.png`.

**Caveats:**

- Two years is short for compounding, so most of the difference comes from saving more, not from returns.
- Money mode assumes people can afford the bigger nudges; a real product needs caps.

## Part 3: robustness (does it hold if people are more or less different?)

The simulator's **taste_sd** controls how much each person differs from others of the same "type" (same age group, same situation). The default is 0.6. We re-ran the world at 0.3 (people very similar), 1.0 and 1.5 (people very different). The XGBoost model was retrained on each world's train customers, but **k stayed at 200** (tuned for 0.6), on purpose, to see what happens when the assumption is wrong. (Test customers, 60 per seed × 3 seeds.)

**Habit regret / 100 (lower = better)**

| Strategy | 0.3 | **0.6** | 1.0 | 1.5 |
|---|---|---|---|---|
| always_round_up | 3.33 | 6.75 | 13.32 | 22.60 |
| model_greedy | **1.30** | 5.12 | 12.00 | 21.95 |
| thompson_habit (cold start) | 7.40 | 8.56 | 10.22 | **11.31** |
| thompson_xgb (k = 200) | 1.51 | **4.42** | **9.60** | 16.54 |

**% of best possible savings (money mode)**

| Strategy | 0.3 | **0.6** | 1.0 | 1.5 |
|---|---|---|---|---|
| model_greedy_money | **97.0** | 92.5 | 85.9 | 79.7 |
| thompson_money (cold start) | 81.5 | 82.1 | 84.4 | **86.8** |
| thompson_xgb_money (k = 200) | 96.1 | 92.4 | **87.8** | 83.8 |

Plot: `outputs/step6_robustness.png`.

**What it shows:**

1. **When people are similar (0.3), the model alone is almost perfect**, and learning adds only a small exploration cost (1.51 vs 1.30). Personalisation isn't needed when everyone of a type behaves alike.
2. **As people get more different, the model-only strategy collapses** towards always-round-up (21.95 vs 22.60 at 1.5), because "what similar people like" stops predicting the individual. Learning matters more and more.
3. **When people are very different (1.5), the head start with k = 200 loses to a cold start.** Trusting the model as much as 200 real answers is too much when individuals stray far from their type. The prior becomes a liability.

**Follow-up: is that the head start's fault, or the wrong k?** (`experiments/retune_k_high_diversity.py`) In the taste_sd = 1.5 world we re-chose k on validation customers, exactly as in Step 5. Validation picked **k = 5** for both modes (weak trust). Then, on test customers:

| Strategy (taste_sd = 1.5) | Habit regret / 100 ↓ | % of best savings |
|---|---|---|
| **thompson_xgb, k = 5 (re-chosen)** | **9.12** ± 0.76 | **88.2%** |
| thompson cold start | 11.31 ± 0.62 | 87.0% |
| thompson_xgb, k = 200 (old) | 16.53 ± 2.43 | 84.0% |

With k chosen properly, the head start **wins again**: 19% lower habit regret than the cold start, and slightly more savings.

**Lesson:** the head start always helps **if its trust level k is learned from data**, because k has to match how different real people are from their type. That's why k is chosen on validation customers, and why a real launch would re-check it on real users. A more advanced version would estimate k automatically from the data (a hierarchical / empirical-Bayes model).

## The overall story after Step 6

1. A cold-start bandit (Steps 3–4) can't beat a good fixed default in the time available: too much to learn per person.
2. A population model (Step 5) gives a strong start but can't personalise; it stays flat.
3. **The combination**, a model-based prior worth k answers plus Thompson Sampling, starts nearly as well as the model and keeps improving. It ends 23% better than model-only in habit mode, matches it in money mode, and saves 6.2× more than the usual fixed nudge.
4. How much to trust the model (k) depends on how alike people are, so it must be chosen from data. When it is, the combination beat the cold start in every world tested.

## Interview questions for this step

1. **Why 10 seeds now?** Final numbers deserve the most data. Spreads are reported, and every key comparison is either well outside the spread (vs round-up, vs cold start) or reported as a tie (vs model-only in money mode).
2. **What does "first 100 vs last quarter" show?** Learning speed. The model-only strategy is flat; Thompson + head start trades a 7% early cost for a 23% gain later.
3. **Why include the robustness test?** The simulator's assumptions are the obvious weak point. The test shows when each method wins and that the conclusions hold once k is chosen from data.
4. **What if real users are very different from each other?** The model alone then performs badly, and k should be small. Our validation procedure picked k = 5 automatically in that world, and the head start still beat the cold start.
5. **Are the growth numbers realistic?** They're illustrative (7% steady; 12% ± 15% market). The key comparison, ₹76k vs ₹12k from the same purchases, comes mostly from saving more, not from returns.
