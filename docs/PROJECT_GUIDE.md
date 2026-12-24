# Savings Nudge Bandit: the complete project guide (Steps 0–7)

Everything built so far, why each decision was made, every result, and the questions an interviewer is likely to ask, with answers. Read it once end to end; after that, use sections 19–20 for revision.

## 1. The pitch

**30 seconds:** "After every purchase, my system suggests one small way to save: round up, save ₹20, save 5%, a weekly challenge, or skip the next similar purchase. It learns which suggestion each person actually accepts in each situation, using a contextual multi-armed bandit with Thompson Sampling. New users get a head start from an XGBoost model trained on other people's answers. On 1.84 million transactions with simulated users, tested on 458 customers it had never seen, it captured 92% of the best possible savings: 6.2× what the 'always round up' approach most apps use would save. It runs as a FastAPI service with a live demo page."

**One line for the résumé header:** Personalised savings nudges that learn from yes/no feedback (contextual Thompson Sampling + XGBoost head start, served with FastAPI).

## 2. The problem and why it matters

- People want to save but don't, because "save ₹5,000 this month" feels like a big decision and gets postponed.
- Small, well-timed asks work better: right after a purchase, ask for a tiny amount.
- **But one nudge doesn't fit everyone.** A round-up feels natural after a ₹180 snack and silly after a ₹4,000 bill. Young people may like challenges; older people may prefer simple automatic round-ups.
- So the system must **learn, from yes/no answers only**, which nudge works for each person in each situation, and learn fast, because every wrong suggestion is a missed chance to save.
- This is a textbook **explore vs exploit** problem, which is what multi-armed bandits solve.

## 3. How the whole system works

1. A purchase happens (e.g. ₹180, food, Saturday).
2. It's mapped to a **situation**: purchase type × size × weekday/weekend, giving 30 possible situations.
3. The strategy (e.g. Thompson Sampling) looks at its beliefs for this person and this situation and picks **one of 5 nudges**. From Step 5 on, a new person's beliefs don't start blank: they start from what an XGBoost model predicts for people of the same age and gender.
4. The (simulated) person says yes or no.
5. The strategy **updates** its belief from the answer.
6. If yes, the rupees go to savings.
7. Repeat for every purchase in the person's 2-year history.

We then score each strategy by **regret** (how far it falls short of perfect), **yes-rate** and **rupees saved**. In Step 7 the same loop runs live behind an API: steps 1–3 are `POST /nudge`, and steps 5–6 are `POST /feedback`.

## 4. The data

**Source:** Kaggle "Credit Card Transactions Fraud Detection" (by kartik2112). Two CSVs (fraudTrain + fraudTest), 1,852,394 rows. It's **synthetic** (computer-generated) US card data covering 1 Jan 2019 – 31 Dec 2020, with 14 merchant categories.

**Cleaning (`src/nudge/data.py`):**

| What | Why |
|---|---|
| Removed 9,651 fraud rows | A thief's spending isn't the customer's behaviour |
| That removed 91 "customers" entirely | Their cards had only fraud rows (~10 each), so they were fake customers |
| Dropped names, address, card number; card → anonymous id 0..907 | Not needed; privacy hygiene |
| Amount × 22 → rupees | Purchasing-power-style rate, not the market rate (~₹85). A $5 coffee becomes a ₹110 snack, i.e. how the purchase *feels* in India |
| Age at purchase from date of birth → 3 groups | young < 30, middle 30–55, senior > 55 |
| Sorted each customer's purchases by time | The strategy must live through them in order, like a real app |

**After cleaning:** 1,842,743 purchases from **908 customers**. Every customer has at least 723 purchases; the median is 2,181 and the maximum 4,380.

| Purchase type | Count | Size band | Count |
|---|---|---|---|
| shopping | 505,889 | small (< ₹400) | 584,194 |
| lifestyle | 385,989 | medium (₹400–2,000) | 868,518 |
| food | 369,190 | big (> ₹2,000) | 390,031 |
| home | 336,618 | | |
| travel | 245,057 | Weekend share | 32.8% |

Customers by age group: 443 middle, 301 senior, 164 young.

## 5. Situations (contexts)

The 14 raw categories are grouped into 5 types:

| Type | Raw categories |
|---|---|
| food | food_dining, grocery_pos, grocery_net |
| shopping | shopping_pos, shopping_net, misc_pos, misc_net |
| travel | gas_transport, travel |
| lifestyle | entertainment, personal_care, health_fitness |
| home | home, kids_pets |

**Situation = type (5) × size band (3) × weekday/weekend (2) = 30 situations.** Each gets a number: `context = type×6 + band×2 + weekend`.

**Why only 30?** Every extra split means less data per situation. With ~2,180 purchases per person, 30 situations give **~73 purchases per situation**, which is already a tight learning budget. More detail (e.g. 7 weekdays, hour of day) would make it worse.

## 6. The 5 nudges (the "arms")

| # | Nudge | Rupees saved if yes | Average ₹ per yes |
|---|---|---|---|
| 0 | round_up | Gap to the next ₹50 (an exact multiple saves ₹10) | ₹25 |
| 1 | save_20 | ₹20 | ₹20 |
| 2 | save_5_percent | 5% of the purchase, min ₹5, max ₹500 | ₹69 |
| 3 | weekly_challenge | ₹200 | ₹200 |
| 4 | skip_next | The purchase amount, capped at ₹300 | ₹251 |

The rupee amount is known **before** showing the nudge; only the yes/no is uncertain. That fact is what makes money mode possible.

## 7. Simulated people

**Why simulate?** No public dataset records "person was shown a savings nudge and said yes/no". Apps like Jar or Acorns don't release this data. So we create people with **hidden preferences**.

**How a person decides (`src/nudge/simulator.py`):** chance of yes = sigmoid(score), where

score = base appeal of the nudge + purchase-type effect + size effect + weekend effect + age-group effect + **personal taste**

- The first five parts are the same for everyone with the same visible features (e.g. "round-ups suit small food purchases", "challenges land better on weekends", "young people like challenges").
- **Personal taste** is random per person (normal distribution, standard deviation 0.6) and invisible from their data. Only watching *their* answers reveals it.
- **Why this split matters:** a model trained on many users (Step 5, XGBoost) can learn the shared part; only the bandit can learn the personal part. That's what lets Step 5 test whether a head start helps.
- The hidden truth is fixed by a "world seed" (0), so every experiment faces the same people.

**Sanity check (first 300 customers):**

| | round_up | save_20 | save_5% | challenge | skip_next |
|---|---|---|---|---|---|
| Average yes-chance | 21.5% | 16.3% | 14.3% | 11.1% | 11.2% |
| Share of situations where it's the best nudge | 46.4% | 18.9% | 18.0% | 9.0% | 7.7% |

- Average yes-chance over all nudges is 14.9%. If everyone always got their best nudge, it would be 28.2%.
- The average gap between the best and second-best nudge is 9.8 percentage points, which is small and hard to learn. Individual chances range from 0.3% to 73.9%.
- **Key insight:** round-up is the most popular nudge but the best choice in only 46% of situations, so "one nudge for everyone" can't be optimal.

**Honest caveat:** the effect sizes are **assumptions**, chosen to be plausible, not measured from real people. They're all listed openly (Appendix A), so anyone can change them and re-run. Testing bandits on simulated users is standard practice; the real test would be an A/B test with real users.

## 8. The core concepts (with the maths)

### 8.1 Multi-armed bandit

- **Arms:** the choices (our 5 nudges). **Pull:** show one. **Reward:** 1 for yes, 0 for no.
- **Explore vs exploit:** use the best-known option, or try a less-known one that might be better?
- **Contextual:** the best arm depends on the situation, so we keep separate statistics per situation (30 × 5 = 150 per person).
- **Personalised:** one learner object per person.

### 8.2 Regret: how we score

- **Habit regret** of one choice = p(best nudge) − p(shown nudge), where p is the true yes-chance in that moment.
- **Money regret** = max over nudges of [p × ₹] − [p × ₹] of the shown nudge, i.e. expected rupees left on the table.
- We report it "per 100 nudges" (average × 100).
- We use **expected** regret (from the true probabilities), not realised yes/no outcomes, so luck in coin flips doesn't add noise. This is often called *pseudo-regret*.
- Regret is only measurable in simulation, because we know the truth.
- **Shape matters:** a strategy that keeps making mistakes has a straight-line cumulative regret; a learning one flattens over time.

### 8.3 Beta distribution

- **Beta(α, β)** is a curve over 0–1 describing belief about a yes-rate.
- With α = 1 + yeses and β = 1 + nos: mean = α / (α + β). More data makes the curve narrower.
- **Conjugacy:** Beta prior + yes/no data gives a Beta posterior again. Updating is just +1 to α or β, with no heavy maths.

![](img/beta_curves.png)

### 8.4 Thompson Sampling

- For each nudge in the current situation, **draw one random guess** from its Beta curve. Show the nudge with the highest guess.
- **Uncertain** nudges (wide curves) sometimes produce high guesses, so they get explored. **Proven-bad** nudges (narrow, low curves) almost never win.
- Equivalent view: each nudge is shown with probability equal to the probability that it's the best (*probability matching*).
- **Money mode:** multiply each guess by the nudge's rupees and pick the highest expected rupees.

![](img/ts_one_decision.png)

### 8.5 The other strategies
| Strategy | Rule | Weakness |
|---|---|---|
| Random | Uniform choice | Never learns |
| Always round-up | Always nudge 0 | Ignores person and situation |
| ε-greedy (ε = 0.1) | Try each nudge once, then best observed rate with probability 0.9, random with 0.1 | Wastes 10% of chances forever |
| UCB1 | Pick the highest (rate + √(2·ln N / n)), where N = shows in the situation and n = shows of that nudge | The bonus is huge relative to 10–30% rates, so it over-explores |
| Oracle | Knows the true chances, picks the best | Impossible in reality; defines "perfect" (regret 0) |

Money versions: ε-greedy uses rate × ₹; UCB1 uses min(rate + bonus, 1) × ₹; the money oracle picks max p × ₹.

## 9. Experiment design (how we made the comparison fair)

- **Sampling:** each seed randomly picks 150 of the 908 customers. 5 seeds gives 750 customer-runs per strategy.
- **Each strategy lives through each customer's full 2-year history**, one nudge per purchase. A fresh learner is created per customer.
- **Common random numbers:** for every purchase we pre-draw one random number per nudge. A person says yes to nudge *a* if that number < p(a). All strategies share these draws, so if two show the same nudge at the same moment, they get the same answer. Differences then come from the strategies, not luck.
- **Reporting:** average over customers within each seed, then mean ± standard deviation across the 5 seeds. A small std means the ranking is stable.
- **Regret curves** are plotted over the first 700 purchases, because every customer has at least 723, so all of them can be averaged at every point.
- **Runtime:** Step 3 ≈ 1.5 min; Step 4 ≈ 3 min (pure Python loop, ~1.5M decisions per strategy).
- **Tests:** 22 automatic checks (pytest) for data mapping, rupee rules, simulator validity, and each strategy's behaviour on a toy problem with a known answer.

## 10. Step 3 results: baselines

(150 customers × 5 seeds; ₹ saved is per person per year)

| Strategy | Yes-rate | Habit regret / 100 ↓ | ₹ saved / yr |
|---|---|---|---|
| oracle (habit) | 28.6% | 0 | ₹20,999 |
| **always_round_up** | 22.1% | **6.51** ± 0.94 | ₹5,571 |
| eps_greedy_0.1 | 21.0% | 7.56 ± 0.16 | ₹17,757 |
| ucb1 | 17.5% | 11.09 ± 0.20 | ₹15,822 |
| random | 14.9% | 13.73 ± 0.28 | ₹14,353 |

![](../outputs/step3_regret_curve.png)

**Surprise 1: the "dumb" fixed strategy beats both learners on habit regret.**

- Each person has 150 (situation, nudge) pairs to learn but only ~73 purchases per situation.
- The learners spend their budget experimenting and never earn it back.
- Round-up is a strong default (best in 46% of situations), so it starts ahead and stays ahead.
- UCB1 is worst among the learners because its confidence bonus dwarfs the small differences it's trying to detect.

**Surprise 2: yeses ≠ money.**

- Round-up gets the most yeses but saves the least (~₹25 per yes).
- Random saves 2.5× more because it often shows the ₹200–250 nudges.
- So "maximise yeses" (habit) and "maximise rupees" (money) are **different goals**, which led to the two modes.

## 11. Step 4 results: Thompson Sampling

**The code (`src/nudge/policies.py`):**

```python
def beliefs(self, context):
    alpha = self.prior_yes[context] + self.accepts[context]
    beta  = self.prior_no[context]  + (self.shows[context] - self.accepts[context])
    return alpha, beta

def select(self, context, step, values=None):
    alpha, beta = self.beliefs(context)
    guesses = self.rng.beta(alpha, beta)      # one random guess per nudge
    if self.mode == "money":
        guesses = guesses * values            # expected rupees
    return self._argmax(guesses)              # ties broken randomly
```

Update: the base class counts shows and yeses after each answer, and those counts *are* α and β. `prior_yes` / `prior_no` default to 1 (flat Beta(1,1)); Step 5 will set them from a model.

**Fairness fix:** every learner also got a money version, so each mode compares like with like.

### Money mode (goal: most rupees)
| Strategy | ₹ saved / yr | % of best possible | Money regret / 100 ↓ |
|---|---|---|---|
| oracle_money | ₹38,825 | 100% | 0 |
| **thompson_money** | **₹32,111** | **82.7%** | **₹697** ± 11 |
| ucb1_money | ₹30,553 | 78.7% | ₹845 ± 24 |
| eps_greedy_0.1_money | ₹22,383 | 57.7% | ₹1,639 ± 23 |
| random | ₹14,353 | 37.0% | ₹2,302 ± 29 |
| always_round_up | ₹5,571 | 14.3% | ₹3,115 ± 45 |

![](../outputs/step4_regret_money.png)

**Thompson Sampling wins money mode clearly:**

- It has 18% less money regret than UCB1-money and 57% less than ε-greedy-money.
- It saves 5.8× what always-round-up saves.
- The seed-to-seed spread is tiny.
- Why: the rupee gaps between nudges are large (₹25 vs ₹250), so the right answer becomes clear quickly. TS concentrates on it smoothly, while ε-greedy keeps wasting 10% at random.

### Habit mode (goal: most yeses)
| Strategy | Yes-rate | Habit regret / 100 ↓ |
|---|---|---|
| always_round_up | 22.1% | **6.51** |
| eps_greedy_0.1 | 21.0% | 7.56 |
| thompson_habit | 20.0% | 8.70 ± 0.18 |
| ucb1 | 17.5% | 11.09 |

![](../outputs/step4_regret_habit.png)

**TS loses in habit mode, and we diagnosed why (`experiments/diagnose_ts_prior.py`, 60 customers × 3 seeds):**

| Strategy | Habit regret / 100 ↓ |
|---|---|
| always_round_up | 6.32 ± 0.55 |
| TS, realistic prior Beta(0.3, 1.7) | **7.39** ± 0.18 |
| ε-greedy | 7.44 ± 0.45 |
| TS, realistic prior ×5, Beta(0.75, 4.25) | 7.61 ± 0.30 |
| TS, flat prior Beta(1,1) | 8.49 ± 0.34 |

- **Cause:** the flat prior Beta(1,1) has a **mean of 50%**, but real yes-rates are about 15%, so untested nudges look far better than they are. TS keeps re-checking all 5 nudges in all 30 situations until enough nos accumulate. With only ~73 purchases per situation and ~10-point gaps, that exploration never pays back.
- **Evidence:** a weak, realistic prior ("nudges usually get ~15% yes", worth just 2 imaginary answers, identical everywhere and with **no information about the person or situation**) cuts regret by 13% and ties ε-greedy. A stronger prior (×5) is slightly worse, because it takes longer to override where the truth differs.
- **Why nothing beats round-up yet:** every learner starts each person's 150 beliefs from scratch, with no sharing across people. Beating a strong default needs a smarter start, which is Step 5.

## 12. Step 5: the XGBoost head start (fixing cold start)

**The problem.** In Step 4 every new person started with flat beliefs, Beta(1,1), for 150 (situation, nudge) pairs. The bandit wasted many chances re-learning what other people's answers already show, e.g. "round-ups suit small food purchases".

**The fix, in 4 parts** (`src/nudge/head_start.py`):

1. **Split customers three ways (never overlapping):** 300 train (teach the model), 150 validation (measure it and choose settings), 458 test (final scores only).
2. **Logs from "past users":** run a random strategy on the train customers, recording every nudge and yes/no. That gives 620,402 logged answers. Random logging shows every nudge in every situation, so the data isn't biased towards one strategy's favourites.
3. **XGBoost** predicts P(yes) from nudge, purchase type, size band, weekday/weekend, age and gender. It can only learn the **shared** part of preferences: personal taste is invisible from these features, by design.
4. **The head start:** for a new person, predict P(yes) for all 150 pairs from **sign-up info only** and start Thompson Sampling at **Beta(k·p̂, k·(1 − p̂))**. The mean is the prediction, and **k = how many imaginary answers the prediction is worth**.

**How good is the model?** On 150 validation customers (309,352 answers):

| Measure | Value | Meaning |
|---|---|---|
| AUC, XGBoost | **0.633** | Ranks yeses above nos (0.5 = coin flip) |
| AUC ceiling (true hidden chances) | 0.707 | The best any model could reach: personal taste and luck are unpredictable |
| AUC, simple lookup table | 0.638 | A per-(nudge, situation, age group) average does as well here |
| Predicted vs actual yes-rate | 15.2% vs 15.1% | Well calibrated |
| Brier score | 0.124 | Squared error of the probabilities |

- 0.633 closes **64% of the gap** between a coin flip and the best possible.
- **Honest finding:** a lookup table matches XGBoost, because the simulated preferences are simple categories with plenty of data. XGBoost's advantage would appear with many, continuous or sparse features, as real data has.
- Feature importance: size band and nudge matter most, and gender least (4%). That's correct, because the simulator gives gender no effect.

**Choosing k** (validation customers only; tried 1 to 1000): **k = 200** is best in both modes. Regret rises again above 200, because the bandit then trusts the model too much and is slow to learn the person. The first grid stopped at 50 and picked its edge, so it was widened.

**Result (test, 5 seeds):**

- Habit regret fell from 8.68 (flat start) to **4.37**: 50% lower and 34% below always-round-up. **The target is beaten.**
- Money mode went from 82.7% to **91.9%** of the best possible savings.
- A generic "15% everywhere" prior only reached 7.41, so what helps is the model knowing *which* nudge suits *which* situation.
- **Does the bandit still add anything?** It was compared with `model_greedy`, which trusts the model forever and never learns. Habit mode: yes, 12% better (personal taste matters when options are close). Money mode: a tie, because one nudge usually dominates on rupees.

## 13. Step 6: final experiments, savings growth, robustness

**Part 1: final scoreboard** (458 test customers, 150 per seed × **10 seeds**):

| Habit mode | Regret / 100 ↓ | First 100 purchases | Last quarter |
|---|---|---|---|
| **thompson_xgb (k = 200)** | **4.34** ± 0.21 | 5.33 | **3.74** |
| model_greedy (never learns) | 4.90 | 4.97 | 4.87 |
| always_round_up | 6.67 | | |
| eps_greedy_0.1 | 7.68 | 12.93 | 6.04 |
| thompson_habit (flat start) | 8.78 | 13.25 | 6.59 |
| ucb1 | 11.24 | | |
| random | 14.08 | | |

| Money mode | ₹ saved / person / yr | % of best | Regret / 100 ↓ |
|---|---|---|---|
| oracle_money | ₹37,178 | 100% | 0 |
| **thompson_xgb_money** | **₹34,160** | **91.9%** | **₹317** ± 21 |
| model_greedy_money | ₹33,910 | 91.2% | ₹331 ± 29 |
| thompson_money (flat start) | | 82.6% | ₹699 |
| ucb1_money | | 78.9% | |
| eps_greedy_0.1_money | | 57.0% | |
| always_round_up | ₹5,543 | 14.9% | |

**How to read the learning-speed columns:** the head start begins slightly behind model-only (5.33 vs 4.97), because it is checking the model against the person's real answers. By the last quarter it is **23% better** (3.74 vs 4.87). Model-only never improves.

![](../outputs/step6_regret_habit.png)

**Part 2: what the savings grow into** (2 years of each person's deposits; growth is an illustrative assumption):

| Strategy | Saved in 2 yrs | Grown at steady 7% | Market median (P10–P90) |
|---|---|---|---|
| **thompson_xgb_money** | ₹68,273 | ₹72,842 | **₹76,026** (₹65,242 – ₹88,400) |
| always_round_up | ₹11,079 | ₹11,820 | ₹12,336 |
| oracle_money | | | ₹82,809 |

The market case uses 1,000 simulated paths with 12% average return and 15% volatility. Over 2 years most of the difference comes from **saving more**, not from returns.

![](../outputs/step6_savings_growth.png)

**Part 3: robustness. What if people differ more or less than assumed?** The simulator's taste_sd (how much each person differs from others like them) was varied from its default 0.6; the model was retrained in each world, with k kept at 200.

| Habit regret / 100 | taste_sd 0.3 | 0.6 | 1.0 | 1.5 |
|---|---|---|---|---|
| always_round_up | 3.33 | 6.75 | 13.32 | 22.60 |
| model_greedy | **1.30** | 5.12 | 12.00 | 21.95 |
| thompson_habit (cold start) | 7.40 | 8.56 | 10.22 | **11.31** |
| thompson_xgb (k = 200) | 1.51 | **4.42** | **9.60** | 16.54 |

- **People very similar:** the model alone is nearly perfect.
- **People very different:** the model falls apart. With k = 200 the head start trusts it too much and loses to plain Thompson Sampling.
- **Follow-up:** re-choosing k on validation customers in the taste_sd 1.5 world picked **k = 5**. On test the head start then **won again**: habit regret 9.12 vs 11.31 for cold start (16.53 with k = 200), and money 88.2% vs 87.0%.
- **Lesson:** how much to trust the model must itself be learned from data. This is the honest answer to "what if your simulator is wrong?".

![](../outputs/step6_robustness.png)

## 14. Step 7: the API and the demo page

**Architecture:**

| Layer | File | Job |
|---|---|---|
| Saved model | `models/` (from `experiments/export_model.py`) | XGBoost model, config (k = 200), and 6 test customers' purchases for the demo. ~770 KB, so the app runs **without the 500 MB dataset** |
| Service | `src/nudge/service.py` | Plain Python: create user, recommend, feedback, simulate. Tested on its own |
| Web API | `api/app.py` (FastAPI) | Thin wrapper: checks inputs, calls the service, returns proper HTTP errors |
| Demo page | `api/static/index.html` | One file, plain JavaScript, no libraries |

**The endpoints:**

1. `POST /users {age, is_female, mode}`: XGBoost predicts all 150 P(yes) values for this person, and Thompson Sampling starts at Beta(200·p̂, 200·(1 − p̂)). Returns a `user_id`.
2. `POST /nudge {user_id, amount_inr, category, is_weekend}`: works out the situation and the rupees each nudge would save, then Thompson Sampling picks one. Returns the nudge, a ready-to-show message ("Round ₹180 up to ₹200 and save ₹20?"), a one-time `nudge_id`, and the current beliefs.
3. `POST /feedback {user_id, nudge_id, accepted}`: a yes adds 1 to α and a no adds 1 to β; rupees are added to savings if yes. Each `nudge_id` can be answered only once, so a double tap can't count twice.
4. Also `GET /users/{id}` (totals), `GET /demo/simulate` (savings curves for three strategies on a real 2-year history), `GET /health`, and `GET /docs`, FastAPI's automatic interactive documentation.

Bad input (age outside 18–100, a negative amount, an unknown category) returns **422**; an unknown user or nudge returns **404**.

**The demo page** (editorial style: paper background, serif type, one green accent): you fill in two sentences ("I'm 23 years old, a man… I just spent ₹2,600 on shopping on a weekend"), press Pay, and answer the nudge. A ledger records each purchase, and for each nudge you can watch its 90% range line, best-estimate dot and XGBoost head-start tick move. "Two years, replayed" shows one sample person's real history under smart nudges, model-only and always-round-up; for person 1 that's ₹38,570 vs ₹15,959 (2.4×). Adding `#auto` to the URL plays a short demo by itself.

![screenshot](img/demo.png)

**A good live example to mention:** a 23-year-old man makes a ₹2,600 weekend shopping purchase, and the app suggests the ₹200 weekly challenge. In money mode, ₹200 at a 31% chance beats 5% of ₹2,600 (₹130) at 30%.

**Limits:** users are kept in memory, so they're lost on restart; that's fine for a demo, and production would keep the 300 numbers per user in Redis or a database. There is no login, rate limiting or consent flow, which a real service needs.

**Run:** `.venv/Scripts/python -m uvicorn api.app:app --port 8000`, then open http://localhost:8000.

## 15. Key design decisions and why

| Decision | Why |
|---|---|
| Simulated responses | No public nudge-response data exists, and simulation makes regret measurable |
| Shared vs personal parts in the simulator | Lets Step 5 test a population-learned head start honestly |
| 30 situations, not more | ~73 purchases per situation is already tight; more splits starve learning |
| ₹22 per $ (purchasing power) | Purchases should *feel* Indian; market-rate conversion would inflate amounts 4× |
| Per-person learners | The project is about personalisation |
| Expected (pseudo) regret | Removes coin-flip noise from the score |
| Common random numbers | Fair head-to-head comparison |
| 5 seeds, mean ± std | Shows the ranking isn't luck |
| Money versions of every baseline | Otherwise TS-money would "win" just by optimising the right goal |
| Reporting the habit-mode loss | Honest negative results build credibility, and it found a real cause |
| Pure numpy, no bandit library | Every line is explainable; the core is ~10 lines |
| Train / validation / test split by customer | The model and k are always judged on people they've never seen |
| Random-policy logs for training | Every nudge appears in every situation, so the model isn't biased |
| Prior from sign-up info only | Works for a brand-new user, and no leakage from their future |
| k chosen on validation, grid widened at the edge | Avoids tuning on test; a best value at a grid edge may lie beyond it |
| Model-only baseline (model_greedy) | Shows whether the bandit adds anything on top of the model |
| 10 seeds for final numbers | Tighter error bars for the headline result |
| Robustness sweep over taste_sd | Tests the result when the simulator's key assumption is wrong |
| Service layer separate from the API | Logic testable without a web server; API is a thin wrapper |
| Bundle the model + a small sample | The app deploys without the 500 MB dataset |

## 16. Limitations (say these before the interviewer does)

1. **Simulated users.** Effect sizes are assumptions. Real people may behave differently, e.g. getting tired of nudges ("fatigue"), changing over time, or being influenced by the wording.
2. **Synthetic, US-based transactions.** The amounts were rescaled, but spending patterns aren't Indian. The data isn't real customers either.
3. **Stationary preferences.** Each person's tastes never change in the simulation. Real tastes drift; a fix is discounting old evidence.
4. **One nudge per purchase, always.** A real app would sometimes show nothing, to avoid annoying people.
5. **Sharing across people is only through the head start.** The bandit itself doesn't pool information across situations (a hierarchical or logistic bandit would). The best trust level k also depends on how much people differ, so it has to be re-tuned on real data (Step 6, Part 3).
6. **Money mode ignores affordability.** Pushing ₹250 "skip next" nudges may not suit everyone; a product would add limits.
7. **A real launch would need an A/B test** with real users and ethics/consent considerations (nudging people's money behaviour).
8. **The demo API keeps users in memory** and has no login; production needs a database, authentication and rate limits.
9. **XGBoost didn't beat a lookup table** on this simulated data; its value would show only with richer real features.

## 17. What comes next

- **Step 8:** deploy the API + demo for free (e.g. Render or Hugging Face Spaces) so a recruiter can click a link, write the final README, and freeze the résumé bullets.
- **If there were more time:** nudge fatigue and changing tastes (discount old evidence), a "show nothing" option, a logistic or hierarchical bandit that shares across situations, and validation on real logged bandit data (e.g. the Open Bandit Dataset).

## 18. Code map and how to run

| File | What it does |
|---|---|
| `src/nudge/data.py` | Cleans Kaggle CSVs into time-ordered purchases with situation ids |
| `src/nudge/nudges.py` | The 5 nudges and the rupee rules (single and vectorised) |
| `src/nudge/simulator.py` | Hidden-preference people; all assumptions listed at the top |
| `src/nudge/policies.py` | Random, AlwaysRoundUp, EpsilonGreedy, UCB1, Oracle, ThompsonSampling, ModelGreedy |
| `src/nudge/runner.py` | Plays one strategy through one person; computes habit and money regret, rupees |
| `src/nudge/experiment.py` | Shared loop: many customers × seeds; summary table; savings growth |
| `src/nudge/head_start.py` | Customer split, random-policy logs, XGBoost model, Beta prior |
| `src/nudge/growth.py` | Steady 7% and Monte Carlo market growth of deposits |
| `src/nudge/service.py` | The live service: create user, recommend, feedback, simulate |
| `api/app.py`, `api/static/index.html` | FastAPI wrapper and the demo page |
| `experiments/run_baselines.py`, `run_step4.py`, `diagnose_ts_prior.py` | Steps 3–4 |
| `experiments/run_step5.py` | Model metrics, k sweep on validation, test results |
| `experiments/run_step6.py`, `retune_k_high_diversity.py` | Final 10-seed results, growth, robustness |
| `experiments/export_model.py` | Saves `models/` for the API |
| `tests/test_core.py`, `tests/test_api.py` | 36 tests |

**Run:**

1. `cd src && ../.venv/Scripts/python -m nudge.data` (builds the dataset once)
2. `.venv/Scripts/python experiments/run_step6.py` (final results)
3. `.venv/Scripts/python experiments/export_model.py`, then `.venv/Scripts/python -m uvicorn api.app:app --port 8000`
4. `.venv/Scripts/python -m pytest`

## 19. Résumé bullets (final numbers)

- Built a contextual multi-armed bandit (Beta-Bernoulli Thompson Sampling) that personalises micro-savings nudges across 30 spending situations, evaluated on 1.84M transactions from 908 customers with simulated users.
- Fixed cold start with an XGBoost acceptance model (AUC 0.633 vs a 0.707 ceiling, well calibrated) used as a Beta prior. On 458 held-out customers this captured 91.9% of oracle savings (₹34.2k per user per year, 6.2× a fixed round-up) and cut yes-rate regret 51% vs a cold-start bandit (10 seeds).
- Stress-tested the simulator's key assumption: when users were far more diverse, the fixed prior over-trusted the model, and re-tuning its strength on validation data restored a 19% lead over a cold-start bandit.
- Served the policy as a FastAPI service (user creation, nudge, feedback, simulation endpoints; 36 tests) with an interactive demo page showing live belief updates.

## 20. Interview question bank

### About the project
**Q1. What does your project do?**
After each purchase it picks one of 5 savings nudges and learns, from yes/no answers, which nudge each person accepts in each situation. It's a contextual bandit solved with Thompson Sampling.

**Q2. Why is this a bandit problem and not ordinary supervised learning?**
We only see the outcome of the nudge we **showed**; we never learn what would have happened with the others (partial feedback). We also have to act while learning, so every exploration has a cost. Supervised learning assumes all labels are available and doesn't handle the explore–exploit trade-off.

**Q3. Why not just A/B test the 5 nudges?**
An A/B test finds the single best nudge on average and wastes traffic on losers for the whole test. A bandit adapts as it goes, moving traffic to winners, and can be personal and situation-specific. Our results show the best nudge differs by situation and person (round-up is best in only 46% of situations).

**Q4. What is your main result?**
On 458 test customers the model never saw (10 seeds), Thompson Sampling with the XGBoost head start saved ₹34,160 per person per year in money mode: 91.9% of the theoretical best and 6.2× always-round-up. In habit mode its regret was 4.34 per 100 nudges vs 6.67 for round-up and 8.78 for a cold-start bandit. Over 2 years that's about ₹76k invested vs ₹12k with round-up.

**Q5. What didn't work?**
In habit mode TS lost to always-round-up and ε-greedy. I traced it to the flat Beta(1,1) prior (mean 50% vs real ~15%) causing over-exploration across 150 beliefs per person. A realistic weak prior cut regret by 13%, which led to the Step 5 head start. Two more honest negatives: XGBoost was no better than a simple lookup table on this simulated data, and the fixed k = 200 lost when people were made much more diverse (fixed by re-tuning k on validation).

### Data and simulation
**Q6. Where does your data come from?**
A Kaggle synthetic card-transaction dataset (kartik2112): 1.85M rows, 999 cards, 2019–2020. I removed fraud rows and personal fields, converted to rupee-equivalents, and built situations. The nudge responses are simulated.

**Q7. If the responses are simulated, aren't your results meaningless?**
They show how the methods compare under stated, plausible assumptions, which is the standard first step for bandit research before live tests. The assumptions are explicit and editable, and the comparison is fair (same people, same coin flips). What it can't prove is real-world uplift; that needs an A/B test.

**Q8. Why did 91 customers disappear?**
Their cards had only fraud transactions (~10 each), so they weren't real customers.

**Q9. Why ₹22 per dollar and not ₹85?**
I wanted purchases to feel like Indian purchases, so I used a purchasing-power-style rate. At ₹85, a coffee would become ₹400+, which distorts the size bands and the rupee rules.

**Q10. How did you design the simulated people?**
A logistic model: shared effects (nudge, purchase type, size, weekend, age group) plus a random personal taste per person per nudge. Shared parts can be learned from other users; the personal part only from that person. Yes-rates average 15%, ranging 0.3% to 74%.

**Q11. How do you know your simulator isn't biased towards your method?**
The parameters were fixed before running Thompson Sampling and weren't tuned to make it win; in fact TS **lost** in habit mode. The same world and coin flips are used for every strategy.

### Theory
**Q12. Explain explore vs exploit with an example.**
Ordering your usual dish (exploit) vs trying a new one that might be better (explore). Too much exploiting can lock you onto a mediocre choice; too much exploring wastes meals.

**Q13. What is regret?**
The gap between the reward of the best action and the action taken, summed over time. We use expected regret from the true probabilities. Good algorithms have regret that grows slowly (logarithmically); bad ones grow linearly.

**Q14. Why the Beta distribution?**
It lives on 0–1 like a probability, and it's conjugate to Bernoulli (yes/no) data: posterior = Beta(α + yeses, β + nos). Updates are trivial.

**Q15. What's the mean and how does confidence grow?**
Mean = α / (α + β). Variance shrinks roughly as 1 / (α + β), so more answers give a narrower curve.

**Q16. Explain Thompson Sampling in two sentences.**
Sample a plausible yes-rate for each nudge from its posterior and play the highest sample. Uncertain arms get explored naturally, and exploration fades as evidence accumulates.

**Q17. How is UCB different?**
UCB is deterministic: it adds an uncertainty bonus and picks the highest optimistic score ("optimism in the face of uncertainty"). TS is randomised (probability matching). Both have strong guarantees; TS often does better in practice, and in our money mode TS beat UCB1 by 18% on regret.

**Q18. Why did UCB1 do so badly in habit mode?**
Its bonus √(2 ln N / n) is large relative to yes-rates of 10–30% with ~10-point gaps, so it keeps exploring for a long time. UCB1's bonus is designed for rewards in [0,1] without knowledge of the variance; tuned variants (UCB-V, KL-UCB) would be tighter.

**Q19. Why does ε-greedy waste chances?**
It explores at a fixed 10% forever, even when it's sure, so ~10% of nudges are random, and most random choices aren't the best.

**Q20. What is a prior and why did it matter?**
The starting belief before data. Beta(1,1) has mean 50%, which is optimistic here (true ~15%), so TS over-explores. A weak realistic prior Beta(0.3, 1.7) matches reality without carrying information about the person.

**Q21. What's a contextual bandit, and how is yours implemented?**
The best arm depends on observed features (context). Mine is the simplest form: a separate Beta-Bernoulli bandit per discrete situation (30). More advanced versions share information across contexts with a model (e.g. linear or logistic TS), which is the direction of Step 5.

### Experiment design
**Q22. What are common random numbers and why use them?**
The same random coin flips for all strategies. It removes luck from comparisons: if two strategies show the same nudge at the same time, they get the same answer.

**Q23. Why 5 seeds and standard deviations?**
To show the results aren't a fluke of one sample. For example, money regret is ₹697 ± 11 for TS vs ₹845 ± 24 for UCB1; the gap is far bigger than the spread.

**Q24. Why plot only the first 700 purchases?**
Every customer has at least 723, so every customer contributes at every point of the curve. Otherwise the curve's tail would be averaged over fewer customers.

**Q25. Why expected regret instead of counting actual yeses?**
Actual yeses include coin-flip noise; expected regret uses the true probabilities, so it measures decision quality directly with less variance.

**Q26. How did you make the money-mode comparison fair?**
I gave ε-greedy and UCB1 money versions (estimate × rupees, optimistic estimate capped at 1 × rupees), so all strategies optimise the same goal.

### Results and product
**Q27. Habit mode or money mode for a real product?**
It's a business decision: habit mode maximises engagement, money mode maximises savings. A middle path is money mode with a minimum yes-rate, or a reward blending both.

**Q28. Why does round-up get the most yeses but save the least?**
It's easy to accept but saves ~₹25. Skip-next and challenges save ₹200–250 but are accepted less often.

**Q29. Is 91.9% of the oracle good?**
The oracle knows each person's hidden preferences from day one, which is impossible. A cold-start bandit reached 82.7%; with the head start it reaches 91.9%, versus 14.9% for the industry-style fixed nudge. The remaining gap is mostly personal taste, which has to be learned from each person's own answers.

**Q30. How would you deploy this?**
I built it (Step 7). FastAPI: POST /users creates a person with the XGBoost head start; POST /nudge with the purchase returns a nudge and a one-time id; POST /feedback with yes/no updates the person's counts (just α and β per situation and nudge, i.e. 300 numbers per user). For production: user state in Redis or a database, authentication, then an A/B test against the current fixed nudge measuring savings and opt-out rates.

**Q31. How does it scale?**
Each decision is 5 Beta draws plus an argmax, i.e. microseconds. State is 150 pairs of counts per user. The simulation ran ~1.5M decisions per strategy in pure Python in about 20 seconds.

**Q32. What would you improve?**

1. Learn k per user segment, or let it adapt online.
2. Share information across situations and people (hierarchical or logistic TS).
3. Model nudge fatigue and changing tastes (discounting).
4. Allow "no nudge".
5. Validate on real logged bandit data (e.g. the Open Bandit Dataset) and with an A/B test.

**Q33. What ethical issues are there?**
Nudging money behaviour needs consent, transparency and easy opt-out. Money mode shouldn't push people into savings they can't afford; add caps and affordability checks.

### Honesty questions
**Q34. Did you build this yourself? Did you use AI?**
Answer truthfully. Say what you decided and understood, which tools you used (including any AI coding assistant), and walk through any file on request. Interviewers mainly test whether you understand the work, which is what this guide is for. Never claim more than you did.

**Q35. What was the hardest part?**
Interpreting the habit-mode loss: realising the flat prior was over-optimistic, and proving it with a controlled diagnostic instead of tuning until TS "won".

### Step 5–7 questions
**Q36. What is cold start and how did you fix it?**
A new user has no history, so the bandit explores blindly. I trained XGBoost on other users' logged answers and turned its prediction into a Beta prior worth k imaginary answers: Beta(k·p̂, k·(1 − p̂)).

**Q37. Why train on random-policy logs?**
Random logging shows every nudge in every situation, so the model learns about all of them. Logs from a smart strategy would mostly contain its favourite nudges, which biases the model.

**Q38. AUC is only 0.633. Is that bad?**
No. The ceiling is 0.707, because personal taste and coin-flip luck can't be predicted from features. 0.633 closes 64% of the gap from a coin flip, and the predictions are well calibrated (15.2% predicted vs 15.1% actual).

**Q39. Why XGBoost if a lookup table did as well?**
Here the shared preferences are a few categories with plenty of data, so a table suffices, and I report that. With real data (more features, continuous values, interactions, sparse cells) a tree model generalises where a table can't.

**Q40. How did you pick k without cheating?**
On separate validation customers, then reported once on untouched test customers. When the first grid's best value was at its edge (50), I widened the grid and found 200.

**Q41. Does the bandit still matter if the model is good?**
In habit mode yes: 23% better than model-only by the end, because it learns each person's own taste. In money mode it's a tie, because one nudge usually dominates on rupees, so personal taste rarely changes the answer.

**Q42. Why does the head start look worse than model-only in the first 100 purchases?**
It's still checking the model's advice against the person's real answers, and that exploration costs a little early. Model-only never explores, so it never improves either.

**Q43. What if your simulator's assumptions are wrong?**
I tested that. When people were much more different from each other, k = 200 over-trusted the model and lost to a cold-start bandit. Re-choosing k on validation data picked k = 5 and the head start won again (9.12 vs 11.31). So the trust level must be learned from real data, and with real users I would re-tune it.

**Q44. What did the savings-growth part show?**
Over 2 years smart nudges saved about ₹68k per person vs ₹11k for round-up, which grows to roughly ₹76k vs ₹12k at the market median. Most of the difference comes from saving more, not from returns. The growth rates are illustrative assumptions.

**Q45. Why 10 seeds in Step 6?**
For tighter error bars on the headline numbers. The ranking didn't change from 5 seeds, which is itself evidence that it isn't luck.

**Q46. Walk me through an API request.**
Purchase → situation id → rupees per nudge → Thompson draws (× rupees in money mode) → nudge, message and one-time nudge_id → the user answers → /feedback adds 1 to α or β and adds rupees to savings.

**Q47. How do you stop double counting and bad input?**
Each recommendation has a one-time nudge_id; answering it twice returns 404. Pydantic models validate the input (age 18–100, a positive amount, one of 5 categories) and return 422 automatically.

**Q48. Why separate the service from the API?**
The logic can be tested without a web server, and the web layer could be swapped for a queue or a batch job without touching the logic.

**Q49. How would it scale, and how often would you retrain?**
Recommendations are microseconds: 5 Beta draws and an argmax. API servers are stateless behind a load balancer, and user state (300 numbers) lives in Redis. Retrain XGBoost offline from logged data, e.g. weekly, and re-check k on validation each time.

**Q50. Why can't the model see the user's past spending?**
The head start uses only sign-up info (age, gender), so it works for a brand-new user and can't leak anything from the future. Each person's actual behaviour is what the bandit learns afterwards.

## 21. Glossary

| Term | Meaning |
|---|---|
| Arm | One choice the algorithm can make (a nudge) |
| Context / situation | What's known when choosing (purchase type, size, weekend) |
| Reward | 1 if yes, 0 if no (habit); rupees if yes (money) |
| Regret | Shortfall from the best choice; lower is better |
| Prior / posterior | Belief before data / after data |
| Beta(α, β) | Belief curve for a probability; α ≈ yeses + 1, β ≈ nos + 1 |
| Conjugate prior | A prior that stays the same family after updating |
| Oracle | A strategy that knows the truth; defines perfect |
| Seed | A number fixing randomness, for reproducibility |
| Common random numbers | Shared random draws across compared strategies |
| Pseudo-regret | Regret computed from true probabilities, not outcomes |
| Cold start | No data yet for a new user |
| AUC | How well a model ranks positives above negatives (Step 5) |
| Calibration | Predicted probabilities match real frequencies (15.2% vs 15.1%) |
| Brier score | Average squared error of predicted probabilities |
| Head start / informative prior | Beliefs that start from a model's prediction instead of flat |
| k (prior strength) | How many imaginary answers the model's prediction is worth |
| Train / validation / test | Learn on one group, choose settings on another, report on a third |
| Model greedy | Always follow the model; never learn (ablation baseline) |
| taste_sd | How much one person differs from others like them (simulator) |
| Monte Carlo | Many random simulations to see a range of outcomes (P10–P90) |
| API / endpoint | A URL other programs call; e.g. POST /nudge |
| FastAPI / pydantic | Python web framework / input-validation library |
| 404 / 422 | HTTP "not found" / "invalid input" |

## Appendix A: simulator assumptions (score added to the logit)

Base appeal: round_up −1.6, save_20 −1.9, save_5% −2.1, challenge −2.3, skip_next −2.4.

| Nudge | food | shop | travel | lifestyle | home | small | medium | big | weekday | weekend | young | middle | senior |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| round_up | +0.5 | 0 | −0.2 | +0.2 | −0.1 | +0.4 | 0 | −0.5 | 0 | 0 | −0.1 | 0 | +0.4 |
| save_20 | 0 | +0.2 | 0 | +0.1 | 0 | −0.2 | +0.2 | 0 | 0 | +0.1 | 0 | +0.1 | 0 |
| save_5% | −0.3 | +0.5 | +0.3 | 0 | +0.2 | −0.6 | 0 | +0.6 | 0 | 0 | +0.1 | +0.1 | −0.2 |
| challenge | 0 | −0.1 | +0.3 | +0.2 | 0 | 0 | 0 | 0 | −0.2 | +0.5 | +0.6 | 0 | −0.5 |
| skip_next | +0.3 | +0.2 | −0.5 | +0.4 | −0.3 | +0.4 | 0 | −0.6 | +0.1 | −0.3 | +0.4 | 0 | −0.3 |

Personal taste: Normal(0, 0.6) per person per nudge. Probability = 1 / (1 + e^(−score)).
