# Step 3: simple strategies first (baselines)

Before building the clever method we measure the simple ones. Otherwise "my method is good" has nothing to be compared against.

## The strategies (`src/nudge/policies.py`)
| Strategy | What it does |
|---|---|
| **oracle** | Cheats: knows each person's hidden truth and always shows their best nudge. Defines "perfect" (regret 0). Impossible in real life |
| **random** | Any nudge, equal chance. Never learns. The floor |
| **always_round_up** | Same nudge for everyone, always. What most real savings apps do |
| **eps_greedy_0.1** | Shows the best-so-far nudge 90% of the time and a random one 10% of the time (tries each nudge once first) |
| **ucb1** | Optimistic: score = yes-rate so far + an uncertainty bonus that shrinks as a nudge gets shown more |

Each strategy keeps a separate scoreboard for each of the 30 situations, and one strategy object serves one person (personalised).

**Fair test:** every person's yes/no coin flips are drawn once and shared by all strategies ("common random numbers"). If two strategies show the same nudge at the same moment, they get the same answer.

## Results (150 customers × 5 seeds, each customer's full 2-year history)
| Strategy | Yes-rate | Regret per 100 nudges ↓ | ₹ saved / person / year | % of oracle's ₹ |
|---|---|---|---|---|
| oracle | 28.6% | 0 | ₹21,000 | 100% |
| **always_round_up** | 22.1% | **6.5** | ₹5,571 | 27% |
| eps_greedy_0.1 | 21.0% | 7.6 | ₹17,757 | 85% |
| ucb1 | 17.5% | 11.1 | ₹15,822 | 75% |
| random | 14.9% | 13.7 | ₹14,353 | 68% |

Spread across seeds is small (e.g. ±0.16 for eps-greedy regret), so these rankings are stable. Full table: `outputs/step3_baselines_summary.csv`. Plot: `outputs/step3_regret_curve.png`.

## What this tells us (2 surprises, both useful)

**Surprise 1: the dumb "always round-up" beats both learning strategies on regret.**
- Each person has 30 situations × 5 nudges = 150 things to learn, but only ~73 purchases per situation in 2 years.
- The learners spend so many of those chances experimenting that they never earn the cost back.
- Round-up is a decent default (best in 46% of situations), so it starts ahead and stays ahead.
- UCB1 does worst among learners. With low yes-rates (10–30%) its uncertainty bonus is huge compared with the differences it's trying to detect, so it over-explores.
- The regret curves are almost straight lines, meaning the learners barely improve within 700 purchases.

**This is exactly the problem steps 4–5 must solve:**
- **Thompson Sampling** explores in proportion to real uncertainty, so it should waste fewer chances than fixed-rate 10% exploration or UCB's big bonuses.
- **The XGBoost head start** means a new person doesn't start from zero: their beliefs begin at what similar people accept, so much less exploring is needed.
- If TS + head start can't beat always_round_up, that's an honest result we'd report. The bar is now clearly set: **6.5 regret per 100 nudges**.

**Surprise 2: yes-rate and money disagree.**
Always round-up gets the most yeses but saves the least money (₹5.6k/yr), while random saves 2.5× more. Average rupees saved per accepted nudge:

| Nudge | Avg ₹ per yes |
|---|---|
| round_up | ₹25 |
| save_20 | ₹20 |
| save_5_percent | ₹69 |
| weekly_challenge | ₹200 |
| skip_next | ₹251 |

So "maximise yeses" and "maximise rupees saved" are **different goals**. This is a design decision for step 4:
- **Habit mode:** maximise the yes-rate. Small wins build the saving habit. This is what we've measured so far.
- **Money mode:** maximise expected rupees = (chance of yes) × (rupees if yes). The rupees are known before showing the nudge; only the chance is unknown. So Thompson Sampling still learns the chance exactly as before and simply multiplies its guess by the amount.

Showing both modes, and the trade-off between them, makes the project much more interesting than a single number.
