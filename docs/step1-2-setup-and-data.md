# Steps 1–2: project setup, data, and simulated people

## Step 1: setup
```
savings-nudge-bandit/
  data/raw/          Kaggle CSVs (downloaded, not committed)
  data/processed/    cleaned transactions (rebuilt by code, not committed)
  src/nudge/         the actual code: data, nudges, simulator, policies, runner
  experiments/       scripts that run comparisons and save results
  tests/             automatic checks (pytest)
  outputs/           result tables and plots
  docs/              these explanations
```
Python 3.13 virtual environment in `.venv`, with versions pinned in `requirements.txt`.

**Rebuild from scratch:**
```
.venv/Scripts/python -m pip install -r requirements.txt
# download Kaggle "kartik2112/fraud-detection" CSVs into data/raw/ (kagglehub does this)
cd src && ../.venv/Scripts/python -m nudge.data
```

## Step 2a: the spending data (`src/nudge/data.py`)
**Source:** Kaggle "Credit Card Transactions Fraud Detection" (kartik2112). It's **computer-generated** (simulated) card data, US-based, covering Jan 2019 – Dec 2020.

**What we did to it:**
| Step | Why |
|---|---|
| Dropped the 9,651 fraud rows | A thief's spending isn't the customer's real behaviour |
| This removed 91 "customers" entirely | Those cards had only fraud rows (~10 each), so they're fake customers |
| Removed names, addresses, card numbers → plain customer id 0..907 | We don't need personal data; good practice |
| Dollars × 22 → rupees | A purchasing-power rate (what ₹22 buys in India ≈ what $1 buys in the US), not the market rate (~₹85). It makes a $5 coffee a ₹110 chai-and-snack, which is what it "feels like" |
| 14 categories → 5 groups | food, shopping, travel, lifestyle, home |
| Amount → 3 bands | small < ₹400, medium ₹400–2,000, big > ₹2,000 |
| Weekday / weekend flag | People behave differently on weekends |
| Situation (context) number 0–29 | group × band × weekend |

**Result:** 1,842,743 purchases from 908 customers. Every customer has at least 723 purchases (median ~2,180), which is plenty of history for learning. That's about 73 purchases per person per situation over 2 years.

## Step 2b: simulated people (`src/nudge/simulator.py`)
No public dataset records people accepting or declining savings nudges, so we **create people with hidden preferences**. Each person's chance of saying yes to a nudge is built from:

1. how appealing the nudge is in general (round-up is the most liked)
2. purchase type (round-ups feel natural after food)
3. purchase size (5% of a big bill is meaningful; 5% of ₹60 is silly)
4. weekday vs weekend (challenges land better on weekends)
5. age group (young people like challenges; seniors like simple round-ups)
6. **personal taste**: random, different for every person, and invisible from their data

Parts 1–5 are shared by everyone of the same "type", so a model trained on many users (step 5) can learn them. Part 6 can only be learnt by watching that specific person, which is the bandit's job.

**Sanity check:**
- Average yes-chance is 15%, and 28% if every person were always shown their best nudge.
- Round-up is the single best nudge in only 46% of situations. The rest are won by save ₹20 (19%), save 5% (18%), challenge (9%) and skip-next (8%).
- So "one nudge for everyone" can't be optimal, and that's the gap the project exploits.

**Honest caveat:** these effect sizes are our assumptions, chosen to be plausible, not measured from real people. They're written openly at the top of `simulator.py` so anyone can change them and re-run. This is standard practice for testing bandit methods.
