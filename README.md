# Savings Nudge Bandit

After every purchase, the app suggests one small way to save (round up, save ₹20, save 5%, weekly challenge, skip the next one). It **learns which nudge each person actually accepts** in each situation, using contextual Thompson Sampling with an XGBoost head start, and measures that against simpler strategies.

> Steps 0–7 are done: research, final experiments, and a working API + demo page. Deployment (step 8) is next.

**Live demo:** coming soon (deploying on Render's free tier; the first visit after a quiet spell takes about a minute while the server wakes up).

**Try it locally:** `.venv/Scripts/python -m uvicorn api.app:app --port 8000`, then open http://localhost:8000 (add `#auto` for a self-playing demo). API docs at `/docs`.

**Final results (458 held-out test customers, 10 seeds):**

| | Thompson Sampling + XGBoost head start | Always round-up (what most apps do) |
|---|---|---|
| Money mode: share of best possible savings | **91.9%** (₹34,160 / person / yr) | 14.9% (₹5,543) |
| Habit mode: regret per 100 nudges ↓ | **4.34** (3.74 by the end) | 6.67 |
| 2 years of savings, invested (market median) | **₹76,026** | ₹12,336 |

- The head start fixes cold start: −51% habit regret vs a cold-start bandit.
- It keeps improving where a model alone stays flat: 23% better than model-only by the end in habit mode; tied in money mode.
- It held up in robustness tests, as long as the trust level k is chosen on validation data.

See [step 5](docs/step5-xgboost-head-start.md), [step 6](docs/step6-final-experiments.md) and the [full guide](docs/PROJECT_GUIDE.md).

## Status
| Step | What | Status |
|---|---|---|
| 0 | Concepts: bandits, regret, Thompson Sampling ([docs](docs/step0-concepts.md)) | done |
| 1–2 | Setup, spending data, simulated people ([docs](docs/step1-2-setup-and-data.md)) | done |
| 3 | Baselines: random, always round-up, ε-greedy, UCB1 ([docs](docs/step3-baselines.md)) | done |
| 4 | Contextual Thompson Sampling, habit + money modes ([docs](docs/step4-thompson-sampling.md)) | done |
| 5 | XGBoost acceptance model as a head start ([docs](docs/step5-xgboost-head-start.md)) | done |
| 6 | Final experiments, savings growth, robustness ([docs](docs/step6-final-experiments.md)) | done |
| 7 | FastAPI service + demo page ([docs](docs/step7-api-and-demo.md)) | done |
| 8 | Deploy, results write-up | next |

## Baseline results so far (150 customers × 5 seeds)
| Strategy | Yes-rate | Regret / 100 nudges ↓ | ₹ saved / person / year |
|---|---|---|---|
| oracle (knows the truth) | 28.6% | 0 | ₹21,000 |
| always round-up | 22.1% | 6.5 | ₹5,571 |
| ε-greedy (0.1) | 21.0% | 7.6 | ₹17,757 |
| UCB1 | 17.5% | 11.1 | ₹15,822 |
| random | 14.9% | 13.7 | ₹14,353 |

## Data and honesty notes
- **Spending:** Kaggle "Credit Card Transactions Fraud Detection" (kartik2112). It's synthetic card data, 908 customers, 2019–2020. Fraud rows are removed, and dollars are converted to rupee-equivalents at ₹22/$ (purchasing-power style).
- **Yes/no answers are simulated.** No public data of real nudge responses exists. Simulated people have hidden preferences (listed openly in `src/nudge/simulator.py`), which is what makes regret measurable.

## Run
```
python -m venv .venv && .venv/Scripts/python -m pip install -r requirements.txt
# put fraudTrain.csv + fraudTest.csv from Kaggle kartik2112/fraud-detection into data/raw/
cd src && ../.venv/Scripts/python -m nudge.data && cd ..
.venv/Scripts/python experiments/run_baselines.py      # step 3, ~1.5 min
.venv/Scripts/python experiments/run_step4.py          # step 4, ~3 min
.venv/Scripts/python experiments/run_step5.py          # step 5, ~8 min
.venv/Scripts/python experiments/run_step6.py          # step 6, ~20 min
.venv/Scripts/python experiments/export_model.py       # saves models/ for the API
.venv/Scripts/python -m uvicorn api.app:app --port 8000
.venv/Scripts/python -m pytest                         # 36 tests
```

## Deploy

The repo includes a [Render](https://render.com) blueprint (`render.yaml`). In Render: **New → Blueprint**, pick this repo, deploy. It installs only `requirements-deploy.txt` (no training packages, CPU-only XGBoost) and serves the API and demo page from `models/` (~770 KB), so the 500 MB dataset isn't needed. Demo users live in memory and reset when the free server restarts.
