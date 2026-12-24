# Step 7: the API and the demo page

The research (Steps 3–6) becomes a working product: a web service a real app could call after every purchase, plus a demo page anyone can try in a browser.

## Architecture (3 layers)

| Layer | File | Job |
|---|---|---|
| Saved model | `models/` (made by `experiments/export_model.py`) | XGBoost model (trained on the 300 train customers), config (k = 200), and the purchase histories of 6 test customers for the demo. ~770 KB, so the app runs **without the 500 MB dataset** |
| Service | `src/nudge/service.py` | Plain Python, no web code: create user, recommend, feedback, simulate. Tested on its own |
| Web API | `api/app.py` (FastAPI) | Thin wrapper: checks inputs, calls the service, turns errors into proper HTTP codes |
| Demo page | `api/static/index.html` | One file, plain JavaScript, no libraries, no internet needed |

**Why split service and API?** The logic can be tested without a web server, and the API could be swapped (e.g. for a message queue) without touching the logic.

## What happens on each call

**`POST /users`** `{age, is_female, mode}`

1. XGBoost predicts P(yes) for all 30 situations × 5 nudges for this kind of person, using **sign-up info only**.
2. Thompson Sampling starts at Beta(200·p̂, 200·(1−p̂)), the head start from Step 5.
3. Returns a `user_id`.

**`POST /nudge`** `{user_id, amount_inr, category, is_weekend}`

1. Work out the situation, e.g. ₹180 food on a Saturday → "food / small / weekend".
2. Compute the rupees each nudge would save on this purchase.
3. Thompson Sampling draws a guess per nudge and picks the best (in money mode, guess × rupees).
4. Return the nudge, a ready-to-show message ("Round ₹180 up to ₹200 and save ₹20?"), a `nudge_id`, and the current beliefs for all 5 nudges in this situation.

**`POST /feedback`** `{user_id, nudge_id, accepted}`

1. Update the belief: a yes adds 1 to α, a no adds 1 to β.
2. Add the rupees to savings if yes.
3. Each `nudge_id` can be answered **once**; a second answer is rejected, so a double tap can't count twice.

**Other endpoints:**

- `GET /users/{id}`: totals.
- `GET /demo/people` and `GET /demo/simulate?person=0&mode=money`: savings curves for smart vs model-only vs always round-up.
- `GET /health`.
- `GET /docs`: FastAPI's automatic interactive documentation.

**Input checks:**

- Age must be 18–100 and the amount positive.
- Category must be one of the 5 groups.
- Wrong input returns **422**; an unknown user or nudge returns **404**.

## The demo page

The page is styled like an editorial finance product: warm paper background, serif headlines, thin rules instead of boxes, one green accent. It has four parts:

1. **Hero.** One line on what it does, plus the three headline results (91.9% of best savings, 6.2× round-up, −51% regret).
2. **Try it on yourself.** You fill in two sentences instead of a form: "I'm **23** years old, **a man**, and I'd like to **save as much as I can**" and "I just spent ₹**2,600** on **shopping** on a **weekend**". Press *Pay* and the nudge appears like a notification ("Join this week's ₹200 savings challenge?"), with *Yes, save ₹200* and *Not now*. After you answer it says how its estimate moved, e.g. "rose from 31% to 32%". A **ledger** lists every purchase, the nudge shown and what you saved.
3. **What it believes.** For each of the 5 nudges in this situation:

    - a thin line for the 90% range (shorter = more sure)
    - a dot for the best estimate
    - an orange tick for the XGBoost head start
    - rupees if yes, and how often it was tried and accepted

    When you answer, the line and dot slide to their new place.

4. **Two years, replayed.** Pick one of 6 sample people and a goal. A chart shows cumulative savings for learned nudges, model-only and always round-up, with names at the line ends and a hover readout for any date. Underneath are the totals, e.g. person 1 (a 76-year-old man): **₹38,570 vs ₹15,959 with always round-up (2.4×)**. Results differ by person: the 6.2× in Step 6 is the average over many test customers. A "show as a table" option lists the same numbers.

![screenshot](img/demo.png)

![screenshot](img/demo_replay.png)

Add `#auto` to the URL (`http://localhost:8000/#auto`) to make the page play a short demo by itself.

**A nice live example:** a 23-year-old man makes a ₹2,600 weekend shopping purchase, and the app suggests the **₹200 weekly challenge**. That's what the model learned: young people like challenges, a big weekend purchase is a good moment, and in money mode ₹200 at 31% beats 5% of ₹2,600 (₹130 at 30%).

## Run it
```
.venv/Scripts/python experiments/export_model.py           # once: saves models/
.venv/Scripts/python -m uvicorn api.app:app --port 8000    # then open http://localhost:8000
```

## Tests (`tests/test_api.py`, 7 tests; 36 in total)

- a new user's beliefs start exactly at the model's prediction with strength 200
- recommend → feedback updates the belief count and the savings; the same nudge can't be answered twice
- the round-up message wording is correct
- the simulation: smart saves more than always round-up
- the HTTP flow end to end (create → nudge → feedback → totals)
- error codes (404 unknown user, 422 bad age / negative amount / unknown category, bad demo person)

## Design decisions and limits
| Decision | Why / limit |
|---|---|
| State kept in memory | Fine for a demo; restarting the server forgets users. Per user it's only 300 numbers (α, β for 150 pairs), so production would use Redis or any database |
| Sign-up features only for the head start | No data leakage, and works for a brand-new user |
| One `nudge_id` per recommendation | Feedback is tied to exactly what was shown; protects against double counting |
| Model loaded once at start-up | Each recommendation is just 5 random draws and an argmax: microseconds |
| No login / security | It's a demo. A real service needs authentication, rate limits, and consent for using spending data |
| Sample data bundled | 6 test customers' synthetic purchases (from the Kaggle dataset), only for the simulation demo |

## Interview questions for this step

1. **Walk me through a request.** Purchase → situation → rupees per nudge → Thompson draws → nudge + message + `nudge_id` → user answers → feedback updates α or β and the savings.
2. **How would you scale it?** Stateless API servers behind a load balancer, with user state (300 numbers each) in Redis. Recommendations are cheap. Retrain the XGBoost model offline from logged data, e.g. weekly.
3. **What if feedback never arrives?** The pending nudge just stays unanswered and the beliefs don't change. In production you'd expire it after a while and could treat it as "ignored".
4. **How do you prevent double counting?** Each recommendation has a one-time `nudge_id`; a second answer returns 404.
5. **Why FastAPI?** Type-checked inputs (pydantic) give automatic 422 errors and automatic interactive docs at `/docs`, with very little code.
