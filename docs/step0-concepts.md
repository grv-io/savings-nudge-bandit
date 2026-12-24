# Step 0: the 3 ideas behind this project

## 1. Multi-armed bandit (the problem type)
Imagine a row of slot machines ("one-armed bandits"). Each pays out at a different, unknown rate. You have a limited number of pulls. Every pull is both:
- a chance to **earn** (pull the machine you currently think is best), and
- a chance to **learn** (pull a machine you're unsure about, which might be even better).

Leaning too far towards earning means you might lock onto a mediocre machine forever. Leaning too far towards learning wastes pulls on bad machines. This tension is called **explore vs exploit**.

**In our app:** the "machines" (arms) are the 5 nudges (round-up, save ₹20, save 5%, weekly challenge, skip next). A "pull" is showing one nudge after a purchase. The "payout" is the person saying **yes**.

## 2. Regret (how we score a strategy)
For each choice: regret = (yes-chance of the best nudge here) − (yes-chance of the nudge we actually showed).
- Picked the best nudge → regret 0.
- Picked a nudge with 10% chance when the best had 30% → regret 0.20.

Adding regret up over time gives the cost of learning. A good strategy's total regret **flattens out**, because once it has learned it stops making mistakes. A bad strategy's regret keeps climbing in a straight line.

We can only compute regret because our users are simulated and we know their hidden truth. Real apps can't measure it directly, which is why this kind of research is done in simulation first.

## 3. Thompson Sampling (the method we will build in step 4)
For every nudge, keep a **belief** about its yes-rate as a curve (a Beta distribution):
- Start: a flat curve, meaning "no idea, 0–100% all equally likely".
- After each **yes**, the curve shifts right; after each **no**, it shifts left. As evidence piles up, it gets narrower (more confident).

To choose: draw one random guess from each nudge's curve and show the nudge with the highest guess.
- Nudges we're **unsure** about have wide curves, so they sometimes produce high guesses and get tried. That's exploration, and it happens automatically.
- Nudges we're **sure** are bad have narrow, low curves, so they almost never win and stop being tried.
- No settings to tune. It explores exactly as much as its uncertainty justifies.

## The word "contextual"
The best nudge depends on the **situation**: a round-up suits a ₹180 food order, while "save 5%" suits a ₹4,000 shopping bill. So we keep separate beliefs per situation (context): purchase type (5) × size (3) × weekday/weekend (2) = **30 situations**.

## The XGBoost head start (step 5, preview)
A brand-new user starts with flat curves, so the app knows nothing on day one ("cold start"). We'll train a model on many past users to predict yes-chances from visible features (purchase type, size, day, age group), then start each new user's curves at that prediction instead of flat.
