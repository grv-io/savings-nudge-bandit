"""Step 7 prep: save what the live API needs, so it can run without the 500 MB dataset.

  models/xgb_acceptance.json   the XGBoost model (trained on the 300 TRAIN customers, as in step 5)
  models/config.json           head-start strength k (chosen on validation in step 5) + model metrics
  models/demo_purchases.parquet  purchase histories of 6 TEST customers, for the demo's simulation button

Run: .venv/Scripts/python experiments/export_model.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nudge import data  # noqa: E402
from nudge.head_start import make_logs, split_customers, train_model  # noqa: E402
from nudge.simulator import Population  # noqa: E402

OUT = ROOT / "models"
OUT.mkdir(exist_ok=True)

df = data.load()
train_ids, _, test_ids = split_customers(df["customer_id"].unique())
pop = Population(int(df["customer_id"].max()) + 1, world_seed=0)
model = train_model(make_logs(df, train_ids, pop, seed=0))
model.save_model(OUT / "xgb_acceptance.json")

metrics = json.loads((ROOT / "outputs" / "step5_model_metrics.json").read_text())
config = {"k_habit": 200, "k_money": 200, "world_seed": 0,
          "note": "k chosen on validation customers in step 5; model trained on the 300 train customers",
          "model_metrics": metrics}
(OUT / "config.json").write_text(json.dumps(config, indent=2))

demo_ids = sorted(test_ids)[:6]
cols = ["customer_id", "ts", "category", "group", "group_idx", "band_idx", "is_weekend", "context",
        "amt_inr", "age", "age_group", "is_female"]
demo = df[df["customer_id"].isin(demo_ids)][cols]
demo.to_parquet(OUT / "demo_purchases.parquet", index=False)
print("saved", [p.name for p in OUT.iterdir()], "| demo rows:", len(demo), "customers:", demo_ids)
