"""Step 7: the web API (FastAPI) - a thin wrapper around nudge.service.NudgeService.

Endpoints
  GET  /health                      is it alive
  POST /users      {age, is_female, mode}                 -> new user with an XGBoost head start
  POST /nudge      {user_id, amount_inr, category, is_weekend} -> which nudge to show + message + beliefs
  POST /feedback   {user_id, nudge_id, accepted}           -> learn from yes/no, update savings
  GET  /users/{id}                  totals for a user
  GET  /demo/people                 the sample people available for simulation
  GET  /demo/simulate?person=0&mode=money   savings curves: smart vs model-only vs always round-up
  GET  /                            the demo page (api/static/index.html)
  GET  /docs                        automatic interactive API docs (FastAPI built-in)

Run locally (from the project root):
  .venv/Scripts/python -m uvicorn api.app:app --reload --port 8000
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nudge.data import GROUPS  # noqa: E402
from nudge.service import NudgeService  # noqa: E402

app = FastAPI(title="Savings Nudge Bandit", version="1.0",
              description="Learns which small savings nudge each person accepts (contextual Thompson "
                          "Sampling with an XGBoost head start).")
service = NudgeService(ROOT / "models")
STATIC = Path(__file__).parent / "static"


class NewUser(BaseModel):
    age: int = Field(..., ge=18, le=100)
    is_female: bool = False
    mode: Literal["habit", "money"] = "money"


class Purchase(BaseModel):
    user_id: str
    amount_inr: float = Field(..., gt=0, le=1_000_000)
    category: Literal["food", "shopping", "travel", "lifestyle", "home"]
    is_weekend: bool = False


class Feedback(BaseModel):
    user_id: str
    nudge_id: str
    accepted: bool


def _not_found(e: KeyError):
    raise HTTPException(status_code=404, detail=str(e).strip("'\""))


@app.get("/health")
def health():
    return {"status": "ok", "users_in_memory": len(service.users), "categories": GROUPS}


@app.post("/users")
def create_user(body: NewUser):
    return service.create_user(body.age, body.is_female, body.mode)


@app.post("/nudge")
def nudge(body: Purchase):
    try:
        return service.recommend(body.user_id, body.amount_inr, body.category, body.is_weekend)
    except KeyError as e:
        _not_found(e)


@app.post("/feedback")
def feedback(body: Feedback):
    try:
        return service.feedback(body.user_id, body.nudge_id, body.accepted)
    except KeyError as e:
        _not_found(e)


@app.get("/users/{user_id}")
def user(user_id: str):
    try:
        return service.summary(user_id)
    except KeyError as e:
        _not_found(e)


@app.get("/demo/people")
def demo_people():
    return service.demo_people()


@app.get("/demo/simulate")
def demo_simulate(person: int = 0, mode: Literal["habit", "money"] = "money", seed: int = 0):
    try:
        return service.simulate(person, mode, seed)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
