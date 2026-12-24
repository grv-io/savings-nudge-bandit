"""Step 7: the service and the web API behave as documented."""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.app import app  # noqa: E402
from nudge.nudges import NUDGES  # noqa: E402
from nudge.service import NudgeService  # noqa: E402

client = TestClient(app)


@pytest.fixture(scope="module")
def svc():
    return NudgeService(ROOT / "models", seed=0)


def test_new_user_starts_from_model_predictions(svc):
    uid = svc.create_user(25, False, "habit")["user_id"]
    u = svc.users[uid]
    a, b = u.policy.beliefs(0)
    assert (a + b) == pytest.approx([200] * 5)                 # head start worth k = 200 answers
    assert (a / (a + b)) == pytest.approx(u.p_table[0], abs=1e-6)   # model outputs are float32


def test_recommend_then_feedback_updates_belief_and_savings(svc):
    uid = svc.create_user(30, True, "money")["user_id"]
    rec = svc.recommend(uid, 180.0, "food", is_weekend=True)
    assert rec["nudge"] in NUDGES and "?" in rec["message"]
    assert rec["situation"] == "food / small / weekend"
    arm = NUDGES.index(rec["nudge"])
    before = rec["beliefs"][arm]["shown"]
    out = svc.feedback(uid, rec["nudge_id"], accepted=True)
    assert out["beliefs"][arm]["shown"] == before + 1
    assert out["total_saved_inr"] == pytest.approx(rec["rupees_if_yes"])
    with pytest.raises(KeyError):                               # can't answer the same nudge twice
        svc.feedback(uid, rec["nudge_id"], accepted=True)


def test_round_up_message_is_correct(svc):
    from nudge.service import nudge_message
    assert nudge_message(0, 180.0, 20.0, "food") == "Round ₹180 up to ₹200 and save ₹20?"


def test_simulation_smart_beats_round_up_on_money(svc):
    sim = svc.simulate(0, "money")
    s = sim["series"]
    assert s["smart (Thompson + head start)"]["total_saved_inr"] > s["always round-up"]["total_saved_inr"]
    assert len(s["always round-up"]["cumulative_saved"]) == len(sim["dates"])


# ---------- HTTP layer ----------
def test_http_full_flow():
    assert client.get("/health").json()["status"] == "ok"
    uid = client.post("/users", json={"age": 22, "is_female": False, "mode": "habit"}).json()["user_id"]
    r = client.post("/nudge", json={"user_id": uid, "amount_inr": 2500, "category": "shopping", "is_weekend": False})
    assert r.status_code == 200
    nid = r.json()["nudge_id"]
    f = client.post("/feedback", json={"user_id": uid, "nudge_id": nid, "accepted": False})
    assert f.status_code == 200 and f.json()["nudges_shown"] == 1 and f.json()["total_saved_inr"] == 0
    assert client.get(f"/users/{uid}").json()["nudges_shown"] == 1


def test_http_errors():
    assert client.post("/nudge", json={"user_id": "nope", "amount_inr": 10, "category": "food"}).status_code == 404
    assert client.post("/users", json={"age": 5}).status_code == 422                    # too young
    uid = client.post("/users", json={"age": 40}).json()["user_id"]
    assert client.post("/nudge", json={"user_id": uid, "amount_inr": -5, "category": "food"}).status_code == 422
    assert client.post("/nudge", json={"user_id": uid, "amount_inr": 50, "category": "cars"}).status_code == 422


def test_http_demo_endpoints():
    people = client.get("/demo/people").json()
    assert len(people) == 6
    sim = client.get("/demo/simulate", params={"person": 1, "mode": "habit"}).json()
    assert set(sim["series"]) == {"smart (Thompson + head start)", "model only (never learns)", "always round-up"}
    assert client.get("/demo/simulate", params={"person": 99}).status_code == 422
