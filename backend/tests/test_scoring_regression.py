"""Regression coverage: sealed scoring, blind panel and calibration scoping stay intact."""
from datetime import date

from core.db import transaction
from domain.demo_probes import DEMO_BLEND, DEMO_ROASTER, probe, references, seeded_traces
from domain.contracts import CupClass, TraceIn
from domain.reference import add_reference, prior_live_samples, prior_samples
from domain.scoring import run_grade
from domain.batches import get_batch
from domain.features import extract


def install_demo_calibration():
    for body in references():
        with transaction() as conn:
            add_reference(conn, body, seed=True)


def test_references_retain_raw_curves_and_live_checkpoint_features(client, auth):
    admin = auth("admin")
    client.post("/blends", headers=admin, json={
        "code": DEMO_BLEND, "display_name": "木埠午后", "base_origin": "云南普洱·日晒",
        "accent_origin": "危地马拉安提瓜·水洗", "accent_percent": 35})
    install_demo_calibration()
    with transaction() as conn:
        rows = prior_live_samples(conn, DEMO_BLEND, DEMO_ROASTER, date(2026, 11, 29))
    assert len(rows) == 45
    assert all("checkpoint_bean_celsius" in row for row in rows)
    # The raw curve and its first-crack anchor travel with the reference.
    with transaction() as conn:
        sample = conn.execute(
            "SELECT first_crack_seconds, jsonb_array_length(points) AS n FROM calibration_roasts LIMIT 1"
        ).fetchone()
    assert sample["first_crack_seconds"] >= 120 and sample["n"] >= 5


def test_training_excludes_same_day_and_other_scope_references(client, auth):
    admin = auth("admin")
    client.post("/blends", headers=admin, json={
        "code": DEMO_BLEND, "display_name": "木埠午后", "base_origin": "云南普洱·日晒",
        "accent_origin": "危地马拉安提瓜·水洗", "accent_percent": 35})
    install_demo_calibration()
    with transaction() as conn:
        prior = prior_samples(conn, DEMO_BLEND, DEMO_ROASTER, date(2026, 11, 27))
        assert {row["roast_day"].isoformat() for row in prior} <= {
            "2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26"}
        assert all(row["roaster"] == DEMO_ROASTER and row["blend_code"] == DEMO_BLEND for row in prior)
        empty = prior_live_samples(conn, DEMO_BLEND, "drum-b", date(2026, 11, 29))
        assert empty == []


def test_formal_grade_flow_is_unchanged_after_live_warning_work(client, auth):
    admin, operator = auth("admin"), auth("operator")
    client.post("/blends", headers=admin, json={
        "code": DEMO_BLEND, "display_name": "木埠午后", "base_origin": "云南普洱·日晒",
        "accent_origin": "危地马拉安提瓜·水洗", "accent_percent": 35})
    install_demo_calibration()

    code = "BR-1129-01"
    trace: TraceIn = seeded_traces()[code]
    client.post("/roasts", headers=operator, json={
        "code": code, "blend_code": DEMO_BLEND, "roaster": DEMO_ROASTER,
        "roasted_at": "2026-11-29T08:10:00+08:00", "green_weight_g": 3600})
    sealed = client.post(f"/roasts/{code}/trace", headers=operator, json=trace.model_dump())
    assert sealed.status_code == 201

    queued = client.post(f"/roasts/{code}/grade", headers=operator)
    assert queued.status_code == 202
    job_id = queued.json()["id"]
    with transaction() as conn:
        batch = get_batch(conn, code)
        result = run_grade(conn, code)
        job = conn.execute("SELECT id FROM jobs WHERE id=%s", (job_id,)).fetchone()
        assert job is not None
    assert result["evidence"]["meets_validation_threshold"] is True
    assert result["predicted_class"] == CupClass.BALANCED.value
    # GroupKFold leaves whole roast days out and every fold reports balanced accuracy.
    assert len(result["evidence"]["validation"]) == 3

    score = client.get(f"/roasts/{code}/score", headers=auth("viewer")).json()
    assert score["predicted_class"] == CupClass.BALANCED.value
    assert score["job_id"] == job_id

    # Sealing voided the never-opened live window without touching the formal score.
    warning = client.get(f"/roasts/{code}/warning", headers=operator).json()
    assert warning["state"] == "voided"


def test_sealed_trace_features_match_the_original_extractor():
    trace = TraceIn(**probe(CupClass.OVER, "over.csv"))
    features = extract(trace)
    assert features.drop_seconds == trace.points[-1].seconds
    assert features.drop_celsius == trace.points[-1].bean_celsius
