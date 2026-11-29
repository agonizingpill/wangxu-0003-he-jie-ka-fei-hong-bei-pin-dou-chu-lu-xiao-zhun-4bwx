"""End-to-end behavior of the one-minute overdevelopment early warning."""
from core.db import transaction
from domain.demo_probes import references as demo_references
from domain.live_features import HORIZON_SECONDS
from domain.reference import add_reference
from tests.curve_factory import curve, split_segments

CRACK = 534
DROP = 632
CHECKPOINT = CRACK + HORIZON_SECONDS  # 594


def seed_calibration():
    for body in demo_references():
        with transaction() as conn:
            add_reference(conn, body, seed=True)


def open_live_roast(client, operator, code="BR-TEST-01"):
    response = client.post("/roasts", headers=operator, json={
        "code": code, "blend_code": "BROWN-42", "roaster": "drum-a",
        "roasted_at": "2026-11-29T08:10:00+08:00", "green_weight_g": 3600,
    })
    assert response.status_code == 201, response.text
    response = client.post(f"/roasts/{code}/first-crack", headers=operator,
                           json={"first_crack_seconds": CRACK})
    assert response.status_code == 201, response.text
    return code


def post_segments(client, headers, code, points, sizes):
    for number, chunk in split_segments(points, sizes):
        response = client.post(f"/roasts/{code}/probe-segments", headers=headers, json={
            "segment_no": number, "probe_file": f"seg-{number}.csv", "points": chunk,
        })
        assert response.status_code == 202, response.text
    return response.json()


def test_out_of_order_segments_wait_then_issue_single_warning(client, auth):
    admin, operator = auth("admin"), auth("operator")
    client.post("/blends", headers=admin, json={
        "code": "BROWN-42", "display_name": "木埠午后", "base_origin": "云南普洱·日晒",
        "accent_origin": "危地马拉安提瓜·水洗", "accent_percent": 35})
    seed_calibration()
    code = open_live_roast(client, operator)

    # Hot, fast post-crack curve mirrors the overdeveloped reference centre.
    points = curve(CRACK, DROP, 221.5, exhaust_base=170.0, exhaust_slope=0.12)
    segments = split_segments(points, [15, 14, 14])
    seg_1, seg_2, seg_3 = segments

    # Segment 2 arrives before segment 1: the checkpoint cannot be judged yet.
    r2 = client.post(f"/roasts/{code}/probe-segments", headers=operator, json={
        "segment_no": seg_2[0], "probe_file": "seg-2.csv", "points": seg_2[1]})
    assert r2.status_code == 202
    assert r2.json()["state"] == "collecting"

    r3 = client.post(f"/roasts/{code}/probe-segments", headers=operator, json={
        "segment_no": seg_3[0], "probe_file": "seg-3.csv", "points": seg_3[1]})
    assert r3.json()["state"] == "collecting"

    # The missing first segment completes the window; one and only one warning fires.
    r1 = client.post(f"/roasts/{code}/probe-segments", headers=operator, json={
        "segment_no": seg_1[0], "probe_file": "seg-1.csv", "points": seg_1[1]})
    body = r1.json()
    assert body["state"] == "issued"
    assert body["calibration_passed"] is True
    assert body["checkpoint_seconds"] == CHECKPOINT
    assert body["over_probability"] > 0.5

    with transaction() as conn:
        assert conn.execute(
            "SELECT count(*) AS n FROM roast_warnings WHERE batch_code=%s AND state='issued'",
            (code,)).fetchone()["n"] == 1
        stored = conn.execute("SELECT count(*) AS n FROM roast_probe_segments WHERE batch_code=%s",
                              (code,)).fetchone()["n"]
        assert stored == 3

    detail = client.get(f"/roasts/{code}/warning", headers=operator).json()
    assert detail["state"] == "issued"
    assert detail["evidence"]["segments_used"] == [1, 2, 3]
    assert detail["evidence"]["cutoff_seconds"] == CHECKPOINT
    assert max(point["seconds"] for point in detail["evidence"]["observed_points_in_window"]) <= CHECKPOINT
    assert len(detail["segments"]) == 3


def test_replay_and_retry_never_duplicate_warning(client, auth):
    admin, operator = auth("admin"), auth("operator")
    client.post("/blends", headers=admin, json={
        "code": "BROWN-42", "display_name": "木埠午后", "base_origin": "云南普洱·日晒",
        "accent_origin": "危地马拉安提瓜·水洗", "accent_percent": 35})
    seed_calibration()
    code = open_live_roast(client, operator)
    points = curve(CRACK, DROP, 221.5, exhaust_base=170.0, exhaust_slope=0.12)
    issued = post_segments(client, operator, code, points, [15, 14, 14])
    assert issued["state"] == "issued"
    issued_at = client.get(f"/roasts/{code}/warning", headers=operator).json()["decided_at"]

    # Replaying every segment after the decision returns stored data, replay=True, no new warning.
    for number, chunk in split_segments(points, [15, 14, 14]):
        again = client.post(f"/roasts/{code}/probe-segments", headers=operator, json={
            "segment_no": number, "probe_file": f"seg-{number}.csv", "points": chunk})
        assert again.status_code == 202
        assert again.json()["replay"] is True
        assert again.json()["state"] == "issued"

    detail = client.get(f"/roasts/{code}/warning", headers=operator).json()
    assert detail["decided_at"] == issued_at
    with transaction() as conn:
        assert conn.execute("SELECT count(*) AS n FROM roast_warnings WHERE batch_code=%s",
                            (code,)).fetchone()["n"] == 1
        assert conn.execute("SELECT count(*) AS n FROM roast_probe_segments WHERE batch_code=%s",
                            (code,)).fetchone()["n"] == 3

    # A conflicting replay of an existing segment number is rejected instead of overwriting it.
    conflict = client.post(f"/roasts/{code}/probe-segments", headers=operator, json={
        "segment_no": 1, "probe_file": "seg-1.csv",
        "points": [{"seconds": 0, "bean_celsius": 25.0, "exhaust_celsius": 160.0}]})
    assert conflict.status_code == 409


def test_post_checkpoint_temperatures_never_enter_model(client, auth):
    admin, operator = auth("admin"), auth("operator")
    client.post("/blends", headers=admin, json={
        "code": "BROWN-42", "display_name": "木埠午后", "base_origin": "云南普洱·日晒",
        "accent_origin": "危地马拉安提瓜·水洗", "accent_percent": 35})
    seed_calibration()
    code = open_live_roast(client, operator)

    points = curve(CRACK, DROP, 221.5, exhaust_base=170.0, exhaust_slope=0.12)
    baseline = post_segments(client, operator, code, points, [15, 14, 14])
    assert baseline["state"] == "issued"
    baseline_prob = baseline["over_probability"]

    # A second roast: the checkpoint completes with the first two segments, then a hotter tail
    # segment arrives after the warning already fired and must never reach the model.
    code2 = open_live_roast(client, operator, "BR-TEST-02")
    hot_tail = curve(CRACK, DROP, 221.5, exhaust_base=170.0, exhaust_slope=0.12, end_seconds=900)
    for index, point in enumerate(hot_tail):
        if point["seconds"] > CHECKPOINT:
            point["bean_celsius"] = round(min(245.0, point["bean_celsius"] + 12.0), 2)
            point["exhaust_celsius"] = round(min(285.0, point["exhaust_celsius"] + 10.0), 2)
    first_two, late_segment = hot_tail[:41], hot_tail[41:]
    for number, chunk in ((1, first_two[:21]), (2, first_two[21:])):
        early = client.post(f"/roasts/{code2}/probe-segments", headers=operator, json={
            "segment_no": number, "probe_file": f"seg-{number}.csv", "points": chunk})
        assert early.status_code == 202
    decided = early.json()
    assert decided["state"] == "issued"
    assert decided["over_probability"] == baseline_prob

    late = client.post(f"/roasts/{code2}/probe-segments", headers=operator, json={
        "segment_no": 3, "probe_file": "seg-3.csv", "points": late_segment})
    assert late.status_code == 202
    assert late.json()["state"] == "issued"
    assert late.json()["over_probability"] == baseline_prob

    detail = client.get(f"/roasts/{code2}/warning", headers=operator).json()
    assert max(p["seconds"] for p in detail["evidence"]["observed_points_in_window"]) <= CHECKPOINT
    # All three segments were received, but the post-checkpoint one never fed the model.
    assert [s["segment_no"] for s in detail["segments"]] == [1, 2, 3]
    assert detail["evidence"]["segments_received"] == [1, 2]
    assert detail["evidence"]["segments_used"] == [1, 2]
    assert all(p["seconds"] <= CHECKPOINT for p in detail["evidence"]["observed_points_in_window"])


def test_balanced_curve_withheld_when_over_not_dominant(client, auth):
    admin, operator = auth("admin"), auth("operator")
    client.post("/blends", headers=admin, json={
        "code": "BROWN-42", "display_name": "木埠午后", "base_origin": "云南普洱·日晒",
        "accent_origin": "危地马拉安提瓜·水洗", "accent_percent": 35})
    seed_calibration()
    code = open_live_roast(client, operator)

    points = curve(CRACK, DROP, 203.0, exhaust_base=150.0, exhaust_slope=0.10)
    body = post_segments(client, operator, code, points, [15, 14, 14])
    assert body["state"] == "withheld"
    assert body["calibration_passed"] is True
    detail = client.get(f"/roasts/{code}/warning", headers=operator).json()
    probs = detail["probabilities"]
    assert max(probs, key=probs.get) != "overdeveloped"


def test_warning_blocked_when_calibration_line_fails(client, auth):
    admin, operator = auth("admin"), auth("operator")
    client.post("/blends", headers=admin, json={
        "code": "BROWN-42", "display_name": "木埠午后", "base_origin": "云南普洱·日晒",
        "accent_origin": "危地马拉安提瓜·水洗", "accent_percent": 35})
    # Only one prior day and a handful of references: the existing calibration line cannot pass.
    for body in demo_references():
        if body.roast_day.isoformat() == "2026-11-23":
            with transaction() as conn:
                add_reference(conn, body, seed=True)

    code = open_live_roast(client, operator)
    points = curve(CRACK, DROP, 221.5, exhaust_base=170.0, exhaust_slope=0.12)
    body = post_segments(client, operator, code, points, [15, 14, 14])
    assert body["state"] == "unavailable"
    assert body["calibration_passed"] is False
    detail = client.get(f"/roasts/{code}/warning", headers=operator).json()
    assert "reason" in detail["evidence"]
    assert detail["over_probability"] is None

    # The window is terminal: later segments cannot resurrect a warning.
    follow = client.post(f"/roasts/{code}/probe-segments", headers=operator, json={
        "segment_no": 9, "probe_file": "seg-9.csv",
        "points": [{"seconds": 900, "bean_celsius": 230.0, "exhaust_celsius": 250.0}]})
    assert follow.json()["state"] == "unavailable"


def test_sealing_formal_trace_voids_unissued_warning_but_keeps_issued(client, auth):
    admin, operator = auth("admin"), auth("operator")
    client.post("/blends", headers=admin, json={
        "code": "BROWN-42", "display_name": "木埠午后", "base_origin": "云南普洱·日晒",
        "accent_origin": "危地马拉安提瓜·水洗", "accent_percent": 35})
    seed_calibration()

    # Roast one: a warning is issued and must survive sealing for later review.
    issued_code = open_live_roast(client, operator, "BR-ISSUED")
    hot = curve(CRACK, DROP, 221.5, exhaust_base=170.0, exhaust_slope=0.12)
    assert post_segments(client, operator, issued_code, hot, [15, 14, 14])["state"] == "issued"

    # Roast two: segments are still incomplete at sealing time, so its pending warning is voided.
    pending_code = open_live_roast(client, operator, "BR-PENDING")
    early = [point for point in curve(CRACK, DROP, 203.0) if point["seconds"] <= 300]
    r = client.post(f"/roasts/{pending_code}/probe-segments", headers=operator, json={
        "segment_no": 1, "probe_file": "seg-1.csv", "points": early})
    assert r.json()["state"] == "collecting"

    formal_trace = {
        "probe_file": "br-pending-drum-a.csv", "first_crack_seconds": CRACK,
        "points": curve(CRACK, DROP, 203.0),
    }
    sealed = client.post(f"/roasts/{pending_code}/trace", headers=operator, json=formal_trace)
    assert sealed.status_code == 201, sealed.text
    pending = client.get(f"/roasts/{pending_code}/warning", headers=operator).json()
    assert pending["state"] == "voided"
    issued = client.get(f"/roasts/{issued_code}/warning", headers=operator).json()
    assert issued["state"] == "issued"

    # After sealing, neither new segments nor first-crack declarations are accepted.
    locked = client.post(f"/roasts/{pending_code}/probe-segments", headers=operator, json={
        "segment_no": 2, "probe_file": "seg-2.csv",
        "points": [{"seconds": 320, "bean_celsius": 170.0, "exhaust_celsius": 190.0}]})
    assert locked.status_code == 409
    locked_crack = client.post(f"/roasts/{pending_code}/first-crack", headers=operator,
                               json={"first_crack_seconds": CRACK})
    assert locked_crack.status_code == 409


def test_first_crack_declaration_is_idempotent_and_immutable(client, auth):
    admin, operator = auth("admin"), auth("operator")
    client.post("/blends", headers=admin, json={
        "code": "BROWN-42", "display_name": "木埠午后", "base_origin": "云南普洱·日晒",
        "accent_origin": "危地马拉安提瓜·水洗", "accent_percent": 35})
    response = client.post("/roasts", headers=operator, json={
        "code": "BR-FC-01", "blend_code": "BROWN-42", "roaster": "drum-a",
        "roasted_at": "2026-11-29T08:10:00+08:00", "green_weight_g": 3600})
    assert response.status_code == 201
    first = client.post("/roasts/BR-FC-01/first-crack", headers=operator,
                        json={"first_crack_seconds": CRACK})
    assert first.json()["stored"] is False
    again = client.post("/roasts/BR-FC-01/first-crack", headers=operator,
                        json={"first_crack_seconds": CRACK})
    assert again.status_code == 201 and again.json()["stored"] is True
    conflict = client.post("/roasts/BR-FC-01/first-crack", headers=operator,
                           json={"first_crack_seconds": CRACK + 5})
    assert conflict.status_code == 409


def test_segment_store_is_keyed_naturally_for_manual_backfill(client, auth):
    admin, operator = auth("admin"), auth("operator")
    client.post("/blends", headers=admin, json={
        "code": "BROWN-42", "display_name": "木埠午后", "base_origin": "云南普洱·日晒",
        "accent_origin": "危地马拉安提瓜·水洗", "accent_percent": 35})
    seed_calibration()
    code = open_live_roast(client, operator)
    points = curve(CRACK, DROP, 221.5, exhaust_base=170.0, exhaust_slope=0.12)

    # Out-of-order back-fill of numbered slots with a still-missing segment keeps collecting.
    client.post(f"/roasts/{code}/probe-segments", headers=operator, json={
        "segment_no": 1, "probe_file": "seg-1.csv", "points": points[0:15]})
    client.post(f"/roasts/{code}/probe-segments", headers=operator, json={
        "segment_no": 3, "probe_file": "seg-3.csv", "points": points[29:43]})
    waiting = client.get(f"/roasts/{code}/warning", headers=operator).json()
    assert waiting["state"] == "collecting"

    final = client.post(f"/roasts/{code}/probe-segments", headers=operator, json={
        "segment_no": 2, "probe_file": "seg-2.csv", "points": points[15:29]})
    assert final.json()["state"] == "issued"


def test_overlapping_segment_seconds_are_rejected(client, auth):
    admin, operator = auth("admin"), auth("operator")
    client.post("/blends", headers=admin, json={
        "code": "BROWN-42", "display_name": "木埠午后", "base_origin": "云南普洱·日晒",
        "accent_origin": "危地马拉安提瓜·水洗", "accent_percent": 35})
    seed_calibration()
    code = open_live_roast(client, operator)
    points = curve(CRACK, DROP, 221.5, exhaust_base=170.0, exhaust_slope=0.12)
    client.post(f"/roasts/{code}/probe-segments", headers=operator, json={
        "segment_no": 1, "probe_file": "seg-1.csv", "points": points[0:5]})
    overlap = client.post(f"/roasts/{code}/probe-segments", headers=operator, json={
        "segment_no": 2, "probe_file": "seg-2.csv", "points": points[4:9]})  # repeats seconds=60
    assert overlap.status_code == 409


def test_live_roast_on_other_drum_or_blend_has_no_calibration(client, auth):
    admin, operator = auth("admin"), auth("operator")
    client.post("/blends", headers=admin, json={
        "code": "BROWN-42", "display_name": "木埠午后", "base_origin": "云南普洱·日晒",
        "accent_origin": "危地马拉安提瓜·水洗", "accent_percent": 35})
    client.post("/blends", headers=admin, json={
        "code": "DOCK-17", "display_name": "码头试配", "base_origin": "云南保山·水洗",
        "accent_origin": "哥伦比亚慧兰·水洗", "accent_percent": 25})
    seed_calibration()
    response = client.post("/roasts", headers=operator, json={
        "code": "BR-DRUM-B", "blend_code": "BROWN-42", "roaster": "drum-b",
        "roasted_at": "2026-11-29T08:10:00+08:00", "green_weight_g": 3600})
    assert response.status_code == 201
    client.post("/roasts/BR-DRUM-B/first-crack", headers=operator,
                json={"first_crack_seconds": CRACK})
    points = curve(CRACK, DROP, 221.5, exhaust_base=170.0, exhaust_slope=0.12)
    body = post_segments(client, operator, "BR-DRUM-B", points, [15, 14, 14])
    assert body["state"] == "unavailable"
