"""Live overdevelopment warnings from numbered, possibly out-of-order probe segments.

A roast owns at most one warning-ledger row. Segments are idempotent on
(batch_code, segment_no): replays and retries return the stored segment and never re-fire a
warning. The checkpoint model only sees readings up to first crack + 60 seconds; anything
received afterwards is stored but never enters the model. When the formal trace is sealed,
warnings that have not been issued are voided and the warning window closes.
"""
import zlib
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends
from psycopg.types.json import Jsonb

from core.access import allow
from core.db import transaction
from core.errors import DomainError
from domain.batches import get_batch
from domain.contracts import CupClass, FirstCrackIn, ProbeSegmentIn, WarningState
from domain.live_classifier import evaluate_checkpoint
from domain.live_features import HORIZON_SECONDS, extract_live
from domain.reference import prior_live_samples

router = APIRouter(tags=["Live warnings"])
ROASTERY_ZONE = ZoneInfo("Asia/Shanghai")
TERMINAL_STATES = (
    WarningState.ISSUED.value, WarningState.WITHHELD.value,
    WarningState.UNAVAILABLE.value, WarningState.VOIDED.value,
)


def advisory_key(code: str) -> int:
    return zlib.crc32(code.encode()) % 2_000_000_000


def get_ledger(conn, code: str, *, lock: bool = False):
    return conn.execute(
        f"SELECT * FROM roast_warnings WHERE batch_code=%s{' FOR UPDATE' if lock else ''}", (code,)
    ).fetchone()


def ensure_ledger(conn, code: str):
    row = get_ledger(conn, code, lock=True)
    if row is None:
        conn.execute("INSERT INTO roast_warnings(batch_code,state) VALUES (%s,'collecting')", (code,))
        row = get_ledger(conn, code, lock=True)
    return row


def list_segments(conn, code: str):
    return conn.execute("""
        SELECT segment_no,probe_file,points,received_at FROM roast_probe_segments
        WHERE batch_code=%s ORDER BY segment_no
        """, (code,)).fetchall()


def merge_points(segments: list[dict]):
    """Order segments by their numbered slot and concatenate their readings."""
    ordered = sorted(segments, key=lambda segment: segment["segment_no"])
    numbers = [segment["segment_no"] for segment in ordered]
    if numbers != list(range(1, len(numbers) + 1)):
        return None  # A numbered slot is still in flight; wait for the missing segment.
    points = [point for segment in ordered for point in segment["points"]]
    if any(a["seconds"] >= b["seconds"] for a, b in zip(points, points[1:])):
        raise DomainError(409, "Probe segments overlap or their seconds do not increase")
    return points


def sealed_trace_exists(conn, code: str) -> bool:
    return conn.execute("SELECT 1 FROM roast_traces WHERE batch_code=%s", (code,)).fetchone() is not None


def decide(conn, batch, ledger, segments):
    """Run the checkpoint decision once the segments cover first crack + 60 seconds.

    Readings after the checkpoint exist in the segment store but are filtered out before feature
    extraction, so post-checkpoint temperatures never reach the model.
    """
    checkpoint = ledger["first_crack_seconds"] + HORIZON_SECONDS
    points = merge_points(segments)
    if points is None or not points or points[0]["seconds"] != 0 or points[-1]["seconds"] < checkpoint:
        return None  # Readings up to the checkpoint are not all in yet; keep collecting.

    model_points = [point for point in points if point["seconds"] <= checkpoint]
    # Only segments carrying at least one reading at or before the cutoff entered the model.
    contributing = sorted(
        segment["segment_no"] for segment in segments
        if any(point["seconds"] <= checkpoint for point in segment["points"])
    )
    segment_numbers = sorted(segment["segment_no"] for segment in segments)
    base_evidence = {
        "horizon_seconds": HORIZON_SECONDS,
        "segments_used": contributing,
        "segments_received": segment_numbers,
        "cutoff_seconds": checkpoint,
        "observed_points_in_window": model_points,
    }
    try:
        live, interpolation = extract_live(points, ledger["first_crack_seconds"])
        roast_day = batch["roasted_at"].astimezone(ROASTERY_ZONE).date()
        archive = prior_live_samples(conn, batch["blend_code"], batch["roaster"], roast_day)
        result = evaluate_checkpoint(archive, live)
    except DomainError as exc:
        # The probe is complete but the existing calibration line cannot be met honestly.
        conn.execute("""
            UPDATE roast_warnings
            SET state='unavailable', checkpoint_seconds=%s, evidence=%s, decided_at=now()
            WHERE batch_code=%s
            """, (checkpoint, Jsonb({**base_evidence, "reason": exc.detail}), batch["code"]))
        return get_ledger(conn, batch["code"], lock=True)

    will_issue = (result["meets_validation_threshold"]
                  and result["probabilities"][CupClass.OVER.value] == max(result["probabilities"].values()))
    evidence = {**base_evidence, "checkpoint": interpolation, "model": result["evidence"]}
    state = WarningState.ISSUED.value if will_issue else WarningState.WITHHELD.value
    conn.execute("""
        UPDATE roast_warnings
        SET state=%s, checkpoint_seconds=%s, over_probability=%s, probabilities=%s,
            balanced_accuracy=%s, evidence=%s, decided_at=now()
        WHERE batch_code=%s
        """, (state, checkpoint, result["over_probability"], Jsonb(result["probabilities"]),
              result["balanced_accuracy"], Jsonb(evidence), batch["code"]),
    )
    return get_ledger(conn, batch["code"], lock=True)


@router.post("/roasts/{code}/first-crack", status_code=201)
def declare_first_crack(code: str, body: FirstCrackIn, actor=Depends(allow("operator", "admin"))):
    with transaction() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (advisory_key(code),))
        get_batch(conn, code, lock=True)
        if sealed_trace_exists(conn, code):
            raise DomainError(409, "The formal trace is sealed; the live warning window has closed")
        ledger = ensure_ledger(conn, code)
        if ledger["state"] == WarningState.VOIDED.value:
            raise DomainError(409, "The live warning window for this roast is voided")
        if ledger["first_crack_seconds"] is not None:
            if ledger["first_crack_seconds"] != body.first_crack_seconds:
                raise DomainError(409, "First crack timing for this roast is already declared")
            return {"batch_code": code, "first_crack_seconds": body.first_crack_seconds,
                    "state": ledger["state"], "stored": True}
        conn.execute("UPDATE roast_warnings SET first_crack_seconds=%s WHERE batch_code=%s",
                     (body.first_crack_seconds, code))
        return {"batch_code": code, "first_crack_seconds": body.first_crack_seconds,
                "state": WarningState.COLLECTING.value, "stored": False}


@router.post("/roasts/{code}/probe-segments", status_code=202)
def ingest_segment(code: str, body: ProbeSegmentIn, _actor=Depends(allow("operator", "admin"))):
    with transaction() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (advisory_key(code),))
        batch = get_batch(conn, code, lock=True)
        if sealed_trace_exists(conn, code):
            raise DomainError(409, "The formal trace is sealed; probe segments are no longer accepted")
        ledger = ensure_ledger(conn, code)
        if ledger["state"] == WarningState.VOIDED.value:
            raise DomainError(409, "The live warning window for this roast is voided")

        existing = conn.execute(
            "SELECT segment_no,points FROM roast_probe_segments WHERE batch_code=%s AND segment_no=%s",
            (code, body.segment_no),
        ).fetchone()
        replay = existing is not None
        if replay:
            if existing["points"] != [point.model_dump() for point in body.points]:
                raise DomainError(409, "Segment number already exists with different probe readings")
        else:
            conn.execute("""
                INSERT INTO roast_probe_segments(batch_code,segment_no,probe_file,points)
                VALUES (%s,%s,%s,%s)
                """, (code, body.segment_no, body.probe_file,
                      Jsonb([point.model_dump() for point in body.points])),
            )

        response = {"batch_code": code, "segment_no": body.segment_no, "replay": replay}
        if ledger["state"] in TERMINAL_STATES or ledger["first_crack_seconds"] is None:
            current = get_ledger(conn, code)
            return {**response, "state": current["state"],
                    "calibration_passed": _calibration_flag(current),
                    "over_probability": current["over_probability"],
                    "checkpoint_seconds": current["checkpoint_seconds"]}

        updated = decide(conn, batch, get_ledger(conn, code, lock=True), list_segments(conn, code))
        current = updated if updated is not None else get_ledger(conn, code)
        return {**response, "state": current["state"],
                "calibration_passed": _calibration_flag(current),
                "over_probability": current["over_probability"],
                "checkpoint_seconds": current["checkpoint_seconds"]}


def _calibration_flag(ledger):
    if ledger["state"] in (WarningState.COLLECTING.value, WarningState.UNAVAILABLE.value):
        return False if ledger["state"] == WarningState.UNAVAILABLE.value else None
    return bool(ledger["evidence"]["model"]["meets_validation_threshold"])


@router.get("/roasts/{code}/warning")
def warning_detail(code: str, _actor=Depends(allow())):
    with transaction() as conn:
        get_batch(conn, code)
        ledger = get_ledger(conn, code)
        segments = list_segments(conn, code)
        if ledger is None and not segments:
            raise DomainError(404, "No live warning activity for this roast")
        return {
            **(ledger or {"batch_code": code, "state": None}),
            "segments": [
                {"segment_no": segment["segment_no"], "probe_file": segment["probe_file"],
                 "point_count": len(segment["points"]),
                 "from_seconds": segment["points"][0]["seconds"],
                 "to_seconds": segment["points"][-1]["seconds"],
                 "received_at": segment["received_at"]}
                for segment in segments
            ],
        }


def void_pending_warnings(conn, code: str):
    """Close the live window when the formal curve is sealed.

    Issued warnings stay on the ledger for review; every other state (including a completed but
    never-emitted withheld or unavailable decision, or a roast with no activity) becomes voided.
    """
    conn.execute("SELECT pg_advisory_xact_lock(%s)", (advisory_key(code),))
    ledger = get_ledger(conn, code, lock=True)
    if ledger is None:
        conn.execute("INSERT INTO roast_warnings(batch_code,state) VALUES (%s,'voided')", (code,))
    elif ledger["state"] != WarningState.ISSUED.value:
        conn.execute("UPDATE roast_warnings SET state='voided' WHERE batch_code=%s AND state <> 'issued'",
                     (code,))
