"""Checkpoint features for the one-minute post first-crack early-warning model.

Only readings at or before the checkpoint (first crack + 60 seconds) are ever observed.
Temperatures exactly at the checkpoint are linearly interpolated between the two bracketing
probe readings; the development-window exhaust mean uses trapezoidal integration so it stays
independent of how the probe segmented its uploads.
"""
from dataclasses import asdict, dataclass

from core.errors import DomainError

LIVE_FEATURE_NAMES = (
    "first_crack_seconds", "checkpoint_bean_celsius", "post_crack_rise_celsius_per_min",
    "checkpoint_exhaust_celsius", "mean_exhaust_celsius",
)
HORIZON_SECONDS = 60


@dataclass(frozen=True)
class LiveFeatures:
    first_crack_seconds: int
    checkpoint_bean_celsius: float
    post_crack_rise_celsius_per_min: float
    checkpoint_exhaust_celsius: float
    mean_exhaust_celsius: float

    def row(self):
        return tuple(getattr(self, key) for key in LIVE_FEATURE_NAMES)

    def describe(self):
        return asdict(self)


def interpolate(points: list[dict], seconds: int, field: str):
    """Return the probe value at ``seconds`` plus the bracket used to derive it."""
    for point in points:
        if point["seconds"] == seconds:
            return float(point[field]), (seconds, seconds)
    before = max((point for point in points if point["seconds"] < seconds),
                 key=lambda point: point["seconds"], default=None)
    after = min((point for point in points if point["seconds"] > seconds),
                key=lambda point: point["seconds"], default=None)
    if before is None or after is None:
        raise DomainError(409, "Checkpoint readings are not fully covered by the probe segments")
    ratio = (seconds - before["seconds"]) / (after["seconds"] - before["seconds"])
    value = before[field] + ratio * (after[field] - before[field])
    return float(value), (before["seconds"], after["seconds"])


def window_mean_exhaust(points: list[dict], start: int, end: int, end_exhaust: float) -> float:
    """Trapezoidal mean exhaust temperature over [start, end] using interpolated endpoints."""
    start_value, _ = interpolate(points, start, "exhaust_celsius")
    inside = [point for point in points if start < point["seconds"] < end]
    timeline = [(start, start_value), *[(p["seconds"], float(p["exhaust_celsius"])) for p in inside],
                (end, end_exhaust)]
    area = sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(timeline, timeline[1:]))
    return area / (end - start)


def extract_live(points: list[dict], first_crack_seconds: int, horizon: int = HORIZON_SECONDS):
    """Build checkpoint features from a merged, strictly increasing probe timeline."""
    checkpoint = first_crack_seconds + horizon
    if not points or points[0]["seconds"] != 0 or points[-1]["seconds"] < checkpoint:
        raise DomainError(409, "Checkpoint readings are not fully covered by the probe segments")
    if any(a["seconds"] >= b["seconds"] for a, b in zip(points, points[1:])):
        raise DomainError(409, "Merged probe seconds must strictly increase")
    bean_at_crack, crack_bracket = interpolate(points, first_crack_seconds, "bean_celsius")
    bean_at_check, bean_bracket = interpolate(points, checkpoint, "bean_celsius")
    exhaust_at_check, exhaust_bracket = interpolate(points, checkpoint, "exhaust_celsius")
    return LiveFeatures(
        first_crack_seconds=first_crack_seconds,
        checkpoint_bean_celsius=round(bean_at_check, 4),
        post_crack_rise_celsius_per_min=round((bean_at_check - bean_at_crack) * 60 / horizon, 4),
        checkpoint_exhaust_celsius=round(exhaust_at_check, 4),
        mean_exhaust_celsius=round(
            window_mean_exhaust(points, first_crack_seconds, checkpoint, exhaust_at_check), 4),
    ), {
        "checkpoint_seconds": checkpoint,
        "interpolation_brackets": {
            "bean_at_first_crack_seconds": crack_bracket,
            "bean_at_checkpoint_seconds": bean_bracket,
            "exhaust_at_checkpoint_seconds": exhaust_bracket,
        },
    }
