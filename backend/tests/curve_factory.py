"""Deterministic probe-curve builders used across the live-warning tests."""


def bean_profile(seconds, crack_seconds, drop_seconds, drop_celsius, crack_bean=None):
    """Two-slope bean curve: slow drying to first crack, then a steady rise to the drop point."""
    crack_bean = crack_bean if crack_bean is not None else drop_celsius - 11.0
    if seconds <= crack_seconds:
        return round(22.0 + (crack_bean - 22.0) * (seconds / crack_seconds), 2)
    ratio = (seconds - crack_seconds) / (drop_seconds - crack_seconds)
    return round(crack_bean + (drop_celsius - crack_bean) * ratio, 2)


def curve(crack_seconds, drop_seconds, drop_celsius, *, step=15, exhaust_base=150.0,
          exhaust_slope=0.10, end_seconds=None):
    """Probe readings on a fixed grid, optionally extending past the drop point."""
    last = end_seconds if end_seconds is not None else drop_seconds
    points = []
    seconds = 0
    while seconds <= last:
        points.append({
            "seconds": seconds,
            "bean_celsius": bean_profile(min(seconds, drop_seconds), crack_seconds,
                                         drop_seconds, drop_celsius),
            "exhaust_celsius": round(exhaust_base + exhaust_slope * seconds, 2),
        })
        seconds += step
    return points


def split_segments(points, sizes):
    """Partition the whole curve into numbered segments of the given reading counts."""
    segments = []
    start = 0
    for number, size in enumerate(sizes, start=1):
        chunk = points[start:start + size]
        if not chunk:
            break
        segments.append((number, chunk))
        start += size
    assert start == len(points), "segment sizes must cover the complete curve"
    return segments
