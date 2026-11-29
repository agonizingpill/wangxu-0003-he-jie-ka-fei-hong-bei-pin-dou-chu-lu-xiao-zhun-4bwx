"""Pure checkpoint feature extraction: interpolation, cutoff and trapezoidal exhaust means."""
import pytest

from core.errors import DomainError
from domain.live_features import HORIZON_SECONDS, extract_live


def linear_points(crack=534, last=700, step=10, bean_rate=0.18, exhaust_rate=0.15):
    return [{"seconds": t, "bean_celsius": round(100 + bean_rate * t, 3),
             "exhaust_celsius": round(130 + exhaust_rate * t, 3)}
            for t in range(0, last + 1, step)]


def test_checkpoint_features_on_an_exact_grid():
    crack = 540
    live, meta = extract_live(linear_points(crack=crack), crack)
    checkpoint = crack + HORIZON_SECONDS
    assert meta["checkpoint_seconds"] == checkpoint
    assert live.checkpoint_bean_celsius == pytest.approx(100 + 0.18 * checkpoint)
    # 60 seconds of 0.18 C/s rise is 10.8 C/min, independent of probe spacing.
    assert live.post_crack_rise_celsius_per_min == pytest.approx(10.8, abs=1e-6)
    assert live.checkpoint_exhaust_celsius == pytest.approx(130 + 0.15 * checkpoint)
    # Linear exhaust over the development window: the mean is the midpoint value.
    assert live.mean_exhaust_celsius == pytest.approx(
        (130 + 0.15 * crack + 130 + 0.15 * checkpoint) / 2, abs=1e-6)


def test_interpolation_brackets_are_recorded_for_off_grid_checkpoint():
    crack = 534  # checkpoint 594 lies between grid points 590 and 600
    live, meta = extract_live(linear_points(crack=crack), crack)
    assert meta["interpolation_brackets"]["bean_at_checkpoint_seconds"] == (590, 600)
    assert meta["interpolation_brackets"]["exhaust_at_checkpoint_seconds"] == (590, 600)
    assert live.checkpoint_bean_celsius == pytest.approx(100 + 0.18 * 594)
    assert live.post_crack_rise_celsius_per_min == pytest.approx(10.8, abs=1e-6)


def test_sparse_probes_share_the_same_window_mean_as_dense_ones():
    crack = 534
    dense = linear_points(crack=crack, step=5)
    sparse = [point for point in linear_points(crack=crack, step=30)
              if point["seconds"] != crack + HORIZON_SECONDS]
    dense_live, _ = extract_live(dense, crack)
    sparse_live, _ = extract_live(sparse, crack)
    assert sparse_live.mean_exhaust_celsius == pytest.approx(dense_live.mean_exhaust_celsius, abs=1e-6)
    assert sparse_live.checkpoint_bean_celsius == pytest.approx(dense_live.checkpoint_bean_celsius, abs=1e-6)


def test_readings_must_cover_the_checkpoint_and_start_at_zero():
    crack = 534
    with pytest.raises(DomainError, match="not fully covered"):
        extract_live(linear_points(crack=crack, last=crack + 30), crack)
    points = linear_points(crack=crack)
    with pytest.raises(DomainError, match="not fully covered"):
        extract_live(points[1:], crack)


def test_non_increasing_seconds_are_refused():
    crack = 534
    points = linear_points(crack=crack)
    points[5] = dict(points[4])
    with pytest.raises(DomainError, match="strictly increase"):
        extract_live(points, crack)
