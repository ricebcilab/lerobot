"""Pure measurements for ``diagnose.py``: the plant gain, the gripper, the step clock.

This is the throwaway diagnostic's analysis half (``diagnose.py``'s docstring says why). It touches no
station, no device, no policy and no torch, so its functions are unit-tested on synthetic traces.
Printing lives in ``diagnose_print.py``; every threshold here is a module constant the verdict names.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

ARM_DIMS = 7
"""The Franka's joint count: the arm width of ``executed``/``plan``/``served``."""

STEP_RADIANS = 0.2
"""The station's integration: one joint-velocity action unit moves 0.2 rad per control step."""

ACTIVE_ACTION_UNITS = 0.02
"""A command component below this is treated as no command (action units per step)."""

MOTION_FLOOR_RAD = 1e-4
"""Joint motion below this is treated as none: a dry run's q is exactly constant."""

MAX_LAG_STEPS = 3
"""The command-to-motion lags tested; a backlogged client shows a lag above zero."""

PLANT_SCALE_TOL = 0.15
"""A faithful plant's least-squares scale is within this of 1.0."""

PLANT_R2_MIN = 0.90
"""A faithful plant's fit explains at least this share of the active motion."""

CLIP_EPS = 1e-9  # "at the clip" means |v| >= 1 - this
RATIO_BINS = 4  # magnitude bins for the scale-vs-|v| curve
GRIPPER_THRESHOLD = 0.5  # the station's binarization threshold
GRIPPER_BAND = 0.1  # "near the threshold" is within this
GRIPPER_CHATTER_FLIPS_PER_100 = 5.0  # more open/close flips than this per 100 steps is chatter
GRIPPER_TRACK_TOL = 0.20  # |position - bit| below this tracks
GRIPPER_TRACK_SEPARATION = 0.5  # an open mean and a closed mean must differ by this to track
GRIPPER_WANDER = 0.20  # a position range above this with a constant bit is plant-side chatter
GRIPPER_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
BACKLOG_WAIT_FRACTION = 0.25  # a step_wait median below this share of 1/rate means a queued observation
BACKLOG_COMPUTE_MULTIPLE = 1.0  # a tick_duration p90 above this many periods means a growing backlog


@dataclass(frozen=True)
class Trace:
    """One captured run: the arrays ``diagnose.py`` saves, in the units the report reads."""

    tick: NDArray
    t_send_s: NDArray
    t_recv_s: NDArray
    q_rad: NDArray
    gripper_position: NDArray
    executed: NDArray
    plan: NDArray
    served: NDArray
    deflection: NDArray
    chunk_boundary: NDArray
    cmd_velocity: NDArray
    cmd_gripper: NDArray
    meta: dict[str, Any]


_ARRAYS = (
    ("tick", "tick"),
    ("t_send_s", "t_send"),
    ("t_recv_s", "t_recv"),
    ("q_rad", "q"),
    ("gripper_position", "gripper"),
    ("executed", "executed"),
    ("plan", "plan"),
    ("served", "served"),
    ("deflection", "deflection"),
    ("chunk_boundary", "chunk_boundary"),
    ("cmd_velocity", "cmd_velocity"),
    ("cmd_gripper", "cmd_gripper"),
)
"""(Trace field, npz key): the saved names are the deliverable's; the fields carry their units."""


def save_trace(path: Path, trace: Trace) -> Path:
    """Write one ``.npz`` (the arrays plus the JSON ``meta``) and return the path actually written."""
    path = path if path.suffix == ".npz" else path.with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {key: getattr(trace, field) for field, key in _ARRAYS}
    np.savez(path, **arrays, meta=np.array(json.dumps(trace.meta)))
    return path


def load_trace(path: str | Path) -> Trace:
    """Read one ``diagnose.py`` capture back into a :class:`Trace` (the report's only input)."""
    with np.load(path) as data:
        fields = {field: data[key] for field, key in _ARRAYS}
        return Trace(**fields, meta=json.loads(str(data["meta"])))


@dataclass(frozen=True)
class MagnitudeBin:
    """One ``|v|`` slice of the plant's scale-vs-magnitude curve (a saturating plant falls)."""

    lo: float
    hi: float
    median_scale: float
    n: int


@dataclass(frozen=True)
class PlantFit:
    """The best lag's fit of ``dq = s * 0.2 * v``, plus the magnitude curve and the motion flag."""

    has_motion: bool
    lag: int
    scale: float
    per_joint: NDArray
    residual_rms_rad: float
    r2: float
    n_active: int
    bins: tuple[MagnitudeBin, ...]


def _joint_displacement(q_rad: NDArray) -> NDArray:
    """``dq[t] = q[t] - q[t-1]`` with row 0 NaN: the reset pose is not part of the trace."""
    dq = np.full_like(q_rad, np.nan, dtype=np.float64)
    dq[1:] = np.diff(q_rad, axis=0)
    return dq


def fit_plant(trace: Trace) -> PlantFit:
    """Fit each lag in ``0..MAX_LAG_STEPS`` and keep the one that explains the motion best."""
    dq_rad = _joint_displacement(trace.q_rad)
    if len(trace.tick) < 2 or not np.any(np.abs(dq_rad[1:]) > MOTION_FLOOR_RAD):
        return PlantFit(False, 0, np.nan, np.full(ARM_DIMS, np.nan), np.nan, np.nan, 0, ())
    candidates = [_fit_lag(dq_rad, trace.cmd_velocity, lag) for lag in range(MAX_LAG_STEPS + 1)]
    candidates = [fit for fit in candidates if fit.n_active > 0]
    if not candidates:
        return PlantFit(True, 0, np.nan, np.full(ARM_DIMS, np.nan), np.nan, np.nan, 0, ())
    return max(candidates, key=lambda fit: (fit.r2, -fit.lag))


def _fit_lag(dq_rad: NDArray, cmd_velocity: NDArray, lag: int) -> PlantFit:
    """The least-squares scale of ``dq[t] = s * 0.2 * v[t-lag]`` over active command components."""
    n, start = len(dq_rad), max(1, lag)
    if start >= n:
        return PlantFit(True, lag, np.nan, np.full(ARM_DIMS, np.nan), np.nan, np.nan, 0, ())
    y, v = dq_rad[start:], cmd_velocity[start - lag : n - lag]
    mask = (np.abs(v) > ACTIVE_ACTION_UNITS) & np.isfinite(v) & np.isfinite(y)
    if not mask.any():
        return PlantFit(True, lag, np.nan, np.full(ARM_DIMS, np.nan), np.nan, np.nan, 0, ())
    x, y_active = STEP_RADIANS * v[mask], y[mask]
    scale = _scale(x, y_active)
    residual = y_active - scale * x
    ss_res = float(np.dot(residual, residual))
    ss_tot = float(np.sum((y_active - y_active.mean()) ** 2))
    per_joint = np.array([_scale(STEP_RADIANS * v[:, j], y[:, j], mask[:, j]) for j in range(ARM_DIMS)])
    return PlantFit(
        True,
        lag,
        scale,
        per_joint,
        float(np.sqrt(ss_res / len(y_active))),
        1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0,
        int(mask.sum()),
        _magnitude_bins(np.abs(v[mask]), y_active / x, RATIO_BINS),
    )


def _scale(x: NDArray, y: NDArray, mask: NDArray | None = None) -> float:
    """``sum(x*y) / sum(x*x)`` through the origin, optionally on one column's mask."""
    xs = x if mask is None else x[mask]
    ys = y if mask is None else y[mask]
    denom = float(np.dot(xs, xs))
    return float(np.dot(xs, ys)) / denom if denom > 0 else float("nan")


def _magnitude_bins(magnitude: NDArray, ratio: NDArray, n_bins: int) -> tuple[MagnitudeBin, ...]:
    """Equal-count ``|v|`` slices with the median ``dq/x`` in each: saturation shows as a fall."""
    order = np.argsort(magnitude)
    count = min(n_bins, len(order))
    if count == 0:
        return ()
    return tuple(
        MagnitudeBin(float(magnitude[c[0]]), float(magnitude[c[-1]]), float(np.median(ratio[c])), len(c))
        for c in np.array_split(order, count)
    )


@dataclass(frozen=True)
class GripperStats:
    """The policy's continuous gripper dim and the station's position, side by side."""

    n: int
    mean: float
    quantiles: NDArray
    band_fraction: float
    bit_flips: int
    flips_per_100: float
    position_flips_per_100: float
    position_error: float
    position_spread: float
    open_mean: float
    closed_mean: float


def gripper_stats(trace: Trace) -> GripperStats:
    """Distribution and flips of ``executed[7]``, and whether the position tracks its bit."""
    executed, position = trace.executed[:, ARM_DIMS], trace.gripper_position[:, 0]
    n = len(executed)
    if n == 0:
        empty = np.full(len(GRIPPER_QUANTILES), np.nan)
        return GripperStats(0, np.nan, empty, np.nan, 0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)
    bit = (executed > GRIPPER_THRESHOLD).astype(np.float64)
    position_bit = (position > GRIPPER_THRESHOLD).astype(np.float64)
    open_values, closed_values = position[bit == 0], position[bit == 1]
    bit_flips = int(np.sum(bit[1:] != bit[:-1]))
    return GripperStats(
        n,
        float(np.mean(executed)),
        np.quantile(executed, GRIPPER_QUANTILES),
        float(np.mean(np.abs(executed - GRIPPER_THRESHOLD) <= GRIPPER_BAND)),
        bit_flips,
        100.0 * bit_flips / max(n - 1, 1),
        100.0 * int(np.sum(position_bit[1:] != position_bit[:-1])) / max(n - 1, 1),
        float(np.mean(np.abs(position - bit))),
        float(np.ptp(position)),
        float(np.mean(open_values)) if open_values.size else np.nan,
        float(np.mean(closed_values)) if closed_values.size else np.nan,
    )


@dataclass(frozen=True)
class TimingStats:
    """The step clock: the station's block, the client's compute, and the chunk-boundary spike."""

    step_wait_med_s: float
    step_wait_p90_s: float
    tick_duration_med_s: float
    tick_duration_p90_s: float
    compute_fraction: float
    steps_per_s: float
    n_boundaries: int
    boundary_med_s: float
    midchunk_med_s: float


def _median(values: NDArray) -> float:
    return float(np.median(values)) if values.size else float("nan")


def _percentile(values: NDArray, q: float) -> float:
    return float(np.percentile(values, q)) if values.size else float("nan")


def timing_stats(trace: Trace) -> TimingStats:
    """Derive ``tick_duration`` and ``step_wait`` from the two clocks and summarise both."""
    n, n_boundaries = len(trace.tick), int(np.sum(trace.chunk_boundary))
    if n < 2:
        return TimingStats(*(np.nan,) * 6, n_boundaries, np.nan, np.nan)
    wait = trace.t_recv_s - trace.t_send_s
    compute = trace.t_send_s[1:] - trace.t_recv_s[:-1]
    boundary = trace.chunk_boundary[1:].astype(bool)
    span = float(trace.t_recv_s[-1] - trace.t_send_s[0])
    return TimingStats(
        _median(wait),
        _percentile(wait, 90),
        _median(compute),
        _percentile(compute, 90),
        float(np.sum(compute) / span) if span > 0 else np.nan,
        float((n - 1) / span) if span > 0 else np.nan,
        n_boundaries,
        _median(compute[boundary]),
        _median(compute[~boundary]),
    )


@dataclass(frozen=True)
class Report:
    """One trace's three analyses and the clip fraction the plant section prints."""

    trace: Trace
    plant: PlantFit
    gripper: GripperStats
    timing: TimingStats
    clip_fraction: float


def analyse(trace: Trace) -> Report:
    """The three analyses, computed once so every printed number and verdict reads the same value."""
    executed = trace.executed[:, :ARM_DIMS]
    clip_fraction = float(np.mean(np.abs(executed) >= 1.0 - CLIP_EPS)) if len(executed) else np.nan
    return Report(trace, fit_plant(trace), gripper_stats(trace), timing_stats(trace), clip_fraction)
