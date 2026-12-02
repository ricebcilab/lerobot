"""Pure measurement for ``jog.py``: one joint, one constant command per hold, and its response.

``jog.py`` explains why the jog exists; this is its measurement half. It touches no station, no policy
and no torch, so the tests build synthetic traces and read exactly the numbers a live run prints.
Printing and the verdict live in ``jog_print.py``; every threshold is a module constant there names.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

ARM_DIMS = 7  # the Franka's joint count: the width of q and of the executed action's arm part
STEP_RADIANS = 0.2  # the documented convention: one action unit moves 0.2 rad per control step
RAMP_SKIP = 0.3  # the share of a hold excluded from its speed: the first part is the ramp
RAMP_FRACTION = 0.9  # a local speed within this share of the steady one counts as "up to speed"
RAMP_WINDOW_S = 0.1  # local speeds average over this span; one-step t_recv gaps are not tick durations
NO_MOTION_RAD_S = 0.01  # a hold slower than this moved nothing (a dry run's q is exactly constant)
SETTLE_SPEED_RAD_S = 0.02  # a zero hold whose end speed is below this settled
SEND_RATE_TOL = 0.15  # a hold paced further below the station's rate is caveated, not trusted
CONSTANT_SCALE_SPREAD = 0.30  # ratios count as constant when (max - min) / median is within this
FAITHFUL_TOL = 0.15  # a constant ratio within this of 1.0 is the documented convention itself
CAPPED_RATIO_FALL = 0.6  # the largest amplitude's ratio below this share of the smallest's is a cap
COAST_LOOKAHEAD = 2  # a hold's zero (after its -a partner) is at most this many segments ahead


@dataclass(frozen=True)
class SegmentSpec:
    """One planned segment: what was sent, with which sign, and for how many steps.

    ``kind`` is ``"reset"`` (the zero hold after ``reset()``), ``"hold"`` (a constant amplitude) or
    ``"zero"`` (a settle). ``amplitude_units`` is the action on the jogged joint, zero except on holds.
    """

    kind: str
    amplitude_units: float
    steps: int


@dataclass(frozen=True)
class JogTrace:
    """One jog: the arrays ``jog.py`` saves, in the units the analysis reads."""

    tick: NDArray
    t_send_s: NDArray
    t_recv_s: NDArray
    q_rad: NDArray
    gripper_position: NDArray
    executed: NDArray
    cmd_velocity: NDArray
    cmd_gripper: NDArray
    segment: NDArray
    segments: tuple[SegmentSpec, ...]
    meta: dict[str, Any]


_ARRAYS = (
    ("tick", "tick"),
    ("t_send_s", "t_send"),
    ("t_recv_s", "t_recv"),
    ("q_rad", "q"),
    ("gripper_position", "gripper"),
    ("executed", "executed"),
    ("cmd_velocity", "cmd_velocity"),
    ("cmd_gripper", "cmd_gripper"),
    ("segment", "segment"),
)
"""(JogTrace field, npz key): the saved names are the diagnostic tooling's; the fields carry units."""


def save_jog(path: Path, trace: JogTrace) -> Path:
    """Write the arrays plus one JSON ``meta`` (which also carries the segment plan) to a ``.npz``."""
    path = path if path.suffix == ".npz" else path.with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {key: getattr(trace, name) for name, key in _ARRAYS}
    plan = [{"kind": s.kind, "amplitude_units": s.amplitude_units, "steps": s.steps} for s in trace.segments]
    np.savez(path, **arrays, meta=np.array(json.dumps({**trace.meta, "segments": plan})))
    return path


@dataclass(frozen=True)
class SegmentMetrics:
    """One table row: the amplitude, the measured speed, the ratio and the ramp/coast numbers."""

    kind: str
    amplitude_units: float
    n: int
    speed_rad_s: float  # signed along the command for a hold; the drift speed on zero/reset rows
    drift_rad: float
    ramp_s: float
    coast_rad: float
    send_rate_hz: float
    implied_rad_s_per_unit: float
    ratio: float
    end_speed_rad_s: float
    wall_s: float

    @property
    def settled(self) -> bool:
        """A zero or reset hold settled when its end speed is below ``SETTLE_SPEED_RAD_S``."""
        return bool(self.end_speed_rad_s <= SETTLE_SPEED_RAD_S)


@dataclass(frozen=True)
class AmplitudeResponse:
    """One amplitude's two holds reduced to one mean speed, so the verdict reads amplitudes, not rows."""

    amplitude_units: float
    speed_rad_s: float
    implied_rad_s_per_unit: float
    ratio: float


@dataclass(frozen=True)
class JogAnalysis:
    """The whole run's numbers: the table rows, the per-amplitude response and the achieved rate."""

    joint: int
    rate_hz: float
    convention_rad_s_per_unit: float
    metrics: tuple[SegmentMetrics, ...]
    responses: tuple[AmplitudeResponse, ...]
    reset_drift_rad: float
    reset_end_speed_rad_s: float
    reset_settles: bool
    achieved_rate_hz: float
    min_hold_rate_hz: float
    send_rate_ok: bool
    aborted: str | None


@dataclass(frozen=True)
class _Window:
    """Only the jogged joint's samples of one segment, with their two clocks."""

    t_send_s: NDArray
    t_recv_s: NDArray
    q_joint_rad: NDArray


def analyse(trace: JogTrace) -> JogAnalysis:
    """Measure every captured segment, reduce the holds per amplitude, and read the achieved rate."""
    joint, rate_hz = int(trace.meta["joint"]), float(trace.meta["rate_hz"])
    convention = STEP_RADIANS * rate_hz
    metrics = _with_coast(
        tuple(
            _segment_metrics(_window(trace, index, joint), spec, rate_hz, convention)
            for index, spec in enumerate(trace.segments)
            if np.any(trace.segment == index)
        )
    )
    reset = next((metric for metric in metrics if metric.kind == "reset"), None)
    hold_rates = [
        metric.send_rate_hz
        for metric in metrics
        if metric.kind == "hold" and np.isfinite(metric.send_rate_hz)
    ]
    return JogAnalysis(
        joint=joint,
        rate_hz=rate_hz,
        convention_rad_s_per_unit=convention,
        metrics=metrics,
        responses=_responses(metrics, convention),
        reset_drift_rad=reset.drift_rad if reset else float("nan"),
        reset_end_speed_rad_s=reset.end_speed_rad_s if reset else float("nan"),
        reset_settles=bool(reset and reset.settled),
        achieved_rate_hz=_send_rate(trace.t_send_s),
        min_hold_rate_hz=min(hold_rates, default=float("nan")),
        send_rate_ok=all(rate >= rate_hz * (1.0 - SEND_RATE_TOL) for rate in hold_rates),
        aborted=trace.meta.get("aborted"),
    )


def _window(trace: JogTrace, index: int, joint: int) -> _Window:
    """One segment's rows as the jogged joint's samples; keeps the clocks that go with each ``q``."""
    rows = np.flatnonzero(trace.segment == index)
    return _Window(trace.t_send_s[rows], trace.t_recv_s[rows], trace.q_rad[rows, joint])


def _segment_metrics(window: _Window, spec: SegmentSpec, rate_hz: float, convention: float) -> SegmentMetrics:
    """One segment's speed and timing; the coast is filled in by :func:`_with_coast` after all rows."""
    duration_s = spec.steps / rate_hz
    start_s = float(window.t_send_s[0])
    hold = spec.kind == "hold"
    speed = (
        np.sign(spec.amplitude_units) * _window_speed(window, start_s + RAMP_SKIP * duration_s)
        if hold
        else abs(_window_speed(window, -np.inf))
    )
    implied = speed / abs(spec.amplitude_units) if hold else float("nan")
    return SegmentMetrics(
        kind=spec.kind,
        amplitude_units=spec.amplitude_units,
        n=len(window.t_send_s),
        speed_rad_s=speed,
        drift_rad=abs(float(window.q_joint_rad[-1] - window.q_joint_rad[0])),
        ramp_s=_ramp_s(window, speed) if hold else float("nan"),
        coast_rad=float("nan"),
        send_rate_hz=_send_rate(window.t_send_s),
        implied_rad_s_per_unit=implied,
        ratio=implied / convention,
        end_speed_rad_s=abs(_window_speed(window, start_s + (1.0 - RAMP_SKIP) * duration_s)),
        wall_s=float(window.t_send_s[-1] - window.t_send_s[0]) + 1.0 / rate_hz,
    )


def _window_speed(window: _Window, first_s: float) -> float:
    """``(last q - first q after first_s) / their own wall time``: the honest speed of a queued stream."""
    last = len(window.t_recv_s) - 1
    first = int(np.searchsorted(window.t_recv_s, first_s))
    if first >= last:
        first = 0
    span_s = float(window.t_recv_s[last] - window.t_recv_s[first])
    if span_s <= 0:
        return float("nan")
    return float(window.q_joint_rad[last] - window.q_joint_rad[first]) / span_s


def _send_rate(t_send_s: NDArray) -> float:
    """Sends per wall second over their own span, so a slow client's rate is visible per row."""
    span_s = float(t_send_s[-1] - t_send_s[0]) if len(t_send_s) > 1 else 0.0
    return (len(t_send_s) - 1) / span_s if span_s > 0 else float("nan")


def _ramp_s(window: _Window, speed_rad_s: float) -> float:
    """Seconds from the command's start until a windowed local speed reaches the steady one's share."""
    if not np.isfinite(speed_rad_s) or abs(speed_rad_s) < NO_MOTION_RAD_S:
        return float("nan")
    sign = 1.0 if speed_rad_s > 0 else -1.0
    target = RAMP_FRACTION * abs(speed_rad_s)
    clock = window.t_recv_s
    span_s = float(clock[-1] - clock[0]) if len(clock) > 1 else 0.0
    window_s = min(RAMP_WINDOW_S, span_s)
    for k in range(1, len(clock)):
        first = min(int(np.searchsorted(clock, clock[k] - window_s)), k - 1)
        local = sign * (window.q_joint_rad[k] - window.q_joint_rad[first])
        length_s = float(clock[k] - clock[first])
        if length_s > 0 and local / length_s >= target:
            return float(clock[k] - window.t_send_s[0])
    return float("nan")


def _with_coast(metrics: tuple[SegmentMetrics, ...]) -> tuple[SegmentMetrics, ...]:
    """Attach each hold's coast: the drift during the zero segment that follows its ``-a`` partner."""
    out = []
    for index, metric in enumerate(metrics):
        zero = next(
            (later for later in metrics[index + 1 : index + 1 + COAST_LOOKAHEAD] if later.kind == "zero"),
            None,
        )
        if metric.kind == "hold":
            out.append(replace(metric, coast_rad=zero.drift_rad if zero else float("nan")))
        else:
            out.append(replace(metric, coast_rad=metric.drift_rad))
    return tuple(out)


def _responses(metrics: tuple[SegmentMetrics, ...], convention: float) -> tuple[AmplitudeResponse, ...]:
    """Mean the ``+a`` and ``-a`` holds per amplitude, so a cap or a deadzone reads as one number."""
    amplitudes = sorted({abs(metric.amplitude_units) for metric in metrics if metric.kind == "hold"})
    responses = []
    for amplitude in amplitudes:
        speeds = [
            abs(metric.speed_rad_s)
            for metric in metrics
            if metric.kind == "hold"
            and abs(metric.amplitude_units) == amplitude
            and np.isfinite(metric.speed_rad_s)
        ]
        if speeds:
            implied = float(np.mean(speeds)) / amplitude
            responses.append(
                AmplitudeResponse(amplitude, float(np.mean(speeds)), implied, implied / convention)
            )
    return tuple(responses)
