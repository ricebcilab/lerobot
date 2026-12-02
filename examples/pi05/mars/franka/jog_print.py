"""Printing and verdicts for ``jog.py``: pure text over ``jog_analysis`` numbers.

Kept apart from the measurements so each file fits the 300-line budget, exactly as ``diagnose_print``
is kept from ``diagnose_report``. Nothing here touches a station or torch; every verdict sentence is
built from the numbers printed above it and names the module constant it compares against.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jog_analysis import (
    CAPPED_RATIO_FALL,
    CONSTANT_SCALE_SPREAD,
    FAITHFUL_TOL,
    NO_MOTION_RAD_S,
    SEND_RATE_TOL,
    SETTLE_SPEED_RAD_S,
    STEP_RADIANS,
    AmplitudeResponse,
    JogAnalysis,
    SegmentMetrics,
)

IMPEDANCE_REALISED = (0.2, 0.28)
"""The impedance loop's designed realisation of the 0.2 rad/unit target delta. A measured ratio in this
band is the executor working as designed, not a scale fault."""


@dataclass(frozen=True)
class Verdict:
    """The diagnosis: which shape the table has, with the numbers it was read from."""

    kind: str
    text: str
    scale_rad_s: float
    ratio_to_convention: float


def verdict(analysis: JogAnalysis) -> Verdict:
    """Read the table: no motion, a deadzone, a cap, a constant scale, or an incomplete run."""
    if analysis.aborted:
        return _aborted(analysis)
    moving = [response for response in analysis.responses if response.speed_rad_s >= NO_MOTION_RAD_S]
    if not moving:
        return _no_motion(analysis)
    if moving[0].amplitude_units > analysis.responses[0].amplitude_units:
        return _deadzone(analysis, moving)
    if len(moving) > 1 and moving[-1].ratio <= CAPPED_RATIO_FALL * moving[0].ratio:
        return _cap(analysis, moving)
    return _scale(analysis, moving)


def _no_motion(analysis: JogAnalysis) -> Verdict:
    """The dry-run shape: nothing above the motion floor, so there is no plant measurement."""
    fastest = max((response.speed_rad_s for response in analysis.responses), default=float("nan"))
    asked = ", ".join(f"{response.amplitude_units:g}" for response in analysis.responses) or "none"
    text = (
        f"no motion: every hold moved the joint slower than {NO_MOTION_RAD_S:g} rad/s (fastest "
        f"{_fmt(fastest, 3)} rad/s over amplitudes [{asked}] units); a FakeStation (--dry-run) is "
        "constant, so this is not a plant measurement"
    )
    return Verdict("no_motion", text + _rate_note(analysis), float("nan"), float("nan"))


def _deadzone(analysis: JogAnalysis, moving: list[AmplitudeResponse]) -> Verdict:
    """Silent below the first moving amplitude: a deadzone, and the threshold is that amplitude."""
    quiet = [response for response in analysis.responses if response.speed_rad_s < NO_MOTION_RAD_S]
    first = moving[0]
    quiet_units = ", ".join(f"{response.amplitude_units:.2f}" for response in quiet)
    text = (
        f"deadzone below {first.amplitude_units:.2f} units: [{quiet_units}] units moved < "
        f"{NO_MOTION_RAD_S:g} rad/s, while {first.amplitude_units:.2f} units moved "
        f"{first.speed_rad_s:.2f} rad/s (ratio {first.ratio:.2f})"
    )
    return Verdict("deadzone", text + _rate_note(analysis), float("nan"), float("nan"))


def _cap(analysis: JogAnalysis, moving: list[AmplitudeResponse]) -> Verdict:
    """Speed stops growing with amplitude: name the plateau speed and the first flat amplitude."""
    floor = CAPPED_RATIO_FALL * moving[0].ratio
    flat = next((response for response in moving[1:] if response.ratio <= floor), moving[-1])
    plateau = [
        response.speed_rad_s for response in moving if response.amplitude_units >= flat.amplitude_units
    ]
    cap_speed = float(np.median(plateau))
    text = (
        f"capped at {cap_speed:.2f} rad/s: the ratio fell from {moving[0].ratio:.2f} at "
        f"{moving[0].amplitude_units:.2f} units to {moving[-1].ratio:.2f} at "
        f"{moving[-1].amplitude_units:.2f} units, flattening first at {flat.amplitude_units:.2f} units "
        f"({flat.speed_rad_s:.2f} rad/s, ratio {flat.ratio:.2f}; CAPPED_RATIO_FALL = "
        f"{CAPPED_RATIO_FALL:g})"
    )
    return Verdict("capped", text + _rate_note(analysis), cap_speed, moving[-1].ratio)


def _scale(analysis: JogAnalysis, moving: list[AmplitudeResponse]) -> Verdict:
    """Ratios roughly constant: one scale, the convention at 1.0, the impedance design at 0.2-0.28."""
    ratios = np.array([response.ratio for response in moving])
    median_ratio = float(np.median(ratios))
    spread = float(np.max(ratios) - np.min(ratios)) / abs(median_ratio) if median_ratio else float("inf")
    if spread > CONSTANT_SCALE_SPREAD:
        text = (
            f"inconclusive: the ratio varies from {np.min(ratios):.2f} to {np.max(ratios):.2f} across "
            f"{moving[0].amplitude_units:.2f}-{moving[-1].amplitude_units:.2f} units (spread "
            f"{spread:.2f} > CONSTANT_SCALE_SPREAD = {CONSTANT_SCALE_SPREAD:g}); rerun with more amplitudes"
        )
        return Verdict("inconclusive", text + _rate_note(analysis), float("nan"), median_ratio)
    scale = float(np.median([response.implied_rad_s_per_unit for response in moving]))
    text = (
        f"constant scale: 1 unit = {scale:.2f} rad/s ({median_ratio:.2f} x the "
        f"{STEP_RADIANS:g} rad/tick convention; ratios within CONSTANT_SCALE_SPREAD = "
        f"{CONSTANT_SCALE_SPREAD:g} of their median)"
    )
    if abs(median_ratio - 1.0) <= FAITHFUL_TOL:
        text += (
            f"; faithful to the documented {STEP_RADIANS:g} rad/unit convention "
            f"(|ratio - 1| <= FAITHFUL_TOL = {FAITHFUL_TOL:g})"
        )
    else:
        text += _scale_note(median_ratio)
    return Verdict("constant_scale", text + _rate_note(analysis), scale, median_ratio)


def _scale_note(ratio: float) -> str:
    """Name the impedance design when the ratio is its, else the plain constant attenuation."""
    if IMPEDANCE_REALISED[0] <= ratio <= IMPEDANCE_REALISED[1]:
        return (
            f"; consistent with the impedance executor's designed realisation "
            f"({IMPEDANCE_REALISED[0]:g}-{IMPEDANCE_REALISED[1]:g} of the {STEP_RADIANS:g} rad/unit "
            "target delta); not a scale fault"
        )
    return f"; the arm moves {ratio:.2f} x as far as the client asks, roughly constant"


def _aborted(analysis: JogAnalysis) -> Verdict:
    """The run stopped early: say what the partial rows showed and refuse a final scale verdict."""
    moving = [response for response in analysis.responses if response.speed_rad_s >= NO_MOTION_RAD_S]
    if not moving:
        text = f"incomplete ({analysis.aborted}): the run stopped before any hold moved the joint; no verdict"
        return Verdict("aborted", text, float("nan"), float("nan"))
    last = max(moving, key=lambda response: response.amplitude_units)
    text = (
        f"incomplete ({analysis.aborted}): before the stop, {last.amplitude_units:.2f} units moved "
        f"{last.speed_rad_s:.2f} rad/s (ratio {last.ratio:.2f} to the convention); no scale verdict"
    )
    return Verdict("aborted", text + _rate_note(analysis), float("nan"), last.ratio)


def _rate_note(analysis: JogAnalysis) -> str:
    """Caveat a verdict whose holds were paced below the station's rate: its speeds are lower bounds."""
    if analysis.send_rate_ok:
        return ""
    return (
        f"; send rate {analysis.achieved_rate_hz:.2f} Hz is below the station's {analysis.rate_hz:.2f} Hz "
        f"by more than SEND_RATE_TOL = {SEND_RATE_TOL:g}: the hold speeds are lower bounds"
    )


def _fmt(value: float, digits: int) -> str:
    """Format one table cell, with a dash for a missing measurement and no "-0.00"."""
    return "—" if not np.isfinite(value) else f"{(0.0 if value == 0 else value):.{digits}f}"


def _row(index: int, metric: SegmentMetrics, analysis: JogAnalysis) -> str:
    """One segment's line; the convention column is what the amplitude would mean at 0.2 rad/unit."""
    convention_speed = metric.amplitude_units * analysis.convention_rad_s_per_unit
    return (
        f"{index:>2} {metric.kind:<5} {metric.amplitude_units:>6.2f} {convention_speed:>10.2f} "
        f"{_fmt(metric.speed_rad_s, 3):>11} {_fmt(metric.implied_rad_s_per_unit, 2):>12} "
        f"{_fmt(metric.ratio, 2):>6} {_fmt(metric.ramp_s, 3):>7} {_fmt(metric.coast_rad, 3):>9} "
        f"{_fmt(metric.send_rate_hz, 1):>7}"
    )


def format_table(analysis: JogAnalysis) -> list[str]:
    """The per-segment table and the achieved send rate; the caller appends the reset line and verdict."""
    lines = [
        f"jog: joint {analysis.joint}, station rate {analysis.rate_hz:.2f} Hz, convention "
        f"{analysis.convention_rad_s_per_unit:.2f} rad/s per unit ({STEP_RADIANS:g} rad/step)",
        f"{'#':>2} {'kind':<5} {'amp_u':>6} {'conv_rad_s':>10} {'speed_rad_s':>11} "
        f"{'impl_rad/s/u':>12} {'ratio':>6} {'ramp_s':>7} {'coast_rad':>9} {'send_hz':>7}",
    ]
    lines += [_row(index, metric, analysis) for index, metric in enumerate(analysis.metrics)]
    lines.append(
        f"send rate: {analysis.achieved_rate_hz:.2f} Hz overall, station {analysis.rate_hz:.2f} Hz, "
        f"slowest hold {_fmt(analysis.min_hold_rate_hz, 2)} Hz"
    )
    if not analysis.send_rate_ok:
        lines.append(
            f"send rate: below the station by more than SEND_RATE_TOL = {SEND_RATE_TOL:g}; treat the "
            "hold speeds as lower bounds"
        )
    lines.append(
        "rows: holds show the speed along the command; reset/zero rows the drift speed. coast is the "
        "drift during the zero segment after the hold's -a partner."
    )
    return lines


def reset_line(analysis: JogAnalysis) -> str:
    """The step-2 answer: did the joint keep moving under a zero command right after ``reset()``?"""
    reset = next((metric for metric in analysis.metrics if metric.kind == "reset"), None)
    if reset is None:
        return "reset: no zero hold was captured after reset"
    seconds = reset.wall_s
    if reset.settled:
        tail = (
            "settles: the joint is at rest under a zero command (reset homed it during reset(), or it "
            "never moved)"
        )
    else:
        tail = (
            f"does NOT settle (end speed > SETTLE_SPEED_RAD_S = {SETTLE_SPEED_RAD_S:g}): reset leaves a "
            "sweep that a zero command does not stop, so reset() is homing the arm"
        )
    return (
        f"reset: drift {reset.drift_rad:.3f} rad over {seconds:.2f} s, end speed "
        f"{reset.end_speed_rad_s:.3f} rad/s -> {tail}"
    )
