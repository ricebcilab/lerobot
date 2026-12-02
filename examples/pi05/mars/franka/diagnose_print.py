"""Printing and verdicts for ``diagnose.py``'s report mode: pure text over ``diagnose_report`` numbers.

Kept apart from the measurements so each file fits the 300-line budget; nothing here touches a station,
a device or torch. Every verdict sentence is built from the numbers printed above it and names the
module constant it compares against (``PLANT_SCALE_TOL``, ``GRIPPER_CHATTER_FLIPS_PER_100``, ...).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from diagnose_report import (
    ACTIVE_ACTION_UNITS,
    BACKLOG_COMPUTE_MULTIPLE,
    BACKLOG_WAIT_FRACTION,
    GRIPPER_BAND,
    GRIPPER_CHATTER_FLIPS_PER_100,
    GRIPPER_THRESHOLD,
    GRIPPER_TRACK_SEPARATION,
    GRIPPER_TRACK_TOL,
    GRIPPER_WANDER,
    MAX_LAG_STEPS,
    MOTION_FLOOR_RAD,
    PLANT_R2_MIN,
    PLANT_SCALE_TOL,
    STEP_RADIANS,
    GripperStats,
    PlantFit,
    Report,
    Trace,
    analyse,
    load_trace,
    timing_stats,
)

IMPEDANCE_REALISED = (0.2, 0.28)
"""The impedance loop's designed realisation of the 0.2 rad/unit target delta. A fitted scale in this
band is the executor working as designed, not a scale fault."""


def _plant_verdict(fit: PlantFit) -> str:
    """Faithful is lag 0, scale within ``PLANT_SCALE_TOL`` of 1 and R² at least ``PLANT_R2_MIN``."""
    if not fit.has_motion:
        return f"plant: no motion in this trace (no |dq| above {MOTION_FLOOR_RAD:g} rad)"
    if fit.n_active == 0:
        return f"plant: no command above |v| {ACTIVE_ACTION_UNITS:g} action units; cannot fit"
    faithful = fit.lag == 0 and abs(fit.scale - 1.0) <= PLANT_SCALE_TOL and fit.r2 >= PLANT_R2_MIN
    label = "faithful" if faithful else "NOT faithful"
    verdict = (
        f"plant: {label} (lag {fit.lag}, scale {fit.scale:.2f}, R² {fit.r2:.2f}; thresholds lag 0, "
        f"|scale-1| <= {PLANT_SCALE_TOL:g}, R² >= {PLANT_R2_MIN:g})"
    )
    if fit.lag > 0:
        verdict += (
            f" Lag {fit.lag} means either the station applies each action one tick late or step returns "
            "the observation taken before the action; jog one joint by hand and compare executed with q."
        )
    if IMPEDANCE_REALISED[0] <= fit.scale <= IMPEDANCE_REALISED[1]:
        verdict += (
            f" The scale is the impedance loop's designed realisation of the {STEP_RADIANS:g} rad/unit "
            f"target delta ({IMPEDANCE_REALISED[0]:g}-{IMPEDANCE_REALISED[1]:g} of it per cycle), not a "
            "scale fault; jog.py measures the plant directly with a constant command."
        )
    return verdict


def _gripper_verdict(gripper: GripperStats) -> str:
    """Chatter is the policy's when the bit flips, the plant's when only the position does."""
    if gripper.n == 0:
        return "gripper: no data in this trace"
    if gripper.flips_per_100 > GRIPPER_CHATTER_FLIPS_PER_100:
        return (
            f"gripper: chatter in the policy's command ({gripper.flips_per_100:.1f} flips/100 > "
            f"{GRIPPER_CHATTER_FLIPS_PER_100:g}, {100 * gripper.band_fraction:.1f}% within ±"
            f"{GRIPPER_BAND:g} of {GRIPPER_THRESHOLD:g})"
        )
    if (
        gripper.position_flips_per_100 > GRIPPER_CHATTER_FLIPS_PER_100
        or gripper.position_spread > GRIPPER_WANDER
    ):
        return (
            f"gripper: chatter in the plant (bit {gripper.flips_per_100:.1f} flips/100 <= "
            f"{GRIPPER_CHATTER_FLIPS_PER_100:g}, position {gripper.position_flips_per_100:.1f} flips/100, "
            f"spread {gripper.position_spread:.2f} > {GRIPPER_WANDER:g})"
        )
    return (
        f"gripper: steady (bit {gripper.flips_per_100:.1f} flips/100, "
        f"{100 * gripper.band_fraction:.1f}% within ±{GRIPPER_BAND:g} of {GRIPPER_THRESHOLD:g}, "
        f"|pos-bit| {gripper.position_error:.3f})"
    )


def _gripper_track_line(gripper: GripperStats) -> str:
    """Whether the position reaches the two ends the bit commands, and in which orientation."""
    if gripper.n == 0:
        return "gripper: no position data in this trace"
    open_mean, closed_mean = gripper.open_mean, gripper.closed_mean
    if np.isfinite(open_mean) and np.isfinite(closed_mean):
        separation = closed_mean - open_mean
        if abs(separation) >= GRIPPER_TRACK_SEPARATION:
            label = "inverted" if separation < 0 else "tracks"
            return (
                f"gripper: position {label} the bit (open {open_mean:.2f}, closed {closed_mean:.2f}, "
                f"separation {separation:.2f} >= {GRIPPER_TRACK_SEPARATION:g})"
            )
        return (
            f"gripper: position sits between the bits (open {open_mean:.2f}, closed {closed_mean:.2f}, "
            f"separation {separation:.2f} < {GRIPPER_TRACK_SEPARATION:g}; "
            f"|pos-bit| {gripper.position_error:.2f})"
        )
    mean = closed_mean if np.isfinite(closed_mean) else open_mean
    label, bit = ("closed", 1.0) if np.isfinite(closed_mean) else ("open", 0.0)
    return (
        f"gripper: the bit never changes, so only {label} is observed; position mean {mean:.2f} vs bit "
        f"{bit:.0f} (|pos-bit| {gripper.position_error:.2f}, tracks if <= {GRIPPER_TRACK_TOL:g})"
    )


def _timing_numbers(report: Report) -> list[str]:
    """The clock's numbers: the station's block, the client's compute, the boundary spike, the rate."""
    timing, meta = report.timing, report.trace.meta
    rate, n_action_steps = meta.get("station_rate"), meta.get("n_action_steps")
    if not np.isfinite(timing.step_wait_med_s):
        return ["3. timing and stalls", "   fewer than two steps; no step clock"]
    lines = [
        "3. timing and stalls",
        f"   step_wait: median {1e3 * timing.step_wait_med_s:.1f} ms, p90 {1e3 * timing.step_wait_p90_s:.1f} ms; "
        f"tick_duration: median {1e3 * timing.tick_duration_med_s:.1f} ms, "
        f"p90 {1e3 * timing.tick_duration_p90_s:.1f} ms",
        f"   compute {100 * timing.compute_fraction:.1f}% of wall time; {timing.steps_per_s:.1f} steps/s "
        f"vs {rate:g} Hz configured; {timing.n_boundaries} chunk boundaries",
    ]
    if rate is None or n_action_steps is None:
        return [*lines, "timing: meta lacks station_rate/n_action_steps; no thresholds"]
    chunk_s = int(n_action_steps) / float(rate)
    lines.append(
        f"   boundary tick_duration median {1e3 * timing.boundary_med_s:.1f} ms vs mid-chunk "
        f"{1e3 * timing.midchunk_med_s:.1f} ms (chunk period {1e3 * chunk_s:.1f} ms)"
    )
    return lines


def _timing_verdict(report: Report) -> list[str]:
    """The boundary pause and the two signatures: a growing backlog and a wait at every chunk."""
    timing, meta = report.timing, report.trace.meta
    if not np.isfinite(timing.boundary_med_s):
        return ["timing: no timed chunk boundary in this trace"]
    rate, n_action_steps = meta.get("station_rate"), meta.get("n_action_steps")
    if rate is None or n_action_steps is None:
        return []
    period_s, chunk_s = 1.0 / float(rate), int(n_action_steps) / float(rate)
    wait_s = timing.boundary_med_s - chunk_s
    if wait_s > 0:
        lines = [
            f"timing: boundary {1e3 * timing.boundary_med_s:.1f} ms vs mid-chunk "
            f"{1e3 * timing.midchunk_med_s:.1f} ms, arm waits {1e3 * wait_s:.1f} ms per chunk"
        ]
    else:
        lines = [
            f"timing: boundary {1e3 * timing.boundary_med_s:.1f} ms vs mid-chunk "
            f"{1e3 * timing.midchunk_med_s:.1f} ms, no chunk pause (chunk period {1e3 * chunk_s:.1f} ms)"
        ]
    if (
        timing.step_wait_med_s < period_s * BACKLOG_WAIT_FRACTION
        and timing.boundary_med_s > period_s * BACKLOG_COMPUTE_MULTIPLE
    ):
        lines.append(
            f"flag: observation backlog (step_wait median {1e3 * timing.step_wait_med_s:.1f} ms < "
            f"{1e3 * period_s * BACKLOG_WAIT_FRACTION:.1f} ms = {BACKLOG_WAIT_FRACTION:g} x period; "
            f"boundary tick_duration {1e3 * timing.boundary_med_s:.1f} ms > {1e3 * period_s:.1f} ms = period)"
        )
    return lines


def _timing_lines(report: Report) -> list[str]:
    """Section 3: the clock's numbers, then the verdicts read off them."""
    return [*_timing_numbers(report), *_timing_verdict(report)]


def _header_lines(report: Report) -> list[str]:
    """What the trace is: the run, the method's knobs, the effective readout and the code."""
    meta = report.trace.meta
    readout = meta.get("readout") or {}
    applied = "" if meta.get("mode") != "autonomous" else " (not applied: autonomous)"
    return [
        f"mode {meta.get('mode')}, prompt {meta.get('prompt')!r}, {len(report.trace.tick)} steps, "
        f"rate {meta.get('station_rate')} Hz, n_action_steps {meta.get('n_action_steps')}, "
        f"reversal {meta.get('n_reversal_steps')} pinned {meta.get('pinned_steps')}",
        f"config {meta.get('config')} sha256 {str(meta.get('config_sha256'))[:12]}, "
        f"git {str(meta.get('git_head'))[:12]}",
        f"readout corruption {readout.get('corruption')} noise {readout.get('noise')} "
        f"seed {readout.get('seed')}{applied}",
    ]


def _plant_lines(report: Report) -> list[str]:
    """Section 1: the best lag, the scale, the residual, the magnitude curve and the clip."""
    fit = report.plant
    lines = ["1. plant gain and lag"]
    if not fit.has_motion:
        lines.append(f"   no joint motion above {MOTION_FLOOR_RAD:g} rad; nothing to fit")
        return [*lines, _plant_verdict(fit)]
    if fit.n_active == 0:
        lines.append(f"   no command component above |v| {ACTIVE_ACTION_UNITS:g} action units")
        return [*lines, _plant_verdict(fit)]
    lines.append(
        f"   best lag {fit.lag} of 0..{MAX_LAG_STEPS}: scale {fit.scale:.3f}, residual RMS "
        f"{fit.residual_rms_rad:.4f} rad, R² {fit.r2:.3f} (n={fit.n_active} active components)"
    )
    lines.append("   per-joint scale: " + " ".join(f"{value:.2f}" for value in fit.per_joint))
    lines.append(f"   clip: {100 * report.clip_fraction:.1f}% of command components at |v| >= 1.0")
    lines.append("   scale vs |v| (median dq/x per |v| quartile, action units):")
    lines.extend(f"     |v| {b.lo:.3f}-{b.hi:.3f}: {b.median_scale:.2f} (n={b.n})" for b in fit.bins)
    lines.append(_plant_verdict(fit))
    return lines


def _gripper_lines(report: Report) -> list[str]:
    """Section 2: the policy's dim, its threshold band, the flips and the observed position."""
    gripper = report.gripper
    lines = ["2. gripper"]
    if gripper.n == 0:
        return [*lines, _gripper_verdict(gripper)]
    quantiles = " ".join(f"{value:.2f}" for value in gripper.quantiles)
    lines.append(f"   executed[7]: mean {gripper.mean:.3f}, quantiles 5/25/50/75/95 = {quantiles}")
    lines.append(
        f"   within ±{GRIPPER_BAND:g} of {GRIPPER_THRESHOLD:g}: {100 * gripper.band_fraction:.1f}%; "
        f"open/close flips {gripper.flips_per_100:.1f} per 100 steps ({gripper.bit_flips} total)"
    )
    lines.append(
        f"   observed position: open mean {gripper.open_mean:.3f}, closed mean {gripper.closed_mean:.3f}, "
        f"|pos-bit| {gripper.position_error:.3f}; position flips "
        f"{gripper.position_flips_per_100:.1f} per 100"
    )
    return [*lines, _gripper_verdict(gripper), _gripper_track_line(gripper)]


def format_report(path: Path, report: Report) -> list[str]:
    """All printed lines for one trace, in the four sections the operator reads."""
    title = f"=== {path} ==="
    return [
        title,
        *_header_lines(report),
        *_plant_lines(report),
        *_gripper_lines(report),
        *_timing_lines(report),
    ]


def format_comparison(traces: Sequence[tuple[Path, Trace]]) -> list[str]:
    """The replan price by subtraction: each trace's boundary median against the smallest one."""
    if len(traces) < 2:
        return []
    rows = [(path, timing_stats(trace), trace.meta) for path, trace in traces]
    timed = [row for row in rows if np.isfinite(row[1].boundary_med_s)]
    if len(timed) < 2:
        return ["", "comparison: fewer than two traces have a timed chunk boundary"]
    baseline = min(timed, key=lambda row: row[1].boundary_med_s)
    base_rate, base_steps = baseline[2].get("station_rate"), baseline[2].get("n_action_steps")
    lines = ["", "=== comparison: boundary tick_duration median (the replan cost) ==="]
    for path, timing, meta in rows:
        rate, steps = meta.get("station_rate"), meta.get("n_action_steps")
        if not np.isfinite(timing.boundary_med_s):
            lines.append(f"  {path.name}: no timed boundary")
            continue
        same = rate == base_rate and steps == base_steps
        delta = timing.boundary_med_s - baseline[1].boundary_med_s
        suffix = f", {1e3 * delta:+.1f} ms vs {baseline[0].name}" if same else ", config differs: no delta"
        lines.append(
            f"  {path.name}: {1e3 * timing.boundary_med_s:.1f} ms boundary, "
            f"{1e3 * timing.midchunk_med_s:.1f} ms mid-chunk, {timing.n_boundaries} boundaries{suffix}"
        )
    return lines


def report_main(paths: Sequence[str]) -> int:
    """Print each trace's report, then the cross-trace replan comparison; 0 even for an empty trace."""
    traces = [(Path(path), load_trace(path)) for path in paths]
    for path, trace in traces:
        print("\n".join(format_report(path, analyse(trace))), flush=True)
    comparison = format_comparison(traces)
    if comparison:
        print("\n".join(comparison), flush=True)
    return 0
