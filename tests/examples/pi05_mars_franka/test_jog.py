"""``jog.py``'s pure analysis on synthetic traces, plus the dry-run jog smoke test.

The analysis tests need no torch, no station and no checkpoint: they build a ``jog_analysis.JogTrace``
from a known response and assert the number the table and verdict would print. The smoke test drives
the real composition (FakeStation through ``cli.open_station``) through ``main(argv)``, not a subprocess.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from jog_analysis import JogTrace, SegmentSpec, analyse
from jog_print import verdict

EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "pi05" / "mars" / "franka"
SHIPPED = EXAMPLE_DIR / "configs" / "franka.toml"
RATE_HZ = 15.0
JOINT = 3
AMPLITUDES = (0.05, 0.1, 0.2, 0.35)
HOLD_S = 0.8
SETTLE_S = 0.4


def _plan() -> tuple[SegmentSpec, ...]:
    """The shipped plan's shape: reset settle, then +a, -a and zero for every amplitude."""
    hold_steps, settle_steps = round(HOLD_S * RATE_HZ), round(SETTLE_S * RATE_HZ)
    plan = [SegmentSpec("reset", 0.0, settle_steps)]
    for amplitude in AMPLITUDES:
        plan += [
            SegmentSpec("hold", amplitude, hold_steps),
            SegmentSpec("hold", -amplitude, hold_steps),
            SegmentSpec("zero", 0.0, settle_steps),
        ]
    return tuple(plan)


def _rows(
    segments: tuple[SegmentSpec, ...], response, ramp_s: float, coast_rad_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate each segment's velocity into the jogged joint's ``q``; returns the segment labels too."""
    total = sum(segment.steps for segment in segments)
    segment, q = np.zeros(total, dtype=int), np.zeros(total)
    position, row = 0.0, 0
    for index, spec in enumerate(segments):
        segment[row : row + spec.steps] = index
        for local in range(spec.steps):
            local_s = local / RATE_HZ
            if spec.kind == "hold":
                target = np.sign(spec.amplitude_units) * response(abs(spec.amplitude_units))
                position += target * (min(local_s / ramp_s, 1.0) if ramp_s > 0 else 1.0) / RATE_HZ
            elif spec.kind == "zero":
                position += coast_rad_s * max(0.0, 1.0 - local_s / (spec.steps / RATE_HZ)) / RATE_HZ
            q[row + local] = position
        row += spec.steps
    return segment, q


def _trace(response, *, ramp_s: float = 0.0, coast_rad_s: float = 0.0) -> JogTrace:
    """A synthetic station: each hold moves at ``sign(a) * response(|a|)``, plus an optional ramp/coast."""
    segments = _plan()
    segment, q = _rows(segments, response, ramp_s, coast_rad_s)
    total = len(q)
    t_send = np.arange(total) / RATE_HZ
    q_rad = np.zeros((total, 7))
    q_rad[:, JOINT] = q
    executed = np.zeros((total, 8))
    executed[:, JOINT] = [segments[index].amplitude_units for index in segment]
    return JogTrace(
        tick=np.arange(total),
        t_send_s=t_send,
        t_recv_s=t_send + 0.002,
        q_rad=q_rad,
        gripper_position=np.zeros((total, 1)),
        executed=executed,
        cmd_velocity=executed[:, :7].copy(),
        cmd_gripper=np.zeros((total, 1)),
        segment=segment,
        segments=segments,
        meta={"joint": JOINT, "rate_hz": RATE_HZ, "aborted": None},
    )


def test_a_proportional_response_reads_as_one_constant_scale():
    result = verdict(analyse(_trace(lambda amplitude: amplitude * 3.0)))
    assert result.kind == "constant_scale"
    assert result.ratio_to_convention == pytest.approx(1.0, rel=0.01)
    assert result.scale_rad_s == pytest.approx(3.0, rel=0.01)
    assert "constant scale" in result.text
    assert "faithful" in result.text


def test_a_speed_that_stops_growing_reads_as_a_cap():
    result = verdict(analyse(_trace(lambda amplitude: min(amplitude * 3.0, 0.3))))
    assert result.kind == "capped"
    assert "0.30 rad/s" in result.text
    assert "0.20 units" in result.text


def test_no_motion_at_the_smallest_amplitude_reads_as_a_deadzone():
    result = verdict(analyse(_trace(lambda amplitude: 0.0 if amplitude < 0.15 else amplitude * 3.0)))
    assert result.kind == "deadzone"
    assert "below 0.20 units" in result.text


def test_a_constant_trace_reads_as_no_motion():
    result = verdict(analyse(_trace(lambda amplitude: 0.0)))
    assert result.kind == "no_motion"
    assert "no motion" in result.text


def test_a_start_up_ramp_and_a_coast_are_measured():
    analysis = analyse(_trace(lambda amplitude: amplitude * 3.0, ramp_s=0.2, coast_rad_s=0.05))
    hold = next(
        metric for metric in analysis.metrics if metric.kind == "hold" and metric.amplitude_units == 0.35
    )
    zero = next(metric for metric in analysis.metrics if metric.kind == "zero")
    assert hold.ramp_s == pytest.approx(0.27, abs=0.08)
    assert zero.coast_rad == pytest.approx(0.5 * 0.05 * SETTLE_S, rel=0.3)


def _assert_npz(path: Path) -> None:
    """The saved arrays are the diagnostic tooling's names, and only the jogged joint left the gripper."""
    with np.load(path) as data:
        assert {"tick", "t_send", "t_recv", "q", "gripper", "executed", "cmd_velocity", "cmd_gripper"} <= set(
            data.files
        )
        assert {"segment", "meta"} <= set(data.files)
        assert data["q"].shape[1] == 7
        assert data["executed"].shape[1] == 8
        assert data["segment"].shape == data["tick"].shape
        executed = data["executed"]
    assert np.all(executed[:, [0, 1, 2, 4, 5, 6, 7]] == 0.0)
    assert np.all(np.abs(executed[:, JOINT]) <= 1.0)


def test_a_dry_run_writes_the_npz_and_prints_the_no_motion_table(tmp_path, capsys):
    import jog

    out = tmp_path / "dry.npz"
    argv = ["--config", str(SHIPPED), "--dry-run", "--steps", "3", "--amplitudes", "0.1", "0.2"]
    assert jog.main([*argv, "--out", str(out)]) == 0
    assert out.is_file()
    _assert_npz(out)
    output = capsys.readouterr().out
    assert "no motion" in output
    assert "send rate" in output
    assert "coast_rad" in output
