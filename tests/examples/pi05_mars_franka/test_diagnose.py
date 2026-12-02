"""``diagnose.py``'s pure analysis on synthetic traces, plus the dry-run capture smoke test.

The analysis tests need no torch, no station and no checkpoint: they build a ``diagnose_report.Trace``
from a known plant and assert the number the report would print. The smoke test drives the real
composition (FakeStation + FakeSource + fake_bundle) through ``main(argv)``, not a subprocess.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from diagnose_print import _gripper_verdict, _plant_verdict, format_report
from diagnose_report import (
    GRIPPER_CHATTER_FLIPS_PER_100,
    STEP_RADIANS,
    Trace,
    analyse,
    fit_plant,
    gripper_stats,
    timing_stats,
)

EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "pi05" / "mars" / "franka"
SHIPPED = EXAMPLE_DIR / "configs" / "franka.toml"
CHUNK = 8


def _trace(cmd_velocity: np.ndarray, *, scale: float = 1.0, delay: int = 0) -> Trace:
    """A synthetic plant: ``dq[t] = scale * 0.2 * v[t-delay]``, integrated into ``q``."""
    cmd = np.asarray(cmd_velocity, dtype=np.float64).reshape(-1, 7)
    n = len(cmd)
    dq = np.zeros_like(cmd)
    for t in range(1, n):
        source = t - delay
        if source >= 0:
            dq[t] = scale * STEP_RADIANS * cmd[source]
    q = np.cumsum(dq, axis=0)
    executed = np.concatenate([cmd, np.zeros((n, 1))], axis=1)
    return Trace(
        tick=np.arange(n),
        t_send_s=np.arange(n) * 0.066,
        t_recv_s=np.arange(n) * 0.066 + 0.003,
        q_rad=q,
        gripper_position=np.zeros((n, 1)),
        executed=executed,
        plan=executed.copy(),
        served=cmd.copy(),
        deflection=np.zeros((n, 6)),
        chunk_boundary=np.arange(n) % CHUNK == 0,
        cmd_velocity=cmd.copy(),
        cmd_gripper=np.zeros((n, 1)),
        meta={
            "mode": "frs",
            "prompt": "pick the cube",
            "station_rate": 15.0,
            "n_action_steps": CHUNK,
            "n_reversal_steps": 10,
            "pinned_steps": 8,
        },
    )


@pytest.fixture
def command() -> np.ndarray:
    """An uncorrelated command sequence: a one-step shift is a visibly worse fit than lag 0."""
    return np.random.default_rng(0).uniform(-0.8, 0.8, (24, 7))


def test_a_faithful_plant_fits_lag_zero_with_scale_one(command):
    fit = fit_plant(_trace(command))
    assert fit.has_motion and fit.lag == 0
    assert fit.scale == pytest.approx(1.0)
    assert fit.r2 == pytest.approx(1.0)
    assert fit.per_joint == pytest.approx(np.ones(7))


def test_a_half_scale_plant_fits_scale_one_half(command):
    fit = fit_plant(_trace(command, scale=0.5))
    assert fit.lag == 0
    assert fit.scale == pytest.approx(0.5)
    assert fit.per_joint == pytest.approx(np.full(7, 0.5))
    assert fit.r2 == pytest.approx(1.0)


def test_a_one_step_late_plant_fits_lag_one(command):
    fit = fit_plant(_trace(command, delay=1))
    assert fit.lag == 1
    assert fit.scale == pytest.approx(1.0)
    assert fit.r2 == pytest.approx(1.0)
    verdict = _plant_verdict(fit)
    assert "one tick late" in verdict
    assert "before the action" in verdict
    assert "jog one joint" in verdict


def test_the_step_clock_puts_the_compute_spike_at_the_chunk_boundary(command):
    """A 0.9 s replan every 8 ticks and 3 ms elsewhere: the two medians are read off the clock."""
    trace = _trace(command)
    n = len(trace.tick)
    compute = np.full(n, 0.003)
    compute[CHUNK::CHUNK] = 0.9
    t_send = np.zeros(n)
    t_recv = np.zeros(n)
    t_recv[0] = 0.002
    for t in range(1, n):
        t_send[t] = t_recv[t - 1] + compute[t]
        t_recv[t] = t_send[t] + 0.001
    timing = timing_stats(replace(trace, t_send_s=t_send, t_recv_s=t_recv))
    assert timing.boundary_med_s == pytest.approx(0.9)
    assert timing.midchunk_med_s == pytest.approx(0.003)
    assert timing.n_boundaries == 3


def test_a_gripper_crossing_the_threshold_every_chunk_counts_flips(command):
    trace = _trace(command)
    n = len(trace.tick)
    executed = trace.executed.copy()
    executed[:, 7] = np.where((np.arange(n) // CHUNK) % 2 == 0, 0.1, 0.9)
    gripper = gripper_stats(replace(trace, executed=executed))
    assert gripper.bit_flips == 2
    assert gripper.flips_per_100 > GRIPPER_CHATTER_FLIPS_PER_100
    assert "chatter in the policy's command" in _gripper_verdict(gripper)


def test_a_constant_dry_run_trace_has_no_motion_verdict(command):
    trace = _trace(command, scale=0.0)
    fit = fit_plant(trace)
    assert not fit.has_motion
    assert "no motion" in _plant_verdict(fit)
    assert any("no motion" in line for line in format_report(Path("dry.npz"), analyse(trace)))


def test_corrupted_reaches_compose_arm(monkeypatch, tmp_path):
    """The flag reproduces the old corrupted-default runs; it must reach the composition root."""
    import cli
    import diagnose
    from config import load_config

    seen = {}
    compose_arm = cli.compose_arm

    def compose(command, config, path, **kwargs):
        seen.update(kwargs)
        return compose_arm(command, config, path, **kwargs)

    monkeypatch.setattr(cli, "compose_arm", compose)
    config = load_config(SHIPPED)
    station = diagnose.TimedStation(cli.open_station(config, dry_run=True), 1)
    ticks = diagnose.TickRecorder(1, None)
    monkeypatch.setattr(diagnose, "_run_capture", lambda args, config, arm: (station, ticks, 0))
    args = diagnose._parser().parse_args(
        ["--dry-run", "--corrupted", "--steps", "1", "--out", str(tmp_path / "corrupted.npz")]
    )
    assert diagnose.capture(args) == 0
    assert seen["corrupted"] is True


def test_a_dry_run_capture_writes_an_npz_the_report_reads(tmp_path, capsys):
    import diagnose

    out = tmp_path / "dry.npz"
    argv = ["--config", str(SHIPPED), "--mode", "frs", "--steps", "5", "--dry-run", "--prompt", "pick"]
    assert diagnose.main([*argv, "--out", str(out)]) == 0
    assert out.is_file()
    with np.load(out) as data:
        assert data["tick"].shape == (5,)
        assert data["q"].shape == (5, 7)
        assert data["executed"].shape == (5, 8)
        assert data["cmd_velocity"].shape == (5, 7)
        assert {"t_send", "t_recv", "gripper", "plan", "served", "deflection", "meta"} <= set(data.files)
    assert diagnose.main(["--report", str(out)]) == 0
    assert "no motion in this trace" in capsys.readouterr().out
