"""Throwaway diagnostic for the MARS-on-Franka example: live capture, then an offline report.

Not part of the runbook and not wired into ``cli.py``. It exists to answer two operational complaints
from one session's numbers: the gripper hovering and wiggling above an object in every policy mode (is
the c3po/r2d2 rig executing the policy's actions faithfully?), and FRS/MARS feeling start-pause-start
(the reversal pass roughly doubles the chunk-boundary compute, and a slow client makes observations
stale). The instrument does not change the loop: a station proxy times each ``step``, the loop's
``on_tick`` hook records the action, the plan, the served command and the deflection in force;
``diagnose_report.py`` measures the plant, the gripper and the step clock, and ``diagnose_print.py``
renders the verdicts.

Live capture (from this directory; ``--dry-run`` runs the same path on FakeStation/FakeSource/fake
bundle, with no hardware and no checkpoint):

    python diagnose.py --config configs/franka.toml --mode frs --steps 200 --corrupted \\
        --prompt "pick the cube" --out /tmp/diag_frs.npz
    python diagnose.py --config configs/franka.toml --mode autonomous --steps 200 \\
        --prompt "pick the cube" --out /tmp/diag_autonomous.npz
    python diagnose.py --config configs/franka.toml --mode frs --steps 5 --dry-run \\
        --out /tmp/diag_dry.npz

Add ``--corrupted`` to reproduce the config's ``[readout]`` (the old default); omit it for a clean run.

Report (one or more files; the last block subtracts the replan costs):

    python diagnose.py --report /tmp/diag_frs.npz /tmp/diag_autonomous.npz

Ctrl-C stops the run and still saves the completed rows, then returns 130. A dry run has a constant
joint position, so its report says ``no motion in this trace``: that is the degenerate-trace path, not
a plant measurement.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import diagnose_print
import numpy as np
from diagnose_report import ARM_DIMS, Trace, save_trace
from numpy.typing import NDArray

if TYPE_CHECKING:
    from cli import Arm
    from config import Config
    from loop import Loop
    from source import DeflectionSource
    from station import Station, StationManifest

EXAMPLE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = EXAMPLE_DIR / "configs" / "franka.toml"
TWIST_DIMS = 6  # the deflection's width: saved but not analysed


class TimedStation:
    """The station's timing proxy: one row per ``step`` call, delegating everything else.

    ``step`` records the send time, the receive time and the returned observation, so the report can
    separate the client's compute from the station's block without touching ``loop.py``.
    """

    def __init__(self, station: Station, capacity: int) -> None:
        self._station = station
        arm = station.arm
        self.t_send_s = np.full(capacity, np.nan)
        self.t_recv_s = np.full(capacity, np.nan)
        self.q_rad = np.full((capacity, ARM_DIMS), np.nan)
        self.gripper_position = np.full((capacity, 1), np.nan)
        self.count = 0
        self._joint_key = f"{arm}/joint_position"
        self._gripper_key = f"{arm}/gripper_position"

    @property
    def manifest(self) -> StationManifest:
        return self._station.manifest

    @property
    def arm(self) -> str:
        return self._station.arm

    def reset(self) -> dict[str, NDArray]:
        return self._station.reset()

    def step(self, action8: NDArray) -> dict[str, NDArray]:
        k = self.count
        self.t_send_s[k] = time.perf_counter()
        observation = self._station.step(action8)
        self.t_recv_s[k] = time.perf_counter()
        self.q_rad[k] = np.asarray(observation[self._joint_key], dtype=np.float64)
        self.gripper_position[k] = np.asarray(observation[self._gripper_key], dtype=np.float64)
        self.count = k + 1
        return observation

    def close(self) -> None:
        self._station.close()

    def cancel_episode(self) -> None:
        self._station.cancel_episode()


class SourceProbe:
    """The source's last deflection: the loop's hook has no other way to see the command's input."""

    def __init__(self, source: DeflectionSource) -> None:
        self._source = source
        self.last_deflection = np.zeros(TWIST_DIMS)

    def deflection(self) -> NDArray:
        self.last_deflection = np.asarray(self._source.deflection(), dtype=np.float64)
        return self.last_deflection

    def gripper(self) -> bool:
        return self._source.gripper()

    def reset(self) -> None:
        self._source.reset()

    def close(self) -> None:
        self._source.close()


class TickRecorder:
    """The per-tick rows the loop's ``on_tick`` hook hands over, preallocated to ``steps``."""

    def __init__(self, steps: int, source: SourceProbe | None) -> None:
        self.executed = np.full((steps, ARM_DIMS + 1), np.nan)
        self.plan = np.full((steps, ARM_DIMS + 1), np.nan)
        self.served = np.full((steps, ARM_DIMS), np.nan)
        self.deflection = np.zeros((steps, TWIST_DIMS))
        self._source = source
        self.count = 0

    def record(
        self, tick: int, action8: NDArray, plan8: NDArray | None, served7: NDArray | None, _q7: NDArray
    ) -> None:
        """One row; ``q`` is not taken here because the station proxy records the observation it returns."""
        self.executed[tick] = action8
        if plan8 is not None:
            self.plan[tick] = plan8
        if served7 is not None:
            self.served[tick] = served7
        if self._source is not None:
            self.deflection[tick] = self._source.last_deflection
        self.count = max(self.count, tick + 1)


def commanded_actions(executed: NDArray, arm: str) -> tuple[NDArray, NDArray]:
    """The station's own ``action_dict``, row by row: the clipped velocity and the binarized gripper."""
    from station import action_dict

    if len(executed) == 0:
        return np.zeros((0, ARM_DIMS)), np.zeros((0, 1))
    actions = [action_dict(row, arm) for row in executed]
    return (
        np.stack([action[f"{arm}/joint_velocity"] for action in actions]),
        np.stack([action[f"{arm}/gripper_position"] for action in actions]),
    )


def build_trace(meta: dict[str, Any], station: TimedStation, ticks: TickRecorder, arm: str) -> Trace:
    """The completed rows of both recorders, truncated to what both saw (Ctrl-C can stop mid-step)."""
    n = min(station.count, ticks.count)
    tick = np.arange(n)
    executed = ticks.executed[:n]
    cmd_velocity, cmd_gripper = commanded_actions(executed, arm)
    return Trace(
        tick=tick,
        t_send_s=station.t_send_s[:n],
        t_recv_s=station.t_recv_s[:n],
        q_rad=station.q_rad[:n],
        gripper_position=station.gripper_position[:n],
        executed=executed,
        plan=ticks.plan[:n],
        served=ticks.served[:n],
        deflection=ticks.deflection[:n],
        chunk_boundary=(tick % int(meta["n_action_steps"])) == 0,
        cmd_velocity=cmd_velocity,
        cmd_gripper=cmd_gripper,
        meta=meta,
    )


def git_head() -> str:
    """The example's git HEAD, so an npz names the code that took it (a worktree's HEAD is fine)."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=EXAMPLE_DIR, capture_output=True, text=True, check=False
    )
    return result.stdout.strip() or "unknown"


def capture_meta(args: argparse.Namespace, config: Config, arm: Arm, station: TimedStation) -> dict[str, Any]:
    """What the trace has to be read against: the run, the effective readout, the method and the code."""
    steering = config.modes.get(args.mode, config.steering)
    readout = arm.loop_config.readout
    return {
        "mode": args.mode,
        "config": str(args.config),
        "config_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
        "prompt": args.prompt,
        "steps": args.steps,
        "readout": {"corruption": readout.corruption, "noise": readout.noise, "seed": readout.seed},
        "station_rate": float(station.manifest.control_rate),
        "n_action_steps": int(config.policy.n_action_steps),
        "n_reversal_steps": int(steering.n_reversal_steps),
        "pinned_steps": int(steering.pinned_steps),
        "git_head": git_head(),
    }


def _drive(run_loop: Loop, args: argparse.Namespace, ticks: TickRecorder) -> int:
    """Run the loop, returning 130 when Ctrl-C stopped it (the caller still closes and saves)."""
    try:
        run_loop.run(prompt=args.prompt, max_steps=args.steps, on_tick=ticks.record)
    except KeyboardInterrupt:
        return 130
    return 0


def _run_capture(
    args: argparse.Namespace, config: Config, arm: Arm
) -> tuple[TimedStation, TickRecorder, int]:
    """Open the source and station, drive the loop, and close both whichever way the run ends."""
    import cli
    from loop import Loop

    source, probe, station = None, None, None
    ticks = TickRecorder(args.steps, None)
    try:
        if arm.loop_mode != "autonomous":
            if not args.dry_run and config.spacemouse.tare:
                print("spacemouse: leave the stick at rest while the source opens (tare)", flush=True)
            source = cli.open_source(config, args.dry_run)
            probe = SourceProbe(source)
            ticks = TickRecorder(args.steps, probe)
        station = TimedStation(cli.open_station(config, args.dry_run), args.steps)
        run_loop = Loop(
            config=arm.loop_config,
            station=station,
            mode=arm.loop_mode,
            source=probe,
            bundle=arm.bundle,
            steering=arm.steering,
            adapter_from_corruption=arm.adapter_from_corruption,
        )
        return station, ticks, _drive(run_loop, args, ticks)
    finally:
        if station is not None:
            station.close()
        if source is not None:
            source.close()


def capture(args: argparse.Namespace) -> int:
    """Run one episode through the real composition and save the trace; 130 if Ctrl-C stopped it."""
    import cli
    from config import load_config

    config = load_config(args.config)
    arm = cli.compose_arm(args.mode, config, args.config, dry_run=args.dry_run, corrupted=args.corrupted)
    station, ticks, code = _run_capture(args, config, arm)
    trace = build_trace(capture_meta(args, config, arm, station), station, ticks, station.arm)
    path = save_trace(Path(args.out), trace)
    note = " (interrupted)" if code else ""
    print(f"diagnose: wrote {path} ({len(trace.tick)} steps){note}", flush=True)
    return code


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Throwaway MARS-on-Franka plant/gripper/timing diagnostic.")
    parser.add_argument("--report", nargs="+", metavar="NPZ", help="report one or more captured .npz files")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="study config toml")
    parser.add_argument("--mode", default="frs", help="a session command or a [modes.<name>] table")
    parser.add_argument("--steps", type=int, default=200, help="control steps to capture (default 200)")
    parser.add_argument("--prompt", default="", help="the task prompt the policy runs")
    parser.add_argument("--out", type=Path, help="where the live capture writes its .npz")
    parser.add_argument("--dry-run", action="store_true", help="FakeStation + FakeSource + fake_bundle")
    parser.add_argument("--corrupted", action="store_true", help="apply [readout] instead of clean")
    return parser


def main(argv: list[str] | None = None) -> int:
    """The command line: ``--report`` reads traces, otherwise one live capture."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.report:
        return diagnose_print.report_main(args.report)
    if args.out is None:
        parser.error("--out is required for a live capture")
    if args.steps < 1:
        parser.error("--steps must be at least 1")
    return capture(args)


if __name__ == "__main__":
    raise SystemExit(main())
