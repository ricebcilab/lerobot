"""Throwaway jog: hold one Franka joint at a constant command and measure how fast it actually moves.

The operator's three traces show the measured joint motion at ~0.03-0.04 rad per action unit per tick
against the documented 0.2 rad per unit per tick (``DESIGN.md``, "Units and the signal chain"). Those
traces cannot separate a constant scale, a speed cap, and a deadzone, because the policy's commands are
bursty, clipped and often stale. A constant command held for a moment is immune to all three: each
amplitude gets a fixed ``+a`` then ``-a`` hold and a zero settle, and the per-amplitude speed and ratio
say which shape it is. The reset settle also answers whether ``reset()`` homes the arm (the traces
start with a fast sweep while the commanded action is ~0). It talks to the station only: no policy, no
checkpoint, no SpaceMouse.

From this directory (``--dry-run`` is FakeStation: no hardware, no prompt, no watchdog; the joint
cannot move, so it prints the explicit no-motion verdict):

    python jog.py --config configs/franka.toml --dry-run --out /tmp/jog_dry.npz
    python jog.py --config configs/franka.toml --joint 3 --amplitudes 0.05 0.1 0.2 0.35 \\
        --seconds 0.8 --settle 0.4 --out /tmp/jog.npz

The verifier is the operator's: the default amplitude list starts at 0.05 units (0.15 rad/s at 15 Hz
under the 0.2 rad/unit convention) and the watchdog stops a hold after 0.5 rad. A faithful 3 rad/s
convention at 0.35 units would cross that in 0.17 s, so an early watchdog trip is itself the result.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from jog_analysis import (
    ARM_DIMS,
    STEP_RADIANS,
    JogTrace,
    SegmentSpec,
    analyse,
    save_jog,
)
from jog_print import format_table, reset_line, verdict
from numpy.typing import NDArray

if TYPE_CHECKING:
    from station import Station, StationManifest

EXAMPLE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = EXAMPLE_DIR / "configs" / "franka.toml"
DEFAULT_JOINT = 3
"""The elbow: the operator's default, and the joint the traces were read on."""

DRY_RUN_STEPS = 10
"""Steps per segment in ``--dry-run``: short enough for a smoke test, long enough for a table row."""


@dataclass(frozen=True)
class JogSpec:
    """The station's own pacing and the watchdog limit, read once before the arm moves."""

    joint: int
    rate_hz: float
    max_travel_rad: float


@dataclass(frozen=True)
class RunData:
    """The rows that ran, which segment sent each, and why the run stopped early (or ``None``)."""

    executed: NDArray
    segment: NDArray
    aborted: str | None


class TimedStation:
    """The station's timing proxy: one row per ``step`` call, delegating everything else.

    ``step`` records the send time, the receive time and the returned observation, so the trace can
    separate the client's compute from the station's block without touching ``loop.py``. The station
    owns the pace now: artoo holds each action to the next control tick, so a send's rate is the
    station's, not the client's.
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


class Jogger:
    """Sends one constant command per segment, paced by the station, and records the raw rows.

    Only the jogged joint is nonzero; the gripper is 0.0 (open) and the other six joints are 0.0.
    """

    def __init__(self, station: TimedStation, plan: tuple[SegmentSpec, ...], spec: JogSpec) -> None:
        self._station = station
        self._plan = plan
        self._spec = spec
        capacity = sum(segment.steps for segment in plan)
        self._executed = np.zeros((capacity, ARM_DIMS + 1))
        self._segment = np.zeros(capacity, dtype=int)
        self._joint_key = f"{station.arm}/joint_position"

    def run(self) -> RunData:
        """Drive the plan; a watchdog trip or Ctrl-C stops the whole run and returns what ran."""
        sent, aborted = 0, None
        try:
            observation = self._station.reset()
            for index, segment in enumerate(self._plan):
                segment_start_rad = self._joint_rad(observation)
                for _ in range(segment.steps):
                    action8 = self._action(segment)
                    observation = self._station.step(action8)
                    self._executed[sent] = action8
                    self._segment[sent] = index
                    sent += 1
                    if self._watchdog_trips(segment, segment_start_rad, observation):
                        aborted = self._abort_message(segment, segment_start_rad, observation)
                        break
                if aborted:
                    break
        except KeyboardInterrupt:
            aborted = "Ctrl-C"
        return RunData(self._executed[:sent], self._segment[:sent], aborted)

    def _action(self, segment: SegmentSpec) -> NDArray:
        """The 8-wide action: the constant amplitude on the one joint, zeros elsewhere and at the gripper."""
        action8 = np.zeros(ARM_DIMS + 1)
        action8[self._spec.joint] = segment.amplitude_units
        return action8

    def _joint_rad(self, observation: dict[str, NDArray]) -> float:
        return float(observation[self._joint_key][self._spec.joint])

    def _watchdog_trips(
        self, segment: SegmentSpec, start_rad: float, observation: dict[str, NDArray]
    ) -> bool:
        """Watch every segment but the reset settle: the post-reset sweep is what step 2 measures."""
        if segment.kind == "reset":
            return False
        return abs(self._joint_rad(observation) - start_rad) > self._spec.max_travel_rad

    def _abort_message(self, segment: SegmentSpec, start_rad: float, observation: dict[str, NDArray]) -> str:
        moved_rad = abs(self._joint_rad(observation) - start_rad)
        planned_rad = abs(segment.amplitude_units) * STEP_RADIANS * segment.steps
        return (
            f"watchdog: joint {self._spec.joint} moved {moved_rad:.2f} rad from the start of the "
            f"{segment.amplitude_units:+.2f}-unit hold (limit {self._spec.max_travel_rad:g} rad); under "
            f"the {STEP_RADIANS:g} rad/unit convention that hold would move {planned_rad:.2f} rad"
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Jog one Franka joint at a constant command (throwaway).")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="study config toml")
    parser.add_argument("--joint", type=int, default=DEFAULT_JOINT, help="joint index 0-6 (default 3)")
    parser.add_argument(
        "--amplitudes",
        type=float,
        nargs="+",
        default=[0.05, 0.1, 0.2, 0.35],
        help="action units, each in (0, 1], smallest first",
    )
    parser.add_argument("--seconds", type=float, default=0.8, help="each hold's duration (default 0.8)")
    parser.add_argument("--settle", type=float, default=0.4, help="the zero hold after reset and after -a")
    parser.add_argument("--max-travel", type=float, default=0.5, help="watchdog rad per hold (default 0.5)")
    parser.add_argument("--steps", type=int, help="steps per segment, overriding seconds/settle")
    parser.add_argument("--out", type=Path, default=Path("/tmp/jog.npz"), help="where to write the .npz")
    parser.add_argument("--yes", action="store_true", help="do not wait for Enter before moving the arm")
    parser.add_argument("--dry-run", action="store_true", help="FakeStation: no hardware, prompt or watchdog")
    return parser


def _validate(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Fail-closed on every input that could send a wild command: one joint, a bounded amplitude."""
    if not 0 <= args.joint < ARM_DIMS:
        parser.error(f"--joint must be in 0..{ARM_DIMS - 1}")
    if not args.amplitudes or any(not 0 < amplitude <= 1 for amplitude in args.amplitudes):
        parser.error("every --amplitudes value must be in (0, 1] action units")
    if args.seconds <= 0 or args.settle <= 0:
        parser.error("--seconds and --settle must be positive")
    if args.max_travel <= 0:
        parser.error("--max-travel must be positive")
    if args.steps is not None and args.steps < 2:
        parser.error("--steps must be at least 2")


def _plan(args: argparse.Namespace, rate_hz: float) -> tuple[SegmentSpec, ...]:
    """Reset settle, then per amplitude ``+a``, ``-a`` and a zero settle, smallest amplitude first."""
    if args.steps is not None or args.dry_run:
        hold_steps = settle_steps = max(2, args.steps or DRY_RUN_STEPS)
    else:
        hold_steps = max(2, round(args.seconds * rate_hz))
        settle_steps = max(2, round(args.settle * rate_hz))
    plan = [SegmentSpec("reset", 0.0, settle_steps)]
    for amplitude in sorted(args.amplitudes):
        plan.append(SegmentSpec("hold", amplitude, hold_steps))
        plan.append(SegmentSpec("hold", -amplitude, hold_steps))
        plan.append(SegmentSpec("zero", 0.0, settle_steps))
    return tuple(plan)


def _warn(spec: JogSpec, amplitudes: list[float], arm: str) -> None:
    """One line before anything moves: the joint, both unit conventions and the watchdog limit."""
    ordered = sorted(amplitudes)
    units = "/".join(f"{amplitude:g}" for amplitude in ordered)
    speeds = "/".join(f"{amplitude * STEP_RADIANS * spec.rate_hz:.2f}" for amplitude in ordered)
    limit = (
        "off (dry run)" if not np.isfinite(spec.max_travel_rad) else f"{spec.max_travel_rad:g} rad per hold"
    )
    print(
        f"jog: MOVES joint {spec.joint} on arm {arm!r}: amplitudes {units} units = {speeds} rad/s at "
        f"{spec.rate_hz:.2f} Hz under the {STEP_RADIANS:g} rad/unit convention; watchdog {limit}",
        flush=True,
    )


def _meta(args: argparse.Namespace, spec: JogSpec, arm: str, run: RunData) -> dict[str, Any]:
    """What the saved rows have to be read against, including the stop reason if there was one."""
    return {
        "joint": spec.joint,
        "rate_hz": spec.rate_hz,
        "station_arm": arm,
        "amplitudes_units": sorted(args.amplitudes),
        "hold_seconds": args.seconds,
        "settle_seconds": args.settle,
        "max_travel_rad": args.max_travel,
        "steps_per_segment": args.steps,
        "dry_run": args.dry_run,
        "config": str(args.config),
        "aborted": run.aborted,
    }


def _trace(
    timed: TimedStation, run: RunData, plan: tuple[SegmentSpec, ...], meta: dict[str, Any]
) -> JogTrace:
    """Pair the station's timed observations with the actions and segment labels the jog sent."""
    sent = len(run.executed)
    return JogTrace(
        tick=np.arange(sent),
        t_send_s=timed.t_send_s[:sent],
        t_recv_s=timed.t_recv_s[:sent],
        q_rad=timed.q_rad[:sent],
        gripper_position=timed.gripper_position[:sent],
        executed=run.executed,
        cmd_velocity=run.executed[:, :ARM_DIMS].copy(),
        cmd_gripper=run.executed[:, ARM_DIMS : ARM_DIMS + 1].copy(),
        segment=run.segment,
        segments=plan,
        meta=meta,
    )


def _jog(args: argparse.Namespace) -> JogTrace:
    """Open the station, confirm, drive the plan and close; returns whatever rows the run produced."""
    import cli
    from config import load_config

    station = cli.open_station(load_config(args.config), dry_run=args.dry_run)
    try:
        rate_hz = float(station.manifest.control_rate)
        spec = JogSpec(args.joint, rate_hz, float("inf") if args.dry_run else args.max_travel)
        plan = _plan(args, rate_hz)
        _warn(spec, args.amplitudes, station.arm)
        if not (args.dry_run or args.yes):
            input("jog: press Enter to move the arm (Ctrl-C aborts): ")
        timed = TimedStation(station, sum(segment.steps for segment in plan))
        run = Jogger(timed, plan, spec).run()
        return _trace(timed, run, plan, _meta(args, spec, station.arm, run))
    finally:
        station.close()


def main(argv: list[str] | None = None) -> int:
    """The command line: jog, then print and save whatever ran; 130 on Ctrl-C, 1 on a watchdog trip."""
    parser = _parser()
    args = parser.parse_args(argv)
    _validate(parser, args)
    trace = _jog(args)
    analysis = analyse(trace)
    for line in format_table(analysis):
        print(line, flush=True)
    print(reset_line(analysis), flush=True)
    result = verdict(analysis)
    print(f"verdict: {result.text}", flush=True)
    path = save_jog(Path(args.out), trace)
    note = f" ({trace.meta['aborted']})" if trace.meta["aborted"] else ""
    print(f"jog: wrote {path} ({len(trace.tick)} sends){note}", flush=True)
    if trace.meta["aborted"] == "Ctrl-C":
        return 130
    return 1 if trace.meta["aborted"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
