"""The bring-up diagnostic: print what the station, the SpaceMouse and the checkpoint are.

``mars-franka probe --config PATH`` runs four sections and prints each one's status. It sends no
action: the one ``reset()`` is the station's own episode signal and the only other station call is a
read-only ``step(None)``. A section that cannot run says why and the next one still runs; the exit
status is 0 only when every section passed.

Two rules make the report usable when something goes wrong. Every line a section collected is printed
even when a later step of that section fails (the session lost the checkpoint facts because the policy
step raised after collecting them; the section now returns its lines with the failure). And an
unexpected exception prints its traceback: a diagnostic must not swallow the stack.

The configuration section ends with the command calibration: the twelve full deflections' intent and
served command in action units, and each one's ratio to the fixed noise floor. That is what the
operator's tuning does to the signal-to-noise ratio, which the shipped mapping sets at the boundary --
a full +x push rises 0.96 sigma above the noise, so the section warns rather than passing a scale it
cannot prove.

The SpaceMouse section answers the question the session exposed: a 3Dconnexion device can expose five
hidraw nodes for one mouse and only one carries the reports, and the six axes can arrive in one of two
layouts. It prints every 3Dconnexion node's ``HID_NAME`` and report-descriptor size, tallies every
``(report id, byte length)`` pair over the read window, and for each pair prints the max ``|int16|`` of
the translation triple at offset 1 and — for a payload of 12 bytes or more — of the rotation triple at
offset 7. The verdict accepts both layouts: rotation is present when id 2 reports arrive (a SpaceMouse
Pro and similar) or when the id 1 six-axis report's second triple moved beyond a few counts (a
SpaceMouse Wireless through its Universal Receiver sends all six axes in one 13-byte report and never
an id 2). A configured ``[spacemouse] path`` is checked against the 3Dconnexion nodes and the tally: a
pin that is not the mouse, or that was silent while another node reported, is a FAIL naming the node
that did report and the fix (leave ``path = ""`` to let the source search). Then it builds the real
``SpaceMouseSource`` and prints the node it picks (or that none has reported yet, since selection is
lazy), the rest six-vector it actually used and whether it tared.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import os
import select
import shutil
import struct
import sys
import time
import traceback
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import bridge
import numpy as np
import readout
import stats
from bridge import ARM_DIMS, TWIST_DIMS
from config import Config, load_config
from numpy.typing import NDArray
from station import observation_batch

DEFAULT_CONFIG = Path(__file__).parent / "configs" / "franka.toml"
Report = tuple[list[str], int, str | None]  # (lines, failed checks, unavailable reason)

HOLD_SECONDS = 1.0  # the read-only step(None) window: about 15 control steps at 15 Hz
HOLD_TOLERANCE_RAD = 0.1  # measured uncommanded drift is 0.0001-0.005 rad per step (plant.md)
SPACEMOUSE_SECONDS = 5.0  # two full pushes per axis
REST_WINDOW = 0.5  # after the pushes the operator releases; this catches the zeroing reports
HIDRAW_SYSFS = Path("/sys/class/hidraw")
"""Where a hidraw node's uevent and report descriptor live."""

# lerobot's teleop_spacemouse.REPORT_TRANSLATION/REPORT_ROTATION, kept local so the formatting below
# is a pure function of synthetic report bytes (the section imports lerobot only to find the device).
REPORT_TRANSLATION = 1
REPORT_ROTATION = 2

SIX_AXIS_REPORT_BYTES = 13
"""The six-axis single report's length: the id, then three translation and three rotation int16s."""

ROTATION_MOTION_COUNTS = 5
"""The |int16| an id 1 second triple must exceed to count as the operator twisting: the rest triple is
zero and a full twist reached 350 counts, so five counts is noise, not motion."""

STEERED_MODES = ("fc", "frs")
"""The modes the policy section times: flow control and FRS, the two shipped methods that steer."""

STEER_DUMMY_COUNTS = 0.05
"""The steered timing's dummy command in dims 0-2: above the shipped [command] deadband (0.0), so the
steering core takes its steered path (FRS's reversal) instead of the unsteered one, and small enough to
be irrelevant -- nothing is sent."""

QUIET_SNR = 1.5
"""The best full-deflection SNR below which the interface's command is inside its own noise: a full push
then rises less than 1.5 sigma above ``[readout]`` noise, and the shipped interface's 0.96 does."""

_TWIST_AXES = ("x", "y", "z", "rx", "ry", "rz")
"""The twist's six axes in order: the first three take ``translation_gain``, the last three rotation."""


def _error(error: BaseException | None) -> str:
    message = str(error).strip() if error is not None else ""
    name = type(error).__name__ if error is not None else "no error"
    return f"{name}: {message}" if message else name


def _vec(values: Sequence[float]) -> str:
    return "[" + " ".join(f"{float(value):+.3f}" for value in values) + "]"


def _counts(values: Sequence[int]) -> str:
    """The tally's maxima as raw counts, signed: ``[+350 -40 +12]``."""
    return "[" + " ".join(f"{int(value):+d}" for value in values) + "]"


def _ic_gain_text(value: str | float) -> str:
    """FC's ``ic_gain`` as one token: ``action`` the word, a numeric gain without trailing zeros."""
    return value if isinstance(value, str) else f"{value:g}"


def _check(lines: list[str], passed: bool, label: str, detail: str = "") -> int:
    lines.append(f"[{'PASS' if passed else 'FAIL'}] {label}" + (f": {detail}" if detail else ""))
    return 0 if passed else 1


def _unavailable(lines: list[str], reason: str) -> Report:
    lines.append(f"[UNAVAILABLE] {reason}")
    return lines, 0, reason


@dataclass(frozen=True)
class Push:
    """One full-deflection push's command scale in action units, and its ratio to the noise floor."""

    label: str
    intent_norm: float
    served_norm: float
    snr: float | None  # None when [readout] noise is 0: there is no floor to compare against


def deflection_pushes(config: Config, q0: NDArray, settled: readout.Readout) -> list[Push]:
    """The twelve full-deflection pushes: ``||intent||``, ``||served||`` and ``SNR`` in action units.

    A push is the twist a full deflection makes on one axis. ``intent`` is the operator's command the
    bridge serves (``bridge.operator_command``), ``served`` is the readout's own formula at the session's
    ``F`` and gain with no noise draw (``bridge.readout``), and the floor is ``||sigma7||``.
    """
    sigma7 = settled.sigma7
    floor = 0.0 if sigma7 is None else float(np.linalg.norm(sigma7))
    pushes = []
    for label, twist in _full_deflection_twists(config):
        intent = bridge.operator_command(twist, q0, config.command.twist_length)
        served = bridge.readout(intent, settled.matrix7, None, settled.gain)
        served_norm = float(np.linalg.norm(served))
        pushes.append(
            Push(
                label, float(np.linalg.norm(intent)), served_norm, None if not floor else served_norm / floor
            )
        )
    return pushes


def _full_deflection_twists(config: Config) -> list[tuple[str, NDArray]]:
    """The twelve twists: the translation gain on ±x/±y/±z and the rotation gain on ±rx/±ry/±rz."""
    twists = []
    for axis, name in enumerate(_TWIST_AXES):
        gain = config.command.translation_gain if axis < 3 else config.command.rotation_gain
        for label, sign in (("+", 1.0), ("-", -1.0)):
            twist = np.zeros(TWIST_DIMS)
            twist[axis] = sign * float(gain)
            twists.append((f"{label}{name}", twist))
    return twists


def command_calibration(config: Config, q0: NDArray | None, action_std: NDArray | None) -> list[str]:
    """The command-calibration block, or one ``[INFO]`` line when it cannot be measured.

    ``q0`` and the statistics' per-dim ``action_std`` are what the command's scale and the noise floor
    need; either missing leaves the scale unmeasured, which the probe reports rather than guesses.
    """
    if q0 is None:
        return ["[INFO] command calibration: no q0, so a full deflection has no command to measure"]
    if action_std is None and config.readout.noise:
        return ["[INFO] command calibration: the noise scale is unavailable, so there is no floor to compare"]
    settled = readout.resolve(config, q0=q0, action_std7=action_std)
    pushes = deflection_pushes(config, q0, settled)
    lines = [
        f"  command calibration at q0 (full deflection, action units; noise floor {_floor(config, settled)}):",
        "    axis  intent  served  SNR",
    ]
    for push in pushes:
        snr = "off" if push.snr is None else f"{push.snr:.2f}"
        lines.append(f"    {push.label:<6}{push.intent_norm:<8.3f}{push.served_norm:<8.3f}{snr}")
    best = max((push.snr for push in pushes if push.snr is not None), default=None)
    if best is not None and best < QUIET_SNR:
        lines.append(
            f"  [WARN] a full push is at or under the interface noise (best SNR {best:.2f}): "
            "the shared modes cannot see"
        )
        lines.append(
            "    intent above the jitter; lower [readout] noise or raise [command] gains, and record the choice."
        )
    return lines


def _floor(config: Config, settled: readout.Readout) -> str:
    """The noise floor's text: ``0.623 = 0.35 x action std``, or ``off`` when the noise is off."""
    if settled.sigma7 is None:
        return "off"
    return f"{float(np.linalg.norm(settled.sigma7)):.3f} = {config.readout.noise:g} x action std"


def configuration_section(
    config: Config, path, observation, reset_error, lines: list[str] | None = None
) -> Report:
    """The config summary, then q0 / F7 / gain / noise sigma as the loop would resolve them."""
    lines = [] if lines is None else lines
    hi = lines.append
    st, cmd, pol, cam, ro = config.station, config.command, config.policy, config.cameras, config.readout
    hi(f"config: {path} (unknown keys refused); command: probe")
    hi(f"station: {st.arm} at {st.host}:{st.port}, rate {st.rate:g} Hz; policy: {pol.path} on {pol.device}")
    hi(
        f"policy: n_action_steps {pol.n_action_steps}, dtype {pol.dtype}; cameras: exterior "
        f"{cam.exterior!r}, wrist {cam.wrist!r}, third {cam.third or 'omitted (zero mask)'}"
    )
    hi(
        f"command: translation_gain {cmd.translation_gain:g}, rotation_gain {cmd.rotation_gain:g}, "
        f"twist_length {cmd.twist_length:g}, deadband {cmd.deadband:g}, gain {cmd.gain}"
    )
    hi(
        f"readout: corruption {ro.corruption!r}, noise {ro.noise:g} sigma, seed {ro.seed}; steering: "
        f"n_reversal_steps {config.steering.n_reversal_steps}, pinned_steps {config.steering.pinned_steps}"
    )
    modes = []
    for name, mode in sorted(config.modes.items()):
        if mode.mode == "flow_control":
            knobs = f"tau {mode.tau}, lam {mode.lam}, ic_gain {_ic_gain_text(mode.ic_gain)}"
        else:
            knobs = f"n_reversal_steps {mode.n_reversal_steps}, pinned_steps {mode.pinned_steps}"
        adapters = []
        if mode.adapter_matrix is not None:
            adapters.append(f"matrix {mode.adapter_matrix}")
        if mode.adapter_user is not None:
            adapters.append(f"user {mode.adapter_user}")
        if mode.adapter_task is not None:
            adapters.append(f"task {mode.adapter_task}")
        adapter = f", adapter {', '.join(adapters)}" if adapters else ""
        modes.append(f"{name}={mode.mode}({knobs}{adapter})")
    hi(f"modes: {'; '.join(modes)}; every session is clean unless --corrupted selects [readout]")
    q0, source = None, None
    if cmd.q0:
        q0, source = np.asarray(cmd.q0, dtype=np.float64), "from [command] q0"
    elif observation is not None:
        try:
            q0, source = bridge.nominal_pose(observation, st.arm), "the station reset pose"
        except ValueError as error:
            hi(f"[INFO] q0: {error}")
    if q0 is None:
        why = _error(reset_error) if reset_error is not None else "no reset observation"
        hi(f"[INFO] q0: the reset pose is unavailable ({why}); set [command] q0 to pin it")
    else:
        hi(f"q0: {_vec(q0)} ({source})")
    spec, matrix7 = ro.corruption, None
    if spec is None:
        hi("corruption: off (F7 is the identity)")
    elif q0 is None:
        hi("[INFO] F7, gain: unresolved without q0; the identity is not this session's corruption")
    else:
        random = isinstance(spec, dict) and set(spec) == {"random"}
        rng = np.random.default_rng([int(ro.seed), 0]) if random else None
        matrix7 = bridge.corruption_lift(bridge.matrix6_from_spec(spec, rng), q0, cmd.twist_length)
        hi("F7 (7x7, the corruption lift the loop applies):")
        for row in matrix7:
            hi("  " + _vec(row))
        hi(f"||F7||2 = {float(np.linalg.norm(matrix7, 2)):.4f}")
        if rng is not None:
            hi("  one draw for episode 0: a {random} family is redrawn every episode")
    if cmd.gain != "auto":
        hi(f"gain: {float(cmd.gain):.4f} (set in [command])")
    elif spec is None:
        hi("gain: 1.0 (auto with the corruption off)")
    elif matrix7 is not None:
        hi(f"gain: {1.0 / float(np.linalg.norm(matrix7, 2)):.4f} (auto = 1/||F7||2)")
    if not ro.noise:
        hi("noise sigma: off (readout.noise 0.0)")
        action_std = None
    else:
        try:
            action_std = stats.action_std(pol.stats)
        except (OSError, ValueError) as error:
            hi(f"[INFO] noise sigma: cannot be scaled: {_error(error)}; the loop refuses noise")
            action_std = None
        else:
            hi(
                f"noise sigma (8 dims: 7 command dims + gripper; the loop's noise is the first "
                f"{ARM_DIMS}): {_vec(ro.noise * action_std)} ({ro.noise:g} x action std)"
            )
    lines.extend(command_calibration(config, q0, action_std))
    return lines, 0, None


def station_section(
    config: Config, station, observation, reset_error, lines: list[str] | None = None
) -> Report:
    """The station: manifest, rates, one reset, the camera feeds, a held second, action shape and spec."""
    if station is None:
        reason = _error(reset_error) if reset_error is not None else "the station is not available"
        return _unavailable([] if lines is None else lines, reason)
    lines = [] if lines is None else lines
    failures = 0
    hi = lines.append
    m, cfg = station.manifest, config.station
    hi(
        f"manifest: arms {list(m.arms) or 'none'}, cameras {list(m.cameras) or 'none'}, "
        f"action keys {list(m.action_keys) or 'none'}, native rate {m.control_rate:g} Hz"
    )
    arms = m.arms
    failures += _check(lines, len(arms) == 1, "single arm", f"{list(arms)} (the loop drives exactly one)")
    rate = f"native {m.control_rate:g} vs requested {cfg.rate:g} Hz"
    failures += _check(lines, m.control_rate >= cfg.rate, "rate", rate)
    arm = arms[0] if arms else cfg.arm
    if observation is None:
        reason = _error(reset_error) if reset_error is not None else "no observation"
        failures += _check(lines, False, "reset()", reason)
    else:
        for key in sorted(observation):
            value = np.asarray(observation[key])
            hi(f"  {key}: {value.shape} {value.dtype}")
        try:
            hi(f"reset pose q: {_vec(bridge.nominal_pose(observation, arm))}")
        except ValueError as error:
            failures += _check(lines, False, "reset pose", str(error))
    for role in ("exterior", "wrist", "third"):
        feed = getattr(config.cameras, role)
        if feed is None:
            hi("camera third: omitted (the model fills it with a -1 image and a zero mask)")
            continue
        if observation is None:
            continue
        if feed not in observation:
            failures += _check(lines, False, f"camera {role}", f"{feed!r} is not in the observation")
            continue
        frame = np.asarray(observation[feed])
        valid = frame.ndim == 3 and frame.shape[2] == 3 and frame.dtype == np.uint8
        detail = f"{feed}: {frame.shape} {frame.dtype}, mean {frame.mean():.1f}/255"
        failures += _check(lines, valid, f"camera {role}", detail)
    if observation is not None:
        try:
            start = bridge.nominal_pose(observation, arm)
            started = time.monotonic()
            pose, steps = start, 0
            while (elapsed := time.monotonic() - started) < HOLD_SECONDS:
                pose = bridge.nominal_pose(station.step(None), arm)
                steps += 1
        except Exception as error:
            failures += _check(lines, False, "step(None)", _error(error))
        else:
            delta = np.abs(pose - start)
            detail = f"max |dq| {delta.max():.4f} rad over {elapsed:.2f} s, {steps} steps"
            failures += _check(lines, delta.max() <= HOLD_TOLERANCE_RAD, "holds without a command", detail)
    shape = tuple(station.action_shape)
    detail = f"{shape} (the station's canonical action: 7 joint velocities + the gripper)"
    failures += _check(lines, shape == (ARM_DIMS + 1,), "action shape", detail)
    try:
        spec = station.spec()
    except Exception as error:
        failures += _check(lines, False, "spec()", _error(error))
    else:
        hi(_spec_line(spec))
    return lines, failures, None


def _spec_line(spec: dict) -> str:
    """The station's own timing/build report as one line: achieved rate, jitter, late actions, build."""
    build = spec.get("build") or {}
    rate = spec.get("achieved_rate_hz")
    jitter = spec.get("tick_jitter_ms")
    return (
        f"spec: achieved {_number_text(rate)} Hz, tick jitter {_number_text(jitter)} ms, "
        f"late actions {spec.get('late_actions', '?')}, "
        f"action normalizations {spec.get('action_normalizations', '?')}, "
        f"build {build.get('artoo', '?')} / protocol {build.get('protocol', '?')}"
    )


def _number_text(value) -> str:
    """A spec number to two decimals; an absent one is ``?`` rather than a formatting error."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "?"
    return f"{float(value):.2f}"


# ---------------------------------------------------------------- the SpaceMouse


@dataclass
class Tally:
    """The SpaceMouse read window: every ``(report id, byte length)`` pair the nodes delivered.

    ``seen`` counts each pair per node; ``peaks`` holds the maxima of the int16 triples at offset 1
    (and at offset 7 when the report is long enough), keyed by ``(node, report id, length)``;
    ``last`` holds those triples as of the newest report and ``order`` records arrival sequence, so
    the rest six-vector can use the newest translation/rotation report.
    """

    seen: dict[str, dict[tuple[int, int], int]] = field(default_factory=dict)
    peaks: dict[tuple[str, int, int], tuple[tuple[int, int, int], tuple[int, int, int] | None]] = field(
        default_factory=dict
    )
    last: dict[tuple[str, int, int], tuple[tuple[int, int, int], tuple[int, int, int] | None]] = field(
        default_factory=dict
    )
    order: dict[tuple[str, int, int], int] = field(default_factory=dict)
    serial: int = 0


@dataclass(frozen=True)
class SourceFacts:
    """What the real ``SpaceMouseSource`` reported when the probe built one after the read window.

    ``path`` is None when no translation report arrived in the probe's window, so the source left the
    selection lazy; ``rest_assumed_zero`` says the tare captured zeros because nothing had reported.
    """

    path: str | None
    tare: bool
    rest: NDArray | None
    at_rest: NDArray
    rest_assumed_zero: bool = False


def hidraw_nodes() -> list[str]:
    """Every /dev/hidraw* node, sorted; empty on a machine without Linux hidraw devices."""
    return sorted(str(path) for path in Path("/dev").glob("hidraw*"))


def _uevent(node: str, sysfs: Path | str | None = None) -> str:
    """A node's uevent (``HID_ID``, ``HID_NAME``, ...); "" when the sysfs entry is unreadable."""
    root = HIDRAW_SYSFS if sysfs is None else Path(sysfs)
    try:
        return (root / Path(node).name / "device" / "uevent").read_text()
    except OSError:
        return ""


def _uevent_field(uevent: str, name: str) -> str | None:
    prefix = f"{name}="
    for line in uevent.splitlines():
        if line.startswith(prefix):
            return line[len(prefix) :].strip()
    return None


def _report_descriptor_size(node: str, sysfs: Path | str | None = None) -> int | None:
    """The HID report descriptor's byte length from sysfs, or None when it is not readable."""
    root = HIDRAW_SYSFS if sysfs is None else Path(sysfs)
    try:
        return (root / Path(node).name / "device" / "report_descriptor").stat().st_size
    except OSError:
        return None


def _node_line(node: str, is_spacemouse: bool, sysfs: Path | str | None = None) -> str:
    """One hidraw node; a 3Dconnexion node also says its ``HID_NAME`` and descriptor size."""
    uevent = _uevent(node, sysfs)
    hid = _uevent_field(uevent, "HID_ID") or "?"
    kind = "3Dconnexion" if is_spacemouse else "other"
    line = f"hidraw {node}: HID_ID {hid} ({kind})"
    if not is_spacemouse:
        return line
    name = _uevent_field(uevent, "HID_NAME")
    line += f", HID_NAME {name!r}" if name else ", HID_NAME ?"
    size = _report_descriptor_size(node, sysfs)
    line += f", report descriptor {size} bytes" if size is not None else ", report descriptor unavailable"
    return line


def _tally(tally: Tally, node: str, data: bytes) -> None:
    """Count one raw hidraw report and keep the maxima of its int16 triples.

    The first byte is the report id, so a translation report (three int16) is 7 bytes and the rotation
    triple at offset 7 needs 12 bytes after the id (a 13-byte report: the six-axis single report's
    shape, where the translation is triple one and the rotation triple two). Reports shorter than a
    triple are counted but have no maxima; that which ids arrive is the finding, so a short report
    still counts toward its pair.
    """
    pair = (data[0], len(data))
    counts = tally.seen.setdefault(node, {})
    counts[pair] = counts.get(pair, 0) + 1
    if len(data) < 7:
        return
    first = struct.unpack_from("<hhh", data, 1)
    second = struct.unpack_from("<hhh", data, 7) if len(data) >= SIX_AXIS_REPORT_BYTES else None
    key = (node, *pair)
    tally.serial += 1
    tally.order[key] = tally.serial
    previous = tally.peaks.get(key)
    if previous is None:
        tally.peaks[key] = (
            tuple(abs(value) for value in first),
            None if second is None else tuple(abs(value) for value in second),
        )
    else:
        peak_first, peak_second = previous
        tally.peaks[key] = (
            tuple(max(abs(value), peak) for value, peak in zip(first, peak_first, strict=True)),
            None
            if peak_second is None or second is None
            else tuple(max(abs(value), peak) for value, peak in zip(second, peak_second, strict=True)),
        )
    tally.last[key] = (first, second)


def _read_reports(opened: dict, seconds: float, tally: Tally) -> None:
    fds, deadline = list(opened), time.monotonic() + seconds
    while fds and time.monotonic() < deadline:
        ready, _, _ = select.select(fds, [], [], 0.25)
        for fd in ready:
            try:
                data = os.read(fd, 64)
            except OSError:
                fds.remove(fd)
                continue
            if data:
                _tally(tally, opened[fd], data)
            else:
                fds.remove(fd)  # b"" means the device went away, not a report


def _max_counts(tally: Tally, report_id: int) -> tuple[int, int, int] | None:
    """The per-axis largest |int16| of a report id's triples, across nodes and lengths; None if absent."""
    triples = [maxima[0] for key, maxima in tally.peaks.items() if key[1] == report_id]
    if not triples:
        return None
    return tuple(max(triple[axis] for triple in triples) for axis in range(3))  # type: ignore[return-value]


def _second_counts(tally: Tally, report_id: int) -> tuple[int, int, int] | None:
    """The per-axis largest |int16| of a report id's second triple (offset 7); None if none was wide enough."""
    triples = [
        maxima[1] for key, maxima in tally.peaks.items() if key[1] == report_id and maxima[1] is not None
    ]
    if not triples:
        return None
    return tuple(max(triple[axis] for triple in triples) for axis in range(3))  # type: ignore[return-value]


def _newest(tally: Tally, report_id: int) -> tuple[int, int, int] | None:
    """The first triple of the newest report of ``report_id`` across the nodes; None if absent."""
    keys = [key for key in tally.last if key[1] == report_id]
    if not keys:
        return None
    return tally.last[max(keys, key=tally.order.__getitem__)][0]


def _newest_second(tally: Tally, report_id: int) -> tuple[int, int, int] | None:
    """The second triple of the newest report of ``report_id`` wide enough to carry one; None if absent."""
    keys = [key for key, maxima in tally.last.items() if key[1] == report_id and maxima[1] is not None]
    if not keys:
        return None
    return tally.last[max(keys, key=tally.order.__getitem__)][1]


def _tally_lines(tally: Tally) -> list[str]:
    """Every pair's count per node, then every pair's triple maxima — the rotation-shape evidence.

    The triples are labelled by the layout they belong to: the translation is the triple at offset 1
    (id 1), the rotation is at offset 7 of the combined id 1 report (and at offset 1 of the id 2 pair
    layout's report, which the per-pair ``id`` already names).
    """
    lines: list[str] = []
    for node in sorted(tally.seen):
        pairs = ", ".join(
            f"id {report} ({length} bytes) x {count}"
            for (report, length), count in sorted(tally.seen[node].items())
        )
        lines.append(f"  {node} reports: {pairs}")
    for key in sorted(tally.peaks, key=lambda item: (item[0], item[1], item[2])):
        node, report, length = key
        first, second = tally.peaks[key]
        line = f"  {node} id {report} ({length} bytes): max |int16| translation (offset 1) {_counts(first)}"
        if second is not None:
            line += f", rotation (offset 7) {_counts(second)}"
        lines.append(line)
    return lines


def _rest_from_tally(tally: Tally, config: Config) -> NDArray:
    """The rest six-vector from the newest raw reports, scaled and mapped like the source would."""
    translation = _newest(tally, REPORT_TRANSLATION) or (0, 0, 0)
    rotation = (
        _newest(tally, REPORT_ROTATION)
        or _newest_second(tally, REPORT_TRANSLATION)  # the combined layout carries it in the id 1 report
        or (0, 0, 0)
    )
    raw = np.asarray([*translation, *rotation], dtype=np.float64)
    scale = np.asarray([config.spacemouse.full_scale] * 3 + [config.spacemouse.rotation_full_scale] * 3)
    source = np.asarray(config.spacemouse.source, dtype=np.intp)
    sign = np.asarray(config.spacemouse.sign, dtype=np.float64)
    gain = np.asarray(config.spacemouse.gain, dtype=np.float64)
    return raw[source] * sign * gain / scale


def _source_facts(config: Config) -> tuple[SourceFacts | None, Exception | None]:
    """Build the real ``SpaceMouseSource`` the session uses, and record what it chose and tared."""
    try:
        from source import SpaceMouseSource

        source = SpaceMouseSource(
            path=config.spacemouse.path or None,
            hid_id=config.spacemouse.hid_id or None,
            full_scale=config.spacemouse.full_scale,
            rotation_full_scale=config.spacemouse.rotation_full_scale,
            source=config.spacemouse.source,
            sign=config.spacemouse.sign,
            gain=config.spacemouse.gain,
            tare=config.spacemouse.tare,
        )
    except (OSError, ImportError) as error:  # a quiet or unreadable device is a report line
        return None, error
    try:
        facts = SourceFacts(
            path=source.path,
            tare=source.tare,
            rest=source.rest,
            at_rest=np.asarray(source.deflection(), dtype=np.float64).copy(),
            rest_assumed_zero=source.rest_assumed_zero,
        )
    finally:
        source.close()
    return facts, None


def _delivered_translation(tally: Tally, node: str) -> bool:
    """Whether a node delivered a translation report (id 1); a button report alone does not count."""
    return any(report == REPORT_TRANSLATION for report, _length in tally.seen.get(node, {}))


def _translation_text(nodes: Sequence[str]) -> str:
    """Name the nodes that delivered a translation report, the verb agreeing in number."""
    verb = "delivered a translation report" if len(nodes) == 1 else "delivered translation reports"
    return f"{', '.join(nodes)} {verb}"


def _pinned_checks(lines: list[str], config: Config, tally: Tally, spacemice: Sequence[str] | None) -> int:
    """Check a configured ``[spacemouse] path`` against the nodes that are 3Dconnexion and reported.

    The tally reads every node, so it passes while the source would open a dead pinned one: the
    configured path is checked here. "Reported" is a translation report, because that is what the
    source reads: a pinned node that only delivered a button report carries no motion. With
    ``path = ""`` there is nothing to check (the source searches); ``spacemice`` is None when the
    caller has no node list.
    """
    pinned = config.spacemouse.path
    if not pinned or spacemice is None:
        return 0
    reporting = [node for node in spacemice if _delivered_translation(tally, node)]
    fix = '[spacemouse] path = "" to search'
    if reporting:
        fix += f' or path = "{reporting[0]}" to pin it'
    if pinned not in spacemice:
        others = (
            _translation_text(reporting)
            if reporting
            else "no 3Dconnexion node delivered a translation report"
        )
        return _check(
            lines,
            False,
            f"pinned node {pinned}",
            f"not a 3Dconnexion node; the 3Dconnexion nodes are {', '.join(spacemice)}; {others}, so "
            f"set {fix}",
        )
    if _delivered_translation(tally, pinned):
        return _check(
            lines, True, f"pinned node {pinned}", "delivered a translation report in the read window"
        )
    if reporting:
        return _check(
            lines,
            False,
            f"pinned node {pinned} reports",
            f"silent in the read window; {_translation_text(reporting)}, so set {fix}",
        )
    return 0  # no translation report anywhere: the translation check already fails, the pin is unproven


def _mouse_report(
    lines: list[str],
    failures: int,
    config: Config,
    tally: Tally,
    source: SourceFacts | None,
    source_error: Exception | None,
    spacemice: Sequence[str] | None = None,
) -> tuple[list[str], int]:
    """The tallied report, the checks, the scales to copy, and the source's pick, rest and tare.

    Rotation is one check over both device layouts: id 2 reports are the pair layout's rotation
    (SpaceMouse Pro and similar), while the combined layout puts it in the id 1 six-axis report's
    second triple (SpaceMouse Wireless through its Universal Receiver) and sends no id 2 at all.
    ``spacemice`` is the 3Dconnexion node list the configured path is checked against.
    """
    hi = lines.append
    lines.extend(_tally_lines(tally))
    translation = _max_counts(tally, REPORT_TRANSLATION)
    detail = (
        "none arrived"
        if translation is None
        else f"max |counts| x {translation[0]} y {translation[1]} z {translation[2]}"
    )
    failures += _check(
        lines, translation is not None, f"id {REPORT_TRANSLATION} (translation) reports", detail
    )
    rotation = _max_counts(tally, REPORT_ROTATION)
    combined = _second_counts(tally, REPORT_TRANSLATION)
    combined_moved = combined is not None and max(combined) > ROTATION_MOTION_COUNTS
    rotation_scale = None
    if rotation is not None:  # the pair layout: id 2 reports are the rotation's own evidence
        detail = f"max |counts| x {rotation[0]} y {rotation[1]} z {rotation[2]}"
        failures += _check(lines, True, f"id {REPORT_ROTATION} (rotation) reports", detail)
        rotation_scale = max(rotation)
    elif combined_moved:  # the combined layout: rotation is the id 1 report's second triple
        detail = (
            f"max |counts| x {combined[0]} y {combined[1]} z {combined[2]} "
            f"(the id {REPORT_TRANSLATION} six-axis report's second triple, offset 7)"
        )
        failures += _check(lines, True, "rotation in the combined report", detail)
        rotation_scale = max(combined)
    else:
        failures += _check(
            lines, False, f"id {REPORT_ROTATION} (rotation) reports", "none arrived on any node"
        )
        hi(
            "[DIAG] no rotation motion arrived in either layout: id 2 never arrived and no id "
            f"{REPORT_TRANSLATION} six-axis report ({SIX_AXIS_REPORT_BYTES} bytes) moved its second "
            f"triple above +{ROTATION_MOTION_COUNTS} counts; twist each rotation axis to its stop again "
            "during the 5 s window. The (id, bytes) tally above shows every shape, so a pair that is not "
            "id 1 with 7 bytes is the place to look, and a six-axis single report's second triple is the "
            "rotation."
        )
    if translation is not None:
        hi(f"copy into [spacemouse] full_scale = {max(translation):g}; the shipped 350.0 is unverified")
    if rotation_scale is not None:
        where = "id 2" if rotation is not None else "the id 1 second triple"
        hi(
            f"copy into [spacemouse] rotation_full_scale = {rotation_scale:g} (the observed peak: {where}); "
            "the shipped 350.0 is unverified"
        )
    source_map, sign = list(config.spacemouse.source), [float(value) for value in config.spacemouse.sign]
    hi(f"configured source {source_map}, sign {sign}; channels 0 x, 1 y, 2 z, 3 rx, 4 ry, 5 rz")
    failures += _pinned_checks(lines, config, tally, spacemice)
    if source is not None:
        if source.path is None:
            hi("source would pick: none yet (no translation report in the read window)")
        else:
            hi(f"source would pick: {source.path}")
        hi(f"source tare: {'on' if source.tare else 'off'}")
        _rest_line(lines, source)
    else:
        failures += _check(lines, False, "source", _error(source_error))
        hi(
            f"rest six-vector [x y z rx ry rz]: {_vec(_rest_from_tally(tally, config))} "
            "(from the last raw reports; the source is absent)"
        )
    return lines, failures


def _rest_line(lines: list[str], source: SourceFacts) -> None:
    """The rest six-vector the source actually used: never a vector it did not subtract.

    Captured and assumed-zero are different findings and the report must not blur them; the tally's
    fallback belongs to the absent-source case, where there is no offset to report at all.
    """
    if not source.tare:
        lines.append("rest six-vector [x y z rx ry rz]: none (tare off: the source subtracts nothing)")
    elif source.rest_assumed_zero:
        lines.append(
            f"rest six-vector [x y z rx ry rz]: {_vec(np.zeros(TWIST_DIMS))} "
            "(rest assumed zero: the node has not reported; the source subtracts zero)"
        )
    elif source.rest is not None:
        lines.append(
            f"rest six-vector [x y z rx ry rz]: {_vec(source.rest)} "
            "(captured at start, after the node reported and the stick settled)"
        )
        lines.append(f"at rest after tare: {_vec(source.at_rest)}")
    else:
        lines.append("rest six-vector [x y z rx ry rz]: none (no tare captured)")


def spacemouse_section(config: Config, lines: list[str] | None = None) -> Report:
    """The 3Dconnexion nodes and their reports, the tallies, the scales, the source's pick and tare."""
    nodes = hidraw_nodes()
    if not nodes:
        return _unavailable(
            [] if lines is None else lines, "no /dev/hidraw* node: the device is read from Linux hidraw"
        )
    try:
        sm = importlib.import_module("lerobot.teleoperators.spacemouse.teleop_spacemouse")

        _is_3dconnexion = sm._is_3dconnexion
    except (ImportError, OSError) as error:
        return _unavailable(
            [] if lines is None else lines,
            f"lerobot's spacemouse module is not importable ({_error(error)})",
        )
    lines = [] if lines is None else lines
    failures = 0
    hi = lines.append
    spacemice = []
    for node in nodes:
        uevent = _uevent(node)
        is_mouse = _is_3dconnexion(uevent)
        hi(_node_line(node, is_mouse))
        if is_mouse:
            spacemice.append(node)
    if not spacemice:
        return _unavailable(lines, f"no 3Dconnexion node among the {len(nodes)} hidraw nodes")
    mouse = config.spacemouse
    hi(
        f"configured [spacemouse]: path {mouse.path!r}, hid_id {mouse.hid_id!r}, "
        f"sign {list(mouse.sign)}, gain {list(mouse.gain)}, tare {mouse.tare}"
    )
    opened = {}
    for node in spacemice:
        try:
            opened[os.open(node, os.O_RDONLY | os.O_NONBLOCK)] = node
        except OSError as error:
            failures += _check(lines, False, f"readable {node}", _error(error))
    if not opened:
        return _unavailable(lines, "no 3Dconnexion node could be opened for reading")
    tally = Tally()
    try:
        print("  push each translation axis to its stop (+x right, +y toward you, +z down), then", flush=True)
        print("  twist each rotation axis to its stop (rx, ry, rz)", flush=True)
        print(f"  reading {len(opened)} node(s) for {SPACEMOUSE_SECONDS:g} s; move the stick now", flush=True)
        _read_reports(opened, SPACEMOUSE_SECONDS, tally)
        print("  release the stick and hold it still; reading the rest state", flush=True)
        _read_reports(opened, REST_WINDOW, tally)
    finally:
        for fd in opened:
            with contextlib.suppress(OSError):
                os.close(fd)
    source, source_error = _source_facts(config)
    lines, failures = _mouse_report(lines, failures, config, tally, source, source_error, spacemice)
    return lines, failures, None


# ---------------------------------------------------------------- the checkpoint


def _chunk_line(name: str, mode: str, chunk_ms: float, config: Config, detail: str = "") -> str:
    """One steered chunk's timing line: the chunk's cost and, when it overruns, the pause it implies.

    The window is ``n_action_steps`` control periods at ``[station] rate``; the pause is
    ``chunk_ms - n_action_steps * 1000 / rate``, printed only when positive (a chunk inside the window
    costs no pause). ``detail`` is the prepare/act breakdown beside the total.
    """
    steps = int(config.policy.n_action_steps)
    window_ms = steps * 1000.0 / config.station.rate
    line = f"steered chunk time {name} ({mode}): {chunk_ms:.0f} ms"
    if detail:
        line += f" ({detail})"
    pause = chunk_ms - window_ms
    return line + (f"; pause at n_action_steps {steps}: {pause:.0f} ms" if pause > 0 else "")


def _steered_timing(config: Config, prepared, prepare_ms: float, bundle, lines: list[str]) -> None:
    """Time one steered chunk per shared mode: build the mode's steering policy, act once, reset.

    The autonomous chunk above is the base policy's; a steered mode runs the same prepare and then its
    core, and FRS's reversal does roughly twice the base's velocity evaluations, so its chunk can
    overrun the ``n_action_steps`` window the autonomous one already overruns. A command of zero would
    take the cores' unsteered path (``steered_chunk`` with an all-zero command), timing the base policy
    again instead of the reversal this exists to measure, so the probe uses a dummy of the
    deadband-crossing magnitude. The batch is the one ``prepare`` made and the action is thrown away:
    this is a diagnostic, so no action is sent and the real bundle is only read.
    """
    from policy import make_steering

    hi = lines.append
    command = np.zeros(ARM_DIMS)
    command[:3] = STEER_DUMMY_COUNTS
    for name in STEERED_MODES:
        table = config.modes.get(name)
        if table is None:
            hi(f"[INFO] steered timing {name}: the config has no [modes.{name}] table")
            continue
        bundle.reset()  # the autonomous act left its queue: every chunk starts from a reset policy
        try:
            make_steering(bundle, table)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            hi(f"[INFO] steered timing {name} ({table.mode}) did not run: {_error(error)}")
            continue
        started = time.monotonic()
        bundle.act(prepared, command)
        act_ms = 1000.0 * (time.monotonic() - started)
        bundle.reset()
        hi(
            _chunk_line(
                name,
                table.mode,
                prepare_ms + act_ms,
                config,
                detail=f"prepare {prepare_ms:.0f} + act {act_ms:.0f}",
            )
        )


def policy_section(config: Config, observation, lines: list[str] | None = None) -> Report:
    """The checkpoint, the statistics file, one timed prepare + act, and the steered modes' timing."""
    if shutil.which("nvidia-smi") is None:
        return _unavailable(
            [] if lines is None else lines,
            "needs CUDA: no nvidia-smi on PATH; the checkpoint is loaded on the GPU",
        )
    try:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("torch.cuda.is_available() is False")
        import lerobot.policies  # noqa: F401  registers the pi05 config class
        from lerobot.configs.policies import PreTrainedConfig

        ck = PreTrainedConfig.from_pretrained(str(config.policy.path))
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        return _unavailable(
            [] if lines is None else lines,
            f"needs CUDA and the checkpoint's config ({_error(error)})",
        )
    lines = [] if lines is None else lines
    failures = 0
    hi = lines.append
    images = [key for key in (getattr(ck, "input_features", None) or {}) if "image" in key]
    steps = f"n_action_steps {ck.n_action_steps} (config {config.policy.n_action_steps})"
    hi(f"checkpoint: {config.policy.path}; type {ck.type}; chunk_size {ck.chunk_size}")
    hi(f"{steps}; num_inference_steps {ck.num_inference_steps}")
    hi(
        f"max_action_dim {ck.max_action_dim}, max_state_dim {ck.max_state_dim}, "
        f"use_relative_actions {ck.use_relative_actions}, dtype {ck.dtype} (config {config.policy.dtype})"
    )
    hi(f"image keys: {', '.join(images) or 'none'}")
    path = Path(config.policy.stats)
    if not path.is_file():
        return _unavailable(
            lines, f"statistics file {path} is absent: download openpi's droid/norm_stats.json"
        )
    try:
        groups = stats._groups(path)
        panels = stats._quantile_pair(groups, "actions", path, stats.STATION_DIMS)
        stats._quantile_pair(groups, "state", path, stats.STATION_DIMS)
        dims = f"{stats.CHECKPOINT_WIDTH} wide, {stats.STATION_DIMS} meaningful dims"
        hi(f"statistics file: {path}, {dims}")
    except (OSError, ValueError) as error:
        return _unavailable(lines, f"statistics {path}: {_error(error)}")
    hi(f"action mean (8): {_vec((panels['q01'] + panels['q99']) / 2.0)}")
    hi(f"action std (8): {_vec(np.maximum((panels['q99'] - panels['q01']) / 2.0, 1e-6))}")
    try:
        from policy import load_bundle

        started = time.monotonic()
        bundle = load_bundle(config)
        load_ms = 1000.0 * (time.monotonic() - started)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        return _unavailable(lines, f"load_bundle: {_error(error)}")
    hi(f"load_bundle: {load_ms:.0f} ms")
    if observation is None:
        frame, arm = np.zeros((480, 640, 3), dtype=np.uint8), config.station.arm
        observation = {f"{arm}/joint_position": np.zeros(ARM_DIMS), f"{arm}/gripper_position": np.zeros(1)}
        for feed in (config.cameras.exterior, config.cameras.wrist, config.cameras.third):
            if feed is not None:
                observation[feed] = frame.copy()
    cameras = {
        "exterior": config.cameras.exterior,
        "wrist": config.cameras.wrist,
        "third": config.cameras.third,
    }
    batch = observation_batch(observation, arm=config.station.arm, cameras=cameras, task="probe")
    started = time.monotonic()
    prepared = bundle.prepare(batch)  # an unexpected failure here is main's traceback, not a one-liner
    prepare_ms = 1000.0 * (time.monotonic() - started)
    started = time.monotonic()
    action = bundle.act(prepared, None)
    act_ms = 1000.0 * (time.monotonic() - started)
    tick = 1000.0 / config.station.rate
    hi(
        f"chunk time {prepare_ms + act_ms:.0f} ms (prepare {prepare_ms:.0f} + act {act_ms:.0f}); "
        f"one {config.station.rate:g} Hz tick is {tick:.1f} ms"
    )
    hi(f"action (8, action units): {_vec(action)}")
    _steered_timing(config, prepared, prepare_ms, bundle, lines)
    keys = sorted(key for key in prepared if key.startswith("observation.images."))
    third = "present" if "observation.images.right_wrist_0_rgb" in prepared else "omitted (zero mask)"
    hi(f"image keys present: {', '.join(keys) or 'none'}; third camera: {third}")
    return lines, failures, None


def main(argv: list[str] | None = None) -> int:
    """Print the four sections; 0 only when all passed, 1 otherwise, 2 for an unreadable config."""
    parser = argparse.ArgumentParser(
        prog="mars-franka probe",
        description="Print the station, the SpaceMouse and the checkpoint; move nothing.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, metavar="PATH")
    args = parser.parse_args(argv)
    print(
        f"mars-franka probe: config {args.config}; sends no action (one reset, read-only steps)", flush=True
    )
    try:
        config = load_config(args.config)
    except (OSError, ValueError) as error:
        print(f"mars-franka probe: {args.config}: {error}", file=sys.stderr)
        return 2
    print("reading the station: one reset(), no action", flush=True)
    station = observation = reset_error = None
    try:
        import cli

        station = cli.open_station(config)
        observation = dict(station.reset())
    except Exception as error:
        reset_error = error
    builders = (
        (
            "configuration",
            lambda lines: configuration_section(config, args.config, observation, reset_error, lines),
        ),
        ("station", lambda lines: station_section(config, station, observation, reset_error, lines)),
        ("spacemouse", lambda lines: spacemouse_section(config, lines)),
        ("policy", lambda lines: policy_section(config, observation, lines)),
    )
    passed = 0
    try:
        for index, (title, build) in enumerate(builders, 1):
            print(f"=== {index}/{len(builders)} {title} ===", flush=True)
            lines: list[str] = []
            raised: BaseException | None = None
            try:
                _, failures, unavailable = build(lines)
            except Exception as error:  # one section's bug must not hide the other three
                raised, failures, unavailable = error, 1, None
                lines.append(f"[FAIL] the section raised {_error(error)} (traceback below)")
            for line in lines:
                print(f"  {line}", flush=True)
            if raised is not None:  # a diagnostic must not swallow the stack
                traceback.print_exception(type(raised), raised, raised.__traceback__)
            status = f"FAIL ({failures} checks failed)" if failures else "PASS"
            if unavailable is not None:
                status = f"UNAVAILABLE: {unavailable}"
            print(f"status: {status}", flush=True)
            passed += failures == 0 and unavailable is None
    finally:
        if station is not None:
            with contextlib.suppress(Exception):
                station.close()
    print(f"probe: {passed}/{len(builders)} sections passed", flush=True)
    return 0 if passed == len(builders) else 1


if __name__ == "__main__":
    raise SystemExit(main())
