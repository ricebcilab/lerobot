"""The ``session`` command: one process holds the station, the source and each arm's bundle.

No hardware and no checkpoint: the CLI's factories are monkeypatched the way ``test_study.py`` does
(the station, the source, ``load_bundle`` and ``make_steering``), the loop is the real one, and the
operator's commands are a monkeypatched ``input``. The loaded bundle is the real ``fake_bundle()``, so
``Bundle.detached`` and the loop's fixed-action path run as in a ``--dry-run``; one test drives it.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import cli
import numpy as np
import pytest
import session
from policy import fake_bundle
from source import FakeSource

REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE_DIR = REPO_ROOT / "examples" / "pi05" / "mars" / "franka"
"""The worktree's own source tree and example directory: a subprocess must not see the main checkout."""

JOINT = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.75])
"""A DROID-like pose: every reset and step returns it, so every trial starts from the same scene."""

DEFLECTION = np.array([0.5, -0.5, 0.4, 0.0, 0.0, 0.0])

COMMAND_LIST = (
    "commands: teleop, autonomous, fc, frs, mars-f, mars-u, mars-t, mars, reset, prompt <text>, "
    "help, quit; an arm takes --steps N (that trial's cap) and --corrupted (the config's [readout], "
    "else the clean one); prompt <text> changes the task text for the next trial"
)

HEADER = (
    "session: prompt 'pick the cube'; readout: clean unless a line adds --corrupted; "
    "each line takes --steps N; type help for the commands, quit to exit"
)
"""The header a test's ``--prompt pick the cube`` produces; it names the text and the readout default."""


def _observation() -> dict[str, np.ndarray]:
    return {
        "follower/joint_position": JOINT.copy(),
        "follower/gripper_position": np.zeros(1),
        "observation/exterior_image_1_left": np.zeros((8, 8, 3), dtype=np.uint8),
        "observation/wrist_image_left": np.zeros((8, 8, 3), dtype=np.uint8),
    }


class _Station:
    """A deterministic station, counting resets, actions and closes.

    ``interrupt_after`` raises ``KeyboardInterrupt`` from the step that sends that many actions, once:
    it stands in for the operator's Ctrl-C arriving during a control step.
    """

    def __init__(self) -> None:
        self.arm = "follower"
        self.resets = 0
        self.actions: list[np.ndarray] = []
        self.closes = 0
        self.interrupt_after: int | None = None
        self.interrupt_reset = False
        self.graceful_step_at: int | None = None
        self.graceful_reset = False
        self.raise_in_step: BaseException | None = None
        self.raise_in_reset: BaseException | None = None

    def reset(self) -> dict[str, np.ndarray]:
        self.resets += 1
        if self.interrupt_reset:
            self.interrupt_reset = False
            raise KeyboardInterrupt
        if self.graceful_reset:
            self.graceful_reset = False
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        if self.raise_in_reset is not None:
            error, self.raise_in_reset = self.raise_in_reset, None
            raise error
        return _observation()

    def step(self, action: np.ndarray) -> dict[str, np.ndarray]:
        self.actions.append(np.array(action, copy=True))
        if self.graceful_step_at is not None and len(self.actions) == self.graceful_step_at:
            self.graceful_step_at = None
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        if self.interrupt_after is not None and len(self.actions) == self.interrupt_after:
            self.interrupt_after = None
            raise KeyboardInterrupt
        if self.raise_in_step is not None:
            error, self.raise_in_step = self.raise_in_step, None
            raise error
        return _observation()

    def close(self) -> None:
        self.closes += 1


class _Source(FakeSource):
    """``FakeSource`` that counts its closes, so "closed once" can be asserted."""

    def __init__(self) -> None:
        super().__init__(deflection=DEFLECTION)
        self.closes = 0

    def close(self) -> None:
        self.closes += 1


def _stub_threepio(monkeypatch):
    """A stub client whose exception classes ``station.is_client_error`` recognizes."""
    threepio = types.ModuleType("threepio")

    class ThreepioError(Exception):
        pass

    class ProtocolError(ThreepioError):
        pass

    class SessionBusy(ThreepioError):  # noqa: N818 -- threepio's own name
        pass

    threepio.ThreepioError = ThreepioError
    threepio.ProtocolError = ProtocolError
    threepio.SessionBusy = SessionBusy
    monkeypatch.setitem(sys.modules, "threepio", threepio)
    return threepio


def _steering() -> SimpleNamespace:
    """A steering policy as the loop uses it: the adapter holder the ``mars-f`` sync writes."""
    return SimpleNamespace(adapter=SimpleNamespace(matrix=None))


@pytest.fixture
def rig(monkeypatch):
    """Fake devices and policy factories through the CLI's names; returns what was built and loaded.

    ``open_station`` hands out a fresh ``_Station`` per call, so the reopen after an interrupted trial
    is visible as a second station: ``stations[0]`` is the one the first trial ran on.
    """
    stations: list[_Station] = [_Station()]
    opened = 0
    source = _Source()
    loaded: list[tuple[object, Path | None, object]] = []
    made: list[tuple[object, object]] = []
    composed: list[tuple[str, bool]] = []

    def load(config, task=None):
        bundle = fake_bundle()
        loaded.append((config, task, bundle))
        return bundle

    def make(bundle, steering_cfg):
        made.append((bundle, steering_cfg))
        return _steering()

    compose_arm = cli.compose_arm

    def compose(command, *args, corrupted=False, **kwargs):
        composed.append((command, corrupted))
        return compose_arm(command, *args, corrupted=corrupted, **kwargs)

    def open_station(config, dry_run=False):
        nonlocal opened
        if opened >= len(stations):
            stations.append(_Station())
        station = stations[opened]
        opened += 1
        return station

    monkeypatch.setattr(cli, "open_station", open_station)
    monkeypatch.setattr(cli, "SpaceMouseSource", lambda **kwargs: source)
    monkeypatch.setattr(cli, "load_bundle", load)
    monkeypatch.setattr(cli, "make_steering", make)
    monkeypatch.setattr(cli, "compose_arm", compose)
    return SimpleNamespace(
        stations=stations,
        station=stations[0],
        source=source,
        loaded=loaded,
        made=made,
        composed=composed,
    )


def _operator(monkeypatch, *commands: str | BaseException) -> None:
    """The session's stdin: the commands in order; an exception instance is raised instead, and an
    exhausted list raises ``EOFError`` (what Ctrl-D does)."""
    pending = list(commands)

    def read(prompt: str = "") -> str:
        if not pending:
            raise EOFError
        value = pending.pop(0)
        if isinstance(value, BaseException):
            raise value
        return value

    monkeypatch.setattr("builtins.input", read)


def _operator_recording_loads(monkeypatch, loaded: list, *commands: str | BaseException) -> list[int]:
    """Like ``_operator``, and records how many bundles had loaded when each prompt was read."""
    seen: list[int] = []
    pending = list(commands)

    def read(prompt: str = "") -> str:
        seen.append(len(loaded))
        if not pending:
            raise EOFError
        value = pending.pop(0)
        if isinstance(value, BaseException):
            raise value
        return value

    monkeypatch.setattr("builtins.input", read)
    return seen


def _record_prompts(monkeypatch) -> list[str]:
    """The session's ``Loop``, subclassed to record the prompt each trial ran with."""
    prompts: list[str] = []

    class _RecordingLoop(cli.Loop):
        def run(self, *, prompt: str, **kwargs) -> None:
            prompts.append(prompt)
            return super().run(prompt=prompt, **kwargs)

    monkeypatch.setattr(cli, "Loop", _RecordingLoop)
    return prompts


def _config(tmp_path: Path, extra: str = "") -> Path:
    """A config with the two steered modes the tests use, plus whatever ``extra`` adds."""
    path = tmp_path / "franka.toml"
    path.write_text(
        f'[modes.fc]\nmode = "flow_control"\n\n[modes.frs]\nmode = "frs"\n{extra}', encoding="utf-8"
    )
    return path


def _session(path: Path, *argv: str) -> int:
    """``mars-franka session`` over ``path`` with the given extra arguments."""
    return cli.main(["session", "--config", str(path), "--prompt", "pick the cube", *argv])


# ---------------------------------------------------------------- one process, one bundle


def test_two_trials_of_the_same_arm_load_the_bundle_once(tmp_path, rig, monkeypatch, capsys):
    """The arm is composed lazily on first use and cached: the second trial reuses bundle and steering.
    The header comes before the first prompt and each trial reports how many steps it ran."""
    path = _config(tmp_path)
    _operator(monkeypatch, "frs", "frs", "quit")

    assert _session(path, "--steps", "3") == 0

    out = capsys.readouterr().out
    assert "mars-franka session:" in out
    assert out.count("session: frs: ran 3 steps") == 2
    assert len(rig.loaded) == 1
    assert len(rig.made) == 1
    assert rig.station.resets == 2 and len(rig.station.actions) == 6


def test_two_steered_arms_share_one_loaded_base_policy(tmp_path, rig, monkeypatch):
    """``fc`` and ``frs`` wrap the same loaded policy: one load, two detached bundles with their own
    caches and their own steering policies."""
    path = _config(tmp_path)
    _operator(monkeypatch, "fc", "frs", "quit")

    assert _session(path, "--steps", "1") == 0

    assert len(rig.loaded) == 1
    fc_bundle, fc_steering = rig.made[0]
    frs_bundle, frs_steering = rig.made[1]
    assert fc_bundle is not frs_bundle
    assert fc_bundle.policy is frs_bundle.policy
    assert fc_bundle._cache is not frs_bundle._cache
    assert fc_steering is not frs_steering
    assert len(rig.station.actions) == 2


def test_arms_are_grouped_by_the_task_checkpoint_they_name(tmp_path, rig, monkeypatch):
    """The session loads one bundle per distinct task checkpoint: two arms naming the same checkpoint
    share it, and a third naming another loads its own."""
    first = tmp_path / "task-a.pt"
    first.write_bytes(b"a")
    second = tmp_path / "task-b.pt"
    second.write_bytes(b"b")
    path = _config(
        tmp_path,
        f'\n[modes.mars-t]\nmode = "frs"\nadapter_task = "{first}"\n'
        f'\n[modes.task-a]\nmode = "frs"\nadapter_task = "{first}"\n'
        f'\n[modes.task-b]\nmode = "frs"\nadapter_task = "{second}"\n',
    )
    _operator(monkeypatch, "mars-t", "task-a", "task-b", "quit")

    assert _session(path, "--steps", "1") == 0

    assert [task for _, task, _ in rig.loaded] == [None, first, second]


# ---------------------------------------------------------------- the readout condition


def _record_readouts(monkeypatch) -> list[tuple[dict | None, float]]:
    """The session's ``Loop``, subclassed to record the readout each trial ran under."""
    readouts: list[tuple[dict | None, float]] = []
    loop = cli.Loop

    class _RecordingLoop(loop):
        def __init__(self, **kwargs) -> None:
            readouts.append((kwargs["config"].readout.corruption, kwargs["config"].readout.noise))
            super().__init__(**kwargs)

    monkeypatch.setattr(cli, "Loop", _RecordingLoop)
    return readouts


@pytest.mark.parametrize("arm", ["teleop", "autonomous", "fc", "frs"])
def test_every_arm_is_clean_until_its_line_asks_for_the_files_readout(arm, tmp_path, rig, monkeypatch):
    """A bare arm runs the clean readout and ``<arm> --corrupted`` the file's ``[readout]``: two arms
    with two loop configs, each composed once and reused, and every report names what was typed."""
    path = _config(tmp_path, "\n[readout]\ncorruption = {rotation_z_deg = 20}\n")
    readouts = _record_readouts(monkeypatch)
    _operator(monkeypatch, arm, f"{arm} --corrupted", arm, "quit")

    assert _session(path, "--steps", "1") == 0

    assert rig.composed == [(arm, False), (arm, True)]
    assert readouts == [(None, 0.0), ({"rotation_z_deg": 20}, 0.0), (None, 0.0)]


def test_frs_corrupted_and_frs_are_two_cached_arms_that_each_run(tmp_path, rig, monkeypatch, capsys):
    """``--corrupted`` is accepted on a steered line: ``frs`` and ``frs --corrupted`` are two arms with
    two loop configs, each composed once and run, and the reports name the line as typed."""
    path = _config(tmp_path, "\n[readout]\ncorruption = {rotation_z_deg = 20}\nnoise = 0.35\n")
    readouts = _record_readouts(monkeypatch)
    _operator(monkeypatch, "frs --corrupted", "frs", "frs --corrupted", "frs", "quit")

    assert _session(path, "--steps", "1") == 0

    out = capsys.readouterr().out
    assert rig.composed == [("frs", True), ("frs", False)]
    assert out.count("session: frs --corrupted: ran 1 step") == 2
    assert out.count("session: frs: ran 1 step") == 2
    assert readouts == [({"rotation_z_deg": 20}, 0.35), (None, 0.0)] * 2
    assert len(rig.station.actions) == 4


def test_a_corrupted_session_runs_every_line_with_the_files_readout(tmp_path, rig, monkeypatch, capsys):
    """``session --corrupted`` is the default for every line, and a line inherits it: there is no
    per-line way to force clean in a corrupted session."""
    path = _config(tmp_path, "\n[readout]\ncorruption = {rotation_z_deg = 20}\nnoise = 0.35\n")
    readouts = _record_readouts(monkeypatch)
    _operator(monkeypatch, "frs", "fc", "frs --corrupted", "quit")

    assert _session(path, "--steps", "1", "--corrupted") == 0

    assert rig.composed == [("frs", True), ("fc", True)]
    assert readouts == [({"rotation_z_deg": 20}, 0.35)] * 3
    assert "readout: the config's [readout] on every line" in capsys.readouterr().out


def test_a_teleop_flag_other_than_corrupted_prints_one_line_and_runs_no_trial(
    tmp_path, rig, monkeypatch, capsys
):
    path = _config(tmp_path)
    _operator(monkeypatch, "teleop --bogus", "quit")

    assert _session(path, "--steps", "1") == 0

    assert capsys.readouterr().err.splitlines() == [
        "session: teleop: unknown flag '--bogus' (teleop takes --steps N and --corrupted)"
    ]
    assert rig.composed == [] and len(rig.station.actions) == 0


# ---------------------------------------------------------------- the base policy before the prompt


def test_the_base_policy_is_loaded_before_the_first_prompt_and_a_policy_arm_reuses_it(
    tmp_path, rig, monkeypatch, capsys
):
    """The no-checkpoint bundle is loaded before the prompt header; the first policy arm reuses it."""
    path = _config(tmp_path)
    seen = _operator_recording_loads(monkeypatch, rig.loaded, "frs", "frs", "quit")

    assert _session(path, "--steps", "1") == 0

    out = capsys.readouterr().out
    assert seen == [1, 1, 1]  # loaded before the first line was read, and no load after it
    assert len(rig.loaded) == 1 and rig.loaded[0][1] is None
    assert out.index("session: base policy ready") < out.index(HEADER)


def test_a_teleop_only_session_pays_exactly_the_one_preload(tmp_path, rig, monkeypatch):
    """Teleop composes no policy, but the session still loads the base bundle once before the prompt."""
    path = _config(tmp_path)
    seen = _operator_recording_loads(monkeypatch, rig.loaded, "teleop", "teleop", "quit")

    assert _session(path, "--steps", "1") == 0

    assert seen == [1, 1, 1]
    assert len(rig.loaded) == 1
    assert rig.composed == [("teleop", False)]
    assert len(rig.station.actions) == 2


def test_a_failed_preload_prints_one_line_and_the_next_policy_command_retries(
    tmp_path, rig, monkeypatch, capsys
):
    """A preload failure leaves the prompt up and the lazy path in place: teleop runs, and the first
    policy command retries the load (and fails or succeeds then)."""
    attempts: list[Path | None] = []

    def flaky_load(config, task=None):
        attempts.append(task)
        if len(attempts) == 1:
            raise RuntimeError("no CUDA device")
        return fake_bundle()

    monkeypatch.setattr(cli, "load_bundle", flaky_load)
    path = _config(tmp_path)
    _operator(monkeypatch, "teleop", "frs", "quit")

    assert _session(path, "--steps", "1") == 0

    error = capsys.readouterr().err
    assert error.splitlines() == ["session: base policy: RuntimeError: no CUDA device"]
    assert attempts == [None, None]  # the preload, then the policy arm's retry
    assert len(rig.made) == 1  # the retry loaded and frs steered
    assert len(rig.station.actions) == 2  # teleop after the failure, then frs


def test_a_dry_run_preloads_the_fake_bundle_and_touches_no_checkpoint(tmp_path, monkeypatch, capsys):
    """``--dry-run`` preloads ``fake_bundle`` like the lazy path did: no ``load_bundle``, no checkpoint."""
    fakes: list[int] = []
    fake = fake_bundle

    def counting_fake():
        fakes.append(1)
        return fake()

    def forbidden(*args, **kwargs):
        raise AssertionError("a dry run called load_bundle")

    monkeypatch.setattr(cli, "fake_bundle", counting_fake)
    monkeypatch.setattr(cli, "load_bundle", forbidden)
    path = _config(tmp_path)
    _operator(monkeypatch, "help", "quit")

    assert _session(path, "--dry-run") == 0

    assert len(fakes) == 1


# ---------------------------------------------------------------- Ctrl-C and the endings


def test_a_second_ctrl_c_raises_after_the_first_only_requests(capsys):
    """The first SIGINT asks the loop to stop and prints one line; the second aborts the call."""
    flag = session._StopSignal()
    flag.handle(signal.SIGINT, None)
    assert flag.requested is True and flag() is True
    assert session.STOP_LINE in capsys.readouterr().out
    with pytest.raises(KeyboardInterrupt):
        flag.handle(signal.SIGINT, None)


def test_ctrl_c_stops_a_trial_at_the_next_tick_and_keeps_the_station(tmp_path, rig, monkeypatch, capsys):
    """A graceful Ctrl-C ends the trial normally after the in-flight tick: the station is not closed or
    replaced, and the next trial runs on the same object."""
    rig.station.graceful_step_at = 2
    path = _config(tmp_path)
    _operator(monkeypatch, "frs", "frs", "quit")

    assert _session(path, "--steps", "10") == 0

    out = capsys.readouterr().out
    assert session.STOP_LINE in out
    assert "session: frs: stopped after 2 steps" in out
    assert "session: frs: ran 10 steps" in out
    assert rig.stations == [rig.station]  # the same object for both trials
    assert rig.station.closes == 1  # only the session's exit close
    assert len(rig.station.actions) == 2 + 10


def test_ctrl_c_during_reset_lets_it_finish_and_keeps_the_station(tmp_path, rig, monkeypatch, capsys):
    """The first Ctrl-C during a reset lets the reset return: the pose is printed, the station stays
    connected and nothing is reopened."""
    rig.station.graceful_reset = True
    path = _config(tmp_path)
    _operator(monkeypatch, "reset", "teleop", "quit")

    assert _session(path, "--steps", "1") == 0

    out = capsys.readouterr().out
    assert session.STOP_LINE in out
    assert "session: reset: q[" in out
    assert "session: reset: Ctrl-C: the reset finished; the station stays connected" in out
    assert "session: station reopened" not in out
    assert rig.stations == [rig.station]
    assert rig.station.closes == 1
    assert len(rig.station.actions) == 1  # the teleop after the graceful reset ran


def test_a_line_steps_override_caps_that_trial_only(tmp_path, rig, monkeypatch, capsys):
    """``frs --steps 3`` caps one trial; the next line falls back to the session's ``--steps 5``."""
    path = _config(tmp_path)
    _operator(monkeypatch, "frs --steps 3", "frs", "quit")

    assert _session(path, "--steps", "5") == 0

    out = capsys.readouterr().out
    assert "session: frs --steps 3: ran 3 steps" in out
    assert "session: frs: ran 5 steps" in out
    assert len(rig.station.actions) == 3 + 5


def test_a_line_steps_override_composes_with_corrupted(tmp_path, rig, monkeypatch, capsys):
    """The two per-line flags are independent: ``frs --steps 2 --corrupted`` is one trial, capped."""
    path = _config(tmp_path, "\n[readout]\ncorruption = {rotation_z_deg = 20}\n")
    _operator(monkeypatch, "frs --steps 2 --corrupted", "quit")

    assert _session(path, "--steps", "9") == 0

    out = capsys.readouterr().out
    assert "session: frs --steps 2 --corrupted: ran 2 steps" in out
    assert rig.composed == [("frs", True)]
    assert len(rig.station.actions) == 2


@pytest.mark.parametrize("line", ["frs --steps 0", "frs --steps -1", "frs --steps", "frs --steps two"])
def test_a_bad_line_steps_is_one_line_and_runs_no_trial(line, tmp_path, rig, monkeypatch, capsys):
    path = _config(tmp_path)
    _operator(monkeypatch, line, "quit")

    assert _session(path, "--steps", "1") == 0

    error = capsys.readouterr().err
    assert len(error.strip().splitlines()) == 1
    assert "--steps needs a positive integer" in error
    assert rig.composed == [] and rig.station.actions == []


def test_a_mid_trial_client_error_reopens_and_the_next_trial_runs(tmp_path, rig, monkeypatch, capsys):
    """A rejected action (ProtocolError) closes artoo's session; the session prints one line, reopens
    and stays alive instead of ending the process."""
    threepio = _stub_threepio(monkeypatch)
    error = threepio.ProtocolError("invalid_action: action target is outside the DROID joint limits")
    rig.station.raise_in_step = error
    path = _config(tmp_path)
    _operator(monkeypatch, "frs", "frs", "quit")

    assert _session(path, "--steps", "4") == 0

    captured = capsys.readouterr()
    assert f"session: frs: {error}" in captured.err
    assert "session: station reopened after the interrupted station call" in captured.out
    assert "session: frs: ran 4 steps" in captured.out
    assert len(rig.stations) == 2
    assert len(rig.stations[1].actions) == 4


def test_a_reset_client_error_reopens_and_the_session_stays(tmp_path, rig, monkeypatch, capsys):
    threepio = _stub_threepio(monkeypatch)
    error = threepio.ProtocolError("invalid_action: action target is outside the DROID joint limits")
    rig.station.raise_in_reset = error
    path = _config(tmp_path)
    _operator(monkeypatch, "reset", "teleop", "quit")

    assert _session(path, "--steps", "1") == 0

    captured = capsys.readouterr()
    assert f"session: reset: {error}" in captured.err
    assert "session: station reopened after the interrupted station call" in captured.out
    assert len(rig.stations) == 2
    assert len(rig.stations[1].actions) == 1


def test_the_reopen_retries_a_session_busy_and_then_succeeds(tmp_path, rig, monkeypatch, capsys):
    """artoo may not have released the old session yet: the reopen retries rather than giving up."""
    threepio = _stub_threepio(monkeypatch)
    monkeypatch.setattr(session.time, "sleep", lambda seconds: None)
    rig.station.raise_in_step = threepio.ProtocolError("protocol: the session closed")
    attempts: list[int] = []
    original = cli.open_station

    def flaky(config, dry_run=False):
        attempts.append(1)
        if len(attempts) == 2:  # the first reopen attempt; the initial open in run() succeeded
            raise threepio.SessionBusy("another client owns the station")
        return original(config, dry_run)

    monkeypatch.setattr(cli, "open_station", flaky)
    path = _config(tmp_path)
    _operator(monkeypatch, "frs", "frs", "quit")

    assert _session(path, "--steps", "2") == 0

    captured = capsys.readouterr()
    assert len(attempts) == 3  # the initial open, one busy reopen, then the retry succeeded
    assert "session: station reopened after the interrupted station call" in captured.out
    assert "session: frs: ran 2 steps" in captured.out
    assert len(rig.stations) == 2


def test_ctrl_c_reopens_the_station_and_the_next_command_runs(tmp_path, rig, monkeypatch, capsys):
    """Ctrl-C inside a run stops that trial, prints its count, closes and reopens the station (an
    interrupted step leaves threepio's connection desynced), and the next command runs on the new one."""
    rig.station.interrupt_after = 3
    path = _config(tmp_path)
    _operator(monkeypatch, "frs", "frs", "quit")

    assert _session(path, "--steps", "10") == 0

    out = capsys.readouterr().out
    assert "session: frs: stopped after 3 steps" in out
    assert "session: station reopened after the interrupted station call" in out
    assert "session: frs: ran 10 steps" in out
    assert len(rig.stations) == 2
    first, second = rig.stations
    assert len(first.actions) == 3 and first.closes == 1
    assert len(second.actions) == 10 and second.closes == 1
    assert len(rig.loaded) == 1


def test_ctrl_c_in_reset_reopens_the_station_and_the_next_trial_runs(tmp_path, rig, monkeypatch, capsys):
    """An interrupted ``reset`` leaves its observation unread like an interrupted trial, so the station
    is reopened and the next trial runs on the new one instead of dead-ending on the stale message."""
    rig.station.interrupt_reset = True
    path = _config(tmp_path)
    _operator(monkeypatch, "reset", "teleop", "quit")

    assert _session(path, "--steps", "1") == 0

    out = capsys.readouterr().out
    assert "session: reset: interrupted" in out
    assert "session: station reopened after the interrupted station call" in out
    assert "session: teleop: ran 1 step" in out
    assert len(rig.stations) == 2
    first, second = rig.stations
    assert first.closes == 1 and second.closes == 1
    assert len(second.actions) == 1


def test_ctrl_c_at_the_prompt_does_not_exit_and_teleop_runs(tmp_path, rig, monkeypatch):
    """The prompt's Ctrl-C is a blank line: the session keeps reading, teleop runs (and composes no
    policy), and the devices close at exit."""
    path = _config(tmp_path)
    _operator(monkeypatch, KeyboardInterrupt(), "teleop", "quit")

    assert _session(path, "--steps", "1") == 0

    assert rig.composed == [("teleop", False)] and len(rig.made) == 0
    assert len(rig.station.actions) == 1
    assert rig.station.closes == 1 and rig.source.closes == 1


@pytest.mark.parametrize("ending", ["quit", "q", None])
def test_quit_q_and_eof_exit_zero_and_close_the_devices_once(ending, tmp_path, rig, monkeypatch):
    """``quit``, ``q`` and EOF all exit 0 after one trial, run nothing after the ending, and close the
    station and the source exactly once."""
    path = _config(tmp_path)
    commands = ("frs",) if ending is None else ("frs", ending, "frs")
    _operator(monkeypatch, *commands)

    assert _session(path, "--steps", "1") == 0

    assert len(rig.station.actions) == 1  # the command after the ending never ran
    assert rig.station.closes == 1 and rig.source.closes == 1


# ---------------------------------------------------------------- reset: home without leaving


def test_reset_calls_the_station_once_and_prints_the_returned_pose(tmp_path, rig, monkeypatch, capsys):
    """``reset`` homes the arm once and prints the pose the station's reset returned, in the trace format."""
    path = _config(tmp_path)
    _operator(monkeypatch, "reset", "quit")

    assert _session(path) == 0

    assert rig.station.resets == 1
    out = capsys.readouterr().out
    assert "session: reset: q[+0.000 -0.500 +0.000 -2.000 +0.000 +1.500 +0.750] grip 0.00" in out


def test_reset_composes_no_arm_and_loads_no_bundle(tmp_path, rig, monkeypatch):
    """``reset`` touches only the station: no arm, no bundle, no trial, and nothing else loaded."""
    path = _config(tmp_path)
    _operator(monkeypatch, "reset", "quit")

    assert _session(path) == 0

    assert rig.composed == [] and rig.made == []
    assert len(rig.loaded) == 1  # the preload, not a load the reset asked for
    assert len(rig.station.actions) == 0


def test_a_failing_reset_is_one_stderr_line_and_the_next_trial_runs(tmp_path, rig, monkeypatch, capsys):
    """A device fault during ``reset`` is one stderr line; the session keeps its model and teleop runs."""
    original = rig.station.reset
    calls: list[int] = []

    def refuse_the_typed_reset() -> dict[str, np.ndarray]:
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionError("threepio: the station did not answer")
        return original()

    monkeypatch.setattr(rig.station, "reset", refuse_the_typed_reset)
    path = _config(tmp_path)
    _operator(monkeypatch, "reset", "teleop", "quit")

    assert _session(path, "--steps", "1") == 0

    error = capsys.readouterr().err
    assert error.splitlines() == ["session: reset: ConnectionError: threepio: the station did not answer"]
    assert len(rig.station.actions) == 1  # the teleop after the failure ran


def test_help_lists_reset_without_resetting_anything(tmp_path, rig, monkeypatch, capsys):
    """``help`` names ``reset`` among the fixed commands, and reading it homes nothing."""
    path = _config(tmp_path)
    _operator(monkeypatch, "help", "quit")

    assert _session(path) == 0

    assert "reset" in capsys.readouterr().out
    assert rig.station.resets == 0


# ---------------------------------------------------------------- one line, still alive


def test_ready_prints_for_every_trial_even_a_cached_arm(tmp_path, rig, monkeypatch, capsys):
    """A load costs a minute, but ready means the arm is homed: every trial prints it, the cached one
    too, and the bundle is still loaded once."""
    path = _config(tmp_path)
    _operator(monkeypatch, "frs", "frs", "quit")

    assert _session(path, "--steps", "1") == 0

    assert capsys.readouterr().out.count("session: frs: ready") == 2
    assert len(rig.loaded) == 1


def test_the_trial_reset_happens_before_its_ready_line(tmp_path, rig, monkeypatch, capsys):
    """ready is printed after the trial's one reset, which is why the loop is handed that observation:
    the operator must not read ready while the arm is still homing."""
    original = rig.station.reset

    def marked_reset() -> dict[str, np.ndarray]:
        print("ARM HOMING", flush=True)
        return original()

    monkeypatch.setattr(rig.station, "reset", marked_reset)
    path = _config(tmp_path)
    _operator(monkeypatch, "teleop", "quit")

    assert _session(path, "--steps", "1") == 0

    out = capsys.readouterr().out
    assert out.index("ARM HOMING") < out.index("session: teleop: ready")
    assert rig.station.resets == 1  # one reset, used by the loop as its first observation


def test_a_first_ctrl_c_during_the_trial_reset_skips_the_trial(tmp_path, rig, monkeypatch, capsys):
    """The reset finishes so the connection stays aligned, then the trial is skipped, not run with a
    stale stop flag; the next trial still starts normally."""
    rig.station.graceful_reset = True
    path = _config(tmp_path)
    _operator(monkeypatch, "teleop", "teleop", "quit")

    assert _session(path, "--steps", "1") == 0

    out = capsys.readouterr().out
    assert "session: teleop: reset interrupted; trial skipped" in out
    assert out.count("session: teleop: ready") == 1  # only the second trial
    assert len(rig.station.actions) == 1
    assert rig.station.resets == 2


def test_a_client_error_during_the_trial_reset_reopens_without_ready(tmp_path, rig, monkeypatch, capsys):
    threepio = _stub_threepio(monkeypatch)
    error = threepio.ProtocolError("invalid_action: action target is outside the DROID joint limits")
    rig.station.raise_in_reset = error
    path = _config(tmp_path)
    _operator(monkeypatch, "frs", "quit")

    assert _session(path, "--steps", "1") == 0

    captured = capsys.readouterr()
    assert f"session: frs: {error}" in captured.err
    assert "session: frs: ready" not in captured.out
    assert "session: station reopened after the interrupted station call" in captured.out
    assert len(rig.stations) == 2


def test_a_command_that_fails_to_compose_prints_one_line_and_the_session_stays_up(
    tmp_path, rig, monkeypatch, capsys
):
    """A bad composition (the checkpoint's config did not decode) is one stderr line, not an exit:
    the next command still runs in the same process and the session exits 0."""
    compose = cli.compose_arm

    def compose_with_a_bad_frs(command, *args, **kwargs):
        if command == "frs":
            raise RuntimeError("the checkpoint config did not decode")
        return compose(command, *args, **kwargs)

    monkeypatch.setattr(cli, "compose_arm", compose_with_a_bad_frs)
    path = _config(tmp_path)
    _operator(monkeypatch, "frs", "teleop", "quit")

    assert _session(path, "--steps", "1") == 0

    error = capsys.readouterr().err
    assert error.count("\n") == 1
    assert "frs" in error and "RuntimeError" in error and "did not decode" in error
    assert len(rig.station.actions) == 1  # the teleop after the failure ran


def test_an_unknown_command_prints_one_line_and_the_session_stays_alive(tmp_path, rig, monkeypatch, capsys):
    path = _config(tmp_path)
    _operator(monkeypatch, "fly", "frs", "quit")

    assert _session(path, "--steps", "1") == 0

    error = capsys.readouterr().err
    assert error.count("\n") == 1
    assert "unknown command 'fly'" in error
    assert len(rig.station.actions) == 1 and len(rig.loaded) == 1


def test_a_missing_task_checkpoint_prints_one_line_and_the_session_stays_alive(
    tmp_path, rig, monkeypatch, capsys
):
    missing = tmp_path / "assets" / "task" / "pilot" / "task.pt"  # never written
    path = _config(tmp_path, f'\n[modes.mars-t]\nmode = "frs"\nadapter_task = "{missing}"\n')
    _operator(monkeypatch, "mars-t", "frs", "quit")

    assert _session(path, "--steps", "1") == 0

    error = capsys.readouterr().err
    assert error.count("\n") == 1
    assert str(missing) in error and "train-task" in error
    assert len(rig.loaded) == 1  # the arm after the failure loaded; the failed one loaded nothing
    assert len(rig.station.actions) == 1


def test_help_lists_the_commands_without_running_a_trial(tmp_path, rig, monkeypatch, capsys):
    path = _config(tmp_path)
    _operator(monkeypatch, "help", "quit")

    assert _session(path) == 0

    assert COMMAND_LIST in capsys.readouterr().out
    assert rig.station.resets == 0 and len(rig.station.actions) == 0


# ---------------------------------------------------------------- the prompt is the session's


def test_a_prompt_line_between_trials_changes_the_task_text_without_a_reload(
    tmp_path, rig, monkeypatch, capsys
):
    """``prompt`` sets the next trial's text only: two trials run with ``A`` and ``B``, one load."""
    prompts = _record_prompts(monkeypatch)
    path = _config(tmp_path)
    _operator(monkeypatch, "prompt A", "frs", "prompt B", "frs", "quit")

    assert _session(path, "--steps", "1") == 0

    assert prompts == ["A", "B"]
    assert len(rig.loaded) == 1
    assert capsys.readouterr().out.count("session: prompt now ") == 2


def test_prompt_alone_reports_the_current_text_and_changes_nothing(tmp_path, rig, monkeypatch, capsys):
    """A bare ``prompt`` prints the text in force and how to change it; the next trial keeps it."""
    prompts = _record_prompts(monkeypatch)
    path = _config(tmp_path)
    _operator(monkeypatch, "prompt", "frs", "quit")

    assert _session(path, "--steps", "1") == 0

    out = capsys.readouterr().out
    assert "session: prompt 'pick the cube'" in out
    assert "type prompt <text> to change it" in out
    assert prompts == ["pick the cube"]


def test_a_prompt_line_with_spaces_keeps_the_whole_text(tmp_path, rig, monkeypatch, capsys):
    """The text is the rest of the line, spaces included, not just the first word."""
    prompts = _record_prompts(monkeypatch)
    path = _config(tmp_path)
    _operator(monkeypatch, "prompt put the block in the bowl", "frs", "quit")

    assert _session(path, "--steps", "1") == 0

    assert prompts == ["put the block in the bowl"]
    assert "session: prompt now 'put the block in the bowl'" in capsys.readouterr().out


def test_the_header_and_help_name_the_prompt_command_and_the_current_text(tmp_path, rig, monkeypatch, capsys):
    """An operator who looks away still sees the text in force, and ``help`` names the command."""
    path = _config(tmp_path)
    _operator(monkeypatch, "help", "quit")

    assert _session(path) == 0

    out = capsys.readouterr().out
    assert HEADER in out
    assert COMMAND_LIST in out
    assert "prompt <text>" in out


def test_a_prompt_line_composes_no_arm_and_loads_nothing(tmp_path, rig, monkeypatch):
    """``prompt`` is not an arm: it never composes, loads or resets anything beyond the one preload."""
    path = _config(tmp_path)
    _operator(monkeypatch, "prompt put the block in the bowl", "quit")

    assert _session(path) == 0

    assert rig.composed == [] and rig.made == []
    assert len(rig.loaded) == 1  # the preload, not a load the prompt asked for
    assert rig.station.resets == 0 and len(rig.station.actions) == 0


# ---------------------------------------------------------------- the dry run


def test_a_dry_run_session_builds_no_hardware_and_no_checkpoint(tmp_path, monkeypatch, capsys):
    """``--dry-run`` runs the whole command list over ``FakeStation``/``FakeSource``/``fake_bundle``."""

    def forbidden(*args, **kwargs):
        raise AssertionError("a dry run built a real object")

    monkeypatch.setattr(cli, "ThreepioStation", forbidden)
    monkeypatch.setattr(cli, "SpaceMouseSource", forbidden)
    monkeypatch.setattr(cli, "load_bundle", forbidden)
    path = _config(tmp_path)
    _operator(monkeypatch, "frs", "fc", "teleop", "quit")

    assert _session(path, "--steps", "2", "--dry-run") == 0

    assert capsys.readouterr().out.count("act[") == 6  # three trials of two traced steps


# ---------------------------------------------------------------- the prompt's editing


def test_importing_the_session_module_enables_readline_for_input():
    """``input()`` gets its arrow keys and history from the module's guarded ``readline`` import.

    A fresh interpreter importing only ``session`` is the check: nothing else may import readline for it.
    """
    script = "import sys, session; print('readline' in sys.modules)"
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(REPO_ROOT / "src"), str(EXAMPLE_DIR)]),
    )

    result = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=300
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "True"
