"""``mars-franka session``: one long-lived process, one trial per typed arm command.

The operator's loop is "run a trial, watch it, kill it if it is wrong, run the next one with a
different method"; a fresh ``mars-franka fc`` pays the ~56 s ``policy.load_bundle`` every time. A
session opens the station and the operator's source once, loads one base bundle per distinct task
checkpoint, and runs one trial per line, so a killed trial costs a prompt rather than a reload.

Every arm is composed through :func:`cli.compose_arm` -- the one composition root -- lazily on first
use and cached for the process. A steered arm's bundle is the shared group bundle's ``detached()``:
the same loaded policy, with its own steering policy and plan (so a session shares one load per task
checkpoint, never the mutable per-arm state). ``teleop`` composes no policy.

Every line runs the **clean** readout (no corruption, no noise) unless it asks for the config's
``[readout]`` with ``--corrupted``; ``session --corrupted`` makes that the default for every line, and
a line may carry the flag too. A line's flag is or-ed with the session's, so there is no per-line way
to force clean in a corrupted session. The typed line is the arm's cache key, so ``frs`` and
``frs --corrupted`` are two arms with two loop configs, composed once each.

The no-task-checkpoint base bundle is loaded once before the prompt (``cli.load_bundle(config)``, or
``cli.fake_bundle()`` under ``--dry-run``), so the first ``autonomous``/``fc``/``frs``/``mars-*`` is
instant; a teleop-only session pays that one load. A failed preload is one stderr line with the
prompt still up: the lazy path retries on the first policy command, and ``teleop`` still runs. An arm
whose table names a task checkpoint loads its own bundle on first use.

A trial composes its arm, resets the station once under the graceful Ctrl-C handler, prints
``session: <line>: ready`` (every trial, cached or new) once the arm is homed, and runs one
:class:`loop.Loop` from that reset observation, so the loop does not reset a second time; ``--steps``
caps it, and without it the run lasts until the operator stops it. A first Ctrl-C during that reset
finishes it and skips the trial with one line; a client error during it takes the reopen path and
prints no ready. A ``reset`` line homes the arm at the prompt and prints the pose it returned. The
first Ctrl-C inside a trial asks the loop to stop at the next tick: the station call in flight
finishes and reads its observation, so the trial ends normally, prints its step count and the
connection stays up. A second Ctrl-C aborts the call, which can leave an
unread observation on the threepio connection, so that path closes and reopens the station. Ctrl-C at
the prompt is a blank line; the first Ctrl-C during a ``reset`` lets the reset finish and prints the
pose, and a second one takes the reopen path. EOF or ``quit``/``q`` exits 0 and closes the station and
the source once.

An arm line may carry its own ``--steps N`` (``frs --steps 60 --corrupted``): it caps that trial only.
Without one the session's ``--steps`` applies, and with neither the trial runs until Ctrl-C.

A ``prompt <text>`` line changes the task text for the next trial, so the operator can retarget the
VLA without paying the load again; the running trial is untouched (it reads the text when it starts),
and the header and a bare ``prompt`` report the text in force.

A station error (threepio's client errors: the station down, a busy session, a rejected action) prints
one line, reopens the station and returns to the prompt instead of ending the session. The arm holds
its last target; the next trial resets it.

A line that is neither a fixed command nor one of this config's ``[modes.<name>]`` tables, and an arm
that fails to compose (a missing mode table, a missing checkpoint), print one line and leave the
session running.
"""

from __future__ import annotations

import signal
import sys
import time
from collections.abc import Iterator
from contextlib import ExitStack, closing, contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cli
import station
from config import SESSION_COMMANDS, STEERED_COMMANDS, Config

with suppress(ImportError):  # gives input() its line editing and history
    import readline  # noqa: F401

PROMPT = "session> "

EXIT_COMMANDS = ("quit", "q")
"""The commands that end the session; EOF ends it as well."""

HELP_COMMANDS = ("teleop", "autonomous", *STEERED_COMMANDS, "reset", "prompt <text>", "help", "quit")
"""The words ``help`` lists; ``prompt`` takes the rest of its line as the task text."""

HELP = (
    f"commands: {', '.join(HELP_COMMANDS)}; an arm takes --steps N (that trial's cap) and "
    f"--corrupted (the config's [readout], else the clean one); prompt <text> changes the task text "
    f"for the next trial"
)
"""The one line ``help`` prints; the header only says that help exists."""

STOP_LINE = "session: stopping at the next tick (Ctrl-C again to abort)"
"""What the first Ctrl-C prints; the second one aborts the call instead."""


class _StopSignal:
    """The session's graceful Ctrl-C: the first stops the trial, the second aborts the call.

    The first SIGINT only sets ``requested``; the station call in flight is allowed to finish and read
    its observation, so threepio's request sequence stays aligned and nothing is closed. The trial's
    ``loop.run(stop=...)`` sees the flag after that call and returns normally. A second SIGINT raises
    ``KeyboardInterrupt``, which may interrupt the transport mid-call: that is the path that closes and
    reopens the station.
    """

    def __init__(self) -> None:
        self.requested = False

    def __call__(self) -> bool:
        return self.requested

    def handle(self, _signum: int, _frame: object) -> None:
        if self.requested:
            raise KeyboardInterrupt
        self.requested = True
        print(STOP_LINE, flush=True)


@contextmanager
def _stop_signals(flag: _StopSignal) -> Iterator[None]:
    """Install ``flag`` as SIGINT's handler for one station call, then restore the previous one."""
    previous = signal.signal(signal.SIGINT, flag.handle)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def _header(prompt: str, corrupted: bool) -> str:
    """The session's first line: the task text, the readout its lines inherit, and where help is."""
    condition = (
        "the config's [readout] on every line" if corrupted else "clean unless a line adds --corrupted"
    )
    return (
        f"session: prompt {prompt!r}; readout: {condition}; each line takes --steps N; "
        f"type help for the commands, quit to exit"
    )


@dataclass(frozen=True)
class Options:
    """One session's fixed inputs: the session flags (its readout condition included) and the prompt."""

    prompt: str
    config_path: Path
    steps: int | None = None
    dry_run: bool = False
    trace: bool = False
    corrupted: bool = False


def run(config: Config, options: Options) -> int:
    """Open the station and the source once, run commands until an ending, close both; 0 either way."""
    with ExitStack() as stack:
        if not options.dry_run and config.spacemouse.tare:
            print(
                "spacemouse: leave the stick at rest while the source opens (it captures the tare)",
                flush=True,
            )
        source = stack.enter_context(closing(cli.open_source(config, options.dry_run)))
        cli.print_source(source)
        station = cli.open_station(config, options.dry_run)
        if options.dry_run:  # prepared for any line that asks for a noisy readout
            config = cli.dry_run_statistics(stack, config)
        session = _Session(config, options, station, source, options.prompt)
        try:
            session.preload()
            print(_header(options.prompt, options.corrupted), flush=True)
            return session.read_commands()
        finally:
            session.close_station()


class _Steps:
    """The loop's ``on_tick`` hook: counts the control steps the trial began."""

    def __init__(self) -> None:
        self.count = 0

    def __call__(self, *args: Any) -> None:
        self.count += 1


class _BadArmLineError(Exception):
    """A typed arm line the session refuses before composing anything: one line, no trial."""


@dataclass(frozen=True)
class _TypedArm:
    """One typed arm: its command, the readout condition it asked for and its own step cap."""

    command: str
    corrupted: bool = False
    steps: int | None = None  # this trial's --steps N; None = the session's --steps (or no cap)

    def typed(self) -> str:
        """The line as typed (normalized): the report's prefix. The step cap is part of the report."""
        steps = f" --steps {self.steps}" if self.steps is not None else ""
        corrupted = " --corrupted" if self.corrupted else ""
        return f"{self.command}{steps}{corrupted}"

    def cache_key(self) -> str:
        """The arm's composition key: the command and its readout. A step cap composes nothing."""
        return f"{self.command} --corrupted" if self.corrupted else self.command


def _parse_arm(command: str, rest: str, session_corrupted: bool) -> _TypedArm:
    """The typed arm: its ``--corrupted`` (or-ed with the session's) and its own ``--steps N``.

    Every arm runs the clean readout unless the line or the session asks for the file's ``[readout]``,
    so the flag is accepted on any arm and is never silently dropped. It is or-ed rather than replaced:
    a line in a corrupted session inherits the condition, because a per-line "force clean" would be a
    second switch for one bit. ``--steps N`` caps this trial only; without it the session's ``--steps``
    applies, and with neither a trial runs until Ctrl-C. Any other flag, or a missing/non-positive
    step count, is refused in one line before anything composes.
    """
    tokens = rest.split()
    corrupted = session_corrupted
    steps = None
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == "--corrupted":
            corrupted = True
        elif token == "--steps":
            if index + 1 >= len(tokens):
                raise _BadArmLineError(f"{command}: --steps needs a positive integer")
            steps = _step_cap(command, tokens[index + 1])
            index += 1
        else:
            raise _BadArmLineError(
                f"{command}: unknown flag {token!r} ({command} takes --steps N and --corrupted)"
            )
        index += 1
    return _TypedArm(command, corrupted=corrupted, steps=steps)


def _step_cap(command: str, value: str) -> int:
    """A line's ``--steps`` value as a positive integer, or the one-line refusal."""
    try:
        steps = int(value)
    except ValueError:
        raise _BadArmLineError(f"{command}: --steps needs a positive integer, got {value!r}") from None
    if steps < 1:
        raise _BadArmLineError(f"{command}: --steps needs a positive integer, got {value!r}")
    return steps


@dataclass
class _Session:
    """One long-lived process: the opened devices, the composed arms and the task text in force."""

    config: Config
    options: Options
    station: Any
    source: Any
    prompt: str
    arms: dict[str, cli.Arm] = field(default_factory=dict)
    bundles: dict[Path | None, Any] = field(default_factory=dict)

    def preload(self) -> None:
        """Load the no-checkpoint base bundle before the prompt, so the first policy arm reuses it.

        A failure is one stderr line and the prompt: the bundle is left out of the cache, so the lazy
        path retries on the first policy command, and ``teleop`` still runs.
        """
        try:
            self.bundles[None] = self._load(None)
        except Exception as error:
            print(f"session: base policy: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
            return
        print("session: base policy ready", flush=True)

    def read_commands(self) -> int:
        """Read one command per line until an ending (``quit``, ``q`` or EOF); return 0."""
        while (line := self._read()) is not None:
            word, _, rest = line.partition(" ")
            if word in EXIT_COMMANDS:
                return 0
            if word == "help":
                print(HELP, flush=True)
            elif word == "prompt":
                self._change_prompt(rest.strip())
            elif word == "reset":
                self._reset()
            elif word:
                self._trial(word, rest)
        return 0

    def _read(self) -> str | None:
        """One line, stripped; None at EOF. Ctrl-C at the prompt is a blank line, not an exit."""
        try:
            return input(PROMPT).strip()
        except EOFError:
            return None
        except KeyboardInterrupt:
            print(flush=True)
            return ""

    def _change_prompt(self, text: str) -> None:
        """Set the next trial's text, or with no text report the one in force and how to change it."""
        if not text:
            print(f"session: prompt {self.prompt!r}", flush=True)
            print("type prompt <text> to change it", flush=True)
            return
        self.prompt = text
        print(f"session: prompt now {text!r}", flush=True)

    def _reset(self) -> None:
        """Home the arm at the prompt; a fault, or the first Ctrl-C, costs one line, not the session.

        The first Ctrl-C is graceful: the reset completes, its observation is read, the pose is printed
        and the station stays connected. A second Ctrl-C raises out of the call, which may leave the
        observation unread, so that path reopens the station.
        """
        flag = _StopSignal()
        try:
            with _stop_signals(flag):
                observation = self.station.reset()
                arm = self.station.arm
                pose = " ".join(f"{value:+.3f}" for value in observation[f"{arm}/joint_position"])
                grip = observation[f"{arm}/gripper_position"][0]
            print(f"session: reset: q[{pose}] grip {grip:.2f}", flush=True)
            if flag.requested:
                print("session: reset: Ctrl-C: the reset finished; the station stays connected", flush=True)
        except KeyboardInterrupt:
            print("session: reset: interrupted", flush=True)
            self._reopen_station()
        except Exception as error:
            if station.is_client_error(error):
                print(f"session: reset: {error}", file=sys.stderr, flush=True)
                self._reopen_station()
                return
            print(f"session: reset: {type(error).__name__}: {error}", file=sys.stderr, flush=True)

    def _trial(self, command: str, rest: str) -> None:
        """One typed line as one trial: compose, reset, say ready, run one loop, report its steps.

        A line that names a bad flag, or a command that fails to compose (a missing mode table, a
        missing checkpoint, a checkpoint config draccus cannot decode), is one stderr line and the
        prompt again: the session may already hold a loaded model, so a bad line must not end it. The
        trial then resets the station once (``_trial_reset``), prints ``session: <line>: ready`` -- so
        ready means the arm is homed, not merely composed -- and hands that observation to
        ``loop.run(initial_obs=...)``. A fault from ``loop.run`` still surfaces, and a client error
        from it (a rejected action closes artoo's session) is one line, a reopen and the prompt again.
        A line's own ``--steps`` caps this trial; otherwise the session's cap applies. The first
        Ctrl-C sets the loop's ``stop`` predicate and the trial ends normally after the in-flight tick;
        only the second Ctrl-C raises, and that one reopens the station.
        """
        try:
            self._known(command)
            typed = _parse_arm(command, rest, self.options.corrupted)
            arm = self._arm(typed)
        except _BadArmLineError as refusal:
            print(f"session: {refusal}", file=sys.stderr, flush=True)
            return
        except Exception as error:
            print(f"session: {command}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
            return
        observation = self._trial_reset(typed)
        if observation is None:
            return
        print(f"session: {typed.typed()}: ready", flush=True)
        steps = _Steps()
        flag = _StopSignal()
        max_steps = typed.steps if typed.steps is not None else self.options.steps
        loop = cli.Loop(
            config=arm.loop_config,
            station=self.station,
            mode=arm.loop_mode,
            source=None if arm.loop_mode == "autonomous" else self.source,
            bundle=arm.bundle,
            steering=arm.steering,
            adapter_from_corruption=arm.adapter_from_corruption,
        )
        try:
            with _stop_signals(flag):
                loop.run(
                    prompt=self.prompt,
                    max_steps=max_steps,
                    trace=self.options.trace or self.options.dry_run,
                    on_tick=steps,
                    initial_obs=observation,
                    stop=flag,
                )
        except KeyboardInterrupt:
            _report(typed.typed(), steps.count, stopped=True)
            self._reopen_station()
        except Exception as error:
            if not station.is_client_error(error):
                raise
            print(f"session: {typed.typed()}: {error}", file=sys.stderr, flush=True)
            self._reopen_station()
        else:
            _report(typed.typed(), steps.count, stopped=flag.requested)

    def _trial_reset(self, typed: _TypedArm) -> dict[str, Any] | None:
        """The trial's one reset, under a graceful Ctrl-C; ``None`` when the trial must be skipped.

        The reset finishes under the first Ctrl-C (the handler only sets the flag), so its observation
        is read and the connection stays aligned; the trial is then skipped with one line. A second
        Ctrl-C raises out of the call and can desync it, so that path reopens. A client error takes the
        existing one-line reopen path and prints no ready; a non-client exception propagates.
        """
        flag = _StopSignal()
        try:
            with _stop_signals(flag):
                observation = self.station.reset()
        except KeyboardInterrupt:
            print(f"session: {typed.typed()}: reset interrupted; trial skipped", flush=True)
            self._reopen_station()
            return None
        except Exception as error:
            if not station.is_client_error(error):
                raise
            print(f"session: {typed.typed()}: {error}", file=sys.stderr, flush=True)
            self._reopen_station()
            return None
        if flag.requested:
            print(f"session: {typed.typed()}: reset interrupted; trial skipped", flush=True)
            return None
        return observation

    REOPEN_ATTEMPTS = 3
    """How many times a reopen is tried: artoo may not have released the old session yet (SessionBusy)."""

    REOPEN_DELAY_S = 0.5
    """Seconds between reopen attempts; short, so a failed reconnect costs the prompt, not a wait."""

    def _reopen_station(self) -> None:
        """Close and reopen the station, retrying briefly, after a desynced or failed station call.

        A *second* Ctrl-C raises out of ``step`` or ``reset`` and can leave one unread observation on
        the connection; threepio checks every ``request_seq``, so without a drain one unread
        observation makes every later request fail. A client error (a rejected action closes artoo's
        session) lands here too. The old session may still be held for a moment, so the open is tried
        a few times; after the last failure one line says so and the session stays at the prompt --
        the next command's own client error retries the same path. Another Ctrl-C during the reopen is
        swallowed: the session must return to the prompt, not unwind.
        """
        with suppress(Exception, KeyboardInterrupt):
            self.station.close()
        last: BaseException | None = None
        for attempt in range(1, self.REOPEN_ATTEMPTS + 1):
            try:
                self.station = cli.open_station(self.config, self.options.dry_run)
            except (Exception, KeyboardInterrupt) as error:
                last = error
                if attempt < self.REOPEN_ATTEMPTS:
                    time.sleep(self.REOPEN_DELAY_S)
                continue
            print("session: station reopened after the interrupted station call", flush=True)
            return
        print(f"session: station could not be reopened: {last}", file=sys.stderr, flush=True)

    def close_station(self) -> None:
        """Close the station in force (the reopened one, after an interrupted station call)."""
        with suppress(Exception):
            self.station.close()

    def _arm(self, typed: _TypedArm) -> cli.Arm:
        """The typed arm, composed on first use and cached: later trials reuse bundle and steering.

        This prints nothing: ``ready`` is the trial's line, printed after its reset has homed the arm.
        """
        key = typed.cache_key()
        if key not in self.arms:
            bundle = None if typed.command == "teleop" else self._bundle(typed.command)
            self.arms[key] = cli.compose_arm(
                typed.command,
                self.config,
                self.options.config_path,
                dry_run=self.options.dry_run,
                corrupted=typed.corrupted,
                bundle=bundle,
            )
        return self.arms[key]

    def _known(self, command: str) -> None:
        """Refuse a line that is neither a fixed session command nor one of this config's mode tables."""
        if command not in SESSION_COMMANDS and command not in self.config.modes:
            raise ValueError(f"unknown command {command!r}: type help for the commands")

    def _bundle(self, command: str) -> Any:
        """The base bundle the command's task-checkpoint group shares, loaded on first use.

        A dry run has nothing to load (and must not check a checkpoint), so every command shares the
        one fake bundle. A real run keys the bundle by the checkpoint ``cli.arm_task_checkpoint``
        resolves, so two arms naming the same checkpoint pay one ``load_bundle``.
        """
        checkpoint = None
        if not self.options.dry_run:
            checkpoint = cli.arm_task_checkpoint(command, self.config, self.options.config_path)
        if checkpoint not in self.bundles:
            self.bundles[checkpoint] = self._load(checkpoint)
        return self.bundles[checkpoint]

    def _load(self, checkpoint: Path | None) -> Any:
        """One group's base bundle: ``load_bundle`` with its checkpoint, or the dry run's fake."""
        if self.options.dry_run:
            return cli.fake_bundle()
        if checkpoint is None:
            return cli.load_bundle(self.config)
        return cli.load_bundle(self.config, task=checkpoint)


def _report(command: str, steps: int, *, stopped: bool) -> None:
    """The trial's one line: how many control steps it ran, and whether the operator cut it short."""
    verb = "stopped after" if stopped else "ran"
    print(f"session: {command}: {verb} {steps} {'step' if steps == 1 else 'steps'}", flush=True)
