"""The one control loop: the station's clock, the operator's readout, the policy's ensembled action.

The station owns the clock. One iteration sends one action with ``station.step(action8)``, which blocks
until the station's next observation; nothing here waits on time (no ``time.sleep``, no timers, no
tick counters beyond the action index). The station is asked for the checkpoint's own 15 Hz, so one
shipped action per control step is one trained control step. A tick's action is normally new; only the
coverage fallback repeats one, and it says so.

The chain is ``bridge.py``'s, in DESIGN.md's order: the operator's 6-axis deflection in [-1, 1]
scaled to a twist (``command.translation_gain`` m/s and ``command.rotation_gain`` rad/s at full
deflection) -> ``bridge.operator_command`` (IK of the twist at the current pose, in action units) ->
``bridge.readout`` through the corruption lift ``F`` and the noise -> the served 7-wide command ->
the method -> the 8-wide station action. In teleop the whole chain runs every tick. In the shared
modes it runs once per chunk, at the observation that chunk is computed from; the command reported
for a tick is the newest covering chunk's (below), not a value re-read mid-chunk.

The station's raw batch is built once per chunk (``bundle.prepare``) and reused for the chunk's
``n_action_steps`` actions (``bundle.act``): the pre-processor (two images, the tokenizer, the device
transfer) is the expensive half of a chunk, and the policies read a batch only when their action
queue is empty. Teleop has no bundle and never builds a batch. The operator's device port lives in
``source.py`` (``DeflectionSource`` and its two adapters); this module only consumes it.

The policy executor is the config's ``[policy] execution``. ``"receding"`` (the default) executes the
installed chunk from index 0, sequentially, for ``n_action_steps`` actions -- the M3/DROID receding
horizon: run the first 8 of the checkpoint's 15-step plan, then re-infer. The next compute starts
``d_est = ceil(seconds / period) + 1`` cycles before the chunk is exhausted (the previous chunk's
measured compute time, refreshed per chunk), and the new chunk is installed at exhaustion at index 0
again; if it is not ready the take joins and the tick pauses (one warning per episode). No blending:
every tick is one chunk's own prediction for that tick. ``"ensemble"`` is the opt-in variant: a chunk
is installed as soon as it is ready and every tick executes the exponential temporal ensemble
``w(k) = exp(-ensemble_decay * k)`` with ``k = tick - chunk.tick`` the age, ``a_t = sum(w a) / sum(w)``
over chunks with ``0 <= k < L``; a chunk is dropped at ``k = L`` and ``ensemble_decay = 0`` is the
uniform mean. The ensemble never restarts a fresh plan at index 0 -- a plan's later steps are only
reached through an older chunk's weight -- which is why receding is the default.

In the receding mode the tick's ``plan`` and ``served`` are the executing chunk's own ``plans[index]``
and ``command7``, so the study's authority measures the executed action against the plan it came from;
the executed action is the chunk's own step, never a blend. In the ensemble mode they are the *newest
covering* chunk's (``plans[k]``, ``command7``) and the executed action is the mean, not one chunk's
action; a non-first chunk's index-0 action is never executed there, because by the time it is ready
its observation is at least one tick old. The readout is drawn once per chunk, so the ensemble
averages several noise draws: the per-step effective sigma is ``sigma * sqrt(sum w^2) / sum w``
(~0.6x for three chunks at ``ensemble_decay = 0.1``).

A chunk's start is also where a ``statefiles.Recorder`` gets its rows when one is passed to
``run``: once per compute in every mode, teleop included -- at tick 0 or at a
prefetch start, before ``bundle.prepare`` -- the raw batch (the pre-processor's input), the start's
joint positions and gripper, the deflection in force and the served command in force are handed over
*before* the action is computed. Recording is observation only -- it draws no noise and reads no
device a second time -- so a run sends the same actions with and without it. The loop never writes a
file: saving the recorder is the caller's job.

Corruption is resolved lazily, at the first episode, because it needs ``q0``: the configured
``command.q0`` or else the reset pose. A fixed corruption is drawn once and printed in the run
header; a ``{random: ...}`` family is redrawn at every episode from
``numpy.random.default_rng([readout.seed, episode])``. ``adapter_from_corruption`` keeps a ``mars-f``
steering policy's ``adapter.matrix`` in sync with the episode's ``F`` (or its exact inverse), which a
per-trial redraw would otherwise leave stale.

``trace`` prints one flushed line per tick: tick, mode, the newest covering chunk's served command, the
executed (ensembled) action, the joint positions and the gripper bit (``-`` in the shared modes: the
gripper there is the policy's). The joint positions are the observation the action was computed from,
i.e. the state *before* that row's action. ``run`` catches nothing: Ctrl-C propagates and the caller
closes the station.

``run`` takes the study's ``on_tick`` hook: called once per control step, before
``station.step``, as ``on_tick(tick, action8, plan8, served7, q7)`` -- the executed action (the
ensemble), the newest covering chunk's own plan for the tick (``Chunk.plans``; None under teleop), its
served command (None under ``autonomous``) and the joint positions the action was computed from.
Without a hook the loop is unchanged. It also takes ``initial_obs``: an episode that starts from the
caller's observation instead of ``station.reset()``, which is how the study digests the same reset the
trial begins from.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import bridge
import numpy as np
from bridge import ARM_DIMS, TWIST_DIMS
from numpy.typing import NDArray
from policy import teleop_action
from prefetch import Chunk, Prefetcher
from readout import ADAPTER_SOURCES, Readout, resolve
from scene import scene_images
from source import DeflectionSource
from station import observation_batch
from stats import action_std

if TYPE_CHECKING:
    from config import Config
    from policy import Bundle
    from statefiles import Recorder
    from station import Station

MODES = ("teleop", "autonomous", "steered")
"""The loop's three modes: the operator alone, the policy alone, the operator through a method."""

TickHook = Callable[[int, NDArray, NDArray | None, NDArray | None, NDArray], None]
"""The per-tick hook: ``on_tick(tick, action8, plan8, served7, q7)``, called before ``station.step``."""


class Loop:
    """One run: one station, one mode, one command source and (in the shared modes) one method.

    ``mode`` fixes what must be present: ``teleop`` a source and nothing else, ``autonomous`` a
    bundle and nothing else, ``steered`` a source, a bundle and the steering policy. The mode is
    checked here, before the first observation, so a mis-composed run fails on the ground rather than
    after a reset. ``adapter_from_corruption`` is the shared modes' adapter sync (``mars-f``); it
    needs the steering policy, so it is refused by the other modes.

    A bundle with a scene (``Bundle.scene``, from a task checkpoint the composition root loaded the
    bundle with) adds the scene camera's pictures to every chunk's raw batch, under
    ``observation.scene_images``: the bundle's ``prepare`` then encodes them into the tokens the task
    module reads. The scene is fixed for the run -- it is whatever task checkpoint the mode's
    ``adapter_task`` path named when the bundle was built, which is the CLI's choice, not the loop's --
    so a run cannot change it mid-session. A bundle without one changes nothing.
    """

    def __init__(
        self,
        *,
        config: Config,
        station: Station,
        mode: str,
        source: DeflectionSource | None = None,
        bundle: Bundle | None = None,
        steering: Any = None,
        adapter_from_corruption: str | None = None,
    ) -> None:
        _validate(mode, source, bundle, steering, adapter_from_corruption)
        self._config = config
        self._station = station
        self._mode = mode
        self._source = source
        self._bundle = bundle
        self._steering = steering
        self._adapter_from_corruption = adapter_from_corruption

        self._arm = station.arm
        self._n_action_steps = int(config.policy.n_action_steps)
        self._execution = str(config.policy.execution)
        if self._execution not in ("receding", "ensemble"):
            raise ValueError(
                f"[policy] execution: expected 'receding' or 'ensemble', got {self._execution!r}"
            )
        self._ensemble_decay = float(config.policy.ensemble_decay)
        # one station cycle: the receding schedule's d_est is measured in these
        rate = getattr(getattr(station, "manifest", None), "control_rate", config.station.rate)
        self._period = 1.0 / float(rate)
        self._length = float(config.command.twist_length)
        self._cameras = _cameras(config.cameras)
        self._noise_rng = np.random.default_rng(int(config.readout.seed))
        # The shared modes always carry a bundle, so they always prefetch: teleop is the only mode
        # without one, and it never computes a chunk.
        self._prefetcher = Prefetcher(bundle, self._n_action_steps) if bundle is not None else None
        self._episode = 0  # the episode index: the random family's seed
        self._q0: NDArray | None = None  # the corruption's nominal pose, captured at the first episode
        self._fixed_readout: Readout | None = None  # a fixed corruption, resolved once
        self._readout: Readout | None = None  # the episode's readout in force
        self._held_served: NDArray | None = None  # teleop's command in force (one per tick)
        self._held_deflection: NDArray | None = None  # the deflection that command came from
        self._chunks: list[Chunk] = []  # ensemble: the covering chunks, oldest first
        self._chunk: Chunk | None = None  # receding: the installed chunk being executed
        self._chunk_index = 0  # receding: the next action of the installed chunk
        self._next_prefetch_tick: int | None = None  # receding: when the next compute starts
        self._warned_overrun = False  # receding: a take has already joined a late compute this episode
        self._last_action: NDArray | None = None  # the coverage fallback's held action
        self._last_plan: NDArray | None = None  # ... and the plan it was reported with
        self._last_served: NDArray | None = None  # ... and the command it was reported with
        self._warned_coverage = False  # the episode has already said a tick had no covering chunk
        self._states: Recorder | None = None  # the caller's recorder, set by run
        self._on_tick: TickHook | None = None  # the caller's per-tick hook, set by run

    # ------------------------------------------------------------ the run

    def run(
        self,
        *,
        prompt: str,
        max_steps: int | None = None,
        trace: bool = False,
        states: Recorder | None = None,
        on_tick: TickHook | None = None,
        initial_obs: dict[str, NDArray] | None = None,
        stop: Callable[[], bool] | None = None,
    ) -> None:
        """Drive one episode: ``max_steps`` ticks, until ``stop`` returns true, or until interrupted.

        ``prompt`` is the task text in the batch. ``trace`` prints one line per tick; its joint
        positions are the observation that tick's action was computed from, i.e. the state *before*
        the action. ``states`` is an optional ``statefiles.Recorder``: one pre-action state row is
        appended at every chunk's start (``_record``), in every mode. The loop never saves it -- the
        CLI does -- so an interrupted run writes no partial file.
        ``on_tick`` is the study's per-tick hook, called once per control step before ``station.step``
        as ``on_tick(tick, action8, plan8, served7, q7)``: the action being sent (the executing chunk's
        own step in receding mode, the ensemble mean in the ensemble variant), that chunk's own plan
        step for it (``Chunk.plans``; None under teleop), its served command (None under autonomous)
        and the observation's joint positions the action was computed from. The caller closes the station.

        ``initial_obs`` starts the episode from the caller's observation instead of calling
        ``station.reset()``: the study resets once, digests that observation for its pairing key and
        hands the same one here, so the digest describes the scene the first action was computed on.
        Everything else a new episode does (the bundle's queues, the operator's latch, the readout's
        resolution) still happens; with ``None`` the loop is exactly a reset-then-run.

        ``stop`` is an optional predicate, asked before each tick's action and again after the
        station's reply. A true answer returns normally: the tick whose reply arrived is the last
        action sent, and nothing after it is computed. ``None`` (the default) keeps every existing
        caller's behaviour: only ``max_steps`` or Ctrl-C ends the run. Ctrl-C itself still propagates;
        the session's handler turns its first one into this predicate.
        """
        self._states = states
        self._on_tick = on_tick

        def stopping() -> bool:
            return stop is not None and stop()

        try:
            obs = self._station.reset() if initial_obs is None else initial_obs
            self._begin_episode(obs)
            tick = 0
            while (max_steps is None or tick < max_steps) and not stopping():
                obs = self._station.step(self._tick(obs, prompt=prompt, tick=tick, trace=trace))
                tick += 1
                if stopping():
                    break
        finally:
            self._end_prefetch()  # the worker is the loop's to end, even on Ctrl-C or an error

    # ------------------------------------------------------------ the episode

    def _begin_episode(self, obs: dict[str, NDArray]) -> None:
        """A fresh episode: the policy's queues, the operator's latch, and the corruption's draw."""
        self._end_prefetch()  # the previous episode's worker must stop before its bundle resets
        if self._bundle is not None:
            self._bundle.reset()
        if self._source is not None:  # autonomous has no operator device
            self._source.reset()
        self._held_served = None
        self._held_deflection = None
        self._chunks = []
        self._chunk = None
        self._chunk_index = 0
        self._next_prefetch_tick = None
        self._warned_overrun = False
        self._last_action = None
        self._last_plan = None
        self._last_served = None
        self._warned_coverage = False
        # autonomous has no operator command, so there is nothing to corrupt: no readout is drawn
        self._readout = None if self._mode == "autonomous" else self._resolve_readout(obs)
        if self._readout is not None and self._readout.adapter is not None:
            self._steering.adapter.matrix = self._readout.adapter.copy()  # consumers read the holder
        self._episode += 1

    def _end_prefetch(self) -> None:
        """End a running or pending worker before the loop returns or the bundle resets.

        ``prefetch.Prefetcher.close`` cancels between two ``act`` calls and joins, so the bundle is
        the main thread's again after this returns. Idempotent: a loop with no prefetcher or no worker
        does nothing.
        """
        if self._prefetcher is not None:
            self._prefetcher.close()

    def _tick(self, obs: dict[str, NDArray], *, prompt: str, tick: int, trace: bool) -> NDArray:
        """One control step: the command, the action; the station's next observation is the caller's.

        With a bundle the step is ``_prefetch_tick``'s -- the shared modes always carry one, so the
        policy path is always chunked, by the config's executor. Teleop has no bundle: the operator's
        whole chain runs every tick and its action is the served command plus the gripper.

        A recorder, when the caller passed one, is called once per chunk at the chunk's start with the
        *pre-action* state it was computed from: the raw batch before the pre-processor, the start
        observation's joint positions and gripper, the deflection the command was read from and the
        served command in force. In teleop that is every ``n_action_steps`` ticks (there is no chunk to
        compute), in the shared modes every compute's start. The call happens before the action is
        computed, and it neither draws a random number nor reads the operator's device again, so the
        actions are the same with or without it. The per-tick hook (``_on_tick``), when there is one,
        is called last, before the caller's ``station.step``: it draws nothing and moves nothing either.
        """
        if self._prefetcher is not None:
            return self._prefetch_tick(obs, prompt=prompt, tick=tick, trace=trace)
        self._held_served = self._command(obs)  # every tick: the operator is the loop
        if tick % self._n_action_steps == 0 and self._states is not None:
            # teleop has no bundle: a recording builds a batch for the recording alone
            state = (self._held_deflection, self._held_served)
            self._record(self._raw_batch(obs, prompt), obs, state, tick=tick, prompt=prompt)
        served = self._held_served
        action = teleop_action(served, self._source.gripper())
        if trace:
            self._trace(tick, served, action, obs)
        if self._on_tick is not None:
            self._on_tick(tick, action, None, served, bridge.nominal_pose(obs, self._arm))
        return action

    # ------------------------------------------------------------ the chunked path

    def _prefetch_tick(self, obs: dict[str, NDArray], *, prompt: str, tick: int, trace: bool) -> NDArray:
        """One control step in the shared modes: the configured executor's action for this tick."""
        if self._execution == "receding":
            return self._receding_tick(obs, prompt=prompt, tick=tick, trace=trace)
        if tick == 0:
            self._install(self._compute_chunk(obs, prompt=prompt, tick=tick))
        elif self._prefetcher.pending and not self._prefetcher.running:
            self._install(self._prefetcher.take())  # a ready chunk: it covers this tick
            self._start_prefetch(obs, prompt=prompt, tick=tick)  # and the worker starts the next
        if tick > 0 and not self._prefetcher.pending:
            self._start_prefetch(obs, prompt=prompt, tick=tick)  # idle: keep exactly one worker busy
        self._chunks = [chunk for chunk in self._chunks if tick - chunk.tick < len(chunk.actions)]
        action, plan, served = self._ensemble(tick)
        if action is None:  # a compute overran the whole chunk: hold, do not pause
            action, plan, served = self._hold(tick)
        else:
            self._last_action, self._last_plan, self._last_served = action, plan, served
        if trace:
            self._trace(tick, served, action, obs)
        if self._on_tick is not None:
            self._on_tick(tick, action, plan, served, bridge.nominal_pose(obs, self._arm))
        return action

    # ------------------------------------------------------------ the receding path

    def _receding_tick(self, obs: dict[str, NDArray], *, prompt: str, tick: int, trace: bool) -> NDArray:
        """One control step in the receding-horizon mode: the installed chunk's own next step.

        Tick 0 computes the episode's first chunk synchronously. A chunk is executed sequentially from
        index 0 for its ``n_action_steps`` actions; the next compute starts ``d_est`` cycles before it
        is exhausted and is installed at the exhaustion tick, at index 0 again. The take joins, so a
        compute that is not ready pauses this tick; no blending and no held action.
        """
        if tick == 0:
            self._install_receding(self._compute_chunk(obs, prompt=prompt, tick=tick), tick)
        else:
            if self._next_prefetch_tick == tick:
                self._start_prefetch(obs, prompt=prompt, tick=tick)
                self._next_prefetch_tick = None
            if self._chunk is None or self._chunk_index >= len(self._chunk.actions):
                self._install_receding(self._take_or_compute(obs, prompt=prompt, tick=tick), tick)
        chunk = self._chunk
        index = self._chunk_index
        self._chunk_index = index + 1
        action = chunk.actions[index]
        plan = chunk.plans[index]
        served = chunk.command7
        if trace:
            self._trace(tick, served, action, obs)
        if self._on_tick is not None:
            self._on_tick(tick, action, plan, served, bridge.nominal_pose(obs, self._arm))
        return action

    def _take_or_compute(self, obs: dict[str, NDArray], *, prompt: str, tick: int) -> Chunk:
        """The chunk that replaces an exhausted one: the worker's, joining it if it is still running.

        The schedule starts the compute ``d_est`` cycles before exhaustion, so a take normally finds a
        ready chunk; a compute that ran longer than its previous estimate is joined here (the tick
        pauses) and the episode says so once. Without a pending worker (a one-tick chunk, where the
        schedule cannot start before exhaustion) the chunk is computed on the control thread.
        """
        if not self._prefetcher.pending:
            return self._compute_chunk(obs, prompt=prompt, tick=tick)
        if self._prefetcher.running:
            self._warn_overrun(tick)
        return self._prefetcher.take()

    def _install_receding(self, chunk: Chunk, install_tick: int) -> None:
        """Make ``chunk`` the one executing from ``install_tick`` at index 0 and schedule the next one.

        ``d_est`` is the old schedule's estimate: this chunk's compute in whole cycles, rounded up,
        plus one of slack. The next compute starts ``d_est`` cycles before exhaustion -- but never
        before the chunk's own second tick -- so it is ready when this one runs out.
        """
        self._chunk = chunk
        self._chunk_index = 0
        steps = len(chunk.actions)
        start = install_tick + steps - (_cycles(chunk.seconds, self._period) + 1)
        self._next_prefetch_tick = min(max(start, install_tick + 1), install_tick + steps - 1)

    def _warn_overrun(self, tick: int) -> None:
        """Say once per episode that exhaustion waited for the compute (a pause, not a hold)."""
        if self._warned_overrun:
            return
        self._warned_overrun = True
        print(
            f"loop: the next chunk was not ready at tick {tick}: the tick waits for the compute "
            "(a pause; raise n_action_steps or shorten the compute)",
            flush=True,
        )

    def _ensemble(self, tick: int) -> tuple[NDArray | None, NDArray | None, NDArray | None]:
        """The tick's action and its newest covering chunk's plan and command; None if none covers.

        Every installed chunk whose age ``k = tick - chunk.tick`` is in ``[0, L)`` predicts this tick's
        action at its own index ``k``. The prediction is their ``exp(-ensemble_decay * k)``-weighted
        mean -- ``sum(w a) / sum(w)``, so ``ensemble_decay = 0`` is the plain mean -- because an older
        chunk saw a scene that has moved further from the one being acted on. The list is in install
        order, and a chunk's observation tick only grows, so the last covering entry is the newest: its
        ``plans[k]`` and ``command7`` are the tick's reported plan and served command.
        """
        covering = [
            (chunk, tick - chunk.tick)
            for chunk in self._chunks
            if 0 <= tick - chunk.tick < len(chunk.actions)
        ]
        if not covering:
            return None, None, None
        weights = np.array([math.exp(-self._ensemble_decay * age) for _, age in covering])
        actions = np.stack([chunk.actions[age] for chunk, age in covering])
        action = (weights @ actions) / weights.sum()
        newest, index = covering[-1]
        return action, newest.plans[index], newest.command7

    def _hold(self, tick: int) -> tuple[NDArray, NDArray | None, NDArray | None]:
        """No chunk covers the tick: re-send the last executed action and say so once per episode.

        The station still gets exactly one action -- a short hold rather than a pause -- and the tick's
        plan and command are the ones that action was last reported with, so the study measures the
        hold against the pair it came from. ``L = 15`` and a 2-5 tick compute make this pathological;
        the warning names the tick so a real overrun is not silent.
        """
        if self._last_action is None:  # unreachable: tick 0's synchronous chunk always covers tick 0
            raise RuntimeError("no chunk has executed yet: the first chunk must be computed at tick 0")
        if not self._warned_coverage:
            self._warned_coverage = True
            print(
                f"loop: no chunk covers tick {tick}: the compute overran the whole chunk, holding the "
                "last action (a shorter control gap than a pause, but the timing budget is exceeded)",
                flush=True,
            )
        return self._last_action.copy(), self._last_plan, self._last_served

    def _compute_chunk(self, obs: dict[str, NDArray], *, prompt: str, tick: int) -> Chunk:
        """One chunk on the control thread: the episode's first, or the receding fallback.

        The command is read and the recorder row appended here, at the observation the chunk is
        computed from, then ``prepare`` once and ``act`` ``L`` times. The returned ``seconds`` measure
        that compute alone: the receding executor schedules the next compute from them
        (``d_est = ceil(seconds / period) + 1``).
        """
        raw_batch = self._raw_batch(obs, prompt)
        deflection, command7 = self._chunk_command(obs)
        self._record(raw_batch, obs, (deflection, command7), tick=tick, prompt=prompt)
        started = time.perf_counter()
        batch = self._bundle.prepare(raw_batch)
        actions: list[NDArray] = []
        plans: list[NDArray | None] = []
        for _ in range(self._n_action_steps):
            actions.append(self._bundle.act(batch, command7))
            plans.append(self._bundle.plan8)
        return Chunk(
            actions=tuple(actions),
            plans=tuple(plans),
            command7=command7,
            tick=tick,
            seconds=time.perf_counter() - started,
        )

    def _start_prefetch(self, obs: dict[str, NDArray], *, prompt: str, tick: int) -> None:
        """Capture this tick's observation and command and hand them to the worker.

        Receding calls this ``d_est`` cycles before the installed chunk is exhausted; ensemble calls it
        at every take and at tick 1. Either way the compute starts from the observation the loop is
        acting on at that tick, and this is where the recorder row and the command read belong.
        """
        raw_batch = self._raw_batch(obs, prompt)
        deflection, command7 = self._chunk_command(obs)
        self._record(raw_batch, obs, (deflection, command7), tick=tick, prompt=prompt)
        self._prefetcher.start(raw_batch, command7, tick)

    def _install(self, chunk: Chunk) -> None:
        """Append a finished chunk to the covering list; nothing is replaced.

        Every chunk that still covers a tick contributes to the ensemble, and the list is pruned at
        ``L`` ticks of age. One worker produces chunks in increasing observation-tick order, so the
        last entry is the newest -- the tick's plan and command authority.
        """
        self._chunks.append(chunk)

    def _command(self, obs: dict[str, NDArray]) -> NDArray:
        """Teleop's served command (``_chunk_command``), kept as the deflection in force.

        The deflection read here is kept as the one in force, so a recorder stores the exact stick
        position the command came from without reading the device a second time. The shared modes use
        ``_chunk_command`` directly, because each chunk's command belongs to that chunk's own start.
        """
        deflection, served = self._chunk_command(obs)
        self._held_deflection = deflection
        return served

    def _chunk_command(self, obs: dict[str, NDArray]) -> tuple[NDArray | None, NDArray | None]:
        """One chunk's command: deflection -> twist -> IK -> F, gain, one noise draw.

        Autonomous has no operator, so it draws nothing and returns ``(None, None)``; a shared mode
        returns the deflection the command came from too, so the recorder can store it without reading
        the device twice. This reads and draws only; holding the command in force is the caller's job.
        """
        if self._mode == "autonomous":
            return None, None
        if self._readout is None:
            raise RuntimeError("the episode's readout is not resolved: call run() to begin an episode")
        deflection = np.array(self._source.deflection(), dtype=np.float64, copy=True)
        twist = _twist(deflection, self._config.command)
        intent = bridge.operator_command(twist, bridge.nominal_pose(obs, self._arm), self._length)
        return deflection, self._readout.serve(intent, self._noise_rng)

    def _raw_batch(self, obs: dict[str, NDArray], prompt: str) -> dict:
        """The station's observation as the policy's raw batch (before the pre-processor).

        A bundle with a scene adds the scene camera's picture: the configured exterior feed (the ZED2)
        letterboxed to the task module's render size, uint8 channel-first, under
        ``observation.scene_images``. The bundle's ``prepare`` encodes it into the tokens the task module
        reads. Without a scene the batch is exactly the station's.
        """
        scene = None if self._bundle is None else self._bundle.scene
        if scene is None:
            return observation_batch(obs, arm=self._arm, cameras=self._cameras, task=prompt)
        return observation_batch(
            obs,
            arm=self._arm,
            cameras=self._cameras,
            task=prompt,
            scene=scene_images(obs, self._cameras["exterior"], scene.render_size),
            scene_size=scene.render_size,
        )

    def _record(
        self,
        raw_batch: dict,
        obs: dict[str, NDArray],
        state: tuple[NDArray | None, NDArray | None],
        *,
        tick: int,
        prompt: str,
    ) -> None:
        """Append one chunk-start row to the caller's recorder, if there is one.

        Called at every compute's start -- tick 0's synchronous chunk, a prefetch start, or teleop's
        every-``n_action_steps`` boundary -- after the command and raw batch are in hand and before
        the action is computed: the row is the state the new chunk is about to be computed from, i.e.
        the state *before* the action -- the field where steering actually was. ``state`` is the
        deflection and served command the row records, passed explicitly because the caller read them
        for this chunk and they are not necessarily the pair the trace reports for the same tick.
        ``raw_batch`` is the un-preprocessed batch the policy's chunk starts from (teleop builds one
        for this call alone); the joint positions and gripper are the observation's, and
        ``autonomous`` -- which has no operator and no command -- stores zeros in both. ``q0`` is the
        session's nominal pose, which only the loop resolves (the CLI cannot know a station's reset
        pose before the run); ``episode`` is 0-based and is the same index the episode's readout drew
        a ``{random: ...}`` family from. It draws no random number and reads no device, so the actions
        sent do not depend on whether it ran.
        """
        if self._states is None:
            return
        if self._mode == "autonomous" or state[0] is None or state[1] is None:
            deflection, served = np.zeros(TWIST_DIMS), np.zeros(ARM_DIMS)
        else:
            deflection, served = state
        self._states.add(
            raw_batch,
            joint_position=bridge.nominal_pose(obs, self._arm),
            gripper=_gripper(obs, self._arm),
            deflection=deflection,
            served=served,
            q0=self._nominal_pose(obs),
            episode=self._episode - 1,
            tick=tick,
            prompt=prompt,
            mode=self._mode,
        )

    # ------------------------------------------------------------ corruption

    def _resolve_readout(self, obs: dict[str, NDArray]) -> Readout:
        """This episode's readout: once for a fixed spec, redrawn per episode for a random family."""
        spec = self._config.readout.corruption
        random_family = isinstance(spec, dict) and set(spec) == {"random"}
        if self._fixed_readout is not None and not random_family:
            return self._fixed_readout
        episode_readout = resolve(
            self._config,
            q0=self._nominal_pose(obs),
            action_std7=self._action_std(),
            episode=self._episode,
            adapter_from_corruption=self._adapter_from_corruption,
        )
        if not random_family:
            self._fixed_readout = episode_readout
            if episode_readout.label:  # a fixed corruption names itself, once, in the run header
                print(f"readout: {episode_readout.label}", flush=True)
        return episode_readout

    def _nominal_pose(self, obs: dict[str, NDArray]) -> NDArray:
        """``command.q0`` when configured, else the first reset pose: the lift's fixed pose, once."""
        if self._q0 is None:
            configured = tuple(self._config.command.q0)
            self._q0 = (
                np.asarray(configured, dtype=np.float64)
                if len(configured) == ARM_DIMS
                else bridge.nominal_pose(obs, self._arm)
            )
        return self._q0

    def _action_std(self) -> NDArray | None:
        """The per-dim action standard deviation the noise is expressed in, or None when off.

        The bundle carries the statistics in the shared modes; teleop never loads the checkpoint (or
        torch), so it reads the statistics file directly. ``readout.noise = 0`` needs no scale at all,
        so a clean teleop run neither reads nor requires the file. A bundle without statistics has no
        unit for the noise, and ``readout.resolve`` refuses that rather than silently drawing none:
        ``--dry-run``'s ``fake_bundle`` carries a stand-in std for this reason, and a real steered
        bundle always has them (``make_steering`` refuses otherwise).
        """
        if not float(self._config.readout.noise):
            return None
        if self._bundle is None:
            return action_std(self._config.policy.stats)
        return self._bundle.std

    # ------------------------------------------------------------ the trace

    def _trace(self, tick: int, served: NDArray | None, action: NDArray, obs: dict[str, NDArray]) -> None:
        """One flushed line: tick, mode, the served command, the action, the state before it, gripper.

        The action is the chunk's own step in receding mode or the ensemble mean in the ensemble
        variant. The gripper column is the operator's button only in teleop; in the shared modes the
        gripper is the policy's, so the column is ``-`` rather than a button state nobody acts on.
        """
        command = "policy" if served is None else " ".join(f"{value:+.3f}" for value in served)
        executed = " ".join(f"{value:+.3f}" for value in action)
        joints = " ".join(f"{value:+.3f}" for value in bridge.nominal_pose(obs, self._arm))
        gripper = ("1" if action[ARM_DIMS] > 0.5 else "0") if self._mode == "teleop" else "-"
        print(
            f"{tick:6d} {self._mode:10s} cmd[{command}] act[{executed}] q[{joints}] grip {gripper}",
            flush=True,
        )


# ---------------------------------------------------------------- the pieces the loop reads


def _validate(
    mode: str,
    source: DeflectionSource | None,
    bundle: Bundle | None,
    steering: Any,
    adapter_from_corruption: str | None,
) -> None:
    """The mode's composition, checked before anything is loaded or moved."""
    if mode not in MODES:
        raise ValueError(f"mode: expected one of {MODES}, got {mode!r}")
    if mode == "teleop":
        if source is None:
            raise ValueError("teleop needs a source and no bundle or steering: source is None")
        if bundle is not None or steering is not None:
            raise ValueError("teleop has no policy: bundle and steering must be None")
    elif mode == "autonomous":
        if bundle is None:
            raise ValueError("autonomous needs a bundle and no source or steering: bundle is None")
        if source is not None or steering is not None:
            raise ValueError("autonomous has no operator: source and steering must be None")
    else:
        missing = [
            name
            for name, value in (("source", source), ("bundle", bundle), ("steering", steering))
            if value is None
        ]
        if missing:
            raise ValueError(
                f"steered needs a source, a bundle and a steering policy; missing {', '.join(missing)}"
            )
    if adapter_from_corruption is not None:
        if mode != "steered":
            raise ValueError(
                f"adapter_from_corruption is the shared modes' adapter sync; mode {mode!r} has no steering"
            )
        if adapter_from_corruption not in ADAPTER_SOURCES:
            raise ValueError(
                f"adapter_from_corruption: expected None, 'corruption' or 'corruption_inverse', "
                f"got {adapter_from_corruption!r}"
            )


def _cameras(cameras: Any) -> dict[str, str | None]:
    """The station's camera roles from the config's ``[cameras]`` section (third may be absent)."""
    return {"exterior": cameras.exterior, "wrist": cameras.wrist, "third": cameras.third}


def _cycles(seconds: float, period: float) -> int:
    """A compute's wall time in whole station cycles, rounded up: how many ticks it consumes."""
    return int(math.ceil(seconds / period))


def _twist(deflection: NDArray, command: Any) -> NDArray:
    """The 6 deflection axes as a twist: translation m/s, then rotation rad/s."""
    twist = np.array(deflection, dtype=np.float64)
    if twist.shape != (TWIST_DIMS,):
        raise ValueError(f"a deflection must be ({TWIST_DIMS},), got shape {twist.shape}")
    twist[:3] *= float(command.translation_gain)
    twist[3:] *= float(command.rotation_gain)
    return twist


def _gripper(obs: dict[str, NDArray], arm: str) -> NDArray:
    """(1,) the station's gripper position from an observation: the state's dim 8 in the batch."""
    key = f"{arm}/gripper_position"
    if key not in obs:
        raise ValueError(f"the observation has no {key!r} (keys: {sorted(obs)})")
    value = np.asarray(obs[key], dtype=np.float64)
    if value.shape != (1,):
        raise ValueError(f"{key!r}: expected shape (1,), got {value.shape}")
    return value
