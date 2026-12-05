"""The real-time-chunking tests' fakes: a timed station, a scripting bundle and one real-loop driver.

No checkpoint, no torch and no c3po: the station blocks one control period per step (it is the clock),
the bundle spends a scripted number of periods on each chunk's compute (on the queue-empty ``act``,
where pi0.5's inference lands), and every action is a known number per chunk and chunk step. The
fakes' config defaults to the ensemble these fakes were written for; the receding executor uses the
same fakes with ``execution = "receding"``, where the action numbers show each chunk restarting at
index 0.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from config import Config
from loop import Loop, TickHook
from policy import STATION_DIMS
from source import FakeSource
from station import FakeStation

RATE = 100.0  # Hz: a 10 ms cycle, so a whole measurement is a few hundred milliseconds
PERIOD = 1.0 / RATE
STEPS = 15  # the checkpoint's chunk: the shipped n_action_steps
JOINT = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.75])
DEFLECTION = np.array([0.2, -0.1, 0.3, 0.05, -0.05, 0.1])


def observations() -> list[dict]:
    """One canned station observation: the arm state and the two shipped camera feeds."""
    return [
        {
            "follower/joint_position": JOINT.copy(),
            "follower/gripper_position": np.zeros(1),
            "observation/exterior_image_1_left": np.full((8, 8, 3), 10, dtype=np.uint8),
            "observation/wrist_image_left": np.full((8, 8, 3), 20, dtype=np.uint8),
        }
    ]


def make_config(
    *, n_action_steps: int = STEPS, ensemble_decay: float = 0.1, execution: str = "ensemble"
) -> Config:
    """A config with only the chunking knobs changed; the executor defaults to the ensemble the fakes model."""
    config = Config()
    return replace(
        config,
        policy=replace(
            config.policy,
            n_action_steps=n_action_steps,
            ensemble_decay=ensemble_decay,
            execution=execution,
        ),
    )


class TimedStation(FakeStation):
    """A station whose ``step`` blocks one control period: c3po's clock, with entry timestamps."""

    def __init__(self, rate: float = RATE) -> None:
        super().__init__(observations(), rate)
        self.stamps: list[float] = []

    @property
    def ticks(self) -> int:
        """The control steps the station has served: its tick count, the loop's own."""
        return len(self.stamps)

    def step(self, action):
        self.stamps.append(time.perf_counter())
        time.sleep(PERIOD)
        return super().step(action)


def sleep_precise(seconds: float) -> None:
    """Sleep ``seconds`` on a monotonic deadline, spinning out the last millisecond.

    ``time.sleep`` overshoots by hundreds of microseconds here; a compute measured a few percent long
    would move a chunk's take a whole tick later, so the last millisecond is spun. That keeps a
    scripted compute within a fraction of the cycles it names.
    """
    deadline = time.perf_counter() + seconds
    while (remaining := deadline - time.perf_counter()) > 0:
        if remaining > 0.002:
            time.sleep(remaining - 0.001)


class ComputeBundle:
    """A numpy-only bundle spending a scripted number of control periods on each chunk's compute.

    ``compute_cycles`` is one cost for every chunk, or a sequence with one cost per chunk (index 0 is
    the episode's first, synchronous chunk; the last entry repeats). The compute is paid on the
    chunk's *first* ``act`` -- the queue-empty model call -- so the loop's control thread pays it for
    the first chunk and the prefetch worker pays it for every later one. ``sleep_precise`` keeps the
    cost within a fraction of a cycle.

    The action is a number that names its chunk and its index: ``values[chunk] + index_step * index``
    in every station dim. Without ``values`` the chunk base is ``chunk * steps``, so the default action
    is ``chunk * steps + index``; with ``values`` a test picks the bases the ensemble arithmetic uses,
    and ``index_step = 0`` makes each chunk's prediction constant, so a mean names its covering set.
    ``prepares`` counts the chunks, ``acts`` every ``act`` the loop asked for (the main thread or the
    worker), ``commands`` is each chunk's command (None for a chunk cancelled before its first act)
    and ``batches`` the per-chunk raw batches, in compute order.
    """

    def __init__(
        self,
        compute_cycles: float | Sequence[float] = 0.0,
        steps: int = STEPS,
        values: Sequence[float] | None = None,
        index_step: float = 1.0,
    ) -> None:
        self.scene = None
        self.std = np.full(STATION_DIMS, 0.3)
        self.plan8: np.ndarray | None = None
        self.acts = 0
        self.prepares = 0
        self.commands: list[np.ndarray | None] = []
        self.batches: list[dict] = []
        self._steps = steps
        self._costs = (
            tuple(float(cost) for cost in compute_cycles)
            if isinstance(compute_cycles, (list, tuple))
            else None
        )
        self._compute_seconds = 0.0 if self._costs is not None else float(compute_cycles) * PERIOD
        self._values = None if values is None else tuple(float(value) for value in values)
        self._index_step = float(index_step)
        self._step = 0

    def _cost(self, chunk: int) -> float:
        """The chunk's scripted compute, in seconds: its own entry, or the constant."""
        if self._costs is None:
            return self._compute_seconds
        return self._costs[min(chunk, len(self._costs) - 1)] * PERIOD

    def action_value(self, chunk: int, index: int) -> float:
        """The (station-wide) action number chunk ``chunk`` predicts at its index ``index``."""
        base = (
            float(chunk * self._steps)
            if self._values is None
            else self._values[min(chunk, len(self._values) - 1)]
        )
        return float(base + self._index_step * index)

    def prepare(self, raw_batch: dict) -> dict:
        self.batches.append(raw_batch)
        self.commands.append(None)  # the chunk's marker; act fills the last slot
        self._step = 0
        chunk = self.prepares
        self.prepares += 1
        return {"chunk": chunk, "raw": raw_batch}

    def act(self, batch: dict, command7: np.ndarray | None = None) -> np.ndarray:
        chunk = batch["chunk"]
        if self._step == 0 and (cost := self._cost(chunk)):
            sleep_precise(cost)
        if command7 is not None and self.commands[-1] is None:
            self.commands[-1] = np.array(command7, copy=True)
        action = np.full(STATION_DIMS, self.action_value(chunk, self._step))
        self.plan8 = action.copy()
        self._step += 1
        self.acts += 1
        return action

    def reset(self) -> None:
        self.plan8 = None


class Rows:
    """A fake ``statefiles.Recorder``: keeps every ``add`` the loop makes, in order."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def add(self, batch, **values) -> None:
        self.calls.append({"batch": batch, **values})

    @property
    def starts(self) -> list[int]:
        """The tick of every compute start: one row per computed chunk, in compute order."""
        return [row["tick"] for row in self.calls]


class Hook:
    """The loop's per-tick hook, keeping every argument tuple in control-step order."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def __call__(self, tick: int, action8, plan8, served7, q7) -> None:  # the TickHook signature
        self.calls.append((tick, action8, plan8, served7, q7))

    @property
    def executed(self) -> list[float]:
        """Every tick's executed action's first dim: the fake's actions are constant across dims."""
        return [float(call[1][0]) for call in self.calls]

    @property
    def plans(self) -> list[float]:
        return [float("nan") if call[2] is None else float(call[2][0]) for call in self.calls]

    @property
    def served(self) -> list[np.ndarray | None]:
        return [call[3] for call in self.calls]


def run_loop(
    *,
    compute_cycles: float | Sequence[float] = 0.0,
    ticks: int,
    n_action_steps: int = STEPS,
    ensemble_decay: float = 0.1,
    execution: str = "ensemble",
    values: Sequence[float] | None = None,
    index_step: float = 1.0,
    states: Rows | None = None,
    hook: TickHook | None = None,
) -> tuple[TimedStation, ComputeBundle]:
    """Drive the real loop for ``ticks`` steps over the timed station and the scripting bundle."""
    station = TimedStation()
    bundle = ComputeBundle(
        compute_cycles=compute_cycles,
        steps=n_action_steps,
        values=values,
        index_step=index_step,
    )
    loop = Loop(
        config=make_config(n_action_steps=n_action_steps, ensemble_decay=ensemble_decay, execution=execution),
        station=station,
        mode="steered",
        source=FakeSource(deflection=DEFLECTION),
        bundle=bundle,
        steering=SimpleNamespace(),
    )
    loop.run(prompt="pick the cube", max_steps=ticks, states=states, on_tick=hook)
    return station, bundle


def gaps(station: TimedStation) -> list[float]:
    """The station's per-step gaps: the loop's tick duration including the station's own wait."""
    return [later - earlier for earlier, later in zip(station.stamps, station.stamps[1:], strict=False)]
