"""The async-prefetch tests' fakes: a timed station, a scripting bundle and one real-loop driver.

No checkpoint, no torch and no c3po: the station blocks one control period per step (it is the
clock), the bundle spends a scripted number of periods on each chunk's compute (on the queue-empty
``act``, where pi0.5's inference lands), and the actions are distinct integers naming their chunk
and chunk step, so a test can read the skip index off the station's action list.
"""

from __future__ import annotations

import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from config import Config
from loop import Loop
from policy import STATION_DIMS
from source import FakeSource
from station import FakeStation

RATE = 100.0  # Hz: a 10 ms cycle, so a whole measurement is a few hundred milliseconds
PERIOD = 1.0 / RATE
STEPS = 15  # the async variant's chunk: L >= 2 d for FRS's d ~= 5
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


def make_config(*, prefetch: bool, n_action_steps: int = STEPS) -> Config:
    """The shipped config with only the two prefetch knobs changed."""
    config = Config()
    return replace(
        config,
        policy=replace(config.policy, prefetch=prefetch, n_action_steps=n_action_steps),
    )


class TimedStation(FakeStation):
    """A station whose ``step`` blocks one control period: c3po's clock, with entry timestamps."""

    def __init__(self, rate: float = RATE) -> None:
        super().__init__(observations(), rate)
        self.stamps: list[float] = []

    def step(self, action):
        self.stamps.append(time.perf_counter())
        time.sleep(PERIOD)
        return super().step(action)


def sleep_precise(seconds: float) -> None:
    """Sleep ``seconds`` on a monotonic deadline, spinning out the last millisecond.

    ``time.sleep`` overshoots by hundreds of microseconds here; a chunk measured a few percent long
    would change the loop's cycle estimate, so the last millisecond is spun. That keeps the compute
    the test scripts within a fraction of a cycle, which is what the ``L >= 2 d`` rule is about.
    """
    deadline = time.perf_counter() + seconds
    while (remaining := deadline - time.perf_counter()) > 0:
        if remaining > 0.002:
            time.sleep(remaining - 0.001)


class ComputeBundle:
    """A numpy-only bundle spending ``compute_cycles`` control periods on each chunk.

    The compute is paid on the chunk's *first* ``act`` -- the queue-empty model call -- so the
    synchronous path pauses once per boundary and the worker pays it off the control thread. The
    actions are distinct integers ``chunk * steps + step`` in every station dim, so an executed
    action names the chunk and the chunk step it came from. ``acts`` counts every ``act`` the loop
    asked for (the main thread or the prefetch worker), and ``commands``/``batches`` record the
    per-chunk inputs in call order.
    """

    def __init__(self, compute_cycles: float = 0.0, steps: int = STEPS) -> None:
        self.scene = None
        self.std = np.full(STATION_DIMS, 0.3)
        self.plan8: np.ndarray | None = None
        self.acts = 0
        self.chunks = 0
        self.commands: list[np.ndarray | None] = []
        self.batches: list[dict] = []
        self._steps = steps
        self._compute_seconds = compute_cycles * PERIOD
        self._step = 0

    def prepare(self, raw_batch: dict) -> dict:
        self.batches.append(raw_batch)
        self.commands.append(None)  # the chunk's marker; act fills the last slot
        self._step = 0
        chunk = self.chunks
        self.chunks += 1
        return {"chunk": chunk, "raw": raw_batch}

    def act(self, batch: dict, command7: np.ndarray | None = None) -> np.ndarray:
        if self._step == 0 and self._compute_seconds:
            sleep_precise(self._compute_seconds)
        chunk = batch["chunk"]
        if command7 is not None and self.commands[-1] is None:
            self.commands[-1] = np.array(command7, copy=True)
        action = np.full(STATION_DIMS, float(chunk * self._steps + self._step))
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


def run_loop(
    *,
    prefetch: bool,
    compute_cycles: float,
    ticks: int,
    n_action_steps: int = STEPS,
    states: Rows | None = None,
) -> tuple[TimedStation, ComputeBundle]:
    """Drive the real loop for ``ticks`` steps over the timed station and the scripting bundle."""
    station = TimedStation()
    bundle = ComputeBundle(compute_cycles=compute_cycles, steps=n_action_steps)
    loop = Loop(
        config=make_config(prefetch=prefetch, n_action_steps=n_action_steps),
        station=station,
        mode="steered",
        source=FakeSource(deflection=DEFLECTION),
        bundle=bundle,
        steering=SimpleNamespace(),
    )
    loop.run(prompt="pick the cube", max_steps=ticks, states=states)
    return station, bundle


def gaps(station: TimedStation) -> list[float]:
    """The station's per-step gaps: the loop's tick duration including the station's own wait."""
    return [later - earlier for earlier, later in zip(station.stamps, station.stamps[1:], strict=False)]
