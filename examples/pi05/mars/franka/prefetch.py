"""The chunk prefetcher: one worker thread computing the next chunk while the loop executes an ensemble.

The shared modes never compute on the control thread: ``Prefetcher`` moves a chunk's
``Bundle.prepare``/``Bundle.act`` to one daemon worker, and the loop keeps sending one action per
tick -- the exponential temporal ensemble of every chunk that still covers it. The loop hands over the
raw batch, the command and the observation's tick; the worker returns the finished chunk; the loop
takes it as soon as it sees ``pending and not running`` and starts the next compute from the tick it
is acting on now. There is no schedule and no estimate of the compute time: a chunk's age at install
is whatever the compute took. The bundle belongs to the worker from ``start`` to ``take`` (or
``close``); the main thread only reads the returned lists, so no call into the policy ever overlaps
another.

``Chunk.tick`` is the observation tick the chunk was computed from, so the loop can read the chunk's
prediction for tick ``t`` at index ``t - Chunk.tick`` and weight it by that age. ``Chunk.seconds`` is
the compute's wall time, kept as a diagnostic; nothing schedules from it.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from numpy.typing import NDArray

if TYPE_CHECKING:
    from policy import Bundle


@dataclass(frozen=True)
class Chunk:
    """One computed chunk: the actions, their plans, the command, the observation tick and the cost.

    ``tick`` is the loop tick of the observation the chunk was computed from (not the tick it becomes
    ready on); the loop reads index ``tick - Chunk.tick`` for the tick it is acting on and weights it
    by ``exp(-ensemble_decay * (tick - Chunk.tick))``. ``seconds`` is the compute's wall time, kept
    as a diagnostic (nothing schedules from it). ``plans`` mirrors the actions: each entry is
    ``Bundle.plan8`` after that action's ``act`` call, or None for a bundle with no base plan.
    """

    actions: tuple[NDArray, ...]
    plans: tuple[NDArray | None, ...]
    command7: NDArray | None
    tick: int
    seconds: float


class Prefetcher:
    """One daemon worker computing a chunk of ``steps`` actions, one owner at a time.

    ``start`` refuses a second start while a chunk is pending, so the bundle has exactly one user
    between ``start`` and ``take``/``close``. ``take`` joins the worker and returns the chunk; an
    exception the worker caught is re-raised here, on the control thread, with the worker already
    joined. ``close`` sets the cancel flag (checked between two ``act`` calls, so a cancelled compute
    stops before its next pop) and joins. There is one worker and one explicit join -- no pool, no
    callbacks, no shared mutable state beyond the three fields ``take`` consumes.
    """

    def __init__(self, bundle: Bundle, steps: int) -> None:
        if steps < 1:
            raise ValueError(f"steps: a chunk has at least one action, got {steps}")
        self._bundle = bundle
        self._steps = steps
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._chunk: Chunk | None = None
        self._error: BaseException | None = None

    @property
    def pending(self) -> bool:
        """True from ``start`` until ``take`` or ``close``: a chunk is being computed or is ready."""
        return self._thread is not None

    @property
    def running(self) -> bool:
        """True while the worker has not finished: the loop's poll reads it to take only a ready chunk."""
        return self._thread is not None and self._thread.is_alive()

    def start(self, raw_batch: dict, command7: NDArray | None, tick: int) -> None:
        """Hand the worker one observation's batch and the command in force for the chunk it computes."""
        if self._thread is not None:
            raise RuntimeError("a chunk is still pending: take() or close() it before starting another")
        self._cancel.clear()
        self._chunk = None
        self._error = None
        self._thread = threading.Thread(
            target=self._compute,
            args=(raw_batch, command7, tick),
            name="mars-franka-prefetch",
            daemon=True,
        )
        self._thread.start()

    def take(self) -> Chunk:
        """Join the worker and return its chunk: blocks while it computes, re-raises what it caught."""
        thread = self._thread
        if thread is None:
            raise RuntimeError("no chunk was started: call start() before take()")
        thread.join()
        chunk, error = self._chunk, self._error
        self._thread = self._chunk = self._error = None
        if error is not None:
            raise error
        if chunk is None:  # only a cancelled or closed worker gets here, and that worker is joined
            raise RuntimeError("the prefetch worker stopped without a chunk: it was cancelled")
        return chunk

    def close(self) -> None:
        """Cancel between two ``act`` calls and join: the main thread always ends the worker.

        A worker that raised is joined and its exception dropped here: ``close`` runs in a ``finally``
        and from the next episode's reset, where there is no control tick to report it on. A caller
        that wants the error calls ``take`` instead.
        """
        thread = self._thread
        if thread is None:
            return
        self._cancel.set()
        thread.join()
        self._thread = self._chunk = self._error = None

    def _compute(self, raw_batch: dict, command7: NDArray | None, tick: int) -> None:
        """The worker: ``prepare`` once, ``act`` ``steps`` times, unless the cancel flag is set first."""
        started = time.perf_counter()
        try:
            batch = self._bundle.prepare(raw_batch)
            actions: list[NDArray] = []
            plans: list[NDArray | None] = []
            for _ in range(self._steps):
                if self._cancel.is_set():
                    return
                actions.append(self._bundle.act(batch, command7))
                plans.append(self._bundle.plan8)
            self._chunk = Chunk(
                actions=tuple(actions),
                plans=tuple(plans),
                command7=command7,
                tick=tick,
                seconds=time.perf_counter() - started,
            )
        except BaseException as error:  # re-raised by take() on the control thread
            self._error = error
