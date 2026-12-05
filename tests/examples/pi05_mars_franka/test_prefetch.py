"""The chunk prefetcher's own contract, and the chunking knobs the config carries.

No loop, no station and no torch here: a counting bundle stands in for the policy, and the tests
check that ``start``/``take`` hand back the worker's chunk, that a worker exception reaches the
control thread through ``take``, that ``close`` cancels between two ``act`` calls and joins, and
that the config parses ``ensemble_decay`` and ships the checkpoint's 15-action chunk.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest
from config import Config, load_config
from prefetch import Prefetcher


class _UnitBundle:
    """A worker bundle with no station: counts its ``act`` calls and can fail or sleep."""

    def __init__(self, sleep: float = 0.0, error: Exception | None = None) -> None:
        self.plan8: np.ndarray | None = None
        self.sleep = sleep
        self.error = error
        self.calls = 0
        self._lock = threading.Lock()

    def prepare(self, raw_batch: dict) -> dict:
        return raw_batch

    def act(self, batch: dict, command7: np.ndarray | None = None) -> np.ndarray:
        with self._lock:
            self.calls += 1
            call = self.calls
        if self.error is not None:
            raise self.error
        if self.sleep:
            time.sleep(self.sleep)
        self.plan8 = np.array([float(call)])
        return np.array([float(call)])


def test_the_prefetcher_takes_the_chunk_the_worker_computed():
    """``start`` hands the worker the observation's tick; ``take`` joins and returns actions/plans."""
    bundle = _UnitBundle()
    prefetcher = Prefetcher(bundle, steps=3)
    command = np.arange(7, dtype=np.float64)

    prefetcher.start({"task": "pick"}, command, tick=7)
    chunk = prefetcher.take()

    assert len(chunk.actions) == 3 and len(chunk.plans) == 3
    assert chunk.tick == 7 and chunk.seconds > 0
    assert chunk.command7 is command
    np.testing.assert_array_equal(chunk.actions[1], [2.0])
    np.testing.assert_array_equal(chunk.plans[2], [3.0])
    assert not prefetcher.pending and not prefetcher.running
    prefetcher.close()  # idempotent: the worker is already gone


def test_a_worker_exception_is_raised_by_take_on_the_main_thread():
    """No deadlock and no traceback in a daemon thread: ``take`` joins and re-raises what was caught."""
    prefetcher = Prefetcher(_UnitBundle(error=ValueError("boom")), steps=2)
    prefetcher.start({"task": "pick"}, None, tick=0)

    with pytest.raises(ValueError, match="boom"):
        prefetcher.take()

    assert not prefetcher.pending
    prefetcher.close()


def test_close_cancels_between_actions_and_joins():
    """A cancelled compute stops before its next pop, so the join is bounded by one ``act``."""
    bundle = _UnitBundle(sleep=0.02)
    prefetcher = Prefetcher(bundle, steps=1000)
    prefetcher.start({"task": "pick"}, None, tick=0)
    deadline = time.monotonic() + 2.0
    while bundle.calls < 1 and time.monotonic() < deadline:
        time.sleep(0.001)

    started = time.monotonic()
    prefetcher.close()

    assert time.monotonic() - started < 1.0
    assert not prefetcher.pending and not prefetcher.running
    assert 1 <= bundle.calls < 10  # stopped between two acts, not after 1000


def test_ensemble_decay_is_a_finite_non_negative_number_defaulting_to_a_tenth(tmp_path):
    """The ensemble's decay is a number, not a flag: a fraction is the point, and a negative one would
    weight old chunks above the newest."""
    path = tmp_path / "franka.toml"
    path.write_text("[policy]\nensemble_decay = 0.25\n", encoding="utf-8")
    assert load_config(path).policy.ensemble_decay == 0.25
    assert Config().policy.ensemble_decay == 0.1
    path.write_text("[policy]\nensemble_decay = 0.0\n", encoding="utf-8")
    assert load_config(path).policy.ensemble_decay == 0.0  # the uniform mean is a real setting
    for bad in ("-0.1", '"fast"', "true"):
        path.write_text(f"[policy]\nensemble_decay = {bad}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="ensemble_decay"):
            load_config(path)


def test_the_shipped_config_is_the_m3_receding_horizon_and_the_variant_is_the_ensemble():
    """The default executes 8 of the checkpoint's 15 actions from index 0; the opt-in variant is the
    same study config with the 15-action temporal ensemble it replaces."""
    example = Path(__file__).resolve().parents[3] / "examples" / "pi05" / "mars" / "franka"
    shipped = load_config(example / "configs" / "franka.toml")
    ensemble = load_config(example / "configs" / "franka-ensemble.toml")

    assert (shipped.policy.execution, shipped.policy.n_action_steps) == ("receding", 8)
    assert shipped.steering.pinned_steps == 8
    assert shipped.policy.ensemble_decay == 0.1
    assert all(mode.pinned_steps == 8 for mode in shipped.modes.values())  # inherited [steering]
    assert (ensemble.policy.execution, ensemble.policy.n_action_steps) == ("ensemble", 15)
    assert ensemble.steering.pinned_steps == 15
    assert all(mode.pinned_steps == 15 for mode in ensemble.modes.values())
    # everything but the executor keys is the shipped config
    assert (ensemble.station, ensemble.cameras) == (shipped.station, shipped.cameras)
    assert (ensemble.command, ensemble.readout) == (shipped.command, shipped.readout)
    assert (ensemble.study, sorted(ensemble.modes)) == (shipped.study, sorted(shipped.modes))
    assert not (example / "configs" / "franka-async.toml").exists()
