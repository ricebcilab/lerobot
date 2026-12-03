"""The loop's async path: no boundary pause, the skip, the first chunk, the fallback, the row.

The real ``Loop`` over the timed station and the scripting bundle from ``prefetch_fakes``: one
station step per action, the worker computing the next chunk while the installed one executes, and
the recorder row at the prefetch start. Timing assertions compare a run with itself (mean/max gaps)
so the platform's sleep overshoot does not decide them.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from prefetch_fakes import DEFLECTION, PERIOD, STEPS, Rows, gaps, run_loop


@pytest.mark.parametrize("compute_cycles", [2.0, 5.0])
def test_the_async_stream_takes_one_cycle_per_tick_and_the_sync_one_pays_its_computes(compute_cycles):
    """The station gets one action per cycle with prefetch, and one pause per chunk without it.

    The station sleeps one period per step in both runs, so a tick's station gap is the period plus
    whatever the loop did between two steps: with a worker that is nothing, at a synchronous boundary
    it is the whole compute.
    """
    ticks = 4 * STEPS
    async_station, async_bundle = run_loop(prefetch=True, compute_cycles=compute_cycles, ticks=ticks)
    sync_station, sync_bundle = run_loop(prefetch=False, compute_cycles=compute_cycles, ticks=ticks)
    async_gaps, sync_gaps = gaps(async_station), gaps(sync_station)
    compute = compute_cycles * PERIOD

    assert len(async_station.actions) == len(sync_station.actions) == ticks  # one action per tick
    assert np.mean(async_gaps) < np.mean(sync_gaps)
    pause = np.mean(async_gaps) + compute / 2
    assert len([gap for gap in async_gaps if gap > pause]) <= 1  # not the three boundary pauses
    assert max(sync_gaps) > pause  # the synchronous boundary is exactly such a pause
    async_total = async_station.stamps[-1] - async_station.stamps[0]
    sync_total = sync_station.stamps[-1] - sync_station.stamps[0]
    assert sync_total - async_total > compute  # three boundaries' pauses are paid only by the sync run
    assert async_bundle.acts >= ticks  # the executed chunks cover every tick
    assert sync_bundle.acts == 4 * STEPS  # one full chunk per boundary, nothing prefetched


def test_the_first_chunk_is_synchronous_and_the_later_ones_are_not():
    """Tick 0 pays the whole compute (there is no previous chunk to run); later boundaries do not."""
    ticks = 4 * STEPS
    started = time.perf_counter()
    station, _ = run_loop(prefetch=True, compute_cycles=2.0, ticks=ticks)
    first_tick = station.stamps[0] - started
    later = gaps(station)

    assert first_tick > 1.5 * np.median(later)  # tick 0 blocks for the first chunk's compute
    assert max(later) < first_tick  # no later tick blocks as long as the first chunk did


def test_a_switch_executes_the_chunk_from_the_skip_index_not_from_zero():
    """The observation is taken before the switch, so its first cycles are dropped: from ``skip`` on.

    With an instant compute the schedule is ``d_est = ceil(0 / period) + 1 = 2`` cycles of slack, so
    every switch skips exactly two actions and the executed value names that index: it is
    ``chunk * L + 2``, never ``chunk * L``.
    """
    rows = Rows()
    station, _ = run_loop(prefetch=True, compute_cycles=0.0, ticks=3 * STEPS, states=rows)
    executed = [int(round(float(action[0]))) for action in station.actions]

    starts = [row["tick"] for row in rows.calls]  # one row per computed chunk: its observation tick
    switches = [t for t in range(1, len(executed)) if executed[t] // STEPS != executed[t - 1] // STEPS]
    assert switches == [STEPS, 2 * STEPS - 2, 3 * STEPS - 4]
    assert starts == [0, STEPS - 2, 2 * STEPS - 4, 3 * STEPS - 6]
    for chunk, switch in enumerate(switches, start=1):
        skip = switch - starts[chunk]
        assert skip == 2  # d_est = ceil(instant / period) + 1
        assert executed[switch] == chunk * STEPS + skip  # actions[skip], not actions[0]


def test_a_slower_compute_moves_the_skip_with_the_actual_elapsed_ticks():
    """The switch's index is ``switch_tick - chunk.tick``, not a constant: the schedule is dynamic."""
    rows = Rows()
    station, _ = run_loop(prefetch=True, compute_cycles=2.0, ticks=3 * STEPS, states=rows)
    executed = [int(round(float(action[0]))) for action in station.actions]

    starts = [row["tick"] for row in rows.calls]
    switches = [t for t in range(1, len(executed)) if executed[t] // STEPS != executed[t - 1] // STEPS]
    assert len(switches) >= 2
    for chunk, switch in enumerate(switches, start=1):
        skip = switch - starts[chunk]
        assert 2 <= skip < STEPS  # more than the instant case's one, less than the whole chunk
        assert executed[switch] == chunk * STEPS + skip


def test_an_overrunning_compute_warns_once_and_still_produces_actions(capsys):
    """A compute longer than the chunk cannot hide: the loop warns once and falls back, without hang."""
    short = 4
    station, bundle = run_loop(
        prefetch=True, compute_cycles=2.0 * short, ticks=3 * short, n_action_steps=short
    )

    out = capsys.readouterr().out
    assert out.count("prefetch cannot keep up") == 1
    assert len(station.actions) == 3 * short
    assert all(np.all(np.isfinite(action)) for action in station.actions)
    assert bundle.acts >= 3 * short


def test_the_recorder_row_lands_at_the_prefetch_start_with_the_new_chunks_command():
    """The row is the observation the new chunk saw, at the tick it was captured, not at the switch."""
    rows = Rows()
    station, bundle = run_loop(prefetch=True, compute_cycles=0.0, ticks=STEPS + 1, states=rows)

    assert len(rows.calls) == 2
    first, second = rows.calls
    assert first["tick"] == 0  # the episode's first chunk: the boundary and the capture are tick 0
    assert second["tick"] == STEPS - 2  # the prefetch start (two-cycle slack), before the switch
    assert second["batch"] is bundle.batches[1]  # the raw batch the worker prepared
    np.testing.assert_array_equal(second["deflection"], DEFLECTION)
    np.testing.assert_array_equal(second["served"], bundle.commands[1])  # the new chunk's command
    assert len(station.actions) == STEPS + 1
