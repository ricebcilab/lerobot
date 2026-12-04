"""The loop's real-time chunking: one action per tick, the ensemble, the worker, the fallback.

The real ``Loop`` over the timed station and the scripting bundle from ``prefetch_fakes``. With a
zero-cycle compute every take lands on the next tick, so the chunk schedule is exact -- chunk 0 is
installed at tick 0 (the synchronous first chunk) and chunk ``c >= 1`` (started at tick ``c``) at tick
``c + 1`` -- and the weighted mean is an exact number a reader can recompute from the fake's formula
(``values[chunk] + index``). That one-tick install latency is the chunked policy's: at tick ``t`` the
covering chunks are 0..``t - 1``, never the chunk started at ``t``. Timing assertions compare a run
with itself, so the platform's sleep overshoot does not decide them.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from prefetch_fakes import DEFLECTION, PERIOD, STEPS, Hook, Rows, gaps, run_loop

VALUES = [0.0, 6.0, 12.0, 18.0, 24.0]
"""Chunk ``c``'s index-0 action; its index-``k`` action is ``VALUES[c] + k`` (the fake's formula)."""

DECAY = 0.1


# ---------------------------------------------------------------- one action per tick


@pytest.mark.parametrize("compute_cycles", [0.0, 2.0, 5.0])
def test_the_loop_sends_exactly_one_action_per_tick_and_pays_no_compute_between_two(compute_cycles):
    """The station gets one action per cycle whichever the compute costs: the worker pays it.

    The station sleeps one period per step, so a tick's station gap is the period plus whatever the
    loop did between two steps. A compute of two or five periods would show up as such a gap if it ran
    on the control thread; none does.
    """
    ticks = 4 * STEPS
    station, bundle = run_loop(compute_cycles=compute_cycles, ticks=ticks)

    assert station.ticks == ticks and len(station.actions) == ticks  # one action per control tick
    assert all(np.all(np.isfinite(action)) for action in station.actions)
    durations = np.array(gaps(station))
    assert durations.mean() < 3 * PERIOD  # a tick is the station's period, not a compute
    if compute_cycles:
        # A compute on the control thread would add a gap of this size at every chunk boundary
        # (about one tick in two here); one OS hiccup must not decide the test.
        compute = compute_cycles * PERIOD
        assert int((durations >= compute).sum()) <= 2
    assert bundle.prepares > 0


def test_the_first_chunk_is_synchronous_and_the_worker_is_busy_from_tick_one():
    """Tick 0 pays the whole first compute (there is nothing else to execute); from tick 1 one worker
    is kept busy, and a chunk is only ever installed by a take.

    A two-cycle compute therefore cannot start a chunk one tick after the previous start: the row's
    tick is the observation tick of a compute that began after the previous chunk was taken.
    """
    rows = Rows()
    started = time.perf_counter()
    station, _ = run_loop(compute_cycles=2.0, ticks=4 * STEPS, states=rows)

    first_tick = station.stamps[0] - started
    assert first_tick > 1.5 * np.median(gaps(station))  # tick 0 blocks for the first chunk's compute
    assert rows.starts[0] == 0  # the synchronous first chunk, at the observation it was computed from
    assert rows.starts[1] == 1  # the worker's first compute: busy from tick 1 on
    gaps_between_starts = [b - a for a, b in zip(rows.starts, rows.starts[1:], strict=False)]
    assert all(gap >= 2 for gap in gaps_between_starts[1:])  # a take, then the next compute starts


def test_a_take_immediately_starts_the_next_compute():
    """An instant compute forces the starts onto consecutive ticks, which only a start-on-take does.

    A start at every tick can happen only if each take (the chunk installed that tick) is followed by
    the next compute in the same tick; a start deferred to the following tick would leave holes.
    """
    rows = Rows()
    station, bundle = run_loop(compute_cycles=0.0, ticks=6, states=rows)

    assert rows.starts == [0, 1, 2, 3, 4, 5]
    assert bundle.prepares == 6 and station.ticks == 6


# ---------------------------------------------------------------- the ensemble


def test_decay_zero_is_the_uniform_mean_of_every_covering_chunk():
    """``ensemble_decay = 0`` is the plain mean over the chunks that still cover the tick.

    With an instant compute the installed chunks at tick ``t`` are 0..``t - 1`` (tick 0's is the
    synchronous chunk alone); chunk ``c`` predicts ``VALUES[c] + (t - c)`` for it, so the means are
    exactly 0, 1, 9/2, 8 and 23/2.
    """
    hook = Hook()
    run_loop(compute_cycles=0.0, ensemble_decay=0.0, ticks=5, values=VALUES, hook=hook)

    assert [call[0] for call in hook.calls] == [0, 1, 2, 3, 4]  # every tick executed
    np.testing.assert_array_equal(hook.executed, [0.0, 1.0, 4.5, 8.0, 11.5])
    assert hook.executed[3] == (3.0 + 8.0 + 13.0) / 3  # the same number, written out


def test_the_weights_are_exp_minus_decay_times_the_age_and_are_normalised():
    """The decayed mean, as an exact number: at tick 2 the terms are chunk 0's age-2 prediction (2) and
    chunk 1's age-1 prediction (7), weighted ``e^-0.2`` and ``e^-0.1`` and divided by their sum.

    ``(e^-0.2 * 2 + e^-0.1 * 7) / (e^-0.2 + e^-0.1) = 4.624895937394699``; at tick 3 the age-3, age-2
    and age-1 predictions are 3, 8 and 13, and the mean is ``8.332778978775991``; at tick 4 the four
    predictions 4, 9, 14, 19 give ``12.123235910519478``. An un-normalised sum would be e^-0.2 * 2 +
    e^-0.1 * 7 = 7.97..., not 4.62..., so the division is part of the asserted number.
    """
    hook = Hook()
    run_loop(compute_cycles=0.0, ensemble_decay=DECAY, ticks=5, values=VALUES, hook=hook)

    expected = [0.0, 1.0, 4.624895937394699, 8.332778978775991, 12.123235910519478]
    for got, want in zip(hook.executed, expected, strict=True):
        assert got == pytest.approx(want, abs=1e-12)


def test_the_newest_covering_chunk_supplies_the_plan_and_the_served_command():
    """The executed action is the ensemble, the reported plan and command are one chunk's.

    At tick 3, chunk 2 (started at tick 2) is the newest installed chunk and predicts 13 for it, while
    the ensemble is 8: the plan is 13, not the ensemble and not the older chunks' predictions (3 and
    8). The served command is the one that chunk was computed with, which is the row at its start.
    """
    rows, hook = Rows(), Hook()
    run_loop(
        compute_cycles=0.0,
        ensemble_decay=0.0,
        ticks=4,
        values=VALUES,
        states=rows,
        hook=hook,
    )

    tick = 3
    assert rows.starts[:3] == [0, 1, 2]  # one row per computed chunk, in compute order
    assert hook.executed[tick] == 8.0  # the mean of 3, 8 and 13
    assert hook.plans[tick] == 13.0  # chunk 2's own prediction for that tick
    assert hook.served[tick] is not None
    np.testing.assert_array_equal(hook.served[tick], rows.calls[2]["served"])


def test_a_chunk_stops_contributing_when_its_age_reaches_the_chunk_length():
    """A chunk of ``L`` actions is dropped once ``tick - chunk.tick == L``.

    The chunks' predictions are constant per chunk here (``index_step = 0``), so the mean names the
    covering set exactly: with ``L = 4`` and an instant compute, tick 3's mean is over chunks 0, 1 and
    2 (0, 10, 20 -> 10) while tick 4's is over 1, 2 and 3 only (10, 20, 30 -> 20). A chunk 0 still in
    the list would make tick 4's mean 15.
    """
    values = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]
    rows = Rows()
    station, _ = run_loop(
        compute_cycles=0.0,
        ensemble_decay=0.0,
        ticks=8,
        n_action_steps=4,
        values=values,
        index_step=0.0,
        states=rows,
    )

    executed = [float(action[0]) for action in station.actions]
    assert rows.starts == [0, 1, 2, 3, 4, 5, 6, 7]
    assert executed == [0.0, 0.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0]


# ---------------------------------------------------------------- the coverage fallback


def test_a_compute_that_overruns_the_whole_chunk_holds_the_last_action_and_warns_once(capsys):
    """No covering chunk: the station still gets an action -- the last executed one -- and one warning.

    The first chunk (``L = 4``) covers ticks 0..3; the worker's next compute is scripted at ten cycles,
    so it cannot be taken before tick 11 and ticks 4..7 have nothing to average. The held plan is the
    one the held action was reported with.
    """
    hook = Hook()
    station, _ = run_loop(
        compute_cycles=[0.0, 10.0],
        ticks=8,
        n_action_steps=4,
        ensemble_decay=0.0,
        hook=hook,
    )

    out = capsys.readouterr().out
    assert out.count("no chunk covers") == 1  # once per episode, not once per held tick
    assert [float(action[0]) for action in station.actions] == [0.0, 1.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0]
    assert hook.executed[4:] == [3.0] * 4  # the last executed action, re-sent
    assert hook.plans[4:] == [3.0] * 4  # ... with the plan it was reported with
    assert all(np.all(np.isfinite(action)) for action in station.actions)


# ---------------------------------------------------------------- the recorder rows and the counts


def test_every_compute_records_its_own_start_observation_and_command():
    """The recorder row is written at each compute's start, for the observation it is computed from.

    An instant compute starts one chunk per tick (tick 0's is synchronous, tick 1's is the worker's
    first, and every later take starts the next), so the rows are ticks 0, 1, 2, ... and each row's
    served command is the one that chunk's ``act`` later received.
    """
    rows = Rows()
    _, bundle = run_loop(compute_cycles=0.0, ticks=3, states=rows)

    assert rows.starts == [0, 1, 2]
    for chunk, row in enumerate(rows.calls):
        np.testing.assert_array_equal(row["deflection"], DEFLECTION)
        np.testing.assert_array_equal(row["served"], bundle.commands[chunk])
        assert row["batch"]["task"] == "pick the cube"  # the un-preprocessed batch, before prepare


def test_the_counts_are_one_prepare_and_a_full_chunk_of_acts_per_compute():
    """One ``prepare`` and ``L`` ``act`` calls per compute, at whatever cadence the compute allows.

    An instant compute is one chunk per tick; a two-cycle compute is one chunk every second tick, so
    the counts follow the recorded starts rather than a fixed schedule.
    """
    instant = Rows()
    _, instant_bundle = run_loop(compute_cycles=0.0, ticks=6, states=instant)
    assert instant_bundle.prepares == len(instant.starts) == 6
    assert instant_bundle.acts == 6 * STEPS  # the tail chunk finished during the last station step

    rows = Rows()
    _, bundle = run_loop(compute_cycles=2.0, ticks=4 * STEPS, states=rows)
    assert bundle.prepares == len(rows.starts)  # every recorded start is one prepare
    # every completed chunk is a full chunk of acts; the run closes a compute still in flight
    assert (bundle.prepares - 1) * STEPS <= bundle.acts <= bundle.prepares * STEPS
