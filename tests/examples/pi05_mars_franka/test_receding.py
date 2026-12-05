"""The receding-horizon executor: each chunk runs from index 0, and the next compute starts ``d_est`` early.

The real ``Loop`` over the timed station and the scripting bundle from ``prefetch_fakes``. A compute
that takes a few microseconds still rounds up to one cycle, so ``d_est = ceil(seconds / period) + 1 =
2``: a chunk installed at tick ``t`` executes ticks ``t .. t + L - 1`` and its next compute starts at
``t + L - 2``, two ticks before exhaustion. The fake's action names its chunk and index
(``chunk * L + index``), so the executed sequence shows whether each chunk really restarted at index 0.
"""

from __future__ import annotations

from prefetch_fakes import Hook, Rows, run_loop

STEPS = 8  # the shipped receding horizon: 8 of the checkpoint's 15 actions


def test_each_chunk_is_executed_from_index_zero_for_n_action_steps():
    """A chunk's own steps 0..7 are what reaches the station, in order, then the next chunk's 0..7."""
    hook = Hook()
    run_loop(execution="receding", compute_cycles=0.0, ticks=3 * STEPS, n_action_steps=STEPS, hook=hook)

    assert hook.executed == [float(index) for index in range(3 * STEPS)]
    assert hook.plans == hook.executed  # the chunk's own plan for that index, not an ensemble mean


def test_the_next_compute_starts_d_est_cycles_before_exhaustion():
    """A microseconds-long compute is one cycle, so d_est = 1 + 1 = 2: chunk 0 runs ticks 0-7, its next
    compute starts at tick 6, chunk 1 runs 8-15, its next starts at 14; ... The recorder row is the
    compute start. (start = install + L - d_est; exhaustion is install + L.)"""
    rows = Rows()
    run_loop(execution="receding", compute_cycles=0.0, ticks=3 * STEPS, n_action_steps=STEPS, states=rows)

    assert rows.starts == [0, 6, 14, 22]


def test_a_compute_that_is_not_ready_at_exhaustion_joins_and_warns_once(capsys):
    """Chunk 0 is microseconds (one cycle, so d_est 2, its compute starts at tick 6); chunk 1 costs
    five cycles, so tick 8 exhausts chunk 0 and joins it (the tick pauses) and the episode says so
    once. The following chunk fits its window again."""
    hook = Hook()
    station, _ = run_loop(
        execution="receding",
        compute_cycles=[0.0, 5.0],
        ticks=3 * STEPS,
        n_action_steps=STEPS,
        hook=hook,
    )

    out = capsys.readouterr().out
    assert out.count("was not ready at tick") == 1
    assert "tick 8" in out  # chunk 0's exhaustion
    assert station.ticks == 3 * STEPS  # one station action per tick, the pause included
    assert hook.executed == [float(index) for index in range(3 * STEPS)]
