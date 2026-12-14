"""The experiment mechanism: the block design, the records and resume."""


import numpy as np
import pytest

from cursor_sa import config
from cursor_sa.agents import ExpertAgent
from cursor_sa.policy import FlowPolicy
from cursor_sa.records import OUTCOMES, load_run
from cursor_sa.session import (Run, balanced_latin_square, block_order, block_permutation)
from lerobot.envs.cursor import TaskConfig, sample_layouts

PROTOCOL = dict(name="tiny", blocks={"trials": 3, "practice": 1, "order": "latin_square"},
                trial={"ready_s": 0.0, "feedback_s": 0.0}, expert={"lag": 0, "slow_radius": 0.15},
                display={"blind": True})


def _arms(**task):
    """Two arms on one task (the default one, or `task`'s overrides of it)."""
    return {"teleop": config.load_arm("base.yaml", {"mode": "teleop", **task}), "flow_control": config.load_arm("base.yaml", task)}


def test_block_order_is_balanced_by_participant_and_session(tmp_path):
    for n in (2, 3, 4, 5):
        rows = balanced_latin_square(n)
        for row in rows:
            assert sorted(row) == list(range(n))
        for pos in range(n):  # every arm in every position equally often
            assert sorted(row[pos] for row in rows) == sorted(list(range(n)) * (len(rows) // n))
    arms = ["a", "b", "c", "d"]
    assert len({tuple(block_order(arms, f"p{i}")) for i in range(1, 5)}) == 4
    assert block_order(arms, "sim") == block_order(arms, "p4") and block_order(arms, "p3", "listed") == arms  # wrap at 4
    assert block_order(arms, "p1", session=1) == block_order(arms, "p1")  # a first visit is what it always was
    orders = [block_order(arms, "p1", session=k) for k in range(1, 5)]
    for pos in range(4):  # over four visits every arm sits in every position once
        assert sorted(o[pos] for o in orders) == arms
    assert block_order(arms, "p2", session=1) == block_order(arms, "p1", session=2)
    assert block_order(arms, "p1", session=3, order="listed") == arms
    first, second = (Run(PROTOCOL, "p1", k, ExpertAgent(), "cpu", tmp_path, arms=_arms()).order for k in (1, 2))
    assert first == block_order(list(_arms()), "p1", session=1) and second != first


def test_headless_run_writes_records_and_resumes(tmp_path):
    run = Run(PROTOCOL, "sim", 1, ExpertAgent(), "cpu", tmp_path, arms=_arms())
    run.start()
    assert run.run() == 2 * (1 + 3)
    manifest, records = load_run(run.dir)
    assert manifest["block_order"] == run.order and set(manifest["checkpoints"]) == {"policies/flow_goaldrop"}
    assert len(records) == 8 and [r["practice"] for r in records[:4]] == [True, False, False, False]
    for r in records:
        assert r["outcome"] in OUTCOMES and r["agent"] == "expert" and r["frame_dt_ms"] is None
        assert len(r["path"]) == round(r["duration_s"] / 0.02) + 1 == len(r["raw_commands"]) + 1
        assert r["targets_range"] == [2, 8] and r["method"] in ("teleop", "flow_control") and r["obstacles"] == []
    by_block = {b: {r["layout_id"] for r in records if r["block"] == b and not r["practice"]} for b in (1, 2)}
    assert by_block[1] == by_block[2] == {0, 1, 2}  # the same layouts in every arm
    assert not np.array_equal(block_permutation(run.seed, 1, 40), block_permutation(run.seed, 2, 40))  # new order per block
    assert manifest["finished"] is not None

    # a second visit is refused without --resume; with it, only the missing trials are played
    with pytest.raises(FileExistsError):
        Run(PROTOCOL, "sim", 1, ExpertAgent(), "cpu", tmp_path, arms=_arms()).start()
    (run.dir / f"block2_{run.order[1]}.jsonl").unlink()
    again = Run(PROTOCOL, "sim", 1, ExpertAgent(), "cpu", tmp_path, resume=True, arms=_arms())
    again.start()
    assert again.run() == 4
    assert len(load_run(run.dir)[1]) == 8


class FakeRenderer:
    """Counts the real-time hooks; no window."""

    def __init__(self):
        self.calls = []

    def block_screen(self, info, agent):
        self.calls.append("block")

    def break_screen(self, info, agent):
        self.calls.append("break")

    def ready_phase(self, ctx):
        self.calls.append("ready")

    def frame(self, ctx):
        self.calls.append("frame")

    def feedback_phase(self, ctx):
        self.calls.append("feedback")


# ---------------------------------------------------------------- the controller's steering policy


@pytest.fixture
def layouts():
    return sample_layouts(np.random.default_rng(1), 3, (2, 4), TaskConfig())


def test_records_say_whether_the_straight_line_is_blocked():
    from cursor_sa.session import arm_task, readout_for, run_trials
    from lerobot.envs.cursor import straight_blocked

    clutter = {"kind": "clutter", "count": 12, "radius": 0.035, "within": 0.45}
    arm = config.load_arm("condition_goal_free.yaml", {"mode": "teleop", "obstacle": clutter, "time_limit_s": 0.5})
    layouts = sample_layouts(np.random.default_rng(0), 12, (4, 4), arm_task(arm))
    records = run_trials(arm, layouts, ExpertAgent(), readout_for(arm, np.random.default_rng(1), off=True), FlowPolicy(),
                         {}, "cpu")
    blocked = straight_blocked(layouts)
    assert [r["blocked"] for r in records] == blocked.tolist() and blocked.any() and not blocked.all()
