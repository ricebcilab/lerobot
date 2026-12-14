"""The goal-free cursor task: layouts drawn without the goal (every rule over every target, the goal drawn last), one
obstacle per target or about the start, target colours, and the arms, pictures, prompts and observations built on them
(docs/superpowers/specs/2026-12-08-cursor-goal-free-redo-design.md)."""

import hashlib
import inspect

import numpy as np
import pytest

from lerobot.envs.cursor import (
    Layouts,
    TaskConfig,
    goal_free_layout,
    move_layouts,
    obstacle_spec,
    sample_layouts,
    segment_distance,
)

T2 = {"kind": "disc", "radius": 0.05, "along": 0.5, "offset": [0.008, 0.015]}
T3 = {"kind": "clutter", "count": 12, "radius": 0.035, "within": 0.45}
T4 = {
    "kind": "ring",
    "around": "target",
    "ring_radius": 0.10,
    "radius": 0.015,
    "gap": 0.12,
    "gap_away_from_start": [150, 165],
}
T5 = {"kind": "ring", "around": "start"}
# the code before the goal-free path: an old layout's hash, and a plain layout's scene-cache and store keys
OLD_PATH = "c953745eba986f1a8777a20d19d184a3d95e520f6f39f371e2ae1a732909ad38"
PLAIN_DIGESTS = ("0927bc76f05d", "5a5ceed82af885e2")
PLAIN_RENDER = (
    "7b36ee75eeab1ec2a2bf804bc83edbcbdd171c3b2e441cfe6cd0938b6b26e9f8"  # a plain two-target picture
)


def cfg(obstacle):
    return TaskConfig(
        goal_free=True,
        palette=6,
        min_target_sep=0.25,
        min_reach=0.3,
        max_reach=0.55,
        obstacle=obstacle_spec(obstacle, goal_free=True),
    )


def test_the_goal_is_drawn_after_a_layout_that_never_saw_it():
    assert "goal" not in inspect.signature(goal_free_layout).parameters
    for spec in (
        None,
        T2,
    ):  # the goal is drawn after every layout whatever the obstacles; two specs keep it fast
        lay = sample_layouts(np.random.default_rng(0), 600, 4, cfg(spec))
        d = np.linalg.norm(lay.targets - lay.start[:, None], axis=-1)
        assert ((d >= 0.3) & (d <= 0.55)).all()  # every target in the band
        for rank in (d.argmin(1), d.argmax(1)):  # nearest, farthest: no better than chance
            assert abs(np.mean(rank == lay.goal) - 0.25) < 0.05


def test_goal_free_refuses_what_needs_the_goal_and_colours_follow_the_layout():
    for bad in (
        {"kind": "ring", "around": "goal"},
        {"kind": "wall", "along": 0.5, "gap": 0.16},
        {"kind": "disc", "radius": 0.05, "along": 0.5, "decoy": "any"},
        {"kind": "ring", "around": "start", "gap_away_from_goal": [150, 165]},  # its gap's direction is drawn
    ):
        with pytest.raises(ValueError):
            obstacle_spec(bad, goal_free=True)
    with pytest.raises(ValueError):
        obstacle_spec(T3)  # clutter needs goal_free
    lay = sample_layouts(np.random.default_rng(2), 50, 4, cfg(T2))
    assert all(len(set(row)) == 4 and row.min() >= 0 and row.max() < 6 for row in lay.colors)
    moved = move_layouts(lay, np.full(50, 0.3), np.zeros((50, 2)), np.zeros(50, bool))
    for other in (moved, lay[3:7], lay.tile(2), Layouts.concat([lay, lay[:5]])):
        assert other.colors is not None and other.colors.shape == other.mask.shape
    old = sample_layouts(np.random.default_rng(3), 20, (2, 8), TaskConfig())
    assert old.colors is None  # the old path is untouched, to the bit
    digest = hashlib.sha256(
        b"".join(np.ascontiguousarray(a).tobytes() for a in (old.start, old.targets, old.goal))
    )
    assert digest.hexdigest() == OLD_PATH


def test_clutter_keeps_its_start_clearance_free():
    lay = sample_layouts(np.random.default_rng(4), 100, 4, cfg({**T3, "start_clearance": 0.12}))
    edge = np.linalg.norm(lay.obstacles[..., :2] - lay.start[:, None], axis=-1) - lay.obstacles[..., 2]
    assert (edge[lay.obstacle_mask] >= 0.12).all()
    assert (lay.obstacle_mask.sum(1) == 12).all()  # every disc still placed


def test_a_half_ring_round_the_start_stands_between_it_and_every_target():
    half = {"kind": "ring", "around": "start", "arc": 180}
    with pytest.raises(ValueError, match="not both"):
        obstacle_spec({**half, "gap": 0.2}, goal_free=True)  # its arc or its gap
    with pytest.raises(ValueError, match="below 360"):
        obstacle_spec({**half, "arc": 360}, goal_free=True)
    with pytest.raises(ValueError, match="need a goal-free task"):
        obstacle_spec(half)
    lay = sample_layouts(np.random.default_rng(5), 40, 4, cfg(half))
    for start, targets, discs in zip(lay.start, lay.targets, lay.obstacles, strict=True):
        rel = discs[:, :2] - start
        assert np.allclose(np.linalg.norm(rel, axis=1), 0.14) and np.allclose(discs[:, 2], 0.02)
        angles = np.sort(np.arctan2(rel[:, 1], rel[:, 0]))
        steps = np.diff(np.concatenate([angles, angles[:1] + 2 * np.pi]))
        assert np.isclose(np.degrees(steps.max()), 180)  # the discs span half the circle, the rest open
        for target in targets:  # no target's straight line leaves through the open half
            assert (segment_distance(start, target, discs[:, :2]) < discs[:, 2]).any()


def test_a_ring_round_the_start_turns_its_gap_away_from_the_targets():
    turned = {"kind": "ring", "around": "start", "arc": 180, "gap_away_from_targets": [60, 90]}
    with pytest.raises(ValueError, match="only a goal-free ring round the start"):
        obstacle_spec({**T4, "gap_away_from_targets": 90}, goal_free=True)
    lay = sample_layouts(np.random.default_rng(6), 40, 4, cfg(turned))
    for start, targets, discs in zip(lay.start, lay.targets, lay.obstacles, strict=True):
        reach = targets - start
        toward = (reach / np.linalg.norm(reach, axis=1, keepdims=True)).sum(0)  # the targets' mean direction
        gap = start - discs[:, :2].mean(0)  # the open half faces away from the middle of the discs
        turn = np.degrees(np.arccos(gap @ toward / np.linalg.norm(gap) / np.linalg.norm(toward)))
        assert 60 - 1e-6 <= turn <= 90 + 1e-6


def test_check_base_scores_a_policy_alone_with_the_goal_shown(tmp_path, monkeypatch):
    import json

    import check_base
    from cursor_sa.policy import CursorFlowPolicy, FlowPolicy

    monkeypatch.setattr(check_base, "policy_path", lambda name: tmp_path / name)
    CursorFlowPolicy.wrapping(FlowPolicy(d_model=16, layers=1, heads=2, d_ff=32)).save_pretrained(
        tmp_path / "tiny"
    )
    check_base.main(
        [
            "goal-given",
            "--policy",
            "tiny",
            "--arm",
            "condition_goal_free.yaml",
            "--trials",
            "8",
            "--min-target-sep",  # a task's own spacing (T4's rings need the room)
            "0.35",
            "--out",
            str(tmp_path / "out"),
            "--device",
            "cpu",
        ]
    )
    out = json.loads((tmp_path / "out" / "goal_given_tiny.json").read_text())
    assert out["trials"] == 8 and 0 <= out["hits"] <= 1 and out["policy"] == "tiny" and out["seed"] == 820
    assert out["min_target_sep"] == 0.35


def test_a_post_fusion_sampler_flags_the_goal_exactly_where_its_scene_named_it():
    """Post fusion fixes each demonstration's prompt at encoding: the goal flag (which the goal readout's loss reads)
    sits on the demonstrations encoded behind their goal's colour and nowhere else, and no further dropout applies."""
    import torch
    from cursor_sa.demos import DemoSampler, make_demos

    task = cfg(None)
    lay = sample_layouts(np.random.default_rng(4), 20, 4, task)
    actions, lengths = make_demos(np.random.default_rng(5), lay, task)
    shown = np.random.default_rng(6).random(20) >= 0.25
    sampler = DemoSampler(lay, actions, lengths, 16, 4, "cpu", shown=shown)
    torch.manual_seed(0)
    obs, _, i, _ = sampler.sample(512, indexed=True)
    assert torch.equal(obs["goal"].any(1), torch.as_tensor(shown)[i])
    with pytest.raises(ValueError, match="fixed"):
        sampler.sample(8, goal_dropout=0.25)


def test_the_proposed_time_limits_cover_the_demonstrations(tmp_path):
    import json

    import check_base

    (tmp_path / "tasks.yaml").write_text("T1: null\n")
    check_base.main(
        [
            "times",
            "--tasks",
            str(tmp_path / "tasks.yaml"),
            "--trials",
            "16",
            "--out",
            str(tmp_path),
            "--device",
            "cpu",
        ]
    )
    row = json.loads((tmp_path / "times.json").read_text())["tasks"]["T1"]
    assert (
        0 < row["demo_p50_s"] <= row["demo_p99_s"]
        and 0 < row["demo_success"] <= 1
        and 0 < row["hit_share"] <= 1
    )
    assert row["proposed_limit_s"] >= 1.5 * max(
        row["p99_s"], row["demo_p99_s"]
    )  # what the policies imitate fits


def test_drawn_layouts_are_demonstrable_to_every_target():
    from cursor_sa import config
    from cursor_sa.demos import draw_layouts, make_demos
    from cursor_sa.session import arm_task

    task = arm_task(config.load_arm("condition_goal_free.yaml", {"obstacle": T3, "time_limit_s": 4.0}))
    layouts = draw_layouts(np.random.default_rng(0), 12, (4, 4), task)  # the rule redraws trial 7 of these
    for b in range(len(layouts)):
        each = Layouts.concat([layouts[[b]]] * 4)
        each.goal = np.arange(4)
        _, lengths = make_demos(np.random.default_rng(1), each, task, allow_failed=True)
        assert (lengths > 0).all(), b


def test_a_draw_spread_over_processes_is_the_draw_one_process_makes():
    """Every trial's layout comes from its own stream: drawn in worker processes, the layouts are byte for byte the ones
    one process draws (the validity rule's refusals included), and the caller's stream goes on as it would have."""
    from cursor_sa import config
    from cursor_sa.demos import draw_layouts
    from cursor_sa.session import arm_task

    task = arm_task(config.load_arm("condition_goal_free.yaml", {"obstacle": T3, "time_limit_s": 4.0}))
    one, many = np.random.default_rng(0), np.random.default_rng(0)
    a = draw_layouts(one, 12, (4, 4), task)  # the rule redraws trial 7 of these
    b = draw_layouts(many, 12, (4, 4), task, workers=3)
    for name in ("start", "targets", "mask", "goal", "obstacles", "obstacle_mask", "colors"):
        assert getattr(a, name).tobytes() == getattr(b, name).tobytes(), name
    assert one.bit_generator.seed_seq.n_children_spawned == many.bit_generator.seed_seq.n_children_spawned
    assert one.integers(2**62) == many.integers(2**62)


def test_two_writers_of_one_draw_file_at_once_both_finish(tmp_path, monkeypatch):
    """Sweep shards that all miss the draw cache write its file at once: each writes its own temporary file, so both
    finish whichever renames last, and the file reads back whole."""
    import os

    from cursor_sa.demos import load_draws, save_draws

    layouts = sample_layouts(np.random.default_rng(0), 2, (2, 2), cfg(T2))
    file, actions, lengths = tmp_path / "draw.npz", np.zeros(0), np.zeros(0, dtype=np.int64)
    replace, raced = os.replace, []

    # another shard writes and renames the file between this writer's write and its rename
    def racing(src, dst):
        if not raced:
            raced.append(src)
            save_draws(file, layouts, actions, lengths)
        replace(src, dst)

    monkeypatch.setattr(os, "replace", racing)
    save_draws(file, layouts, actions, lengths)
    assert raced and load_draws(file)[0].targets.tobytes() == layouts.targets.tobytes()
