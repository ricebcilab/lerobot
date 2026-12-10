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
    plan_route,
    sample_layouts,
    straight_blocked,
)

T2 = {"kind": "disc", "radius": 0.05, "along": 0.5, "offset": [0.008, 0.015]}
T3 = {"kind": "clutter", "count": 12, "radius": 0.035, "within": 0.45}
T4 = {
    "kind": "ring",
    "around": "target",
    "ring_radius": 0.10,
    "radius": 0.015,
    "gap": 0.12,
    "gap_angle": [15, 30],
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


def test_every_obstacle_task_is_passable_to_every_target_and_blocks_as_designed():
    for spec, always, n in (
        (T2, True, 20),
        (T4, True, 8),
        (T5, True, 20),
        (T3, False, 20),
    ):  # T4 is the slow one
        lay = sample_layouts(np.random.default_rng(1), n, 4, cfg(spec))
        blocked = []
        for t in range(4):  # every target as the goal in turn
            lay.goal[:] = t
            blocked.append(straight_blocked(lay))
            for b in range(len(lay)):
                discs, others = lay.real_obstacles(b), np.delete(lay.targets[b], t, 0)
                avoid = np.concatenate([others, np.full((3, 1), 0.05)], 1)
                assert any(
                    plan_route(lay.start[b], lay.targets[b, t], discs, c, avoid=avoid) is not None
                    for c in (0.05, 0.03, 0.015)
                )
        share = np.mean(blocked)
        assert share == 1.0 if always else 0.25 < share < 0.55, (spec, share)


def test_goal_free_refuses_what_needs_the_goal_and_colours_follow_the_layout():
    for bad in (
        {"kind": "ring", "around": "goal"},
        {"kind": "wall", "along": 0.5, "gap": 0.16},
        {"kind": "disc", "radius": 0.05, "along": 0.5, "decoy": "any"},
        {"kind": "ring", "around": "start", "gap_angle": [15, 30]},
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


def test_a_goal_free_arm_draws_coloured_layouts_and_its_tokens_are_keyed_by_colour():
    from cursor_sa import config
    from cursor_sa.dataset import layout_digests
    from cursor_sa.session import arm_task
    from run_sweep import scene_digest

    arm = config.load_arm("condition_goal_free.yaml")
    task = arm_task(arm)
    assert task.goal_free and task.palette == 6 and task.min_target_sep == 0.25
    lay = sample_layouts(np.random.default_rng(0), 4, tuple(arm["targets"]), task)
    recoloured = lay[:]
    recoloured.colors = lay.colors[:, ::-1].copy()
    assert scene_digest(lay, "vlm_image", 224) != scene_digest(recoloured, "vlm_image", 224)
    assert all(a != b for a, b in zip(layout_digests(lay, 224), layout_digests(recoloured, 224), strict=True))
    plain = sample_layouts(np.random.default_rng(0), 4, (4, 4), TaskConfig())
    assert scene_digest(plain, "vlm_image", 224) == PLAIN_DIGESTS[0]  # a layout without colours keeps its key
    assert layout_digests(plain, 224)[0] == PLAIN_DIGESTS[1]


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
            "--out",
            str(tmp_path / "out"),
            "--device",
            "cpu",
        ]
    )
    out = json.loads((tmp_path / "out" / "goal_given_tiny.json").read_text())
    assert out["trials"] == 8 and 0 <= out["hits"] <= 1 and out["policy"] == "tiny" and out["seed"] == 820


def test_one_speed_demonstrations_peak_near_full_deflection_and_a_push_moves_max_speed(tmp_path):
    from cursor_sa import config
    from cursor_sa.demos import make_demos
    from cursor_sa.policy import FlowPolicy
    from cursor_sa.session import arm_task
    from cursor_sa.steering import MAX_SPEED, SharedController

    task = arm_task(config.load_arm("condition_goal_free.yaml"))
    lay = sample_layouts(np.random.default_rng(0), 300, 4, task)
    actions, lengths = make_demos(np.random.default_rng(1), lay, task)
    peak = np.array(
        [np.linalg.norm(a[:n], axis=-1).max() / task.dt for a, n in zip(actions, lengths, strict=True)]
    )
    # the demonstrator records at the speed the cursor plays: the study's, half the old demonstrations' (about 1 screen/s)
    assert 0.39 < np.median(peak) < 0.6 and 0.65 * MAX_SPEED < np.median(peak) < 1.0 * MAX_SPEED
    ctl = SharedController(FlowPolicy(), lay[:1], "teleop")
    np.testing.assert_allclose(np.linalg.norm(ctl.act(np.array([[1.0, 0.0]]))), MAX_SPEED * task.dt)
    assert ctl.cycle == ctl.execute  # one control step plays one planned step
    for gone in ("speed_gain: 0.5", "gain_mode: time"):  # no second speed to set
        arm = tmp_path / "slow.yaml"
        arm.write_text(f"extends: {config.CONFIG_DIR / 'base.yaml'}\ncontrol:\n  {gone}\n")
        with pytest.raises(ValueError, match="unknown key"):
            config.load_arm(arm)


def test_coloured_targets_render_in_their_colours():
    from lerobot.envs.cursor import TARGET_COLORS, render_layouts

    plain = Layouts(
        np.array([[0.5, 0.5]]),
        np.array([[[0.2, 0.3], [0.8, 0.6]]]),
        np.ones((1, 2), bool),
        np.array([0]),
        np.array([[[0.5, 0.2, 0.05]]]),
        np.ones((1, 1), bool),
    )
    assert hashlib.sha256(render_layouts(plain, 224).tobytes()).hexdigest() == PLAIN_RENDER  # unchanged
    coloured = plain[:]
    coloured.colors = np.array([[0, 1]])
    picture = render_layouts(coloured, 224)[0]
    for (x, y), c in zip(coloured.targets[0], coloured.colors[0], strict=True):
        centre = picture[:, int(y * 224), int(x * 224)].astype(int)
        assert np.abs(centre - np.array(TARGET_COLORS[c][1])).max() <= 3


def test_shown_samples_name_the_goals_colour_and_hidden_ones_the_generic_prompt():
    import torch
    from cursor_sa.demos import DemoSampler, make_demos
    from cursor_sa.policy import FlowPolicy
    from cursor_sa.steering import hide_goal, observation

    from lerobot.envs.cursor import TARGET_COLORS
    from lerobot.policies.cursor_flow.modeling_cursor_flow import prompt_texts

    task = cfg(None)
    lay = sample_layouts(np.random.default_rng(4), 20, 4, task)
    actions, lengths = make_demos(np.random.default_rng(5), lay, task)
    policy = FlowPolicy(
        target_tokens=False,
        scene_source="vlm_image",
        scene_dim=8,
        scene_tokens=4,
        image_size=32,
        prompt_tokens=3,
        prompt_dim=6,
        prompts=prompt_texts([n for n, _ in TARGET_COLORS]),
    )
    torch.manual_seed(0)
    obs, _, i, _ = DemoSampler(lay, actions, lengths, 16, 4, "cpu").sample(
        512, goal_dropout=0.25, indexed=True
    )
    rows, shown = policy.prompt_rows(obs), obs["goal"].any(1)
    goal_colour = torch.as_tensor(lay.colors[np.arange(len(lay)), lay.goal])[i]
    assert torch.equal(rows[shown], goal_colour[shown]) and (rows[~shown] == 6).all()
    assert abs((~shown).float().mean().item() - 0.25) < 0.06
    seen = observation(lay, lay.start, np.zeros((20, 4, 2)), goal_given=True)
    assert torch.equal(policy.prompt_rows(seen), torch.as_tensor(lay.colors[np.arange(20), lay.goal]))
    assert (policy.prompt_rows(hide_goal(seen)) == 6).all()


def test_results_of_two_controllers_do_not_mix():
    from cursor_sa import config
    from cursor_sa.records import arm_fields
    from cursor_sa.steering import MAX_SPEED
    from run_sweep import check_controller

    assert (
        arm_fields(config.load_arm("base.yaml"))["max_speed"] == MAX_SPEED
    )  # every trial record says its controller
    check_controller({"max_speed": MAX_SPEED}, "here")
    for old in ({}, {"max_speed": 1.2}):  # a run from before the one-speed change, or another speed
        with pytest.raises(ValueError, match="controller"):
            check_controller(old, "--merge part")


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


def test_a_prefix_bases_scenes_are_encoded_behind_the_goals_colour_or_the_generic_prompt(
    tmp_path, monkeypatch
):
    """goal-given on a post-fusion base: its layouts' prefix tokens are made behind the prompt naming each goal's
    colour, cached under a digest that carries the prompts; a sweep's go behind its generic prompt."""
    import json

    import check_base
    from _view_stub import TokenStub
    from cursor_sa import config
    from cursor_sa.policy import CursorFlowPolicy, FlowPolicy
    from cursor_sa.session import arm_task
    from run_sweep import scene_digest

    from lerobot.envs.cursor import TARGET_COLORS
    from lerobot.policies.cursor_flow.modeling_cursor_flow import prompt_texts

    seen = []

    class Encoder(TokenStub):
        def prefix_tokens(self, images, batch=64, prompts=None):
            seen.append(list(prompts))
            return super().prefix_tokens(images, batch, prompts)

    monkeypatch.setattr(check_base, "policy_path", lambda name: tmp_path / name)
    monkeypatch.setattr(check_base, "SceneEncoder", Encoder)
    texts = prompt_texts([name for name, _ in TARGET_COLORS])
    model = FlowPolicy(
        d_model=16,
        layers=1,
        heads=2,
        d_ff=32,
        target_tokens=False,
        scene_source="vlm_prefix",
        scene_geometry="relative",
        prompts=texts,
    )
    CursorFlowPolicy.wrapping(model).save_pretrained(tmp_path / "prefix")
    check_base.main(
        [
            "goal-given",
            "--policy",
            "prefix",
            "--arm",
            "condition_goal_free.yaml",
            "--trials",
            "8",
            "--out",
            str(tmp_path / "out"),
            "--device",
            "cpu",
        ]
    )
    arm = config.load_arm("condition_goal_free.yaml", {"mode": "teleop"})
    lay = sample_layouts(
        np.random.default_rng(820), 8, tuple(arm["targets"]), arm_task(arm)
    )  # the tool's layouts
    assert seen == [[texts[lay.colors[b, lay.goal[b]]] for b in range(8)]]
    assert json.loads((tmp_path / "out" / "goal_given_prefix.json").read_text())["trials"] == 8
    (file,) = (tmp_path / "out" / "scene").glob("goal_given_vlm_prefix_224_*.npy")
    assert file.name.endswith(scene_digest(lay, "vlm_prefix", 224, prompts=seen[0]) + ".npy")
    assert scene_digest(lay, "vlm_prefix", 224) not in file.name
    # the arms play the goal hidden: a sweep's prefix scenes go behind such a base's generic prompt
    from run_sweep import scene_prompt

    from lerobot.policies.cursor_flow.modeling_cursor_flow import PROMPT_FREE

    assert (
        scene_prompt({"post": model, "old": FlowPolicy()}) == PROMPT_FREE
        and scene_prompt({"old": FlowPolicy()}) is None
    )
