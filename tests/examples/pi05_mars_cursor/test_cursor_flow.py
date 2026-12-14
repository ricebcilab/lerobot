"""The cursor task: its demonstrations, teleop, the cursor's inertia and curl field, and the configs. The steering
methods themselves are the library's (tests/policies/steering)."""

import numpy as np
import pytest
import torch

from cursor_sa import config
from cursor_sa.agents import ExpertAgent
from cursor_sa.demos import make_demos, replay
from lerobot.envs.cursor import CursorEnv, TaskConfig, sample_layouts
from cursor_sa.policy import FlowPolicy
from cursor_sa.steering import (MAX_SPEED, SharedController)


CFG = TaskConfig()


def test_demos_select_goal_and_end_at_rest_on_it():
    rng = np.random.default_rng(1)
    layouts = sample_layouts(rng, 300, (1, 8), CFG)
    actions, lengths = make_demos(rng, layouts, CFG)
    env = replay(actions, layouts, CFG)
    assert env.success.all()
    np.testing.assert_array_equal(env.steps, lengths)
    end = layouts.start + actions.sum(1)
    np.testing.assert_allclose(end, layouts.goal_pos, atol=1e-9)
    speed = np.linalg.norm(actions, axis=-1)
    assert speed.max() < 0.1  # no teleporting: < 5 screens/s
    assert actions.shape[1] >= lengths.max()


def _obs(B=3, N=5, hist=4):
    g = torch.Generator().manual_seed(0)
    goal = torch.zeros(B, N, dtype=torch.bool)
    goal[torch.arange(B), torch.randint(N, (B,), generator=g)] = True
    return dict(pos=torch.rand(B, 2, generator=g), hist=0.01 * torch.randn(B, hist, 2, generator=g),
                targets=torch.rand(B, N, 2, generator=g), mask=torch.ones(B, N, dtype=torch.bool),
                goal=goal)


def test_teleop_moves_by_the_command_and_a_noiseless_user_always_hits():
    rng = np.random.default_rng(4)
    layouts = sample_layouts(rng, 100, (1, 8), CFG)
    env, ctl, user = CursorEnv(layouts, CFG), SharedController(FlowPolicy(), layouts, "teleop"), ExpertAgent()
    np.testing.assert_allclose(ctl.act(np.array([[1.0, 0.0]])), [[MAX_SPEED * CFG.dt, 0.0]])
    user.reset(len(layouts))
    while not env.done.all():
        raw, served, reference = user.step(env.pos, layouts, ctl)
        np.testing.assert_array_equal(raw, served)  # no readout: served as meant
        assert reference is None
        prev = env.pos.copy()
        env.step(ctl.act(served))
        ctl.record(env.pos - prev)
    assert env.success.all()


def test_shipped_configs_load_and_overrides_win():
    arms = {p.name: config.load_arm(p) for p in config.CONFIG_DIR.glob("*.yaml")
            if not p.name.startswith(("study", "grid", "check_", "goal_free_"))}  # the others: the study, sweeps, task lists
    # the default arm, the sweeps' two bases and the goal-free grid's base
    assert {"base.yaml", "condition_study.yaml", "condition_grid.yaml", "condition_goal_free.yaml"} == set(arms)
    study = arms["condition_study.yaml"]  # the short study's task alone: its sweep sets the user and the noise
    assert (study["targets"], study["reach"], study["corruption"], study["input_noise"]) == ([4, 4], [0.35, 0.5], None, 0.0)
    cfg = config.load_arm("base.yaml", {"mode": "frs", "input_noise": 0.3, "corruption": {"scale": [1.0, 0.5]},
                                        "reversal_adapter": {"translation": "corruption"}})  # MARS with F = M
    assert cfg["input_noise"] == 0.3 and cfg["mode"] == "frs" and cfg["method"] == "mars"
    np.testing.assert_allclose(cfg["adapter_matrix"], cfg["corruption_matrix"])
    assert study["corruption_matrix"] is None
    assert config.load_arm("base.yaml", {"mode": "teleop"})["method"] == "teleop" and config.load_arm("base.yaml", {"mode": "frs"})["method"] == "frs"
    base_fc = config.load_arm("base.yaml")
    assert (base_fc["mode"], base_fc["tau"], base_fc["ic_gain"], base_fc["lambda"]) == ("flow_control", 8, 2.0, 1)
    assert config.load_arm("base.yaml", {"mode": "shared_flow_control"})["mode"] == "flow_control"
    assert config.load_arm("base.yaml", {"tau": 16})["tau"] == 16
    for bad in ({"tau": 17}, {"lambda": 11}, {"ic_gain": 0.0}):
        with pytest.raises(ValueError, match="control"):
            config.load_arm("base.yaml", bad)


def test_config_files_fill_defaults_and_reject_unknown_keys(tmp_path):
    protocol = config.load_protocol("study.yaml", task="T1", user="U1")
    assert list(protocol["cells"]["methods"]) == ["teleop", "flow_control", "frs", "mars"] and "task_order" not in protocol["cells"]
    assert protocol["blocks"]["trials"] == 40 and protocol["display"] == {"blind": True, "cues": False}
    cells = ("cells: {methods: {teleop: {mode: teleop}}, grid: {users: {U1: {corruption: null}}, tasks: {T1: {obstacle: null}}, "
             "noises: [0.5]}, settings: {}}\n")
    (tmp_path / "p.yaml").write_text(cells + "blocks: {trial: 3}\n")
    with pytest.raises(ValueError, match="unknown keys in blocks"):
        config.load_protocol(tmp_path / "p.yaml")
    (tmp_path / "q.yaml").write_text(cells)
    plain = config.load_protocol(tmp_path / "q.yaml")
    assert (plain["study"], protocol["study"]) == ("q", "study")  # results/cursor_<study>/<participant>/, by default the name
    (tmp_path / "deep.yaml").write_text(cells + "study: a/b\n")
    with pytest.raises(ValueError, match="study"):
        config.load_protocol(tmp_path / "deep.yaml")
    assert plain["blocks"]["practice"] == 5 and plain["display"] == {"blind": True, "cues": True}  # by default the window draws the command
    (tmp_path / "short.yaml").write_text("cells: {sweep: grid, user: U1, settings: {}}\n")  # a sweep named, not given
    with pytest.raises(ValueError, match="cells takes"):
        config.load_protocol(tmp_path / "short.yaml")
    (tmp_path / "file.yaml").write_text(cells.replace("settings: {}", "settings: tuned.yaml"))
    with pytest.raises(ValueError, match="cells.settings maps"):
        config.load_protocol(tmp_path / "file.yaml")
    (tmp_path / "bad.yaml").write_text("extends: %s\ncontrol:\n  tua: 3\n" % (config.CONFIG_DIR / "base.yaml"))
    with pytest.raises(ValueError, match="unknown key control.tua"):
        config.load_arm(tmp_path / "bad.yaml")


def test_cursor_inertia_and_curl_field():
    layouts = sample_layouts(np.random.default_rng(6), 1, 1, CFG)
    command = np.array([[0.01, 0.0]])  # 0.5 screens/s to the right
    for curl, angle in [(0.0, 0.0), (10.0, -45.0)]:
        cfg = TaskConfig(velocity_tau=0.1, curl=curl, max_steps=10_000)
        env = CursorEnv(layouts, cfg)
        for _ in range(100):  # 2 s, many time constants
            env.step(command)
        v = env.vel[0]
        np.testing.assert_allclose(np.degrees(np.arctan2(v[1], v[0])), angle, atol=1e-6)  # clockwise turn
        np.testing.assert_allclose(np.linalg.norm(v), 0.5 / np.sqrt(1 + (0.1 * curl) ** 2), rtol=1e-6)
    with pytest.raises(ValueError):
        CursorEnv(layouts, TaskConfig(curl=5.0))
