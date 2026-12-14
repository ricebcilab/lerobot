"""The sweeps (run_sweep.py): chunk references, the shipped sweep files, the scene cache, and the draws a task's cells
share."""

import json
import re

import numpy as np
import pytest
import torch

from cursor_sa import config
import lerobot.envs.cursor
from lerobot.envs.cursor import TaskConfig, sample_layouts
from cursor_sa.policy import FlowPolicy
from cursor_sa.steering import steered_chunk
import run_sweep
from run_sweep import (attach_scene, cell_groups, load_sweep, main as sweep_main, method_arm, settings_for, with_setting)

def _obs(B=3, N=5, hist=4):
    g = torch.Generator().manual_seed(0)
    goal = torch.zeros(B, N, dtype=torch.bool)
    goal[torch.arange(B), torch.randint(N, (B,), generator=g)] = True
    return dict(pos=torch.rand(B, 2, generator=g), hist=0.01 * torch.randn(B, hist, 2, generator=g),
                targets=torch.rand(B, N, 2, generator=g), mask=torch.ones(B, N, dtype=torch.bool), goal=goal)


@pytest.mark.parametrize("mode", ["flow_control", "frs"])
def test_constant_reference_equals_the_command(mode):
    torch.manual_seed(0)
    model, obs = FlowPolicy().eval(), _obs()
    command = torch.tensor([[0.8, 0.0], [0.0, -0.5], [0.3, 0.3]])
    torch.manual_seed(1)
    plain = steered_chunk(model, obs, command, mode)
    torch.manual_seed(1)
    ref = command[:, None].expand(-1, model.horizon, -1)
    torch.testing.assert_close(steered_chunk(model, obs, command, mode, reference=ref), plain)
    torch.manual_seed(1)
    other = ref.clone()
    other[:, 2:] *= -1  # a reference that is not constant steers differently (from step 2: inside flow_control's tau)
    assert not torch.allclose(steered_chunk(model, obs, command, mode, reference=other), plain)


def test_every_shipped_sweep_resolves_every_method():
    for path in (config.CONFIG_DIR / "grid.yaml", config.CONFIG_DIR / "grid_demo_time.yaml"):  # the shipped sweeps
        sweep = load_sweep(path)
        assert sweep.get("focus") is None or sweep["focus"] in sweep["methods"], path.name
        assert all(m in sweep["methods"] for m in sweep.get("against") or []), path.name
        for level, axes in cell_groups(sweep):
            for m in sweep["methods"]:
                arm = method_arm(sweep, m, level, axes)
                assert arm["mode"] in ("teleop", "policy", "flow_control", "frs"), (path.name, m)
                if arm["mode"] in ("flow_control", "frs"):
                    assert settings_for(sweep, arm["mode"], m), (path.name, m)  # every mode a sweep plays has its knobs
    grid = load_sweep("grid.yaml")  # its knobs and checkpoints: test_grid.py's test_the_grid_matches_the_design
    arm = method_arm(grid, "mars", "U4xT4")
    assert arm["reversal_adapter"] == {"user": "goal_free/user_curl5_tau02_n100_s0",
                                       "task": "goal_free/task_ring_target_n300_s0_with_rot60"}
    ft = method_arm(load_sweep("grid.yaml", 1), "ft_mars_user", "U2xT3")  # on the obstacle tasks fine-tuned, per seed
    assert (ft["model"], ft["reversal_adapter"]["user"]) == (
        "goal_free/ft_clutter_n300_s1", "goal_free/user_gain025x_n100_s1_on_ft_clutter_n300")
    arm = method_arm(grid, "ft_frs", "U1xT1")
    assert with_setting(arm, {"n_reverse_steps": 10, "pinned_steps": 4})["n_reverse_steps"] is None
    assert with_setting(arm, {"n_reverse_steps": 6, "pinned_steps": 4})["pinned_steps"] == 4
    assert with_setting(arm, 10)["n_reverse_steps"] is None  # a bare number: an older run's depth


def test_the_cells_of_one_task_share_their_draws(tmp_path, monkeypatch):
    """Cells that differ only in the user's readout play one task: the sweep draws its tuning and test layouts once."""
    drawn, draw = [], run_sweep.draw_layouts
    monkeypatch.setattr(run_sweep, "draw_layouts", lambda rng, n, *a: drawn.append(n) or draw(rng, n, *a))
    (tmp_path / "two.yaml").write_text(
        "name: two\nmethods:\n  teleop: {mode: teleop, time_limit_s: 1}\n  frs: {mode: frs, time_limit_s: 1}\n"
        "tune: {frs: {pinned_steps: [16]}}\ngrid: {family: gain, levels: [0.25, 0.5], noises: [1.0]}\n")
    argv = ["--sweep", str(tmp_path / "two.yaml"), "--tune-trials", "2", "--test-trials", "3", "--cpu",
            "--results", str(tmp_path), "--draw-cache", str(tmp_path / "draws")]
    sweep_main(argv + ["--out", "two"])
    test = json.loads((tmp_path / "cursor_sim" / "sweeps" / "two" / "test.json").read_text())["test"]
    assert set(test) == {"0.25|1.0", "0.5|1.0"} and drawn == [2, 3]
    sweep_main(argv + ["--out", "again"])  # another run (another process: a sweep split into parts) reads them back
    again = json.loads((tmp_path / "cursor_sim" / "sweeps" / "again" / "test.json").read_text())["test"]
    assert drawn == [2, 3] and again == test


def _lay(seed=0, n=3):
    return sample_layouts(np.random.default_rng(seed), n, 4, TaskConfig(min_reach=0.3, max_reach=0.5))


def _files(folder):
    return sorted(p.name for p in folder.iterdir())


def test_scene_cache_is_keyed_by_cell_split_source_size_and_the_digest(tmp_path, monkeypatch):
    lay, calls = _lay(), []
    attach_scene(lay, {"cnn": 64}, tmp_path, "U1xT2|1.0_test", encoder_factory=lambda: calls.append(1))
    assert lay.scene["cnn"].shape == (3, 3, 64, 64) and calls == []
    (name,) = _files(tmp_path)
    assert re.fullmatch(r"U1xT2\|1\.0_test_cnn_64_[0-9a-f]{12}\.npy", name)  # no temporary file is left behind
    real = run_sweep.render_scene_array
    monkeypatch.setattr(run_sweep, "render_scene_array", lambda *a, **k: pytest.fail("recomputed"))
    again = _lay()
    attach_scene(again, {"cnn": 64}, tmp_path, "U1xT2|1.0_test", encoder_factory=None)  # a hit recomputes nothing
    assert np.array_equal(again.scene["cnn"], lay.scene["cnn"]) and _files(tmp_path) == [name]
    goal = _lay()
    goal.goal = (goal.goal + 1) % 3  # the goal is not in the digest (nor is the module seed: it is not an input)
    attach_scene(goal, {"cnn": 64}, tmp_path, "U1xT2|1.0_test", encoder_factory=None)
    monkeypatch.setattr(run_sweep, "render_scene_array", real)
    obstructed = _lay()
    obstructed.obstacles = np.tile([0.5, 0.5, 0.08], (3, 1, 1))  # the same targets, an obstacle
    obstructed.obstacle_mask = np.ones((3, 1), dtype=bool)
    for changed, size in ((_lay(seed=1), 64), (_lay(), 32), (obstructed, 64)):  # another draw, size, render
        attach_scene(changed, {"cnn": size}, tmp_path, "U1xT2|1.0_test", encoder_factory=None)
    assert len(_files(tmp_path)) == 4
    monkeypatch.setitem(lerobot.envs.cursor.RENDER_PALETTE, "obstacle", (1, 2, 3))  # the dict render_layouts draws with
    attach_scene(_lay(), {"cnn": 64}, tmp_path, "U1xT2|1.0_test", encoder_factory=None)
    assert len(_files(tmp_path)) == 5


def test_a_vlm_source_makes_the_encoder_once_and_matches_the_trainer(tmp_path, monkeypatch):
    from lerobot.teleoperators.readout import corruption_spec
    from train import train_adapter

    made, calls = [], []

    class Stub:
        def image_tokens(self, images):
            calls.append(len(images))
            flat = np.asarray(images).reshape(len(images), -1).astype(np.float32)
            return (flat[:, :1, None] + flat[:, 1:2, None] * np.arange(256)[None, :, None] * np.ones((1, 1, 2048))).astype(np.float16)

    encoders = []

    def factory():  # as main's: one encoder for the whole run
        if not encoders:
            made.append(1)
            encoders.append(Stub())
        return encoders[0]

    scenes = {}
    for key, seed in (("a_tune", 0), ("a_test", 1)):
        lay = _lay(seed)
        attach_scene(lay, {"vlm_image": 56}, tmp_path, key, factory)
        scenes[key] = lay.scene["vlm_image"]
    assert made == [1] and calls == [3, 3]
    assert len(list(tmp_path.glob("a_tune_vlm_image_56_*.npy"))) == 1
    assert scenes["a_tune"].dtype == np.float16 and scenes["a_tune"].shape == (3, 256, 2048)
    attach_scene(_lay(0), {"vlm_image": 56}, tmp_path, "a_tune", lambda: pytest.fail("encoder made on a hit"))
    for vlm in ("a/one", "a/two", "a/one"):  # the digest of a vlm source depends on the encoder's path, a cnn's does not
        attach_scene(_lay(), {"vlm_image": 56}, tmp_path / "paths", "k", factory, vlm=vlm)
        attach_scene(_lay(), {"cnn": 64}, tmp_path / "paths", "k", None, vlm=vlm)
    assert len(_files(tmp_path / "paths")) == 3

    # the trainer's attach (expert_splits -> render_scene_array) and attach_scene give one array for the same layouts and stub
    seen = []
    real = train_adapter.render_scene_array
    monkeypatch.setattr(train_adapter, "render_scene_array",
                        lambda lay, *a: (seen.append((lay, real(lay, *a))), seen[-1][1])[1])
    args = train_adapter.parse_args(["--name", "x", "--corruption", "{rotation_deg: 60}", "--n-demos", "6", "--val-demos", "4",
                                     "--token-source", "vlm_image", "--render-size", "56"])
    train_adapter.expert_splits(args, None, FlowPolicy().eval(), "cpu", np.random.default_rng(0), *corruption_spec(args.corruption),
                                encoder=Stub())
    assert len(seen) == 2
    for lay, trained in seen:
        attach_scene(lay, {"vlm_image": 56}, tmp_path / "trainer", "t", lambda: Stub())
        assert np.array_equal(lay.scene["vlm_image"], trained)
