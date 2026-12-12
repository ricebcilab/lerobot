#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.util
from pathlib import Path

import pytest
import torch

from lerobot.policies.cursor_flow.configuration_cursor_flow import CursorFlowConfig
from lerobot.policies.cursor_flow.modeling_cursor_flow import CursorFlowPolicy, FlowPolicy
from lerobot.policies.cursor_flow.processor_cursor_flow import (
    make_cursor_flow_pre_post_processors,
)

CONVERTER = (
    Path(__file__).resolve().parents[3]
    / "examples"
    / "pi05"
    / "mars"
    / "cursor"
    / "tools"
    / "convert_checkpoints.py"
)


def _converter():
    spec = importlib.util.spec_from_file_location("convert_checkpoints", CONVERTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _small_policy(obstacle_tokens: bool, seed: int = 0) -> FlowPolicy:
    torch.manual_seed(seed)
    return FlowPolicy(
        d_model=32, layers=2, heads=2, d_ff=64, action_scale=0.0123, obstacle_tokens=obstacle_tokens
    ).eval()


def _obs(b: int = 3, n_targets: int = 4, n_obstacles: int = 2, seed: int = 1) -> dict:
    g = torch.Generator().manual_seed(seed)
    mask = torch.ones(b, n_targets, dtype=torch.bool)
    mask[0, -1] = False
    goal = torch.zeros(b, n_targets, dtype=torch.bool)
    goal[:, 0] = True
    obstacle_mask = torch.ones(b, n_obstacles, dtype=torch.bool)
    if b > 1:
        obstacle_mask[1] = False
    return {
        "pos": torch.rand(b, 2, generator=g),
        "hist": 0.01 * torch.randn(b, 4, 2, generator=g),
        "targets": torch.rand(b, n_targets, 2, generator=g),
        "mask": mask,
        "goal": goal,
        "obstacles": torch.rand(b, n_obstacles, 3, generator=g) * torch.tensor([1.0, 1.0, 0.1]),
        "obstacle_mask": obstacle_mask,
    }


def _save_old_policy(model: FlowPolicy, root: Path, name: str) -> Path:
    path = root / "policies" / name / "policy.pt"
    path.parent.mkdir(parents=True)
    torch.save({"config": model.config, "state_dict": model.state_dict(), "args": {"seed": 0}}, path)
    return path


@pytest.mark.parametrize("obstacle_tokens", [False, True])
def test_round_trip_is_exact(tmp_path, obstacle_tokens):
    model = _small_policy(obstacle_tokens)
    _save_old_policy(model, tmp_path, "p")
    _converter().convert_tree(tmp_path)
    out = tmp_path / "policies" / "p"
    assert (out / "config.json").is_file() and (out / "model.safetensors").is_file()
    assert not (out / "policy.pt").exists() and (out / "policy.pt.orig").is_file()
    assert (out / "policy_preprocessor.json").is_file() and (out / "policy_postprocessor.json").is_file()

    loaded = CursorFlowPolicy.from_pretrained(out, strict=True)
    assert isinstance(loaded.config, CursorFlowConfig) and loaded.config.obstacle_tokens is obstacle_tokens
    assert loaded.model.config == model.config
    assert loaded.config.action_scale == pytest.approx(0.0123)
    assert torch.equal(loaded.model.action_scale, model.action_scale)
    for obs in (_obs(), _obs(n_obstacles=0), {k: v for k, v in _obs().items() if "obstacle" not in k}):
        x, t = torch.randn(3, 16, 2), torch.rand(3)
        assert torch.equal(loaded.model(obs, x, t), model(obs, x, t))


def test_a_policy_with_scene_tokens_reads_the_scene_and_round_trips(tmp_path):
    """A policy built with scene tokens (the task module's: a picture's vision tokens through a fixed linear reduction,
    each placed at its patch's centre relative to the cursor) reads obs['scene'][source] in place of obstacle
    geometry: full-width tokens are reduced by its basis, reduced ones are taken as they are, a scene it lacks is an
    error, and saving and loading keeps the reduction."""
    torch.manual_seed(0)
    model = FlowPolicy(
        d_model=32,
        layers=2,
        heads=2,
        d_ff=64,
        action_scale=0.0123,
        scene_source="vlm_image",
        scene_dim=12,
        scene_rank=4,
        scene_tokens=16,
    ).eval()
    mean, basis = torch.randn(12), torch.randn(12, 4)
    model.set_reduction(mean, basis)
    full = torch.randn(3, 16, 12)
    obs = {**_obs(), "scene": {"vlm_image": full}}
    x, t = torch.randn(3, 16, 2), torch.rand(3)
    out = model(obs, x, t)
    reduced = ((full - mean) @ basis).to(torch.float16)
    assert torch.allclose(model({**obs, "scene": {"vlm_image": reduced}}, x, t), out, atol=1e-5)
    # the scene matters
    assert not torch.allclose(model({**obs, "scene": {"vlm_image": full.flip(0)}}, x, t), out)
    moved = {**obs, "obstacles": obs["obstacles"] + 0.3}  # obstacle geometry is not read
    assert torch.equal(model(moved, x, t), out)
    with pytest.raises(ValueError, match="scene"):
        model(_obs(), x, t)
    CursorFlowPolicy.wrapping(model).save_pretrained(tmp_path / "p")
    loaded = CursorFlowPolicy.from_pretrained(tmp_path / "p", strict=True)
    assert (loaded.config.scene_source, loaded.config.scene_rank, loaded.config.scene_tokens) == (
        "vlm_image",
        4,
        16,
    )
    assert torch.equal(loaded.model(obs, x, t), out) and loaded.model.config == model.config


PIPELINE_FILES = {
    "policy_preprocessor.json",
    "policy_postprocessor.json",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
}


def _contract_policy() -> CursorFlowPolicy:
    torch.manual_seed(0)
    return CursorFlowPolicy(
        CursorFlowConfig(d_model=32, layers=2, heads=2, d_ff=64, action_scale=0.0123)
    ).eval()


def test_the_postprocessor_restores_screen_units_exactly():
    policy = CursorFlowPolicy(CursorFlowConfig(d_model=32, layers=2, heads=2, d_ff=64, action_scale=0.0123))
    _, post = make_cursor_flow_pre_post_processors(policy.config)
    torch.manual_seed(0)
    chunk = policy.predict_action_chunk(_obs())
    torch.manual_seed(0)
    want = policy.model.sample(_obs(), steps=10)
    assert torch.equal(post(chunk), want)


def test_select_action_serves_n_action_steps_then_replans():
    policy = _contract_policy()
    obs = _obs()
    torch.manual_seed(1)
    chunk = policy.predict_action_chunk(obs)
    second = policy.predict_action_chunk(obs)  # the next draw: the replan's
    torch.manual_seed(1)
    served = [policy.select_action(obs) for _ in range(policy.config.n_action_steps + 1)]
    assert policy.config.n_action_steps == 8
    assert all(torch.equal(a, chunk[:, i]) for i, a in enumerate(served[:8]))
    assert torch.equal(served[8], second[:, 0])
    policy.reset()
    torch.manual_seed(1)
    assert torch.equal(policy.select_action(obs), chunk[:, 0])


def _files(root: Path) -> dict:
    return {p.relative_to(root): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _picture_only(prompts=("a", "b", "free")):
    torch.manual_seed(0)
    model = FlowPolicy(
        target_tokens=False,
        scene_source="vlm_image",
        scene_dim=8,
        scene_tokens=4,
        image_size=32,
        scene_geometry="relative",
        prompt_tokens=3,
        prompt_dim=6,
        prompts=list(prompts),
    ).eval()
    model.set_prompts(torch.randn(len(prompts), 3, 6).half(), torch.ones(len(prompts), 3, dtype=torch.bool))
    return model


def _obs4():
    g = torch.Generator().manual_seed(1)
    goal = torch.zeros(4, 4, dtype=torch.bool)
    goal[:2, 1] = True  # shown on target 1 in rows 0-1, hidden in rows 2-3
    return {
        "pos": torch.rand(4, 2, generator=g),
        "hist": 0.01 * torch.randn(4, 4, 2, generator=g),
        "targets": torch.rand(4, 4, 2, generator=g),
        "mask": torch.ones(4, 4, dtype=torch.bool),
        "goal": goal,
        "colors": torch.tensor([[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]]),
        "scene": {"vlm_image": torch.randn(4, 4, 8, generator=g)},
    }


def test_a_picture_only_policy_reads_the_prompt_not_the_targets():
    model, obs = _picture_only(), _obs4()
    assert model.prompt_rows(obs).tolist() == [
        1,
        0,
        2,
        2,
    ]  # target 1's colour where shown, the generic row else
    x, t = torch.randn(4, 16, 2), torch.rand(4)
    v = model(obs, x, t)
    moved = {**obs, "targets": torch.rand_like(obs["targets"])}
    assert torch.allclose(model(moved, x, t), v)  # target positions are not read
    recoloured = {**obs, "colors": obs["colors"].flip(-1)}
    out = model(recoloured, x, t)
    assert torch.allclose(out[2:], v[2:]) and not torch.allclose(
        out[:2], v[:2]
    )  # hidden rows ignore the colours
    with pytest.raises(ValueError, match="colors"):
        model.prompt_rows({k: v for k, v in obs.items() if k != "colors"})


def test_a_goal_readout_regresses_the_goal_on_shown_rows_only(tmp_path):
    """``goal_readout``: one more context token whose final state regresses the goal's offset from the cursor (in
    units of ``scene_scale``), a term ``loss`` adds on the rows where the goal is shown; saved and reloaded."""
    torch.manual_seed(0)
    model = FlowPolicy(
        target_tokens=False,
        scene_source="vlm_image",
        scene_dim=8,
        scene_tokens=4,
        image_size=32,
        scene_geometry="relative",
        prompt_tokens=3,
        prompt_dim=6,
        prompts=["a", "b", "free"],
        goal_readout=True,
    ).eval()
    model.set_prompts(torch.randn(3, 3, 6).half(), torch.ones(3, 3, dtype=torch.bool))
    obs = _obs4()  # the goal shown on target 1 in rows 0-1, hidden in rows 2-3
    x, t = torch.randn(4, 16, 2), torch.rand(4)
    v, g = model(obs, x, t, readout=True)
    assert torch.allclose(v, model(obs, x, t)) and g.shape == (4, 2)
    chunk = 0.01 * torch.randn(4, 16, 2)
    losses = {}
    hide = {**obs, "goal": torch.zeros_like(obs["goal"])}
    for name, o, w in (
        ("both", obs, 1.0),
        ("flow", obs, 0.0),
        ("hidden", hide, 1.0),
        ("hidden_flow", hide, 0.0),
    ):
        torch.manual_seed(1)
        losses[name] = model.loss(o, chunk, readout_weight=w)
    goal = (
        obs["targets"][:2, 1] - obs["pos"][:2]
    ) / model.scene_scale  # the goal's offset, as the patches are placed
    assert torch.isclose(
        losses["both"] - losses["flow"], torch.nn.functional.mse_loss(g[:2], goal), atol=1e-6
    )
    assert torch.isclose(losses["hidden"], losses["hidden_flow"])  # no shown row, no readout term
    policy = CursorFlowPolicy.wrapping(model)
    policy.save_pretrained(tmp_path / "r")
    loaded = CursorFlowPolicy.from_pretrained(tmp_path / "r", strict=True)
    assert loaded.config.goal_readout is True and torch.allclose(loaded.model(obs, x, t), v)
    assert "goal_readout" not in FlowPolicy().config  # a policy without one saves the config it always did
