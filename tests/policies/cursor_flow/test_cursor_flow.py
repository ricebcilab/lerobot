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
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from lerobot.envs.cursor import TaskConfig, obstacle_spec, render_layouts, sample_layouts
from lerobot.policies.cursor_flow.configuration_cursor_flow import CursorFlowConfig
from lerobot.policies.cursor_flow.modeling_cursor_flow import CursorFlowPolicy, FlowPolicy
from lerobot.policies.cursor_flow.processor_cursor_flow import (
    OBS_LAYOUTS,
    CursorSceneRenderProcessorStep,
    make_cursor_flow_pre_post_processors,
)
from lerobot.policies.factory import get_policy_class, make_policy_config, make_pre_post_processors
from lerobot.policies.steering import (
    AdapterModules,
    Flow,
    LearnedTaskModule,
    LearnedUserModule,
    SteeringConfig,
    SteeringPolicy,
)
from lerobot.policies.steering.processor_steering import OBS_SCENE_DIGEST, OBS_SCENE_IMAGES
from lerobot.types import TransitionKey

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


def test_relative_scene_geometry_gives_each_patch_the_task_modules_features_and_round_trips(tmp_path):
    """scene_geometry="relative" places each patch as the task module with relative token geometry does: its
    centre's offset from the cursor, its half width and the offset's length, all in units of scene_scale; saving and
    loading keeps it. A policy without it keeps the config it always had."""
    torch.manual_seed(0)
    model = FlowPolicy(
        d_model=32,
        layers=1,
        heads=2,
        d_ff=64,
        scene_source="vlm_image",
        scene_dim=12,
        scene_rank=4,
        scene_tokens=16,
        scene_geometry="relative",
        scene_scale=0.2,
    ).eval()
    module = LearnedTaskModule(
        horizon=16,
        token_source="vlm_image",
        scene_dim=12,
        scene_tokens=16,
        image_size=224,
        token_geometry="relative",
        scale=0.2,
        scene_rank=4,
    )
    seen = {}
    model.scene_geom_in.register_forward_hook(lambda m, inputs, out: seen.update(policy=inputs[0]))
    module.token_in.register_forward_hook(lambda m, inputs, out: seen.update(module=inputs[0]))
    obs = {**_obs(), "scene": {"vlm_image": torch.randn(3, 16, 4).half()}}
    x, t = torch.randn(3, 16, 2), torch.rand(3)
    out = model(obs, x, t)
    module.tokens(obs, 3)
    assert torch.allclose(seen["policy"], seen["module"], atol=1e-6)
    CursorFlowPolicy.wrapping(model).save_pretrained(tmp_path / "p")
    loaded = CursorFlowPolicy.from_pretrained(tmp_path / "p", strict=True)
    assert (loaded.config.scene_geometry, loaded.config.scene_scale) == ("relative", 0.2)
    assert torch.equal(loaded.model(obs, x, t), out) and loaded.model.config == model.config
    assert "scene_geometry" not in FlowPolicy(scene_source="vlm_image", scene_rank=4).config
    with pytest.raises(ValueError, match="scene_geometry"):
        FlowPolicy(scene_source="vlm_image", scene_geometry="absolute")


PIPELINE_FILES = {
    "policy_preprocessor.json",
    "policy_postprocessor.json",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
}


def test_a_converted_folder_without_pipelines_gets_them(tmp_path):
    """A policy folder converted before the pipelines gets them on a re-run and nothing else changes; a further run
    changes nothing; a steering policy then loads the base by path with its action statistics."""
    model = _small_policy(False)
    _save_old_policy(model, tmp_path, "p")
    converter = _converter()
    converter.convert_tree(tmp_path)
    out = tmp_path / "policies" / "p"
    assert {f.name for f in out.iterdir()} == {
        "config.json",
        "model.safetensors",
        "policy.pt.orig",
        *PIPELINE_FILES,
    }
    for name in PIPELINE_FILES:
        (out / name).unlink()  # a folder converted before them
    before = {f: (f.read_bytes(), f.stat().st_mtime_ns) for f in out.iterdir()}
    assert converter.convert_tree(tmp_path) == {"policies": 1, "adapters": 0, "tasks": 0, "skipped": 0}
    assert {f.name for f in out.iterdir()} == {f.name for f in before} | PIPELINE_FILES
    assert {f: (f.read_bytes(), f.stat().st_mtime_ns) for f in before} == before
    stamps = {f: f.stat().st_mtime_ns for f in out.iterdir()}
    assert converter.convert_tree(tmp_path)["policies"] == 0
    assert {f: f.stat().st_mtime_ns for f in out.iterdir()} == stamps
    steering = SteeringPolicy(SteeringConfig(base_policy_path=str(out), device="cpu"))
    _ = steering.core  # FRS: the folder's action statistics
    chunk = torch.randn(3, 16, 2)
    assert torch.equal(steering._postprocessor(chunk), chunk * model.action_scale)


def test_predict_action_chunk_is_the_plain_policy_chunk():
    """The plain policy chunk, normalized: noise drawn first, then the core's 10-step Euler flow in the t = 0 noise
    convention (``FlowPolicy.sample_chunk``, the loop the steering wrappers drive; its steps share the context's keys
    and values, the full forward's velocity up to float rounding); the postprocessor scales it to screen units."""
    model = _small_policy(True)
    policy = CursorFlowPolicy(CursorFlowConfig(**model.config, action_scale=0.0123, device="cpu"))
    policy.model.load_state_dict(model.state_dict())
    _, post = make_cursor_flow_pre_post_processors(policy.config)
    obs = _obs()
    torch.manual_seed(7)
    noise = torch.randn(3, model.horizon, 2)
    expected = Flow(lambda x, t: model(obs, x, t), batch_time=True).integrate(noise, 0.0, 0.1, 10)
    torch.manual_seed(7)
    chunk = policy.predict_action_chunk(obs)
    assert chunk.shape == (3, 16, 2)
    torch.testing.assert_close(chunk, expected, rtol=0, atol=1e-5)
    assert torch.equal(post(chunk), chunk * model.action_scale)
    torch.manual_seed(7)
    assert torch.equal(policy.select_action(obs), chunk[:, 0])
    with pytest.raises(NotImplementedError, match="train_policy.py"):
        policy.forward(obs)


def _contract_policy() -> CursorFlowPolicy:
    torch.manual_seed(0)
    return CursorFlowPolicy(
        CursorFlowConfig(d_model=32, layers=2, heads=2, d_ff=64, action_scale=0.0123)
    ).eval()


def test_predict_action_chunk_is_normalized_and_passes_hooks():
    policy = CursorFlowPolicy(CursorFlowConfig(d_model=32, layers=2, heads=2, d_ff=64, action_scale=0.0123))
    obs = _obs()
    z = torch.randn(3, policy.config.horizon, 2)
    seen = {}

    def hook(step, t, x):
        return seen.setdefault("steps", []).append(step) or x

    chunk = policy.predict_action_chunk(obs, noise=z, x_t_hook=hook)
    assert torch.equal(chunk, policy.model.sample_chunk(obs, 10, noise=z))
    assert seen["steps"] == list(range(10))
    assert policy.config.chunk_size == policy.horizon and policy.config.noise_time == 0.0


def test_the_postprocessor_restores_screen_units_exactly():
    policy = CursorFlowPolicy(CursorFlowConfig(d_model=32, layers=2, heads=2, d_ff=64, action_scale=0.0123))
    _, post = make_cursor_flow_pre_post_processors(policy.config)
    torch.manual_seed(0)
    chunk = policy.predict_action_chunk(_obs())
    torch.manual_seed(0)
    want = policy.model.sample(_obs(), steps=10)
    assert torch.equal(post(chunk), want)


def test_prefixed_and_unbatched_observations():
    policy = _contract_policy()
    obs = _obs(b=1)
    one = {k: v[0] for k, v in obs.items()}  # (2,) pos
    prefixed = {f"observation.{k}": v for k, v in obs.items()}
    torch.manual_seed(0)
    a = policy.predict_action_chunk(obs)
    torch.manual_seed(0)
    b = policy.predict_action_chunk(prefixed)
    torch.manual_seed(0)
    c = policy.predict_action_chunk(one)
    assert torch.equal(a, b) and torch.equal(a, c)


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


def test_the_samplers_compute_the_context_once_and_give_the_full_forwards_velocity(monkeypatch):
    """The context tokens (cursor, targets, obstacles or scene) never read the action tokens, so ``sample_chunk`` and
    ``velocity_field`` compute their keys and values once per observation (``FlowPolicy.context``) and run only the
    action tokens at every flow step: the velocity is the full forward's, padded targets and obstacles included."""
    torch.manual_seed(0)
    scene = FlowPolicy(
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
    scene.set_reduction(torch.randn(12), torch.randn(12, 4))
    x, t = torch.randn(3, 16, 2), torch.rand(3)
    for model, obs in (
        (_small_policy(True), _obs()),
        (scene, {**_obs(), "scene": {"vlm_image": torch.randn(3, 16, 12)}}),
    ):
        torch.testing.assert_close(
            model(obs, x, t, context=model.context(obs)), model(obs, x, t), rtol=0, atol=1e-5
        )
        made, context = [], model.context
        monkeypatch.setattr(
            model, "context", lambda o, made=made, context=context: made.append(1) or context(o)
        )
        z = torch.randn(3, 16, 2)
        expected = Flow(lambda x_t, s, model=model, obs=obs: model(obs, x_t, s), batch_time=True).integrate(
            z, 0.0, 0.1, 10
        )
        torch.testing.assert_close(model.sample_chunk(obs, 10, noise=z), expected, rtol=0, atol=1e-5)
        assert len(made) == 1
        field = CursorFlowPolicy.wrapping(model).velocity_field(obs)
        torch.testing.assert_close(field(x, t), model(obs, x, t), rtol=0, atol=1e-5)
        torch.testing.assert_close(field(x, 0.3), model(obs, x, torch.full((3,), 0.3)), rtol=0, atol=1e-5)
        assert len(made) == 2


def test_velocity_field_is_the_model():
    policy = _contract_policy()
    obs = _obs()
    x, t = torch.randn(3, 16, 2), torch.rand(3)
    field = policy.velocity_field({f"observation.{k}": v for k, v in obs.items()})
    # float rounding apart
    torch.testing.assert_close(field(x, t), policy.model(obs, x, t), rtol=0, atol=1e-5)
    torch.testing.assert_close(field(x, 0.3), policy.model(obs, x, torch.full((3,), 0.3)), rtol=0, atol=1e-5)


def test_wrapping_shares_the_model():
    model = _small_policy(True)
    policy = CursorFlowPolicy.wrapping(model)
    assert policy.model is model and policy.config.obstacle_tokens is True
    assert (policy.horizon, policy.hist, policy.config.d_model) == (16, 4, 32)
    assert policy.action_scale is model.action_scale and policy.config.action_scale == float(
        model.action_scale
    )
    torch.manual_seed(2)
    want = model.sample_chunk(_obs(), 10)
    torch.manual_seed(2)
    assert torch.equal(policy.predict_action_chunk(_obs()), want)


def test_regress_mode_returns_the_prediction():
    torch.manual_seed(0)
    policy = CursorFlowPolicy(CursorFlowConfig(d_model=32, layers=2, heads=2, d_ff=64, mode="regress")).eval()
    obs = _obs()
    assert torch.equal(policy.predict_action_chunk(obs), policy.model(obs))
    with pytest.raises(ValueError, match="regress"):
        policy.predict_action_chunk(obs, noise=torch.zeros(3, 16, 2))


def test_render_step_writes_pictures_and_digest():
    """The cursor's render step writes its layouts' render and the digest the steering step computed before the
    render moved here (a sha256 over start, targets, mask, obstacles and their mask: the values pinned at the move),
    and keeps the last render."""
    task = TaskConfig(
        min_reach=0.3, max_reach=0.5, obstacle=obstacle_spec({"kind": "disc", "radius": 0.08, "along": 0.5})
    )
    lay, other = (sample_layouts(np.random.default_rng(seed), 3, 4, task) for seed in (0, 1))
    step = CursorSceneRenderProcessorStep(render_size=32)

    def rendered(layouts):
        return step({TransitionKey.OBSERVATION: {OBS_LAYOUTS: layouts}})[TransitionKey.OBSERVATION]

    obs = rendered(lay)
    assert np.array_equal(obs[OBS_SCENE_IMAGES], render_layouts(lay, 32)) and obs[OBS_LAYOUTS] is lay
    assert obs[OBS_SCENE_DIGEST] == "35302b39f2e6b6512f5435209a9aab3301849889520ca3fa8c29092c470579a3"
    again = rendered(lay[np.arange(3)])  # equal layouts: the kept render
    assert (
        again[OBS_SCENE_IMAGES] is obs[OBS_SCENE_IMAGES] and again[OBS_SCENE_DIGEST] == obs[OBS_SCENE_DIGEST]
    )
    moved = rendered(other)
    assert np.array_equal(moved[OBS_SCENE_IMAGES], render_layouts(other, 32))
    assert moved[OBS_SCENE_DIGEST] == "3f6e3b1ec6d8ca8e34fbac3b6c87dbead8cde9267a4f5d4ad0f9afa71ecff9d6"
    coloured = lay[np.arange(3)]
    coloured.colors = np.tile(np.arange(4), (3, 1))
    recoloured = rendered(coloured)  # the same places, coloured: a new picture under a new key
    assert recoloured[OBS_SCENE_DIGEST] != obs[OBS_SCENE_DIGEST]
    assert np.array_equal(recoloured[OBS_SCENE_IMAGES], render_layouts(coloured, 32))
    with pytest.raises(ValueError, match="observation.layouts"):
        step({TransitionKey.OBSERVATION: {"observation.pos": torch.zeros(1, 2)}})
    assert CursorSceneRenderProcessorStep(**step.get_config()).render_size == 32


def test_factory_knows_cursor_flow():
    assert get_policy_class("cursor_flow") is CursorFlowPolicy
    config = make_policy_config("cursor_flow", device="cpu")
    assert isinstance(config, CursorFlowConfig) and config.type == "cursor_flow"
    assert config.observation_delta_indices is None and config.action_delta_indices is None
    pre, post = make_pre_post_processors(config)
    want = make_cursor_flow_pre_post_processors(config)
    assert [type(s) for s in pre.steps] == [type(s) for s in want[0].steps]
    assert [type(s) for s in post.steps] == [type(s) for s in want[1].steps]
    assert post.steps[0].stats["action"]["std"] == [config.action_scale] * 2


def _save_old_adapters(root: Path) -> None:
    torch.manual_seed(3)
    user = LearnedUserModule(16, n_dims=2, d=32, tdim=16)
    old_user = {"horizon": 16, "d": 32, "tdim": 16}  # the cursor's user module config: no n_dims, no kind
    (root / "adapters" / "u").mkdir(parents=True)
    torch.save(
        {"config": old_user, "state_dict": user.state_dict(), "args": {}},
        root / "adapters" / "u" / "adapter.pt",
    )
    task = LearnedTaskModule(16, d=32, layers=1)
    old_task = {k: v for k, v in task.config.items() if k != "n_dims"}
    obstacle = {"kind": "disc", "radius": 0.08, "along": 0.5}
    (root / "adapters" / "group" / "t").mkdir(parents=True)
    torch.save(
        {
            "kind": "task",
            "config": old_task,
            "state_dict": task.state_dict(),
            "args": {},
            "obstacle": obstacle,
        },
        root / "adapters" / "group" / "t" / "adapter.pt",
    )


def test_converter_is_idempotent(tmp_path):
    _save_old_policy(_small_policy(False), tmp_path, "flow")
    _save_old_policy(_small_policy(True), tmp_path, "flow_obstacles")
    _save_old_adapters(tmp_path)
    converter = _converter()
    first = converter.convert_tree(tmp_path)
    assert first == {"policies": 2, "adapters": 2, "tasks": 1, "skipped": 0}

    _, kind, meta = AdapterModules.load_module(tmp_path / "adapters" / "u" / "adapter.pt")
    assert kind == "user" and meta == {"args": {}, "obstacle": None}
    task, kind, meta = AdapterModules.load_module(tmp_path / "adapters" / "group" / "t" / "adapter.pt")
    assert kind == "task" and isinstance(task, LearnedTaskModule) and meta["obstacle"]["kind"] == "disc"
    assert (tmp_path / "adapters" / "u" / "adapter.pt.orig").is_file()
    assert json.loads((tmp_path / "policies" / "flow" / "config.json").read_text())["type"] == "cursor_flow"

    files = sorted(p for p in tmp_path.rglob("*") if p.is_file())
    stamps = {p: p.stat().st_mtime_ns for p in files}
    second = converter.convert_tree(tmp_path)
    assert second == {"policies": 0, "adapters": 0, "tasks": 0, "skipped": 0}
    assert sorted(p for p in tmp_path.rglob("*") if p.is_file()) == files
    assert {p: p.stat().st_mtime_ns for p in files} == stamps


def _files(root: Path) -> dict:
    return {p.relative_to(root): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _crash_on_first_replace(monkeypatch):
    real = os.replace
    calls = []

    def replace(src, dst):
        calls.append((src, dst))
        if len(calls) == 1:
            raise OSError("simulated crash")
        return real(src, dst)

    monkeypatch.setattr(os, "replace", replace)


def test_word_embeddings_are_the_language_models_input_rows(monkeypatch):
    import types

    import transformers

    from lerobot.policies.cursor_flow.modeling_cursor_flow import prompt_texts
    from lerobot.policies.steering import SceneEncoder

    vocab: dict[str, int] = {}

    class Tokenizer:  # words to ids, padded on the right to the longest text
        def __call__(self, texts, padding, padding_side, return_tensors):
            assert (padding, padding_side, return_tensors) == ("longest", "right", "pt")
            rows = [[vocab.setdefault(w, len(vocab) + 1) for w in t.split()] for t in texts]
            n = max(len(r) for r in rows)
            ids = torch.tensor([r + [0] * (n - len(r)) for r in rows])
            return {"input_ids": ids, "attention_mask": (ids > 0).long()}

    table = torch.nn.Embedding(64, 8)
    stub = types.SimpleNamespace(
        model=types.SimpleNamespace(paligemma_with_expert=types.SimpleNamespace(embed_language_tokens=table))
    )
    monkeypatch.setattr(SceneEncoder, "_load", lambda self: stub)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda name: Tokenizer())
    texts = prompt_texts(["red", "blue"])
    assert texts == ["go to the red target", "go to the blue target", "go to a target"]
    embed, mask = SceneEncoder(device="cpu").word_embeddings(texts)
    words = [f"Task: {t};\nAction: ".split() for t in texts]
    assert embed.shape == (3, max(map(len, words)), 8) and embed.dtype == np.float16
    assert mask.sum(1).tolist() == [len(w) for w in words]
    ids = torch.tensor([vocab[w] for w in words[0]])
    np.testing.assert_allclose(embed[0, : len(ids)], table(ids).detach().half().numpy())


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


def test_prompts_survive_save_and_load_and_old_policies_ignore_colours(tmp_path):
    policy = CursorFlowPolicy.wrapping(_picture_only())
    policy.save_pretrained(tmp_path / "new")
    loaded = CursorFlowPolicy.from_pretrained(tmp_path / "new", strict=True)
    assert (loaded.config.target_tokens, loaded.config.prompt_tokens, loaded.config.prompts) == (
        False,
        3,
        ["a", "b", "free"],
    )
    assert torch.equal(loaded.model.prompt_embed, policy.model.prompt_embed)
    assert torch.equal(loaded.model.prompt_mask, policy.model.prompt_mask)
    torch.manual_seed(0)
    old = FlowPolicy().eval()
    obs = _obs4()
    x, t = torch.randn(4, 16, 2), torch.rand(4)
    plain = {k: v for k, v in obs.items() if k not in ("colors", "scene")}
    assert torch.equal(old(obs, x, t), old(plain, x, t))
    CursorFlowPolicy.wrapping(old).save_pretrained(tmp_path / "old")
    saved = json.loads((tmp_path / "old" / "config.json").read_text())
    assert saved["target_tokens"] is True and saved["prompt_tokens"] == 0 and saved["prompts"] is None
    assert (
        "target_tokens" not in old.config and "prompts" not in old.config
    )  # the model's own config as it always was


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
