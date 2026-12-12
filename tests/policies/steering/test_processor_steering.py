#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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
"""The steering policy's processor: each step on a hand-built transition, its features, and the factory's
pipelines (modelled on tests/processor/test_act_processor.py)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from lerobot.envs.cursor import TaskConfig, obstacle_spec, render_layouts, sample_layouts
from lerobot.policies.cursor_flow import CursorFlowPolicy, FlowPolicy, make_cursor_flow_pre_post_processors
from lerobot.policies.steering import (
    DEADBAND,
    SteeringCommandProcessorStep,
    SteeringConfig,
    SteeringPolicy,
    SteeringSceneTokensProcessorStep,
    make_steering_pre_post_processors,
)
from lerobot.policies.steering.processor_steering import (
    COMMAND,
    OBS_SCENE_DIGEST,
    OBS_SCENE_IMAGES,
    OBS_SCENE_TOKENS,
)
from lerobot.types import TransitionKey

SIZE = 32


class TokenStub:
    """Stands in for SceneEncoder's image_tokens / prefix_tokens: float16 [B, 256, 2048] from each picture's
    16 x 16 cells (a local generator's weights)."""

    def __init__(self):
        self.images = 0
        self.weight = torch.randn(3, 2048, generator=torch.Generator().manual_seed(0))

    def image_tokens(self, images, batch=64):
        self.images += len(images)
        x = torch.as_tensor(images).float() / 255
        pooled = torch.nn.functional.adaptive_avg_pool2d(x, 16).flatten(2).transpose(1, 2)
        return torch.tanh(3 * pooled @ self.weight).to(torch.float16).numpy()

    def prefix_tokens(self, images, batch=64):
        return -self.image_tokens(images)


def _layouts(n=3, seed=0):
    task = TaskConfig(
        min_reach=0.3, max_reach=0.5, obstacle=obstacle_spec({"kind": "disc", "radius": 0.08, "along": 0.5})
    )
    return sample_layouts(np.random.default_rng(seed), n, 4, task)


def _transition(observation=None, complementary=None):
    return {
        TransitionKey.OBSERVATION: observation,
        TransitionKey.ACTION: None,
        TransitionKey.REWARD: 0.0,
        TransitionKey.DONE: False,
        TransitionKey.TRUNCATED: False,
        TransitionKey.INFO: {},
        TransitionKey.COMPLEMENTARY_DATA: complementary,
    }


def _config(task_module=None, **kw):
    adapter = {} if task_module is None else {"adapter_task": str(task_module)}
    return SteeringConfig(**adapter, device="cpu", **kw)


# ---------------------------------------------------------------- the scene tokens step


def test_tokens_step_reads_pictures_and_memoizes_on_the_digest():
    """The last tokens are kept under ``observation.scene_digest``: the same pictures and digest encode once, a new
    digest encodes again; without a digest the key is the pictures' sha256."""
    stub = TokenStub()
    step = SteeringSceneTokensProcessorStep(render_size=SIZE, encoder=stub)
    pictures = render_layouts(_layouts(), SIZE)
    first, again = (
        step(_transition({OBS_SCENE_IMAGES: pictures, OBS_SCENE_DIGEST: "a"}))[TransitionKey.OBSERVATION][
            OBS_SCENE_TOKENS
        ]
        for _ in range(2)
    )
    assert stub.images == 3 and torch.equal(again, first)
    step(_transition({OBS_SCENE_IMAGES: pictures, OBS_SCENE_DIGEST: "b"}))
    assert stub.images == 6
    other = render_layouts(_layouts(seed=1), SIZE)
    for shown in (pictures, pictures.copy(), other):  # no digest: equal bytes are one key
        step(_transition({OBS_SCENE_IMAGES: shown}))
    assert stub.images == 12
    step.reset()
    step(_transition({OBS_SCENE_IMAGES: other}))
    assert stub.images == 15


def test_the_package_imports_no_cursor_env():
    """The steering package's modules name nothing of the cursor environment: a cursor's scenes reach the tokens
    step as pictures, drawn by the cursor's own render step."""
    for name in ("configuration_steering", "modeling_steering", "processor_steering"):
        source = Path(importlib.util.find_spec(f"lerobot.policies.steering.{name}").origin).read_text()
        assert "lerobot.envs" not in source, name  # nor ``from lerobot.envs import cursor``


# ---------------------------------------------------------------- the command step


def test_command_step_zeroes_the_idle_rows_and_refuses_a_wider_command():
    raw = np.array([[0.5, -0.2], [DEADBAND / 2, 0.0], [0.0, -DEADBAND]])
    out = SteeringCommandProcessorStep()(_transition(complementary={COMMAND: raw, "task": "x"}))
    data = out[TransitionKey.COMPLEMENTARY_DATA]
    assert data["task"] == "x" and data[COMMAND].dtype == torch.float32
    torch.testing.assert_close(data[COMMAND], torch.tensor([[0.5, -0.2], [0.0, 0.0], [0.0, -DEADBAND]]))
    per_step = torch.zeros(2, 4, 2)
    per_step[0, 3] = torch.tensor([0.0, 0.3])  # one active step makes the whole row active
    per_step[1] = DEADBAND / 4
    chunk = SteeringCommandProcessorStep().command(per_step)
    assert torch.equal(chunk[0], per_step[0]) and not chunk[1].any()
    with pytest.raises(ValueError, match="n_dims is 2"):  # a pi0.5 translation command on a 2-dim config
        SteeringCommandProcessorStep().command(np.zeros((2, 3)))
    assert SteeringCommandProcessorStep(n_dims=3).command(np.full((2, 3), 0.5)).shape == (2, 3)


# ---------------------------------------------------------------- the factory


@pytest.mark.parametrize("mode", ["flow_control", "frs"])
def test_a_round_trip_through_the_pre_pipeline_into_the_policy(mode):
    """The pre pipeline's batch (the cursor's observation under ``observation.``, the operator's raw command) gives
    the chunk the policy makes of the observation and the command directly."""
    torch.manual_seed(0)
    base = CursorFlowPolicy.wrapping(
        FlowPolicy(d_model=32, layers=2, heads=2, d_ff=64, action_scale=0.0123).eval()
    )
    config = _config(mode=mode)
    policy = SteeringPolicy(
        config, base_policy=base, postprocessor=make_cursor_flow_pre_post_processors(base.config)[1]
    )
    pre, post = make_steering_pre_post_processors(config)
    g = torch.Generator().manual_seed(1)
    obs = {
        "pos": torch.rand(3, 2, generator=g),
        "hist": 0.01 * torch.randn(3, 4, 2, generator=g),
        "targets": torch.rand(3, 4, 2, generator=g),
        "mask": torch.ones(3, 4, dtype=torch.bool),
        "goal": torch.zeros(3, 4, dtype=torch.bool),
    }
    raw = np.array([[0.6, -0.2], [DEADBAND / 2, 0.0], [-0.4, 0.8]])
    batch = pre({**{f"observation.{k}": v for k, v in obs.items()}, COMMAND: raw})
    torch.manual_seed(2)
    chunk = post(policy.predict_action_chunk(batch))
    torch.manual_seed(2)
    want = policy.predict_action_chunk({**obs, COMMAND: torch.as_tensor(raw[:, :2], dtype=torch.float32)})
    assert chunk.shape == (3, 16, 2) and torch.equal(chunk, want)
