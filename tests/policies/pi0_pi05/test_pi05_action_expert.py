#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

import pytest
import torch

pytest.importorskip("transformers")

from lerobot.policies.pi05.modeling_pi05 import PI05Policy  # noqa: E402


def test_the_action_experts_parameters_are_the_action_transformer_and_its_projections():
    policy = torch.nn.Module()  # pi0.5's parameter names on a model small enough to build here
    policy.model = model = torch.nn.Module()
    for name in ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out", "state_proj"):
        setattr(model, name, torch.nn.Linear(1, 1, bias=False))
    model.paligemma_with_expert = both = torch.nn.Module()
    both.paligemma = torch.nn.Linear(1, 1, bias=False)  # the vision-language backbone
    both.gemma_expert = expert = torch.nn.Module()
    expert.model = torch.nn.Linear(1, 1, bias=False)  # the action transformer
    expert.lm_head = torch.nn.Linear(1, 1, bias=False)  # its vocabulary head, which nothing reads
    names = PI05Policy.action_expert_parameters(policy)
    assert set(names) == {
        "model.action_in_proj.weight",
        "model.action_out_proj.weight",
        "model.time_mlp_in.weight",
        "model.time_mlp_out.weight",
        "model.paligemma_with_expert.gemma_expert.model.weight",
    }
    assert names["model.action_in_proj.weight"] is model.action_in_proj.weight
