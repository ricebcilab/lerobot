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
"""The adapter holder (``AdapterModules``: a fixed matrix and/or a user module, and a task module, the one holder of
the cores, the policy and the LIBERO session) and its coercion ``as_adapter``: its parts, its losses and loading."""

from types import SimpleNamespace

import numpy as np
import torch

from lerobot.policies.steering import (
    N_ACTION_DIMS,
    AdaptedField,
    AdapterModules,
    LearnedTaskModule,
    LearnedUserModule,
)

H = 4


def _user():
    torch.manual_seed(0)
    user = LearnedUserModule(H, n_dims=2, d=8, tdim=8)
    with torch.no_grad():  # off the identity, so a module's effect shows
        user.net[-1].weight.normal_(std=0.1)
    return user


def _task():
    torch.manual_seed(1)
    task = LearnedTaskModule(horizon=H, d=16, tdim=8, heads=2, layers=1)
    with torch.no_grad():
        for p in task.parameters():
            p.add_(0.1 * torch.randn_like(p))
    return task


def _obs(b=3, device="cpu"):
    g = torch.Generator().manual_seed(2)
    return {
        "pos": torch.rand(b, 2, generator=g).to(device),
        "obstacles": torch.rand(b, 2, 3, generator=g).to(device),
        "obstacle_mask": torch.tensor([[True, False]] * b, device=device),
    }


def _xtv(b=3):
    g = torch.Generator().manual_seed(3)
    return torch.randn(b, H, 2, generator=g), torch.full((b,), 0.3), torch.randn(b, H, 2, generator=g)


def test_field_binds_the_task_module_and_moves_the_matrix():
    task, matrix = _task(), [[0.0, -1.0], [1.0, 0.0]]
    adapter = AdapterModules(task=task, matrix=matrix)
    assert (
        isinstance(adapter.matrix, np.ndarray) and adapter.matrix.dtype == np.float64
    )  # the operator's units
    obs = _obs()
    field = adapter.field(obs)
    assert isinstance(field, AdaptedField) and field.matrix.dtype == torch.float32
    assert field.task_module.module is task and field.task_module.obs is obs  # bound to this observation
    x, t, v = _xtv()
    torch.testing.assert_close(field.task_module(x, t, v), task(x, t, v, obs))
    # the fixed matrix travels to the observation's device ("meta": a second device on a CPU-only run)
    meta = adapter.field({k: val.to("meta") for k, val in obs.items()})
    assert meta.matrix.device.type == "meta" and field.matrix.device.type == "cpu"
    # a task part without bind (any (x, t, v) -> (A, b) callable) goes in as it is
    plain = lambda x_t, t_, v_: (torch.eye(2).expand(*v_.shape[:-1], 2, 2), torch.zeros_like(v_))  # noqa: E731
    assert AdapterModules(task=plain).field(obs).task_module is plain


def test_load_a_saved_user_and_task_module(tmp_path):
    obs, (x, t, v) = _obs(), _xtv()
    for kind, module in (("user", _user()), ("task", _task())):
        path = AdapterModules.save_module(module, tmp_path / kind / "adapter.pt", kind, meta={"note": kind})
        loaded = AdapterModules.load(path)
        assert loaded.kind == kind and not loaded.training
        part = getattr(loaded, kind)
        assert type(part) is type(module) and part is not module
        assert getattr(loaded, "task" if kind == "user" else "user") is None and loaded.matrix is None
        for name, value in module.state_dict().items():
            torch.testing.assert_close(part.state_dict()[name], value, rtol=0, atol=0)
        torch.testing.assert_close(
            loaded.adapt(obs, x, t, v, True), AdapterModules(**{kind: module}).adapt(obs, x, t, v, True)
        )


def test_normalized_matrix_is_the_pinned_expression_and_uniform_std_is_identity():
    m = np.array([[1.0, 0.3], [0.1, 0.9]])
    std = np.array([2.0, 0.5])
    holder = AdapterModules(matrix=m)
    assert np.array_equal(holder.normalized_matrix(std), m * std[np.newaxis, :] / std[:, np.newaxis])
    assert holder.normalized_matrix(np.array([0.0123, 0.0123])) is holder.matrix


class _SamplerBase:
    """A base offering the sampler contract's surface; its chunk is zeros."""

    config = SimpleNamespace(num_inference_steps=10, chunk_size=8, max_action_dim=2, n_action_steps=2)

    def predict_action_chunk(self, batch, **hooks):
        return torch.zeros(1, 8, 2)

    def reset(self):
        pass


def _camera_module(camera_stage="pre"):
    return LearnedTaskModule(
        horizon=H,
        n_dims=3,
        d=16,
        heads=2,
        layers=1,
        token_source="pi05_cameras",
        scene_tokens=8,
        scene_dim=12,
        camera_stage=camera_stage,
    )


def test_the_task_loss_masks_padded_steps_and_fits_the_modules_dims_from_either_end():
    """`LearnedTaskModule.field_loss` from `start` to `end` (pi0.5 trains from the action, t = 0, to noise) on
    the module's dims, over the `valid` steps alone; without a mask, over every step."""
    actions, noise = torch.randn(2, H, 32), torch.randn(2, H, 32)
    times = torch.tensor([0.0, 1.0])
    valid = torch.tensor([[True, True, False, False], [True, True, True, True]])
    v = (noise - actions).requires_grad_()

    def velocity(x, t):  # asked at the action (t = 0) and at the noise (t = 1), pi0.5's convention
        torch.testing.assert_close(x[0], actions[0])
        torch.testing.assert_close(x[1], noise[1])
        torch.testing.assert_close(t, times)
        return v * 1

    task = _camera_module()
    bound = task.bind({"scene": {"pi05_cameras": torch.randn(2, 8, 12)}})

    def loss(mask=valid):
        return LearnedTaskModule.field_loss(bound, velocity, actions, noise, times, 0.01, 3, valid=mask)[0]

    assert loss().item() == 0  # a fresh module is the identity, and this field is already the target
    with torch.no_grad():
        v[~valid] += 10  # a padded step
        v[..., 3:] -= 20  # a dim past the module's
    assert loss().item() == 0
    with torch.no_grad():
        v[..., 0] += 1
    assert loss(torch.zeros_like(valid)).item() == 0
    torch.testing.assert_close(loss(), torch.tensor(1 / 3))
    loss().backward()
    assert v.grad is None and task.out.weight.grad.abs().sum() > 0  # the policy's field is not trained
    unmasked, parts = LearnedTaskModule.field_loss(bound, velocity, actions, noise, times, 0.01, 3)
    torch.testing.assert_close(unmasked, loss(torch.ones_like(valid)))
    assert set(parts) == {"fm", "identity"}


def test_the_user_loss_takes_a_task_module_narrower_than_the_velocity():
    """pi0.5's velocity is 32 wide, the LIBERO task module adapts 3 dims and the user module 7: the task's dims
    are adapted and put back before the user acts, as `AdaptedField.adapt` does in steering."""
    torch.manual_seed(0)
    user = LearnedUserModule(H, n_dims=N_ACTION_DIMS, d=8, tdim=8)
    task = _camera_module()
    with torch.no_grad():
        user.net[-1].weight.normal_(std=0.1)
        for p in task.parameters():
            p.add_(0.1 * torch.randn_like(p))
    bound = task.bind({"scene": {"pi05_cameras": torch.randn(2, 8, 12)}})
    latent, target, t = torch.randn(2, H, 32), torch.randn(2, H, 32), torch.tensor([0.25, 0.75])

    def velocity(x, tt):
        return 0.5 * x - 0.3 * tt[:, None, None]

    loss = LearnedUserModule.field_loss(user, velocity, latent, target, t, task=bound)
    x = (1 - t[:, None, None]) * latent + t[:, None, None] * target
    expect = AdaptedField(None, user, bound).adapt(x, t, velocity(x, t), backward=True)[..., :N_ACTION_DIMS]
    torch.testing.assert_close(loss, ((expect - (target - latent)[..., :N_ACTION_DIMS]) ** 2).mean())
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in task.parameters())
