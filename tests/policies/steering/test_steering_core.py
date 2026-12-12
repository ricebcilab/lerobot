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
"""The task-generic steering core: one Euler integrator, the task module, the user module's rank settings and FRS's
reversal."""

from types import SimpleNamespace

import pytest
import torch

from lerobot.policies.steering import modeling_steering as steering
from lerobot.policies.steering.modeling_steering import (
    AdaptedField,
    AdapterModules,
    Flow,
    LearnedTaskModule,
    LearnedUserModule,
)

# ---------------------------------------------------------------- the pi0.5 flows before the core


def old_reverse_flow(x, velocity, num_steps, adapter=None, n_reversal_steps=None):
    h = 1.0 / num_steps
    steps = num_steps if n_reversal_steps is None else n_reversal_steps
    x_t = x
    for step in range(steps):
        t = step * h
        v = Flow.adapt_velocity(adapter, x_t, t, velocity(x_t, t), backward=True)
        x_t = x_t + h * v
    return x_t


def old_forward_flow(x, velocity, num_steps, stop_at=None, adapter=None):
    h = 1.0 / num_steps
    steps = num_steps if stop_at is None else num_steps - stop_at
    x_t = x
    for step in range(steps):
        t = 1.0 - step * h
        x_t = x_t - h * Flow.adapt_velocity(adapter, x_t, t, velocity(x_t, t), backward=False)
    return x_t


def _linear_field(dim=7, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(dim, dim, generator=g)
    c = torch.randn(dim, generator=g)
    return lambda x, t: x @ w.T * (1.0 + t) + c


def test_integrate_reproduces_pi05_flows_exactly():
    f = _linear_field()
    x = torch.randn(4, 10, 7, generator=torch.Generator().manual_seed(1))
    assert torch.equal(Flow(f).integrate(x, 0.0, 1 / 10, 10, backward=True), old_reverse_flow(x, f, 10))
    assert torch.equal(Flow(f).integrate(x, 1.0, -1 / 10, 6), old_forward_flow(x, f, 10, stop_at=4))
    # the wrappers themselves, with and without an adapter and a partial reversal
    matrix = torch.randn(7, 7, generator=torch.Generator().manual_seed(2))
    for adapter in (None, matrix, AdaptedField(matrix[:3, :3])):
        assert torch.equal(Flow(f, adapter).reverse(x, 10), old_reverse_flow(x, f, 10, adapter=adapter))
        assert torch.equal(
            Flow(f, adapter).reverse(x, 10, 4),
            old_reverse_flow(x, f, 10, adapter=adapter, n_reversal_steps=4),
        )
        assert torch.equal(Flow(f, adapter).forward(x, 10), old_forward_flow(x, f, 10, adapter=adapter))
        assert torch.equal(
            Flow(f, adapter).forward(x, 10, 4),
            old_forward_flow(x, f, 10, stop_at=4, adapter=adapter),
        )
    # the grad flag (off by default) and the times the field is asked at, a float or one per row
    seen, w = [], torch.ones(1, requires_grad=True)

    def velocity(x, t):
        seen.append(t)
        return x * w

    x = torch.ones(2, 3, 1)
    assert not Flow(velocity).integrate(x, 0.5, 0.25, 2).requires_grad and seen == [0.5, 0.75]
    assert Flow(velocity).integrate(x, 0.5, 0.25, 2, grad=True).requires_grad
    seen.clear()
    Flow(velocity, batch_time=True).integrate(x, 1.0, -0.5, 2)
    assert [s.tolist() for s in seen] == [[1.0, 1.0], [0.5, 0.5]]


def _obstacle_obs(b=3, k=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    obstacles = torch.cat(
        [torch.rand(b, k, 2, generator=g), 0.05 + 0.1 * torch.rand(b, k, 1, generator=g)], -1
    )
    mask = torch.ones(b, k, dtype=torch.bool)
    mask[0, -1] = False
    return {"pos": torch.rand(b, 2, generator=g), "obstacles": obstacles, "obstacle_mask": mask}


def test_task_module_starts_at_identity_and_round_trips(tmp_path):
    torch.manual_seed(0)
    module = LearnedTaskModule(horizon=16).eval()
    with_obs = _obstacle_obs()
    without = {"pos": with_obs["pos"]}
    empty = {
        **with_obs,
        "obstacles": with_obs["obstacles"][:, :0],
        "obstacle_mask": with_obs["obstacle_mask"][:, :0],
    }
    x, v, t = torch.randn(3, 16, 2), torch.randn(3, 16, 2), torch.rand(3)
    eye = torch.eye(2).expand(3, 16, 2, 2)
    for obs in (with_obs, without, empty, None):  # obstacles, none, an empty set, no observation at all
        a, b = module(x, t, v, obs)
        assert torch.equal(a, eye) and torch.equal(b, torch.zeros(3, 16, 2))
        a, b = (module if obs is None else module.bind(obs))(x, 0.4, v)  # a float time too
        assert torch.equal(a, eye) and torch.equal(b, torch.zeros(3, 16, 2))
    assert module.bind(with_obs).n_dims == 2

    with torch.no_grad():
        for p in module.parameters():
            p.add_(0.1 * torch.randn_like(p))
    path = AdapterModules.save_module(module, tmp_path / "task.pt", kind="task", meta={"note": "x"})
    assert "arch" not in torch.load(path, weights_only=True)
    loaded, kind, meta = AdapterModules.load_module(path)
    assert isinstance(loaded, LearnedTaskModule) and kind == "task" and meta == {"note": "x"}
    module.requires_grad_(False)  # both on nn.MultiheadAttention's same (fast, inference) path
    for obs in (with_obs, without, None):
        a0, b0 = module(x, t, v, obs)
        a1, b1 = loaded(x, t, v, obs)
        assert torch.equal(a0, a1) and torch.equal(b0, b1)
        assert not torch.equal(a0, eye)
    # through the adapted field, bound to the observation
    field = AdaptedField(None, task_module=loaded.bind(with_obs))
    a, b = module(x, 0.4, v, with_obs)
    torch.testing.assert_close(
        field.adapt(x, 0.4, v, backward=False), torch.einsum("bhij,bhj->bhi", a, v) + b
    )


# ---------------------------------------------------------------- the user module's rank knobs


RANKS = [
    {},
    {"step_rank": 1},
    {"step_rank": 3},
    {"cross_step_rank": 2},
    {"cross_step_rank": 2, "cross_step_dims": [2, 0]},
    {"step_rank": 2, "cross_step_rank": 3},
    {"step_rank": 2, "cross_step_rank": 1, "cross_step_dims": [1]},
]


def _perturbed_user(seed=2, horizon=6, n_dims=3, **ranks):
    torch.manual_seed(seed)
    user = LearnedUserModule(horizon, n_dims, d=32, tdim=8, **ranks)
    with torch.no_grad():
        for p in user.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return user.eval()


def _inputs(b=3, horizon=6, n_dims=3, pad=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, horizon, n_dims + pad, generator=g)
    return x, torch.rand(b, generator=g), torch.randn(b, horizon, n_dims, generator=g)


def test_every_rank_setting_starts_at_the_identity_and_round_trips(tmp_path):
    x, t, v = _inputs()
    for i, ranks in enumerate(RANKS):
        user = LearnedUserModule(6, 3, d=32, tdim=8, **ranks)
        with torch.no_grad():
            assert torch.equal(user.velocity(x, t, v), v), ranks
            assert torch.equal(user(x, t), torch.eye(3).expand(3, 6, 3, 3)), ranks
        assert user.config == {
            "horizon": 6,
            "n_dims": 3,
            "d": 32,
            "tdim": 8,
            "time_embedding": "mars",
            **ranks,
        }
        user = _perturbed_user(**ranks)
        loaded, kind, _ = AdapterModules.load_module(
            AdapterModules.save_module(user, tmp_path / f"u{i}.pt", kind="user")
        )
        assert kind == "user" and loaded.config == user.config
        assert torch.equal(loaded.velocity(x, t, v), user.velocity(x, t, v))
    # at the identity the coefficients and U get a gradient (the basis and V do not, each multiplied by a zero);
    # after one step all four do
    target, user = torch.randn(3, 6, 3), LearnedUserModule(6, 3, d=32, tdim=8, step_rank=2, cross_step_rank=2)
    n_basis, n_u = 3 * 3 * 2, 6 * 3 * 2
    opt, grads = torch.optim.SGD(user.parameters(), lr=0.1), []
    for _ in range(2):
        opt.zero_grad()
        ((user.velocity(x, t, v) - target) ** 2).mean().backward()
        head, cross = user.net[-1].weight.grad, user.cross.weight.grad
        parts = (head[:n_basis], head[n_basis:], cross[:n_u], cross[n_u:], user.net[0].weight.grad)
        grads.append(
            dict(
                zip(("basis", "coef", "U", "V", "hidden"), (p.abs().sum().item() for p in parts), strict=True)
            )
        )
        opt.step()
    assert grads[0]["coef"] > 0 and grads[0]["U"] > 0 and grads[0]["basis"] == 0 and grads[0]["V"] == 0
    assert all(value > 0 for value in grads[1].values()), grads[1]


class FieldSampler:
    """pi0.5's sampler interface over a toy field in the cursor's convention (t = 0 noise), from a fixed noise:
    what the steering wrappers drive."""

    def __init__(self, field, noise, steps=10):
        self.field, self.noise = field, noise
        self.config = SimpleNamespace(
            num_inference_steps=steps,
            chunk_size=noise.shape[1],
            max_action_dim=noise.shape[2],
            n_action_steps=2,
            noise_time=0.0,
        )

    def reset(self):
        pass

    def predict_action_chunk(
        self,
        batch,
        noise_fn=None,
        flow_start_time=None,
        num_forward_steps=None,
        x_t_hook=None,
        velocity_hook=None,
    ):
        x = self.noise.clone() if noise_fn is None else noise_fn(self.field, self.noise.clone())
        start = 0.0 if flow_start_time is None else flow_start_time
        n = num_forward_steps or self.config.num_inference_steps
        dt = (1.0 - start) / n
        for step in range(n):
            t = start + step * dt
            v = self.field(x, t)
            x = x + dt * (v if velocity_hook is None else velocity_hook(step, t, x, v))
        return x


def _frs(sampler, reference, **kw):
    return steering.FlowReversalSteering(
        sampler, None, operator_dims=None, reference_fn=lambda c: reference, **kw
    )


def test_frs_reversal_uses_the_coupling():
    """FRS (cursor convention) with a cross-step user module: the reversal sees the coupling, so it differs from the
    same module with the coupling cut, while the policy's own plan (no reversal) does not."""
    user = _perturbed_user(seed=3, horizon=6, n_dims=2, cross_step_rank=2)
    cut = LearnedUserModule(6, 2, d=32, tdim=8)
    cut.load_state_dict({k: p for k, p in user.state_dict().items() if not k.startswith("cross")})
    command = torch.tensor([[0.8, 0.1], [-0.5, 0.6]])
    sampler = FieldSampler(
        lambda x_, t_: torch.tanh(x_) - 0.3 * t_,
        torch.randn(2, 6, 2, generator=torch.Generator().manual_seed(0)),
    )

    def chunks(module):
        frs = _frs(sampler, command[:, None].expand(-1, 6, -1), pinned_steps=None)
        return frs.steered_chunk(None, command, field=AdaptedField(None, module.eval(), n_dims=2))

    (steered_user, plain_user), (steered_cut, plain_cut) = chunks(user), chunks(cut)
    assert not torch.allclose(steered_user, steered_cut)
    assert torch.equal(plain_user, plain_cut)


def test_frs_pinned_steps_in_paint_the_later_steps():
    """FRS with pinned_steps (Tang et al., App. D): the first steps are the steered chunk's, the later ones the plain
    chunk's from the same noise (a field acting per step keeps the two apart); a pin covering the whole chunk, or
    None, is the unpinned chunk, for a full and a partial reversal."""
    g = torch.Generator().manual_seed(3)
    w, c = torch.randn(2, 2, generator=g), torch.randn(2, generator=g)
    field = lambda x, t: x @ w.T * (1.0 + t) + c  # noqa: E731
    z, ref = torch.randn(4, 16, 2, generator=g), torch.randn(4, 16, 2, generator=g)
    sampler, command = FieldSampler(field, z), torch.ones(4, 2)
    plain = Flow(field).integrate(z, 0.0, 1 / 10, 10)
    for n in (None, 6):
        whole = _frs(sampler, ref, n_reversal_steps=n, pinned_steps=None).steered_chunk(None, command)[0]
        assert torch.equal(
            _frs(sampler, ref, n_reversal_steps=n, pinned_steps=16).steered_chunk(None, command)[0], whole
        )
        pinned = _frs(sampler, ref, n_reversal_steps=n, pinned_steps=5).steered_chunk(None, command)[0]
        torch.testing.assert_close(pinned[:, :5], whole[:, :5])
        if n is None:  # the later steps start from z itself, so they are the plain chunk
            torch.testing.assert_close(pinned[:, 5:], plain[:, 5:])
        else:  # from the plain flow at t = 0.4, run on to the action in 6 steps of the policy's 1/10
            mid = Flow(field).integrate(z, 0.0, 1 / 10, 4)
            torch.testing.assert_close(pinned[:, 5:], Flow(field).integrate(mid, 0.4, 1 / 10, 6)[:, 5:])
    for bad in (0, 17):
        with pytest.raises(ValueError, match="pinned_steps"):
            _frs(sampler, ref, pinned_steps=bad)
