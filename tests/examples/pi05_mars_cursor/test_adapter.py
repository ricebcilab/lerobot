"""The composed reversal adapter: a user module (backward pass) and a task module (both passes)."""

import torch

from cursor_sa.policy import FlowPolicy
from lerobot.policies.steering import AdapterModules, LearnedTaskModule, LearnedUserModule

from cursor_sa.steering import flow, forward_flow, reverse_flow

MODES = ("policy", "flow_control", "frs")


def _obs(B=3, N=5, hist=4, obstacles=0):
    g = torch.Generator().manual_seed(0)
    goal = torch.zeros(B, N, dtype=torch.bool)
    goal[torch.arange(B), torch.randint(N, (B,), generator=g)] = True
    obs = dict(pos=torch.rand(B, 2, generator=g), hist=0.01 * torch.randn(B, hist, 2, generator=g),
               targets=torch.rand(B, N, 2, generator=g), mask=torch.ones(B, N, dtype=torch.bool), goal=goal)
    if obstacles:
        obs["obstacles"] = torch.cat([torch.rand(B, obstacles, 2, generator=g), torch.full((B, obstacles, 1), 0.05)], -1)
        obs["obstacle_mask"] = torch.ones(B, obstacles, dtype=torch.bool)
    return obs


def _perturbed_task(seed=1):
    task = LearnedTaskModule()
    torch.manual_seed(seed)
    torch.nn.init.normal_(task.out.weight, std=0.3)
    torch.nn.init.normal_(task.out.bias, std=0.3)
    return task.eval()


def test_composed_adapter_applies_task_forward_and_user_task_backward():
    model, obs = FlowPolicy().eval(), _obs(obstacles=2)
    task, F = _perturbed_task(), torch.diag(torch.tensor([1.0, 0.5]))
    adapter = AdapterModules(task=task, matrix=F).eval()
    assert adapter.kind == "composed"
    x, t = torch.randn(3, model.horizon, 2), torch.full((3,), 0.4)
    with torch.no_grad():
        v = model(obs, x, t)
        A, b = task(x, t, v, obs)
        expect_forward = torch.einsum("bsij,bsj->bsi", A, v) + b
        torch.testing.assert_close(adapter.adapt(obs, x, t, v, backward=False), expect_forward)
        torch.testing.assert_close(adapter.adapt(obs, x, t, v, backward=True), torch.einsum("ij,bsj->bsi", F, expect_forward))
        assert not torch.allclose(expect_forward, v)  # the perturbed task module does change the field
        # one Euler step through the adapted field, forward and backward
        v0 = model(obs, x, torch.zeros(3))
        A0, b0 = task(x, torch.zeros(3), v0, obs)
        torch.testing.assert_close(flow(model, obs, x, 0.0, 0.1, 1, adapter), x + 0.1 * (torch.einsum("bsij,bsj->bsi", A0, v0) + b0))
        v1 = model(obs, x, torch.ones(3))
        A1, b1 = task(x, torch.ones(3), v1, obs)
        back = torch.einsum("ij,bsj->bsi", F, torch.einsum("bsij,bsj->bsi", A1, v1) + b1)
        torch.testing.assert_close(reverse_flow(model, obs, x, 1, 10, adapter), x - 0.1 * back)
    # a user-only adapter leaves the forward pass alone
    user_only = AdapterModules(matrix=F)
    torch.testing.assert_close(forward_flow(model, obs, x, 0.0, 1.0, 10, user_only), forward_flow(model, obs, x, 0.0, 1.0, 10))
    # the flow core is differentiable (the trainers' path), the wrappers are not
    model.requires_grad_(False)
    user = LearnedUserModule(16, n_dims=2)
    flow(model, obs, x, 1.0, -0.1, 3, AdapterModules(user=user)).sum().backward()
    assert user.net[-1].weight.grad is not None and user.net[-1].weight.grad.abs().sum() > 0
    assert not reverse_flow(model, obs, x, 3, 10, AdapterModules(user=user)).requires_grad
