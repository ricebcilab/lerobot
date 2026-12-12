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
"""SteeringConfig and SteeringPolicy as lerobot's policy contract has them (the cursor_flow precedent): the
feature-less config, the factory entries, lerobot's save/load format with the base policy outside the weights,
the policy's batch forms, and the one path it drives every base through (pi0.5's sampler interface: the cursor's
``CursorFlowPolicy`` and a pi0.5-style stub alike)."""

import numpy as np
import pytest
import torch

from lerobot.policies.cursor_flow import CursorFlowPolicy, FlowPolicy
from lerobot.policies.cursor_flow.processor_cursor_flow import make_cursor_flow_pre_post_processors
from lerobot.policies.steering import (
    AdapterModules,
    Flow,
    FlowControlSteering,
    FlowReversalSteering,
    LearnedTaskModule,
    LearnedUserModule,
    SteeringConfig,
    SteeringPolicy,
)


def _obs(b=3, seed=1):
    g = torch.Generator().manual_seed(seed)
    mask = torch.ones(b, 4, dtype=torch.bool)
    goal = torch.zeros(b, 4, dtype=torch.bool)
    goal[:, 0] = True
    return {
        "pos": torch.rand(b, 2, generator=g),
        "hist": 0.01 * torch.randn(b, 4, 2, generator=g),
        "targets": torch.rand(b, 4, 2, generator=g),
        "mask": mask,
        "goal": goal,
        "obstacles": torch.rand(b, 2, 3, generator=g) * torch.tensor([1.0, 1.0, 0.1]),
        "obstacle_mask": torch.ones(b, 2, dtype=torch.bool),
    }


def _modules(tmp_path, horizon=16):
    torch.manual_seed(0)
    user = LearnedUserModule(horizon, n_dims=2, d=16, tdim=8)
    task = LearnedTaskModule(horizon=horizon, d=16, tdim=8, heads=2, layers=1)
    for m in (user, task):
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.01 * torch.randn(p.shape))
    return (
        AdapterModules.save_module(user, tmp_path / "u.pt", "user"),
        AdapterModules.save_module(task, tmp_path / "t.pt", "task"),
    )


def _policy():
    """A small cursor base: a ``FlowPolicy`` behind the sampler contract (``CursorFlowPolicy.wrapping``)."""
    torch.manual_seed(0)
    return CursorFlowPolicy.wrapping(
        FlowPolicy(d_model=32, layers=2, heads=2, d_ff=64, action_scale=0.0123).eval()
    )


def _post(base):
    """The cursor base's postprocessor: its action statistics (mean 0, std ``action_scale``)."""
    return make_cursor_flow_pre_post_processors(base.config)[1]


def _steering(config, base=None):
    """A steering policy over ``base`` (a fresh ``_policy()`` by default) and its postprocessor."""
    base = _policy() if base is None else base
    return SteeringPolicy(config, base_policy=base, postprocessor=_post(base))


COMMAND = torch.tensor([[0.6, -0.2], [0.0, 0.0], [-0.4, 0.8]])


def test_save_pretrained_carries_the_adapter_and_from_pretrained_rebuilds_it(tmp_path):
    user_path, task_path = _modules(tmp_path)
    f = np.array([[0.9, -0.2], [0.3, 1.1]])
    config = SteeringConfig(
        adapter_matrix=f, adapter_user=str(user_path), adapter_task=str(task_path), device="cpu"
    )
    steering = _steering(config)
    assert config.user_module == AdapterModules.load(user_path).user.config  # recorded when read
    user_keys = {f"adapter.user.{k}" for k in AdapterModules.load(user_path).user.state_dict()}
    task_keys = {f"adapter.task.{k}" for k in AdapterModules.load(task_path).task.state_dict()}
    assert set(steering.state_dict()) == user_keys | task_keys  # the adapter's weights only, the base's not
    steering.save_pretrained(tmp_path / "steering")
    user_path.unlink()
    task_path.unlink()  # the saved policy no longer needs the module checkpoints
    base = _policy()
    loaded = SteeringPolicy.from_pretrained(
        tmp_path / "steering", base_policy=base, postprocessor=_post(base)
    )
    assert np.array_equal(loaded.config.fixed_matrix, f) and loaded.config.user_module == config.user_module
    assert loaded.state_dict().keys() == steering.state_dict().keys()
    assert all(torch.equal(v, loaded.state_dict()[k]) for k, v in steering.state_dict().items())
    assert not any(
        p.requires_grad for p in loaded.parameters()
    )  # served frozen, as load_module serves a module
    for mode in ("flow_control", "frs"):
        steering.config.mode = loaded.config.mode = mode
        for policy in (steering, loaded):
            base = _policy()
            policy.set_base_policy(base, _post(base))
        torch.manual_seed(2)
        want = steering.predict_action_chunk({**_obs(), "command": COMMAND})
        torch.manual_seed(2)
        assert torch.equal(loaded.predict_action_chunk({**_obs(), "command": COMMAND}), want)


@pytest.mark.parametrize("mode", ["flow_control", "frs"])
def test_no_command_is_the_bases_own_chunk_from_the_noise_given(tmp_path, mode):
    """Without a command, in every mode, the chunk is the base's own through the task module, and ``noise`` (pi0.5's
    keyword) starts it; a steered chunk draws its own noise, so a command with ``noise`` raises."""
    _, task_path = _modules(tmp_path)
    base = _policy()
    steering = _steering(SteeringConfig(mode=mode, adapter_task=str(task_path), device="cpu"), base)
    obs = _obs()
    hook = FlowControlSteering.velocity_hook(steering.adapter.field(obs))
    z = torch.randn(3, base.horizon, 2, generator=torch.Generator().manual_seed(4))
    got = steering.predict_action_chunk(obs, noise=z)
    assert torch.equal(got, base.predict_action_chunk(obs, noise=z, velocity_hook=hook))
    torch.manual_seed(5)
    drawn = steering.predict_action_chunk(obs)
    torch.manual_seed(5)
    assert torch.equal(drawn, base.predict_action_chunk(obs, velocity_hook=hook)) and not torch.equal(
        drawn, got
    )
    if mode == "none":
        assert torch.equal(
            steering.predict_action_chunk({**obs, "command": COMMAND}, noise=z), got
        )  # ignored
    else:
        with pytest.raises(ValueError, match="a steered chunk draws its own"):
            steering.predict_action_chunk({**obs, "command": COMMAND}, noise=z)


class _SamplerBase:
    """A pi0.5-style base: no ``sample_chunk``, pi0.5's sampler interface itself (no ``noise_time`` in its config:
    pi0.5's 1.0), a fixed linear field Euler-integrated from t = 1 as ``PI05Pytorch.sample_actions`` integrates, every
    hook it gets applied; it records the batches and the names of the hooks it gets."""

    def __init__(self):
        from types import SimpleNamespace

        self.config = SimpleNamespace(num_inference_steps=4, chunk_size=6, max_action_dim=8, n_action_steps=3)
        self.batches, self.hooks = [], []

    def reset(self):
        pass

    @staticmethod
    def velocity(x_t, t):
        t = torch.as_tensor(t, dtype=x_t.dtype)
        return 0.5 * x_t - 0.3 * (t.reshape(-1, 1, 1) if t.dim() else t)

    def predict_action_chunk(self, batch, **hooks):
        self.batches.append(batch)
        self.hooks.append(sorted(k for k, v in hooks.items() if v is not None))
        noise = hooks.get("noise")
        x = torch.randn(len(batch["observation.state"]), 6, 8) if noise is None else noise
        if hooks.get("noise_fn") is not None:
            x = hooks["noise_fn"](self.velocity, x)
        start = 1.0 if hooks.get("flow_start_time") is None else float(hooks["flow_start_time"])
        n = 4 if hooks.get("num_forward_steps") is None else int(hooks["num_forward_steps"])
        dt = -start / n
        for step in range(n):
            t = start + step * dt
            if hooks.get("x_t_hook") is not None:
                x = hooks["x_t_hook"](step, t, x)
            v = self.velocity(x, t)
            if hooks.get("velocity_hook") is not None:
                v = hooks["velocity_hook"](step, t, x, v)
            x = x + dt * v
        return x


def _pi05_batch():
    return {
        "observation.state": torch.zeros(2, 8),
        "observation.images.top": torch.zeros(2, 3, 4, 4),
        "observation.language.tokens": torch.zeros(2, 5, dtype=torch.long),
        "task": ["pick", "place"],
        "command": torch.tensor([[0.5, -0.2, 0.1], [0.0, 0.0, 0.0]]),
    }


def _pi05_postprocessor(dims=8):
    """A pi0.5-style postprocessor: MEAN_STD statistics over ``dims`` action dims (by default the 8 padded ones, 7 of
    them the env's)."""
    from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
    from lerobot.processor import (
        PolicyProcessorPipeline,
        UnnormalizerProcessorStep,
        policy_action_to_transition,
        transition_to_policy_action,
    )

    stats = {
        "action": {"mean": 0.1 * torch.arange(float(dims)), "std": 0.5 + 0.25 * torch.arange(float(dims))}
    }
    step = UnnormalizerProcessorStep(
        features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(dims,))},
        norm_map={FeatureType.ACTION: NormalizationMode.MEAN_STD},
        stats=stats,
    )
    return PolicyProcessorPipeline(
        steps=[step], to_transition=policy_action_to_transition, to_output=transition_to_policy_action
    )


# the hooks the stub got, recorded before the steering policy had one path (21b5ee8c): the steered pass, then the
# policy's own plan for the idle row
PI05_HOOKS = {
    "flow_control": [["velocity_hook", "x_t_hook"], ["velocity_hook"]],
    "frs": [["noise_fn", "velocity_hook"], ["velocity_hook"]],
}


@pytest.mark.parametrize("mode", ["flow_control", "frs"])
def test_a_pi05_style_stub_is_driven_unchanged(tmp_path, mode):
    """A pi0.5-style base gets lerobot's batch as it is and the hooks it got before (``PI05_HOOKS``), and its steered
    chunk is the mode's core run directly over it (what ``SteeringPolicy`` ran for such a base before), its task module
    in every pass."""
    torch.manual_seed(0)
    task = LearnedTaskModule(horizon=6, d=16, tdim=8, heads=2, layers=1, n_dims=3)
    with torch.no_grad():
        for p in task.parameters():
            p.add_(0.05 * torch.randn(p.shape))
    path = AdapterModules.save_module(task, tmp_path / "t.pt", "task")
    config = SteeringConfig(
        mode=mode, operator_dims=["translation"], n_dims=3, adapter_task=str(path), device="cpu"
    )
    base, post = _SamplerBase(), _pi05_postprocessor()
    steering = SteeringPolicy(config, base_policy=base, postprocessor=post)
    batch = _pi05_batch()
    torch.manual_seed(1)
    chunk = steering.predict_action_chunk(batch)
    assert chunk.shape == (2, 6, 8)  # normalized: the postprocessor unnormalizes a pi0.5 chunk
    keys = ["observation.state", "observation.images.top", "observation.language.tokens", "task"]
    assert base.hooks == PI05_HOOKS[mode] and all(list(b) == keys for b in base.batches)
    obs = {k: v for k, v in batch.items() if k != "command"}
    if mode == "flow_control":
        core = FlowControlSteering(base, None, post, tau=config.tau, lam=config.lam, ic_gain=config.ic_gain)
    else:
        core = FlowReversalSteering(base, None, post, operator_dims=("translation",), pinned_steps=None)
    torch.manual_seed(1)
    want = core.steered_chunk(obs, batch["command"], field=steering.adapter.field(obs), paired=False)[0]
    assert torch.equal(chunk, want) and not torch.equal(chunk[0], chunk[1])


def test_the_reference_rule_is_the_action_spaces():
    """FRS's default reference is the action space's rule: in the 7-D operator space (pi0.5's statistics, no
    reference_step from the policy) the uniform chunk; without the gripper dim the held command at ``reference_step``,
    zero beyond the commanded dims; there, without a reference_step, a named error."""
    command = torch.tensor([[0.5, -0.2, 0.1], [0.0, 0.3, 0.0]])
    config = SteeringConfig(operator_dims=["translation"], n_dims=3, device="cpu")
    core = SteeringPolicy(config, base_policy=_SamplerBase(), postprocessor=_pi05_postprocessor(7)).core
    assert core._reference_step is None
    want = Flow.uniform_reference(command, core._gripper_ref, core._mean, core._std, 6, 8)
    assert torch.equal(core.reference_chunk(command), want)
    three, two = _pi05_postprocessor(3), command[:, :2]
    held = FlowReversalSteering(
        _SamplerBase(), None, three, operator_dims=None, pinned_steps=None, reference_step=0.5
    )
    reference = held.reference_chunk(two)
    mean, std = 0.1 * torch.arange(2.0), 0.5 + 0.25 * torch.arange(2.0)
    assert reference.shape == (2, 6, 8) and not reference[..., 2:].any()
    assert torch.equal(reference[..., :2], (two[:, None].expand(-1, 6, -1) * 0.5 - mean) / std)
    bare = FlowReversalSteering(_SamplerBase(), None, three, operator_dims=None, pinned_steps=None)
    with pytest.raises(ValueError, match="needs a reference_step or a reference_fn"):
        bare.reference_chunk(two)


class _FieldBase(_SamplerBase):
    """The stub with the contract's ``velocity_field``: its fixed field, whatever the batch."""

    def velocity_field(self, batch):
        return self.velocity


def test_a_task_batch_is_normalized_by_the_statistics_it_needs(tmp_path):
    """``forward``'s task chunk (action units) is normalized by the postprocessor's statistics over its n dims (a
    pi0.5 base's translation: the first 3 of 7); without a postprocessor it is refused by name, not misscaled."""
    torch.manual_seed(0)
    task = LearnedTaskModule(horizon=6, d=16, tdim=8, heads=2, layers=1, n_dims=3)
    path = AdapterModules.save_module(task, tmp_path / "t.pt", "task")
    config = SteeringConfig(
        operator_dims=["translation"], n_dims=3, adapter_task=str(path), lambda_id=0.01, device="cpu"
    )
    steering = SteeringPolicy(config, base_policy=_FieldBase(), postprocessor=_pi05_postprocessor(7))
    batch = {k: v for k, v in _pi05_batch().items() if k != "command"}
    g = torch.Generator().manual_seed(2)
    chunk, z, t = (
        torch.randn(2, 6, 3, generator=g),
        torch.randn(2, 6, 3, generator=g),
        torch.rand(2, generator=g),
    )
    loss, parts = steering({**batch, "kind": "task", "chunk": chunk, "noise": z, "time": t})
    normalized = (chunk - 0.1 * torch.arange(3.0)) / (0.5 + 0.25 * torch.arange(3.0))
    bound = steering.adapter.task.bind(steering._adapter_view(steering.observation(batch)))
    want, want_parts = LearnedTaskModule.field_loss(bound, _SamplerBase.velocity, z, normalized, t, 0.01, 3)
    assert torch.equal(loss, want) and parts == {k: v.item() for k, v in want_parts.items()}
    with pytest.raises(
        ValueError, match=r"a task batch's chunk .*base_policy_path.*policy_postprocessor\.json"
    ):
        SteeringPolicy(config, base_policy=_FieldBase())({**batch, "kind": "task", "chunk": chunk})


def test_select_action_serves_the_chunks_executed_steps_one_per_call():
    base = _policy()
    base.config.n_action_steps = 3  # the base's: the contract's field
    steering = _steering(SteeringConfig(device="cpu"), base)
    batch = {**_obs(), "command": COMMAND}
    torch.manual_seed(6)
    chunk = steering.predict_action_chunk(batch)
    torch.manual_seed(6)
    served = [steering.select_action(batch) for _ in range(3)]
    assert all(torch.equal(a, chunk[:, i]) for i, a in enumerate(served))
    torch.manual_seed(7)
    fresh = steering.predict_action_chunk(batch)
    torch.manual_seed(7)
    assert torch.equal(steering.select_action(batch), fresh[:, 0])  # the queue ran out: a new chunk
    steering.reset()
    torch.manual_seed(6)
    assert torch.equal(steering.select_action(batch), chunk[:, 0]) and len(steering._action_queue) == 2


# ---------------------------------------------------------------- off the cursor path
