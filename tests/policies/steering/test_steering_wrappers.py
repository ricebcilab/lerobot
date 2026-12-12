"""CPU tests for the shared-autonomy steering wrappers (no checkpoint needed)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lerobot.policies.steering import (
    DEADBAND,
    GRIPPER_DIM,
    N_ACTION_DIMS,
    AdapterModules,
    Flow,
    FlowControlSteering,
    FlowReversalSteering,
)

NUM_STEPS = 10
CHUNK = 4
MAX_DIM = 32


class FakePolicy:
    """Records the kwargs of predict_action_chunk and runs the hooks like the real sampler."""

    def __init__(self):
        self.config = SimpleNamespace(
            num_inference_steps=NUM_STEPS, chunk_size=CHUNK, max_action_dim=MAX_DIM, n_action_steps=2
        )
        self.calls: list[dict] = []
        self.resets = 0
        self.last_latent: torch.Tensor | None = None
        self.last_chunk: torch.Tensor | None = None

    def reset(self):
        self.resets += 1

    def noise(self):
        return torch.zeros(1, CHUNK, MAX_DIM)

    def predict_action_chunk(self, batch, **kwargs):
        self.calls.append(kwargs)
        x = self.noise()
        noise_fn = kwargs.get("noise_fn")
        if noise_fn is not None:
            x = noise_fn(lambda x_t, t: torch.ones_like(x_t), x)
            self.last_latent = x.clone()
        hook = kwargs.get("x_t_hook")
        if hook is not None:
            for step in range(NUM_STEPS):
                x = hook(step, 1.0 - step / NUM_STEPS, x)
            self.last_chunk = x.clone()  # the steered chunk; the paired plain pass has no hook
        return x


class NoisyPolicy(FakePolicy):
    """Draws its noise from torch's generator, like the real sampler; hooks may reshape it."""

    def noise(self):
        return torch.randn(1, CHUNK, MAX_DIM)


class Source:
    def __init__(self, translation=(0.0, 0.0, 0.0), gripper=-1.0):
        self.translation = np.asarray(translation, dtype=np.float64)
        self.gripper = gripper


def postprocessor(mean=None, std=None):
    mean = np.zeros(N_ACTION_DIMS) if mean is None else np.asarray(mean)
    std = np.ones(N_ACTION_DIMS) if std is None else np.asarray(std)
    return SimpleNamespace(steps=[SimpleNamespace(stats={"action": {"mean": mean, "std": std}})])


def _ones(x_t, t):
    return torch.ones_like(x_t)


def _frs(policy=None, translation=(1.0, 0.0, 0.0), post=None, **kw):
    policy, post = policy or FakePolicy(), post or postprocessor()
    return FlowReversalSteering(policy, Source(translation), post, **kw)


def _fc(policy=None, translation=(1.0, 0.0, 0.0), post=None, **kw):
    return FlowControlSteering(policy or FakePolicy(), Source(translation), post or postprocessor(), **kw)


# ---------------------------------------------------------------- matrices and adapters


# ---------------------------------------------------------------- the flows


def test_task_slot_acts_in_both_directions_and_composes_before_the_user_module():
    n, eye = N_ACTION_DIMS, torch.eye(N_ACTION_DIMS)
    task = lambda x_t, t, v: (2.0 * eye.expand(v.shape[0], v.shape[1], n, n), torch.zeros_like(v))  # noqa: E731
    user = lambda x_t, t: 3.0 * eye.expand(x_t.shape[0], x_t.shape[1], n, n)  # noqa: E731
    adapter = AdapterModules(n_dims=None, user=user, task=task)
    assert adapter.kind == "composed"
    x0 = torch.zeros(1, CHUNK, MAX_DIM)
    back = Flow(_ones, adapter).reverse(x0, NUM_STEPS)  # backward: user(task(v)) = 6 v
    torch.testing.assert_close(back[..., :n], torch.full((1, CHUNK, n), 6.0))
    torch.testing.assert_close(back[..., n:], torch.full((1, CHUNK, MAX_DIM - n), 1.0))
    fwd = Flow(_ones, adapter).forward(x0, NUM_STEPS)  # forward: task(v) = 2 v
    torch.testing.assert_close(fwd[..., :n], torch.full((1, CHUNK, n), -2.0))
    torch.testing.assert_close(fwd[..., n:], torch.full((1, CHUNK, MAX_DIM - n), -1.0))


# ---------------------------------------------------------------- the wrappers' inputs and knobs


def test_a_fixed_gripper_reference_is_held_at_every_chunk():
    """`gripper_reference` (Tang et al. on LIBERO, App. D.2: the gripper halfway between open and closed): every
    reference holds that environment value, where the default moves on to the model's last executed command."""
    post = postprocessor(mean=[0.0] * 6 + [0.5], std=[2.0] * 7)
    opened, halfway = (-1.0 - 0.5) / 2.0, (0.0 - 0.5) / 2.0

    def gripper_after_a_chunk(**kw):
        wrapper = _frs(post=post, **kw)
        wrapper.select_action({})  # a steered chunk: the default takes the model's gripper command from it
        return wrapper.reference_chunk(np.array([1.0, 0.0, 0.0]))[0, 0, GRIPPER_DIM].item(), wrapper

    assert gripper_after_a_chunk()[0] != pytest.approx(opened)
    value, wrapper = gripper_after_a_chunk(gripper_reference=0.0)
    assert value == pytest.approx(halfway)
    wrapper.reset()
    assert wrapper._gripper_ref == pytest.approx(halfway)
    with pytest.raises(ValueError, match="gripper_reference"):  # an action space without the gripper dim
        FlowReversalSteering(FakePolicy(), Source(), None, reference_fn=lambda c: c, gripper_reference=0.0)


# ---------------------------------------------------------------- flow control


def test_flow_control_writes_the_command_into_tau_chunk_steps():
    # Kao et al.: ic_gain * command (noise-prior units, no mean/std) into the first `tau` chunk steps of x_t at the
    # start of each of the first `lam` Euler steps; the rest of the chunk and the other dims are untouched.
    policy, post = FakePolicy(), postprocessor(mean=[0.1] * 7, std=[0.5] * 7)
    wrapper = _fc(policy, (0.5, 0.0, -0.5), post, tau=2, lam=3, ic_gain=2.0)
    wrapper.reset()
    assert wrapper.select_action({}).shape == (1, MAX_DIM) and policy.resets == 1
    assert wrapper.guided_steps == 3  # one write per Euler step, lam of them
    written = policy.last_chunk  # the chunk as the hooks left it
    np.testing.assert_allclose(written[0, :2, :3].numpy(), np.array([[1.0, 0.0, -1.0]] * 2), atol=1e-6)
    torch.testing.assert_close(written[0, 2:, :], torch.zeros(CHUNK - 2, MAX_DIM))
    torch.testing.assert_close(written[0, :2, 3:], torch.zeros(2, MAX_DIM - 3))
    # the lab's recorded arm, the defaults: the whole chunk, lam 1, the command in action units ((c - mean) / std)
    wrapper = _fc(policy, (0.5, 0.0, -0.5), post)
    assert wrapper.tau == CHUNK and wrapper.lam == 1 and wrapper.ic_gain == "action"
    wrapper.select_action({})
    expected = (np.array([0.5, 0.0, -0.5]) - 0.1) / 0.5
    assert wrapper.guided_steps == 1
    np.testing.assert_allclose(policy.last_chunk[0, :, :3].numpy(), np.tile(expected, (CHUNK, 1)), atol=1e-6)


def test_flow_control_runs_the_policy_alone_when_idle_or_at_lambda_zero():
    policy = FakePolicy()
    wrapper = _fc(policy, lam=0)
    wrapper.select_action({})
    assert wrapper.guided_steps == 0 and len(policy.calls) == 1  # no paired pass
    assert "x_t_hook" not in policy.calls[0]
    policy = FakePolicy()
    wrapper = _fc(policy, (DEADBAND / 2, 0, 0), lam=5)
    first, second = wrapper.select_action({}), wrapper.select_action({})
    assert wrapper.guided_steps == 0 and len(policy.calls) == 1  # n_action_steps=2 actions per chunk
    torch.testing.assert_close(first, torch.zeros(1, MAX_DIM))
    torch.testing.assert_close(second, torch.zeros(1, MAX_DIM))

    class ChangingSource:  # one noisy command is read per chunk
        reads = 0

        @property
        def translation(self):
            self.reads += 1
            return np.array([self.reads / 10, 0.0, 0.0])

    source = ChangingSource()
    wrapper = FlowControlSteering(FakePolicy(), source, postprocessor(), lam=NUM_STEPS)
    first, second = wrapper.select_action({}), wrapper.select_action({})
    assert source.reads == 1 and first[0, 0].item() == pytest.approx(0.1)
    torch.testing.assert_close(first, second)
    wrapper.select_action({})
    assert source.reads == 2


# ---------------------------------------------------------------- flow reversal steering


@pytest.mark.parametrize("depth", [2, 10])
def test_partial_reversal_roundtrip_and_evaluation_budget(depth):
    class IntegratingPolicy(FakePolicy):
        call_times: list[list[float]] = []

        def predict_action_chunk(self, batch, **kwargs):
            self.times = []
            self.call_times.append(self.times)

            def velocity(x, time):
                self.times.append(time)
                return torch.ones_like(x)

            x = torch.zeros(1, CHUNK, MAX_DIM)
            if kwargs.get("noise_fn") is not None:
                x = kwargs["noise_fn"](velocity, x)
            start, steps = kwargs.get("flow_start_time", 1.0), kwargs.get("num_forward_steps", NUM_STEPS)
            self.forward_dt = dt = -start / steps
            for i in range(steps):
                x = x + dt * velocity(x, start + i * dt)
            return x

    policy = IntegratingPolicy()
    wrapper = _frs(policy, (0.5, 0.0, -0.5), n_reversal_steps=depth)
    actual = wrapper.select_action({})
    # Exact constant-field inversion preserves the commanded dimensions, while
    # delegated ones complete the ordinary noise -> action trajectory.
    torch.testing.assert_close(actual[0, :3], torch.tensor([0.5, 0.0, -0.5]))
    torch.testing.assert_close(actual[0, 3:], torch.full((MAX_DIM - 3,), -1.0))
    assert policy.forward_dt == pytest.approx(-1.0 / NUM_STEPS)
    steered, plain = policy.call_times[-2:]
    assert len(steered) == NUM_STEPS + depth  # n reverse, N - n plain, n forward
    assert len(plain) == NUM_STEPS  # the policy's own plan
    torch.testing.assert_close(wrapper.last_policy_action, torch.full((1, MAX_DIM), -1.0))


def test_reverse_flow_steering_delegates_uncommanded_elements():
    # FakePolicy: reference reversed under v=1 gains +h per step; the initial noise is zeros.
    policy = FakePolicy()
    _frs(policy).select_action({})  # full reversal
    latent = policy.last_latent
    assert latent[0, 0, 0].item() == pytest.approx(1.0 + 1.0)  # reference + 10 * 0.1
    assert latent[0, 0, 3:].abs().max().item() == 0.0  # rotation, gripper, padding = fresh noise
    assert latent[0, 2:, :].abs().max().item() == 0.0  # tail beyond n_action_steps = fresh noise
    _frs(policy, n_reversal_steps=4).select_action({})
    assert policy.last_latent[0, 0, 0].item() == pytest.approx(1.0 + 0.4)
    assert policy.last_latent[0, 0, 3].item() == pytest.approx(-0.6)  # unsteered state at t = 0.4
    _frs(policy, operator_dims=("translation", "rotation", "gripper"), pinned_steps=None).select_action({})
    assert policy.last_latent[0, 3, 5].item() == pytest.approx(0.0 + 1.0)  # rotation at the last step: kept
    assert policy.last_latent[0, 3, N_ACTION_DIMS].item() == 0.0  # padding: always the policy's


def test_a_replaced_adapter_matrix_is_used_even_when_it_reuses_the_old_one_s_memory():
    """Per-trial adapters: clearing the adapter and setting a new matrix must not serve the old one."""
    policy, adapter = FakePolicy(), AdapterModules(n_dims=None)
    wrapper = _frs(policy, adapter=adapter, n_reversal_steps=1)
    latents = []
    for gain in (2.0, 3.0, 4.0):
        adapter.matrix = None  # frees the previous matrix, so the next one can land on its address
        matrix = np.eye(7)
        matrix[0, 0] = gain
        adapter.matrix = matrix
        del matrix
        wrapper.reset()
        wrapper.select_action({})
        latents.append(float(policy.last_latent[0, 0, 0]))
    # FakePolicy's velocity is all ones, so one reversal step of 1/10 moves x by 0.1 * gain.
    np.testing.assert_allclose(latents, [1.2, 1.3, 1.4], atol=1e-6)
