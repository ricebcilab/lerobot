import numpy as np
import pytest
import torch
import train_user_module as tum

from lerobot.policies.steering import (
    LearnedUserModule,
)

CHUNK, MAX_DIM = 4, 8


def test_serve_noises_every_core_an_idle_one_included():
    core = np.array([[0.5, 0.0, 0.0], [0.0, 0.0, 0.0]])  # the second: the operator rests
    served = tum.serve(core, [0.1, 0.1], np.random.default_rng(0))
    draws = np.random.default_rng(0).normal(size=core.shape)
    np.testing.assert_allclose(served, np.clip(core + 0.1 * draws, -1.0, 1.0))  # the rollouts' rule
    np.testing.assert_allclose(tum.serve(core, 0.0, np.random.default_rng(0)), core)


def test_field_loss_is_zero_for_the_exact_path_velocity_and_scales_otherwise():
    user = LearnedUserModule(horizon=CHUNK, n_dims=7, d=16, tdim=8)  # the identity at init
    a_bci, z_l = torch.randn(2, CHUNK, MAX_DIM), torch.randn(2, CHUNK, MAX_DIM)
    t = torch.rand(2)
    exact = lambda x_t, tt: z_l - a_bci  # noqa: E731
    assert LearnedUserModule.field_loss(user, exact, a_bci, z_l, t).item() == pytest.approx(0.0, abs=1e-6)
    doubled = lambda x_t, tt: 2 * (z_l - a_bci)  # noqa: E731
    expected = ((z_l - a_bci)[..., :7] ** 2).mean((1, 2))
    assert LearnedUserModule.field_loss(user, doubled, a_bci, z_l, t).item() == pytest.approx(
        expected.mean().item(), rel=1e-5
    )
    weighted = LearnedUserModule.field_loss(user, doubled, a_bci, z_l, t, weight=torch.tensor([1.0, 0.0]))
    assert weighted.item() == pytest.approx(expected[0].item(), rel=1e-5)
    weighted.backward()  # gradients reach the module
    assert user.net[-1].weight.grad is not None


def test_commands_are_relabelled_through_the_arms_readout_and_a_faithful_one():
    from config import ControlSettings

    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    raw = np.array([0.6, -0.2, 0.4])
    states = [{"raw": raw, "episode": 0, "step": 0, "core": np.zeros(3)}]  # cores from another user's file
    tum.label_commands(states, ControlSettings(corruption_matrix=turn, resolved_translation_gain=1.0))
    np.testing.assert_allclose(states[0]["core"], turn @ raw)
    np.testing.assert_allclose(states[0]["intent"], raw)  # what a readout without the corruption serves
    tum.label_commands(states, ControlSettings(corruption_quantize=True, resolved_translation_gain=1.0))
    np.testing.assert_allclose(states[0]["core"], [np.sqrt(0.56), 0.0, 0.0])
    np.testing.assert_allclose(states[0]["intent"], raw)


def test_a_translation_module_corrects_the_translation_alone():
    from lerobot.policies.steering import AdaptedField

    args = tum.parse_args(
        ["--config", "c.yaml", "--out", "o", "--dims", "3", "--step-rank", "1", "--d", "64"]
    )
    user = tum.build_user_module(args, 50)
    assert (
        user.n_dims == 3 and sum(p.numel() for p in user.parameters()) < 30_000
    )  # the default: about 800 000
    torch.manual_seed(0)
    with torch.no_grad():  # away from the identity it starts at
        for p in user.parameters():
            p.add_(0.1 * torch.randn_like(p))
    x, v = torch.randn(2, 50, 32), torch.randn(2, 50, 32)
    out = AdaptedField(None, user).adapt(x, 0.3, v, backward=True)
    torch.testing.assert_close(out[..., 3:], v[..., 3:])  # rotation, gripper and padding pass through
    assert not torch.allclose(out[..., :3], v[..., :3])
    assert tum.parse_args(["--config", "c.yaml", "--out", "o"]).dims == 7  # every action dim unless asked
    args = tum.parse_args(["--config", "c.yaml", "--out", "o", "--dims", "3", "--additive"])
    assert tum.build_user_module(args, 50).additive and not user.additive  # U v + b only when asked
    with pytest.raises(SystemExit):  # a coupling on a dim the module does not have
        tum.parse_args(["--config", "c.yaml", "--out", "o", "--dims", "3", "--cross-step-rank", "1",
                        "--cross-step-dims", "dx,droll"])  # fmt: skip


def test_the_depth_loss_counts_the_executed_translation_of_a_partial_reversal():
    """At depth d the module is fitted along the straight path from the user's reference (t = 0) to the meant chunk
    reversed d steps (t = d / N), on the pinned steps' translation: what steering keeps of a partial reversal."""
    torch.manual_seed(0)
    user = LearnedUserModule(horizon=CHUNK, n_dims=3, d=16, tdim=8)  # the identity at init
    start, end = torch.randn(4, CHUNK, MAX_DIM), torch.randn(4, CHUNK, MAX_DIM)
    t_end, t = 0.8, torch.tensor([0.0, 0.2, 0.5, 0.79])
    exact = lambda x, tt: (end - start) / t_end  # noqa: E731  (a field already on the path)
    assert tum.depth_loss(user, exact, start, end, t, t_end, steps=2).item() == pytest.approx(0.0, abs=1e-10)
    off = end.clone()
    off[:, 2:] += 5.0  # past the pinned steps
    off[..., 3:] += 5.0  # rotation, gripper, padding
    moved = lambda x, tt: (off - start) / t_end  # noqa: E731
    assert tum.depth_loss(user, moved, start, off, t, t_end, steps=2).item() == pytest.approx(0.0, abs=1e-10)
    wrong = lambda x, tt: torch.zeros_like(x)  # noqa: E731
    loss = tum.depth_loss(user, wrong, start, end, t, t_end, steps=2)
    target = ((end - start) / t_end)[:, :2, :3]
    assert loss.item() == pytest.approx((target**2).mean().item(), rel=1e-5)
    args = tum.parse_args(["--config", "c.yaml", "--out", "o", "--depth", "8"])
    assert args.depth == 8 and args.val_depths[0] == 8  # its own depth checked first
    assert (
        tum.parse_args(["--config", "c.yaml", "--out", "o"]).depth is None
    )  # the full reversal unless asked
    with pytest.raises(SystemExit):
        tum.parse_args(["--config", "c.yaml", "--out", "o", "--depth", "0"])
