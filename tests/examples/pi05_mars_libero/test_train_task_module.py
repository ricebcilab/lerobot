"""The LIBERO task trainer (train/train_task_module.py): today's recipe, and the paper's reversal term through one
user's frozen module (the composition study, README "Composition")."""

import contextlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import session as session_module
import torch
import train_task_module as ttm

from lerobot.policies.steering import AdapterModules, LearnedUserModule

from .test_demos import _demos


class _Policy(torch.nn.Module):
    """pi0.5's surface the trainer uses: chunk 6, 8 padded dims, 3 executed steps, N = 4."""

    config = SimpleNamespace(
        chunk_size=6, max_action_dim=8, n_action_steps=3, num_inference_steps=4, device="cpu"
    )

    def __init__(self):
        super().__init__()
        self.model = SimpleNamespace(
            sample_noise=lambda shape, device: torch.randn(shape), sample_time=lambda n, device: torch.rand(n)
        )

    def prepare_action(self, batch):
        return torch.nn.functional.pad(batch["action"] / 100, (0, 1))

    def camera_field(self, batch, stage):
        return (lambda x, t: 0.5 * x - 0.3 * t[:, None, None]), torch.full((1, 512, 2048), 0.01)

    def predict_action_chunk(self, batch):
        return torch.full((1, 6, 8), 0.4)


class _Session:
    """`session.Session` without LIBERO or a checkpoint: the identity preprocessor, mean 0 and std 1."""

    def __init__(self, settings):
        self.policy = self.operator_policy = _Policy()
        self.preprocessor = lambda batch: batch
        stats = {"action": {"mean": np.zeros(7), "std": np.ones(7)}}
        self.postprocessor = SimpleNamespace(steps=[SimpleNamespace(stats=stats)])
        self.autocast_ctx, self.settings = contextlib.nullcontext(), SimpleNamespace(n_action_steps=3)

    @staticmethod
    def list_tasks(suite):
        return [f"task {i}" for i in range(10)]

    def close(self):
        pass


def test_the_reversal_terms_command_is_what_the_demonstration_does_next(tmp_path):
    """In training the user is a person who goes around the obstacles: the command at each replan is the
    demonstration's own executed motion from there (PolicyOperator's rule on it), through the user's readout, never
    the obstacle-blind operator's plan the test runs."""
    from config import CONFIG_DIR, load_experiment_settings
    from demos import Demonstrations
    from train_user_module import calibration_control

    moves = np.array([[0.1, -0.2, 0.05], [-0.3, 0.0, 0.2], [0.0, 0.4, -0.1]])
    action = np.zeros((25, 7), np.float32)
    for k, move in enumerate(moves):
        action[10 * k : 10 * k + 10, :3] = move
    action[:, 6] = np.where(np.arange(25) < 10, -1.0, 1.0)  # the grip closes at the second replan
    np.savez(
        tmp_path / "d.npz",
        action=action,
        state=np.zeros((3, 8), np.float32),
        stride=10,
        **{f"frame_{k}": np.zeros((2, 4, 4, 3), np.uint8) for k in range(3)},
    )
    rows = [{"trial": "d", "goal": 1, "rescue": False, "prompt": "do something", "accepted": True}]
    demos = Demonstrations(tmp_path, rows, horizon=6)
    plain = calibration_control(
        load_experiment_settings(CONFIG_DIR / "study_composition.yaml", {}).session.control
    )
    commands = ttm.reversal_commands(demos, plain, np.zeros(7), np.ones(7), n_action_steps=3)
    gain = plain.resolved_translation_gain
    for replan, move in enumerate(moves):
        core, gripper = commands[("d", replan)]
        np.testing.assert_allclose(core, gain * move, atol=1e-6)
        assert np.sign(gripper) == (-1.0 if replan == 0 else 1.0)


@pytest.mark.parametrize("weight, depth", [(0.0, None), (1.0, 2), (1.0, None)])
def test_a_tiny_training_with_the_reversal_term_saves_a_module_steering_loads(
    tmp_path, monkeypatch, weight, depth
):
    monkeypatch.setattr(session_module, "Session", _Session)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: 0)
    _demos(tmp_path)
    rows = json.loads((tmp_path / "dataset.json").read_text())
    (tmp_path / "dataset.json").write_text(json.dumps([{**r, "prompt": "do something"} for r in rows]))
    user_path = AdapterModules.save_module(
        LearnedUserModule(6, n_dims=7, d=8, tdim=8),
        tmp_path / "user.pt",
        kind="user",
        meta={"depth": depth, "prompt": "do something"},
    )
    flags = ["--config", "study_composition.yaml", "--demos", str(tmp_path), "--out", str(tmp_path / "out")]
    flags += ["--steps", "2"]
    term = ["--reversal-weight", str(weight), "--user-module", str(user_path)]
    term += ["--user-readout", "study_composition_rotation.yaml"]
    ttm.train(ttm.parse_args(flags + (term if weight else [])))
    saved = json.loads((tmp_path / "out/train_log.json").read_text())
    if weight:
        assert saved["meta"]["depth"] == (depth or 4) and saved["meta"]["translation_noise"] == 0.063
        assert all(entry["fr"] > 0 for entry in saved["log"])  # the term acts
    else:  # today's recipe: today's meta and log
        assert set(saved["meta"]) == {
            "config",
            "sets",
            "policy_path",
            "policy_revision",
            "trials",
            "steps",
            "seed",
            "lr",
            "lambda_id",
            "parameters",
            "peak_gpu_bytes",
        }
        assert all(set(entry) == {"step", "loss", "seconds"} for entry in saved["log"])
    task, kind, _ = AdapterModules.load_module(tmp_path / "out/task.pt")
    torch.manual_seed(0)
    fresh = ttm.build_task_module(6)
    trained = zip(task.state_dict().values(), fresh.state_dict().values(), strict=True)
    assert kind == "task" and any(not torch.equal(a, b) for a, b in trained)
    holder = AdapterModules(n_dims=None)
    holder.load_modules(user_path, tmp_path / "out/task.pt")
    assert holder.user is not None and holder.task is not None
    if weight and depth:  # the refusals, once
        with pytest.raises(SystemExit):
            ttm.parse_args(flags + term[2:])  # a user module without a weight
        with pytest.raises(SystemExit):
            ttm.parse_args(flags + term[:2])  # a weight without a user
        with pytest.raises(ValueError, match="prompt"):
            ttm.load_user(user_path, {"put the bowl somewhere"}, "cpu")
        deep = AdapterModules.save_module(
            LearnedUserModule(6, n_dims=7, d=8, tdim=8),
            tmp_path / "deep.pt",
            kind="user",
            meta={"depth": 12, "prompt": "do something"},
        )
        with pytest.raises(ValueError, match="depth"):
            ttm.train(ttm.parse_args(flags + term[:2] + ["--user-module", str(deep)] + term[4:]))
