"""The adapter trainer (train/train_adapter.py): its two losses, a recorded calibration, and one tiny run per path the
goal-free studies use (a post-fusion base; a picture base's user module, task module and fine-tune)."""

import functools
import json

import numpy as np
import pytest
import torch

from cursor_sa import config
from lerobot.envs.cursor import TaskConfig, sample_layouts
from cursor_sa.demos import make_demos
from cursor_sa.policy import FlowPolicy, load_policy
from lerobot.policies.steering import LearnedTaskModule, LearnedUserModule
from train import train_adapter

COMMON = ["--n-demos", "60", "--val-demos", "40", "--steps", "4", "--log-every", "2", "--batch", "8"]
ROT = ["--corruption", "{rotation_deg: 60}"]
TASK = ["--kind", "task", "--user-module", "u", *ROT]
DISC = "{kind: disc, radius: 0.03, along: 0.5}"  # the disc task module's (and so the teacher's) task
IMAGE = "{kind: disc, radius: 0.08, along: 0.5}"
RING = "{kind: ring, around: goal, gap_away_from_start: [150, 165]}"
CNN = ["--token-source", "cnn", "--render-size", "64"]
VIEWS = ["--token-source", "vlm_views", "--render-size", "56", "--scene-rank", "2", "--view-affine", "0.5", "--token-drop", "0.3",
         "--frozen-noise", "--render-workers", "0"]


def _args(*argv):
    return train_adapter.parse_args(list(argv))


def _base_policy():
    return load_policy(train_adapter.policy_path(config.load_arm("base.yaml")["model"]), "cpu").model


def _small_check(mp):
    """What a tiny run spends its time on, made small: the trainer's held-out check on 64 samples instead of its
    2 048, and a time budget's demonstrations drawn 32 layouts at a time instead of 500."""
    mp.setattr(train_adapter, "expert_check", functools.partial(train_adapter.expert_check, n=64))
    mp.setattr(train_adapter, "budget_demos", functools.partial(train_adapter.budget_demos, chunk=32))


@pytest.fixture(autouse=True)
def small_check(monkeypatch):
    _small_check(monkeypatch)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """The checkpoint folder every run of this module writes to, holding three tiny runs: the user module `u`, its
    ReFIT-style closed-loop recalibration `u_cl`, and the disc task module `t` with `u` in the loop, saved every 2 steps."""
    root = tmp_path_factory.mktemp("adapters")
    with pytest.MonkeyPatch.context() as mp:
        _small_check(mp)
        mp.setattr(train_adapter, "adapter_dir", lambda name: root / name)
        mp.setattr(train_adapter, "adapter_path", lambda name: root / name / "adapter.pt")
        for argv in (["--kind", "user", *ROT, "--name", "u"],
                     ["--kind", "user", *ROT, "--name", "u_cl", "--closed-loop", "u", "--closed-loop-trials", "4",
                      "--closed-loop-depth", "2", "--closed-loop-time-limit", "1.0"],
                     [*TASK, "--obstacle", DISC, "--name", "t", "--save-every", "2"]):
            train_adapter.train(_args(*argv, *COMMON))
        yield root


def test_the_field_loss_trains_the_task_module_through_the_frozen_user_module():
    """field_loss's gradient reaches the task module (bound to the observation) through the frozen user module."""
    policy, user, task = FlowPolicy().eval().requires_grad_(False), LearnedUserModule(16, n_dims=2).requires_grad_(False), LearnedTaskModule()
    torch.nn.init.normal_(user.net[-1].weight, std=0.05)
    torch.nn.init.normal_(task.out.weight, std=0.05)
    B, g = 4, torch.Generator().manual_seed(0)
    free = dict(pos=torch.rand(B, 2, generator=g), hist=torch.zeros(B, policy.hist, 2), targets=torch.rand(B, 3, 2, generator=g),
                mask=torch.ones(B, 3, dtype=torch.bool), goal=torch.zeros(B, 3, dtype=torch.bool),
                obstacles=torch.rand(B, 2, 3, generator=g) * 0.1, obstacle_mask=torch.ones(B, 2, dtype=torch.bool))
    latent, bci = torch.randn(B, policy.horizon, 2, generator=g), torch.randn(B, policy.horizon, 2, generator=g)
    loss = train_adapter.field_loss(policy, user, task, free, latent, bci, torch.tensor([1.0, 0.0, 1.0, 1.0]))
    loss.backward()
    assert task.out.weight.grad is not None and task.out.weight.grad.abs().sum() > 0


def test_the_user_modules_loss_counts_every_read(trained, monkeypatch):
    """The readout serves noise at every read, so a calibration cannot tell a rest from a push: the user module's
    field loss takes every sample alike, with no weight from the expert's true push (which only a simulation knows)."""
    weights, real = [], train_adapter.field_loss
    monkeypatch.setattr(train_adapter, "field_loss", lambda *a: weights.append(a[6] if len(a) > 6 else None) or real(*a))
    train_adapter.train(_args("--kind", "user", *ROT, "--name", "u_reads", *COMMON))
    assert len(weights) == 4 and all(w is None for w in weights)


def test_a_recorded_calibration_trains_on_the_commands_it_served(monkeypatch):
    """`train_calibrated_user` (a session's --calibrate): the user module's open-loop recipe on a recording. At every
    step of the demonstrations the cursor played, the command is one the readout served while that step played
    (a slowed calibration plays a step over several frames, so it has a command per frame), held over the chunk as
    the controller holds it; nothing is drawn anew. The chunk it is trained toward stays at the policy's own speed."""
    policy, task, rng = _base_policy(), TaskConfig(min_reach=0.35, max_reach=0.5), np.random.default_rng(0)
    layouts = sample_layouts(rng, 8, (4, 4), task)
    actions, lengths = make_demos(rng, layouts, task)
    served = np.clip(rng.normal(0, 0.5, (*actions.shape[:2], 2, 2)), -1, 1)  # any recording, two frames a step
    seen, real = [], train_adapter.field_loss
    monkeypatch.setattr(train_adapter, "field_loss", lambda *a: seen.append(a[5]) or real(*a))
    user, log = train_adapter.train_calibrated_user(
        policy, layouts, actions, lengths, served, "cpu", steps=3, batch=16, check=64
    )
    assert isinstance(user, LearnedUserModule) and not user.training
    assert len(seen) == 3 and {"heading_cos_none", "heading_cos_user"} <= set(log[-1])
    recorded = train_adapter.to_action(torch.as_tensor(served, dtype=torch.float32), policy).reshape(-1, 2)
    for bci in seen:
        assert bci.shape == (16, policy.horizon, 2) and (bci == bci[:, :1]).all()  # one command, held over the chunk
        assert (bci[:, 0, None] == recorded[None]).all(-1).any(1).all()  # and it is a recorded one


STORED = ["--token-source", "vlm_image", "--render-size", "32", "--rigid-motions", "1", *COMMON]


POOLED = ["--kind", "task", "--pooled", "POOLED", "--name", "x"]
VIEWS_TASK = [*TASK, "--obstacle", IMAGE, "--name", "x", "--token-source", "vlm_views"]
DISCS_TASK = [*TASK, "--obstacle", IMAGE, "--name", "x"]


def test_a_post_fusion_base_encodes_each_demonstration_with_its_prompt_and_reloads(tmp_path, monkeypatch):
    """train_policy.py --picture --fusion post: pi0.5's prefix states of each demonstration's picture behind its own
    prompt (the goal's colour where shown, the generic prompt else, drawn per demonstration), no prompt tokens; the saved
    policy carries the prompts and samples a chunk from free-prompt tokens; with the goal readout it trains (the goal
    flag fixed per demonstration) and reloads; the curriculum is refused with it."""
    from _view_stub import TokenStub
    from cursor_sa.policy import load_policy
    from cursor_sa.steering import observation
    from train import train_policy
    from lerobot.envs.cursor import TARGET_COLORS, render_layouts
    from lerobot.policies.cursor_flow.modeling_cursor_flow import PROMPT_FREE, layout_prompts, prompt_texts

    seen = []

    class Encoder(TokenStub):
        def prefix_tokens(self, images, batch=64, prompts=None):
            seen.append(list(prompts))
            return super().prefix_tokens(images, batch, prompts)

    monkeypatch.setattr(train_policy, "policy_path", lambda name: tmp_path / name)
    monkeypatch.setattr(train_policy, "SceneEncoder", Encoder)
    post = ["--picture", "--fusion", "post", "--goal_free", "--palette", "6", "--targets", "4", "4", "--reach", "0.3",
            "0.55", "--min_target_sep", "0.25"]
    tiny = ["--goal_dropout", "0.25", "--n_demos", "40", "--val_demos", "8", "--steps", "3", "--batch", "8",
            "--log_every", "3", "--d_model", "16", "--layers", "1", "--heads", "2"]
    train_policy.main(["--name", "post", *post, *tiny])
    texts = prompt_texts([name for name, _ in TARGET_COLORS])
    policy = load_policy(tmp_path / "post")
    assert (policy.config.scene_source, policy.config.target_tokens, policy.config.prompt_tokens) == ("vlm_prefix", False, 0)
    assert policy.config.prompts == texts
    train, val = seen[:2]  # one prompt per demonstration of each split
    assert len(train) == 40 and len(val) == 8 and set(train) <= set(texts)
    assert PROMPT_FREE in train and 0.5 <= np.mean([p != PROMPT_FREE for p in train]) <= 0.95
    task = TaskConfig(goal_free=True, palette=6, min_target_sep=0.25, min_reach=0.3, max_reach=0.55)
    lay = sample_layouts(np.random.default_rng(1), 5, 4, task)
    shown = np.array([1, 0, 1, 1, 0], bool)
    assert layout_prompts(texts, lay.colors, lay.goal, shown) == [
        texts[lay.colors[b, lay.goal[b]]] if shown[b] else texts[-1] for b in range(5)]
    assert layout_prompts(texts, lay.colors, lay.goal) == [texts[lay.colors[b, lay.goal[b]]] for b in range(5)]
    lay.scene = {"vlm_prefix": Encoder().prefix_tokens(render_layouts(lay), prompts=[PROMPT_FREE] * 5)}
    obs = observation(lay, lay.start, np.zeros((5, 4, 2)))
    assert torch.isfinite(policy.model.sample(obs)).all()
    train_policy.main(["--name", "readout", *post, *tiny, "--goal_readout"])
    assert load_policy(tmp_path / "readout").config.goal_readout
    with pytest.raises(SystemExit):
        train_policy.main(["--name", "x", *post, "--curriculum", "10"])


GOAL_FREE = ["--goal-free", "--palette", "6", "--min-target-sep", "0.25", "--reach", "0.3", "0.55"]
CLUTTER = "{kind: clutter, count: 12, radius: 0.035, within: 0.45}"  # twelve scattered discs, as T3's


def _picture_base(tmp_path, monkeypatch):
    """A tiny post-fusion picture base `base` (vlm_prefix, the colour prompts, the goal readout) where train_adapter
    finds it, its adapters under tmp_path, and a pi0.5 stand-in recording the prompt behind every picture it encodes:
    returns (the prompts, the recorded prompts)."""
    from _view_stub import TokenStub
    from lerobot.envs.cursor import TARGET_COLORS
    from lerobot.policies.cursor_flow.modeling_cursor_flow import CursorFlowPolicy, prompt_texts

    texts = prompt_texts([name for name, _ in TARGET_COLORS])
    torch.manual_seed(0)
    base = FlowPolicy(d_model=16, layers=1, heads=2, d_ff=32, action_scale=0.01, scene_source="vlm_prefix",
                      scene_geometry="relative", target_tokens=False, prompts=texts, goal_readout=True)
    CursorFlowPolicy.wrapping(base).save_pretrained(tmp_path / "policies" / "base")
    monkeypatch.setattr(train_adapter, "policy_path", lambda name: tmp_path / "policies" / name)
    monkeypatch.setattr(train_adapter, "adapter_dir", lambda name: tmp_path / name)
    monkeypatch.setattr(train_adapter, "adapter_path", lambda name: tmp_path / name / "adapter.pt")
    seen = []

    class Encoder(TokenStub):
        def prefix_tokens(self, images, batch=64, prompts=None):
            seen.extend(prompts or [None] * len(images))
            return super().prefix_tokens(images, batch, prompts)

    import check_base
    from train import train_policy

    for module in (train_adapter, train_policy, check_base):
        monkeypatch.setattr(module, "SceneEncoder", Encoder)
    for module in (train_policy, check_base):
        monkeypatch.setattr(module, "policy_path", lambda name: tmp_path / "policies" / name)
    monkeypatch.setattr(train_policy, "adapter_dir", lambda name: tmp_path / name)
    monkeypatch.setattr(check_base, "adapter_path", lambda name: tmp_path / name / "adapter.pt")
    return texts, seen


def _user_on_base(name="u", *extra):
    train_adapter.train(_args("--kind", "user", *ROT, "--model", "base", "--name", name, "--n-demos", "4",
                              "--val-demos", "4", "--steps", "1", "--batch", "4", *GOAL_FREE, *extra))


def _task_on_base(store, name="t", demos=("--n-demos", "2")):
    train_adapter.train(_args("--kind", "task", "--user-module", "u", *ROT, "--model", "base", "--name", name,
                              "--obstacle", CLUTTER, "--token-source", "vlm_prefix", "--token-geometry", "relative",
                              "--scene-store", str(store), *GOAL_FREE, *demos, "--val-demos", "2",
                              "--rigid-motions", "1", "--steps", "1", "--batch", "4", "--log-every", "1",
                              "--scene-on-device", "--copies-per-demo", "--bf16"))


def test_a_user_module_on_a_picture_base_reads_the_generic_prompt(tmp_path, monkeypatch):
    """train_adapter.py --kind user --model <a post-fusion picture base> on goal-free layouts: the base's scenes are
    encoded behind its generic prompt only (a user module never shows the goal), into the store."""
    texts, seen = _picture_base(tmp_path, monkeypatch)
    _user_on_base("u", "--policy-scene-store", str(tmp_path / "store"))
    assert len(seen) == 8 and set(seen) == {texts[-1]}
    assert json.loads((tmp_path / "u" / "train_log.json").read_text())["args"]["goal_free"] is True


def test_a_task_module_on_a_picture_base_encodes_both_prompts(tmp_path, monkeypatch):
    """train_adapter.py --kind task on a post-fusion picture base: the module reads the base's own vlm_prefix tokens
    from the store, every layout encoded once behind its goal's colour prompt and once behind the generic one, and
    nothing encoded apart for the policy; a goal-free task's obstacles (T3's clutter) parse."""
    texts, seen = _picture_base(tmp_path, monkeypatch)
    _user_on_base()
    seen.clear()
    _task_on_base(tmp_path / "store")
    (folder,) = (tmp_path / "store").iterdir()
    rows = len(json.loads((folder / "index.json").read_text()))
    assert rows == len(seen) and seen.count(texts[-1]) == rows // 2 and rows >= 8
    assert set(seen) - {texts[-1]} <= set(texts[:-1])


FINE_TUNE = ["--init", "base", "--copies_from", "t", "--obstacle", CLUTTER, "--goal_free", "--palette", "6",
             "--min_target_sep", "0.25", "--targets", "4", "4", "--reach", "0.3", "0.55", "--val_demos", "2",
             "--goal_dropout", "0.25", "--steps", "2", "--batch", "4", "--log_every", "1", "--eval_steps", "1",
             "--eval_trials", "2", "--scene_on_device"]


def test_a_fine_tune_of_a_picture_base_reuses_its_task_modules_scenes(tmp_path, monkeypatch, capsys):
    """train_policy.py --init <a post-fusion picture base> --copies_from <its task module>: the module's
    demonstrations (its draws, read back: nothing drawn anew) and rigid copies, read from its store (nothing encoded
    anew), the base's inputs kept (no new head),
    and the scorer's layouts shown by their goal's colour; a draw unlike the module's is refused, and so is a store
    without every row the fine-tune's draws need (nothing is encoded anew: the draws would differ from the module's)."""
    from cursor_sa.policy import load_policy
    from train import train_policy

    texts, seen = _picture_base(tmp_path, monkeypatch)
    _user_on_base()
    _task_on_base(tmp_path / "store")
    seen.clear()
    capsys.readouterr()
    ft = FINE_TUNE
    def drawn_anew(*a, **k):
        raise AssertionError("the fine-tune drew its layouts anew")

    monkeypatch.setattr(train_policy, "layouts_for", drawn_anew)
    train_policy.main(["--name", "ft", "--n_demos", "2", *ft])
    out = capsys.readouterr().out
    assert out.count(" 0 newly encoded") == 2 and len(seen) == 2 and texts[-1] not in seen
    config = load_policy(tmp_path / "policies" / "ft").config
    assert (config.scene_source, config.prompts, config.goal_readout) == ("vlm_prefix", texts, True)
    with pytest.raises(SystemExit):
        train_policy.main(["--name", "other", "--n_demos", "3", *ft])
    (tmp_path / "store").rename(tmp_path / "elsewhere")
    seen.clear()
    with pytest.raises(SystemExit, match="not in the task module's store"):
        train_policy.main(["--name", "unmatched", "--n_demos", "2", *ft])
    assert not seen


def test_a_fine_tunes_tokens_go_on_the_device_after_the_encoder_and_only_when_they_fit(tmp_path, monkeypatch, capsys):
    """train_policy.py --scene_on_device: the splits' tokens are loaded onto the device once the encoder has left it
    (pi0.5 and a task's tokens do not fit on one card together), and only when they fit there beside the training;
    otherwise every batch stays gathered from the store, and the fine-tune trains all the same."""
    from _view_stub import TokenStub
    from cursor_sa.demos import DemoSampler
    from train import train_policy

    _picture_base(tmp_path, monkeypatch)
    _user_on_base()
    _task_on_base(tmp_path / "store")
    events, hold = [], DemoSampler.hold
    monkeypatch.setattr(TokenStub, "close", lambda self: events.append("the encoder leaves"))
    monkeypatch.setattr(DemoSampler, "hold", lambda self, device: (events.append("a split is held"), hold(self, device))[1])
    capsys.readouterr()
    train_policy.main(["--name", "roomy", "--n_demos", "2", *FINE_TUNE])
    assert events == ["the encoder leaves", "a split is held", "a split is held"]
    assert "scene tokens held on" in capsys.readouterr().out
    monkeypatch.setattr(train_policy, "device_free", lambda device: 2**20)  # 1 MiB free: no room beside the training
    train_policy.main(["--name", "tight", "--n_demos", "2", *FINE_TUNE])
    assert events[3:] == ["the encoder leaves"]
    assert "scene tokens gathered from the store" in capsys.readouterr().out
    assert (tmp_path / "policies" / "tight" / "train_log.json").exists()


def test_a_fine_tune_on_a_time_budget_takes_its_modules_demonstrations(tmp_path, monkeypatch):
    """The curve (Fig. 2c): a task module trained on a time budget (--demo-seconds) and its fine-tune given the same
    budget (--demo_seconds with --copies_from): the budget says which demonstrations, so no count is compared;
    another budget is refused."""
    import functools

    from train import train_policy

    _picture_base(tmp_path, monkeypatch)
    _user_on_base()
    monkeypatch.setattr(train_adapter, "budget_demos", functools.partial(train_adapter.budget_demos, chunk=4))
    _task_on_base(tmp_path / "store", demos=("--demo-seconds", "3"))
    held = json.loads((tmp_path / "t" / "train_log.json").read_text())["args"]["n_demos"]
    ft = ["--init", "base", "--copies_from", "t", "--obstacle", CLUTTER, "--goal_free", "--palette", "6",
          "--min_target_sep", "0.25", "--targets", "4", "4", "--reach", "0.3", "0.55", "--val_demos", "2",
          "--goal_dropout", "0.25", "--steps", "1", "--batch", "4", "--log_every", "1"]
    train_policy.main(["--name", "ft", "--demo_seconds", "3", *ft])
    made = json.loads((tmp_path / "policies" / "ft" / "train_log.json").read_text())["args"]
    assert (made["demo_seconds"], made["n_demos"]) == (3.0, held)
    with pytest.raises(SystemExit):
        train_policy.main(["--name", "other", "--demo_seconds", "4", *ft])
