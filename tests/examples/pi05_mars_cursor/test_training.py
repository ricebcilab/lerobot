"""The adapter trainer (train/train_adapter.py): its data, one tiny run per end-to-end path the shipped studies use (a
module fixture's user module, its closed-loop recalibration and a disc task module; the image module with jitter and
rigid copies; the user module on a fine-tuned policy) and the parser's refusals. The pooled, two-view, reduced-token
and teacher variants, which no shipped sweep uses, have no tiny run here (their parser rules are still checked).
The losses are pinned against the cursor reference in test_steering_equivalence.py."""

import functools
import json

import numpy as np
import pytest
import torch

from cursor_sa import config
from lerobot.teleoperators.readout import Readout, corruption_spec
from lerobot.envs.cursor import TaskConfig, obstacle_spec, sample_layouts
from cursor_sa.demos import demo_positions, make_demos
from cursor_sa.policy import FlowPolicy, load_policy
from lerobot.teleoperators.readout import DEADBAND
from lerobot.policies.steering import AdapterModules, LearnedTaskModule, LearnedUserModule, active_rows
from train import train_adapter
from _view_stub import ViewStub

COMMON = ["--n-demos", "60", "--val-demos", "40", "--steps", "4", "--log-every", "2", "--batch", "8"]
ROT = ["--corruption", "{rotation_deg: 60}"]
TASK = ["--kind", "task", "--user-module", "u", *ROT]
DISC = "{kind: disc, radius: 0.03, along: 0.5}"  # the disc task module's (and so the teacher's) task
IMAGE = "{kind: disc, radius: 0.08, along: 0.5}"
RING = "{kind: ring, around: goal, gap_angle: [15, 30]}"
CNN = ["--token-source", "cnn", "--render-size", "64"]
VIEWS = ["--token-source", "vlm_views", "--render-size", "56", "--scene-rank", "2", "--view-affine", "0.5", "--token-drop", "0.3",
         "--frozen-noise", "--render-workers", "0"]


def _args(*argv):
    return train_adapter.parse_args(list(argv))


def _log(root, name):
    return json.loads((root / name / "train_log.json").read_text())["log"]


def _recording(monkeypatch, name):
    """Wrap train_adapter.<name>: the list every call's result lands in, and the real function."""
    calls, real = [], getattr(train_adapter, name)
    monkeypatch.setattr(train_adapter, name, lambda *a, **k: calls.append(real(*a, **k)) or calls[-1])
    return calls, real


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


def test_expert_data_serves_the_pushes_cores_and_frozen_noise():
    policy = FlowPolicy().eval()
    args = _args("--name", "x", "--corruption", "{scale: [1.0, 0.25]}", "--n-demos", "40", "--val-demos", "10", "--frozen-noise")
    data = train_adapter.expert_splits(args, None, policy, "cpu", np.random.default_rng(0), *corruption_spec(args.corruption))
    train = data["train"]
    obs, chunk, push, core, i, k = train.sample(400)
    torch.testing.assert_close(core, torch.clamp(push * torch.tensor([1.0, 0.25]), -1, 1))  # the core is M @ push
    goal = obs["targets"][torch.arange(len(i)), train.sampler.goal[i].float().argmax(1)]
    moving = push.norm(dim=-1) > 0.99  # full deflection: far from the goal, where the push points
    assert moving.any() and (torch.nn.functional.cosine_similarity(push, goal - obs["pos"], dim=-1)[moving] > 0.999).all()
    assert train.noise is not None and data["val"].noise is None  # validation keeps fresh commands
    sigma, active = torch.ones(len(i)), active_rows(push, DEADBAND)
    served = train_adapter.bci_command(policy, core, sigma, train.noise_at(i, k))
    torch.testing.assert_close(served, train_adapter.bci_command(policy, core, sigma, train.noise_at(i, k)))  # one draw per step
    assert active.any() and not torch.allclose(served[active], train_adapter.bci_command(policy, core, sigma)[active])
    # a curl's core is its velocity driven from rest by the pushes in turn (the readout's core), not M @ push
    args = _args("--name", "x", "--corruption", "{curl: 20, tau: 0.1}", "--n-demos", "10", "--val-demos", "4")
    _, curl = corruption_spec(args.corruption)
    curled = train_adapter.expert_splits(args, None, policy, "cpu", np.random.default_rng(0), None, curl)["train"]
    torch.testing.assert_close(curled.core, torch.as_tensor(Readout(curl=curl).core(curled.push.numpy()), dtype=torch.float32))
    assert not torch.allclose(curled.core, curled.push, atol=1e-2)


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


def test_a_time_budget_keeps_the_demonstrations_that_fit_in_it():
    """--demo-seconds: as many of the task's demonstrations as fit in the budget, each taking its duration up to the
    goal's selection; a larger budget extends the same draw, and about a quarter of it is without the obstacle."""
    args = _args("--name", "x", "--corruption", "{scale: [1.0, 0.25]}")
    ring = obstacle_spec({"kind": "ring", "around": "goal", "gap_angle": [15, 30]})
    (small, task, _, small_lengths), (large, _, _, large_lengths) = (
        train_adapter.budget_demos(args, ring, np.random.default_rng(0), s, p_free=0.25, chunk=16) for s in (12.0, 40.0))
    n = len(small)
    assert 0 < n < len(large)
    assert small_lengths.sum() * task.dt <= 12.0 < large_lengths[:n + 1].sum() * task.dt  # all that fit and no more
    np.testing.assert_array_equal(small.start, large.start[:n])  # the same draw, extended
    np.testing.assert_array_equal(small_lengths, large_lengths[:n])
    assert 0 < (~large.obstacle_mask.any(1)).mean() < 0.5


def test_move_pictures_moves_a_share_and_fills_with_the_background():
    images = np.full((200, 3, 32, 32), 255, np.uint8)
    images[:, :, 12:20, 12:20] = 0  # a dark square on the picture's centre
    out, moved = train_adapter.move_pictures(images, np.random.default_rng(0), 0.5)
    assert out.shape == images.shape and out.dtype == np.uint8 and 60 < moved.sum() < 140
    assert np.array_equal(out[~moved], images[~moved]) and not np.array_equal(out[moved], images[moved])
    assert (out[:, :, 0, 0] == 255).all() and (out[:, :, -1, -1] == 255).all()  # the uncovered border is background
    ys, xs = np.mgrid[:32, :32]
    for img in out[moved][:20]:
        w = 255.0 - img[0]
        assert abs((w * ys).sum() / w.sum() - 15.5) <= 2.2 and abs((w * xs).sum() / w.sum() - 15.5) <= 2.2  # 5% of 32 px, and some blur
    again, moved2 = train_adapter.move_pictures(images, np.random.default_rng(0), 0.5)
    assert np.array_equal(again, out) and np.array_equal(moved2, moved)
    assert not train_adapter.move_pictures(images, np.random.default_rng(0), 0.0)[1].any()


def test_the_frame_table_is_the_same_rendered_in_a_process_pool(monkeypatch):
    """--render-workers 2 renders the chunks in spawned processes: the same frame table as rendering in-process, the
    pictures' moves and the reduction's sample drawn in the trainer either way; --scene-rank 0 keeps the full width."""
    monkeypatch.setattr(train_adapter, "VIEW_CHUNK", 8)
    monkeypatch.setattr(train_adapter, "REDUCTION_SAMPLE", 16)
    args = _args(*TASK, "--obstacle", IMAGE, "--name", "x", *VIEWS, "--view-stride", "4")
    rng = np.random.default_rng(0)
    layouts, task = train_adapter.layouts_for(args, args.obstacle, rng, 6, args.p_free)
    actions, lengths = make_demos(rng, layouts, task, allow_failed=True)
    tables, cuda = {}, torch.cuda.is_available()
    for workers in (2, 0):
        args.render_workers = workers
        cpu_state, cuda_state = torch.get_rng_state(), torch.cuda.get_rng_state_all() if cuda else []
        tables[workers] = train_adapter.view_frames(args, layouts, actions, lengths, ViewStub(), "cpu", affine_rng=np.random.default_rng(1))
        assert torch.equal(torch.get_rng_state(), cpu_state)  # the encoder's draws left torch's streams alone
        assert all(torch.equal(a, b) for a, b in zip(torch.cuda.get_rng_state_all() if cuda else [], cuda_state, strict=True))
    (pooled, start, info), (inline, start0, info0) = tables[2], tables[0]
    assert info["frames"] == len(inline) > 2 * 8 and info["moved"] == info0["moved"] > 0  # several chunks through the pool
    assert torch.equal(pooled, inline) and np.array_equal(start, start0) and pooled.shape[1:] == (512, 2)
    args.scene_rank = 0
    full, _, info = train_adapter.view_frames(args, layouts, actions, lengths, ViewStub(), "cpu")
    assert full.shape == (info["frames"], 512, 2048) and info["kept"] is None and info["reduction"] is None and info["moved"] == 0


def test_a_user_module_trains_and_recalibrates_closed_loop(trained):
    ckpt = torch.load(trained / "u" / "adapter.pt")
    assert ckpt["kind"] == "user" and ckpt["meta"]["obstacle"] is None and ckpt["meta"]["args"]["corruption"] == {"rotation_deg": 60}
    assert [ckpt["meta"][k] for k in ("jitter", "jitter_steps", "rigid_motions", "rigid_kept")] == [None] * 4  # the task module's flags
    assert AdapterModules.load(trained / "u" / "adapter.pt").kind == "user"
    log = _log(trained, "u")
    assert len(log) == 2 and {"heading_cos_none", "heading_cos_user"} <= set(log[-1])
    # recalibrated closed loop: the initial module runs the open-field trials, their states join the batches
    args = torch.load(trained / "u_cl" / "adapter.pt")["meta"]["args"]
    assert args["closed_loop"] == ["u"] and args["closed_loop_mix"] == 0.5
    assert {"heading_cos_user", "closed_heading_cos_none", "closed_heading_cos_user"} <= set(_log(trained, "u_cl")[-1])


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


def test_a_disc_task_module_trains_with_the_user_module_in_the_loop(trained):
    final = torch.load(trained / "t" / "adapter.pt")
    meta = final["meta"]
    assert final["kind"] == "task" and meta["obstacle"]["kind"] == "disc" and meta["args"]["user_module"] == "u"
    assert meta["token_geometry"] == "absolute" and "token_geometry" not in final["config"]
    assert (meta["jitter"], meta["jitter_steps"], meta["rigid_motions"], meta["rigid_kept"]) == (0.0, 4, 0, None)  # off, and said so
    assert isinstance(AdapterModules.load(trained / "t" / "adapter.pt").task, LearnedTaskModule)
    log = _log(trained, "t")
    assert {"val_fm", "chunk_collision_hidden", "chunk_collision_policy_given", "collide_user", "collide_composed"} <= set(log[-1])
    assert all(np.isfinite(row[k]) and row[k] >= 0 for row in log for k in ("train_fm", "train_field")), log  # the loss parts
    for n in (2, 4):  # --save-every 2: the module at each of those steps, as a sibling
        step = torch.load(trained / f"t_step{n}" / "adapter.pt")
        assert step["meta"]["step"] == n and step["config"] == final["config"] and "step" not in meta
        assert {k: v for k, v in step["meta"].items() if k != "step"} == meta
        assert AdapterModules.load(trained / f"t_step{n}" / "adapter.pt").task is not None
        same = all(torch.equal(step["state_dict"][k], v) for k, v in final["state_dict"].items())
        assert same == (n == 4)  # the module as it was at that step


def test_an_image_module_trains_on_jittered_and_moved_copies(trained, monkeypatch, capsys):
    """The image path (cnn, relative geometry) with --jitter and --rigid-motions: copies of the train split's
    demonstrations moved rigidly (their pushes moved with them, not recomputed), the jitter on its sampler only."""
    (splits, _), (made, _) = _recording(monkeypatch, "expert_splits"), _recording(monkeypatch, "augment_demos")
    pushed, real_pushes = _recording(monkeypatch, "expert_pushes")
    capsys.readouterr()
    train_adapter.train(_args(*TASK, "--obstacle", IMAGE, "--name", "t_aug", *CNN, "--token-geometry", "relative", "--jitter", "0.02",
                              "--jitter-steps", "3", "--rigid-motions", "2", *COMMON))
    out = capsys.readouterr().out.splitlines()
    ckpt = torch.load(trained / "t_aug" / "adapter.pt")
    cfg, meta = ckpt["config"], ckpt["meta"]
    assert (cfg["token_source"], cfg["image_size"], cfg["token_geometry"]) == ("cnn", 64, "relative") and "scene_pos" not in ckpt["state_dict"]
    assert (meta["token_source"], meta["token_geometry"], meta["teacher"], meta["teacher_demos"], meta["scene_center"]) == ("cnn", "relative", None, None, None)
    assert (meta["scene_store"], meta["scene_rank"], meta["args"]["scene_rank"]) == (None, None, None) and "scene_rank" not in cfg
    assert AdapterModules.load(trained / "t_aug" / "adapter.pt").task.token_geometry == "relative"
    assert {"val_fm", "chunk_collision_hidden", "collide_composed"} <= set(_log(trained, "t_aug")[-1])
    assert (meta["jitter"], meta["jitter_steps"], meta["rigid_motions"]) == (0.02, 3, 2) and type(meta["rigid_kept"]) is int
    (layouts, actions, lengths, kept, _), = made  # the val split never augments
    assert 0 < kept.sum() == meta["rigid_kept"] <= 2 * 60 and [len(p) for p in pushed] == [60, 40]  # train's originals, then val: no copy's
    train, val = splits[-1]["train"], splits[-1]["val"]
    assert train.sampler.jitter == 0.02 and train.sampler.jitter_steps == 3 and val.sampler.jitter == 0.0
    assert len(train.sampler.lengths) == len(train.sampler.scene["cnn"]) == 60 + kept.sum() and len(val.sampler.lengths) == 40  # every copy rendered
    push = train.push.cpu().numpy()  # the split sits on the training device
    origin, dots = np.repeat(np.arange(60), kept), (push * actions).sum(-1)
    assert (np.abs(dots[60:]).sum(1) > 0).all() and np.allclose(dots[60:], dots[origin], atol=1e-6)  # a rigid motion keeps push . action
    fresh = real_pushes(layouts, demo_positions(layouts, actions))
    assert np.allclose(push[:60], fresh[:60], atol=1e-6) and not np.allclose(push[60:], fresh[60:], atol=1e-3)  # a copy's are its original's moved
    assert f"train: 60 demonstrations and {kept.sum()} moved copies ({kept.min()}-{kept.max()} per demonstration)" in out
    seconds = f"train: 60 demonstrations ({lengths[:60].sum() * TaskConfig().dt:.0f} s of demonstrating)"
    assert any(line.startswith(seconds) for line in out), out  # the originals' seconds, not the copies'


def test_the_teacher_loop_is_guarded(trained, monkeypatch):
    policy = _base_policy()

    def demos(*argv):
        args = _args(*TASK, "--name", "s", "--teacher-chunk", "8", *argv)
        return train_adapter.teacher_demos(args, args.obstacle, policy, "cpu", np.random.default_rng(0), 4, args.p_free)

    with pytest.raises(ValueError, match="obstacle"):  # the teacher was trained on a disc
        demos("--obstacle", RING, "--teacher", "t")
    meta = dict(obstacle={"kind": "disc", "radius": 0.03, "along": 0.5})
    AdapterModules.save_module(LearnedTaskModule(horizon=16, token_source="cnn", image_size=64), trained / "t_cnn" / "adapter.pt", "task", meta=meta)
    with pytest.raises(ValueError, match="discs"):  # an image module is not a teacher
        demos("--obstacle", DISC, "--teacher", "t_cnn")
    calls = []
    monkeypatch.setattr(train_adapter, "run_trials", lambda arm, layouts, *a, **k: calls.append(len(layouts)) or [dict(outcome="timeout", path=[[0.0, 0.0]])] * len(layouts))
    with pytest.raises(RuntimeError, match="hits"):
        demos("--obstacle", DISC, "--teacher", "t")
    assert sum(calls) == 88  # 20 * 4 + 8 layouts drawn, then the cap


STORED = ["--token-source", "vlm_image", "--render-size", "32", "--rigid-motions", "1", *COMMON]


def test_a_fine_tune_on_a_time_budget_keeps_its_best_scored_weights(trained, monkeypatch):
    """train_policy.py --init fine-tunes a trained policy for an obstacle task (its architecture and units, an obstacle
    head added); --demo_seconds draws the demonstrations as the adapter trainer does (a task module given the same
    budget and seed gets the same ones); --eval_steps scores the EMA weights alone with the goal given and saves the
    best, without changing the training itself; a user module calibrates on the result with --model."""
    from train import train_policy
    monkeypatch.setattr(train_policy, "policy_path", lambda name: trained / name)
    monkeypatch.setattr(train_policy, "budget_demos", train_adapter.budget_demos)  # the small draw, as the adapter trainer's
    tiny = ["--val_demos", "10", "--steps", "4", "--batch", "16", "--log_every", "2", "--warmup", "2",
            "--goal_dropout", "0.25", "--targets", "4", "4", "--reach", "0.35", "0.5"]
    train_policy.main(["--name", "base", "--n_demos", "30", "--d_model", "32", "--layers", "1", "--heads", "2", *tiny])
    ft = ["--init", "base", "--obstacle", RING, "--demo_seconds", "12", *tiny]
    train_policy.main(["--name", "scored", *ft, "--eval_steps", "2", "--eval_trials", "4"])
    train_policy.main(["--name", "plain", *ft])
    base, scored = (load_policy(trained / n).model for n in ("base", "scored"))  # lerobot policy folders
    assert not any((trained / n / "policy.pt").exists() for n in ("base", "scored", "plain"))
    assert all((trained / "scored" / f"policy_{p}processor.json").is_file() for p in ("pre", "post"))  # its pipelines
    assert scored.config == {**base.config, "obstacle_tokens": True} and hasattr(scored, "obstacle_in")
    log, plain = (json.loads((trained / n / "train_log.json").read_text()) for n in ("scored", "plain"))
    assert log["args"]["init"] == "base" and log["args"]["obstacle"]["kind"] == "ring" and log["args"]["p_free"] == 0.25
    torch.testing.assert_close(scored.action_scale, base.action_scale)  # the base's units
    assert log["action_scale"] == pytest.approx(base.action_scale.item())
    assert [e["step"] for e in log["eval"]] == [2, 4]  # the step asked for and the last
    assert log["best_step"] == max(log["eval"], key=lambda e: (e["success"], e["step"]))["step"]
    for key in ("train", "val"):  # scoring left the training's random state alone
        assert [e[key] for e in log["log"]] == pytest.approx([e[key] for e in plain["log"]], rel=1e-4)
    assert "eval" not in plain
    assert log["args"]["eval_obstacle"] == log["args"]["obstacle"]  # scored on the task's own layouts by default
    args = _args(*TASK, "--obstacle", RING, "--name", "t", "--demo-seconds", "12", "--val-demos", "10")
    data = train_adapter.expert_splits(args, args.obstacle, FlowPolicy().eval(), "cpu", np.random.default_rng(args.seed),
                                       *corruption_spec(args.corruption), args.p_free)
    assert 0 < log["args"]["n_demos"] == args.n_demos == len(data["train"].sampler.lengths)
    monkeypatch.setattr(train_adapter, "policy_path", lambda name: trained / name)
    train_adapter.train(_args("--kind", "user", *ROT, "--model", "scored", "--name", "u_scored", *COMMON))
    assert torch.load(trained / "u_scored" / "adapter.pt")["meta"]["args"]["model"] == "scored"


def test_a_fine_tune_reads_the_task_modules_scene_and_trains_on_its_rigid_copies(trained, tmp_path, monkeypatch):
    """train_policy.py --token_source vlm_image --scene_from <module>: the policy reads the task module's view of the
    scene in place of obstacle tokens (its fixed reduction copied in, the module's picture size) and trains on the
    module's rigid copies of the demonstrations (its count, mirrored as its were); every split's scenes and the scored
    layouts get their tokens, and pi0.5 is closed before training."""
    from train import train_policy
    from lerobot.policies.steering.processor_steering import SCENE_VLM_PATH

    module = LearnedTaskModule(horizon=16, token_source="vlm_image", scene_dim=8, scene_tokens=16, image_size=224, scene_rank=4,
                               token_geometry="relative")
    module.set_reduction(torch.randn(module.scene_dim), torch.randn(module.scene_dim, 4))
    AdapterModules.save_module(module, tmp_path / "m" / "adapter.pt", "task", meta={})
    (tmp_path / "m" / "train_log.json").write_text(json.dumps({"args": {"rigid_motions": 1, "rigid_mirror": None, "vlm": SCENE_VLM_PATH}}))
    monkeypatch.setattr(train_policy, "adapter_path", lambda name: tmp_path / name / "adapter.pt")
    monkeypatch.setattr(train_policy, "adapter_dir", lambda name: tmp_path / name)
    monkeypatch.setattr(train_policy, "policy_path", lambda name: trained / name)
    rendered, closed = [], []

    class Encoder:  # pi0.5 stand-in
        def __init__(self, *a):
            pass

        def close(self):
            closed.append(len(rendered))

    def render(layouts, source, size, encoder):
        rendered.append((len(layouts), source, size))
        return np.random.default_rng(len(rendered)).standard_normal((len(layouts), module.scene_tokens, module.scene_dim)).astype(np.float16)

    monkeypatch.setattr(train_policy, "SceneEncoder", Encoder)
    monkeypatch.setattr(train_policy, "render_scene_array", render)
    tiny = ["--val_demos", "6", "--steps", "2", "--batch", "8", "--log_every", "2", "--warmup", "1", "--targets", "4", "4",
            "--reach", "0.35", "0.5", "--d_model", "32", "--layers", "1", "--heads", "2"]
    train_policy.main(["--name", "sbase", "--n_demos", "20", *tiny])
    autocast, loss = [], FlowPolicy.loss  # --bf16: every loss (the steps' and the val's) under bfloat16 autocast

    def recorded(self, *a):
        autocast.append(torch.is_autocast_enabled("cuda" if torch.cuda.is_available() else "cpu"))
        return loss(self, *a)

    monkeypatch.setattr(FlowPolicy, "loss", recorded)
    # a demo-time budget's copies: encoded ENCODE_CHUNK layouts at a time, the tokens past RESIDENT_SCENE_BYTES kept on the host
    samplers, sampler = [], train_policy.DemoSampler
    monkeypatch.setattr(train_policy, "DemoSampler", lambda *a, **k: samplers.append(sampler(*a, **k)) or samplers[-1])
    monkeypatch.setattr(train_policy, "ENCODE_CHUNK", 7)
    monkeypatch.setattr(train_policy, "RESIDENT_SCENE_BYTES", 0)
    # GPU_DUTY=0.5 (a GPU shared with a desktop): a pause as long as the work after every step and every encoded chunk
    pauses = []
    monkeypatch.setattr(train_policy.time, "sleep", pauses.append)
    monkeypatch.setenv("GPU_DUTY", "0.5")
    train_policy.main(["--name", "seen", "--init", "sbase", "--obstacle", IMAGE, "--n_demos", "10", "--token_source", "vlm_image",
                       "--scene_from", "m", "--eval_steps", "2", "--eval_trials", "3", "--bf16", *tiny])
    assert autocast and all(autocast)
    assert all(s.scene["vlm_image"].device.type == "cpu" for s in samplers) and len(samplers) == 2
    assert len(pauses) >= 2 + 3 and all(p >= 0 for p in pauses)  # the 2 steps and the encoded chunks
    policy = load_policy(trained / "seen").model
    assert (policy.scene_source, policy.scene_rank, policy.image_size, policy.obstacle_tokens) == ("vlm_image", 4, 224, False)
    torch.testing.assert_close(policy.scene_basis, module.scene_basis) and torch.testing.assert_close(policy.scene_mean, module.scene_mean)
    args = json.loads((trained / "seen" / "train_log.json").read_text())["args"]
    assert args["rigid_motions"] == 1 and args["rigid_mirror"] is True and 0 < args["rigid_kept"] <= 10
    n = 10 + args["rigid_kept"]
    chunks = [7] * (n // 7) + ([n % 7] if n % 7 else []) + [6, 3]
    assert [r[0] for r in rendered] == chunks and {r[1:] for r in rendered} == {("vlm_image", 224)}
    assert closed == [len(chunks)]  # after the scored layouts', before training


def test_a_user_module_on_a_policy_that_reads_the_scene_gives_it_its_scene(tmp_path, monkeypatch):
    """train_adapter.py --kind user --model <a policy with a scene_source> (a fine-tune reading the task module's
    tokens): every split's layouts carry that policy's scene tokens, reduced by its own reduction, so the reversals
    and the field see the scene; with --policy-scene-store DIR the full-width tokens stay in a disk store, and a later
    run on the same layouts (another user on the same seed) encodes none."""
    from cursor_sa import dataset
    from lerobot.policies.cursor_flow.modeling_cursor_flow import CursorFlowPolicy

    torch.manual_seed(0)
    policy = FlowPolicy(d_model=32, layers=1, heads=2, d_ff=64, action_scale=0.01, scene_source="vlm_image", scene_rank=4)
    policy.set_reduction(torch.randn(policy.scene_dim), torch.randn(policy.scene_dim, 4))
    CursorFlowPolicy.wrapping(policy).save_pretrained(tmp_path / "policies" / "sp")
    monkeypatch.setattr(train_adapter, "policy_path", lambda name: tmp_path / "policies" / name)
    monkeypatch.setattr(train_adapter, "adapter_dir", lambda name: tmp_path / name)
    monkeypatch.setattr(train_adapter, "adapter_path", lambda name: tmp_path / name / "adapter.pt")
    rendered, widths, closed = [], [], []

    class Encoder:  # pi0.5 stand-in
        def __init__(self, *a):
            pass

        def close(self):
            closed.append(len(widths))

    def render(layouts, source, size, encoder):
        rendered.append(len(layouts))
        return np.random.default_rng(len(layouts)).standard_normal((len(layouts), policy.scene_tokens, policy.scene_dim)).astype(np.float16)

    scene_context = FlowPolicy.scene_context
    monkeypatch.setattr(FlowPolicy, "scene_context", lambda self, obs, pos: widths.append(obs["scene"]["vlm_image"].shape[-1])
                        or scene_context(self, obs, pos))
    monkeypatch.setattr(train_adapter, "SceneEncoder", Encoder)
    monkeypatch.setattr(train_adapter, "render_scene_array", render)
    monkeypatch.setattr(dataset, "render_scene_array", render)
    argv = ["--kind", "user", *ROT, "--model", "sp", *COMMON]
    train_adapter.train(_args(*argv, "--name", "u"))
    assert rendered == [60, 40] and widths and set(widths) == {4} and closed == [0]  # pi0.5 gone before the first use
    store = ["--policy-scene-store", str(tmp_path / "store")]
    for name in ("u1", "u2"):
        train_adapter.train(_args(*argv, "--name", name, *store))
    assert rendered == [60, 40, 60, 40] and (tmp_path / "u2" / "adapter.pt").exists()


POOLED = ["--kind", "task", "--pooled", "POOLED", "--name", "x"]
VIEWS_TASK = [*TASK, "--obstacle", IMAGE, "--name", "x", "--token-source", "vlm_views"]
DISCS_TASK = [*TASK, "--obstacle", IMAGE, "--name", "x"]


@pytest.mark.parametrize("argv, outcome", [  # True: refused; else the parsed values. One case per kind of rule.
    (["--kind", "task", "--obstacle", IMAGE, *ROT, "--name", "x"], True),            # a task module needs its user module
    (["--kind", "user", "--obstacle", IMAGE, *ROT, "--name", "x"], True),           # a user module calibrates on the open field
    (["--kind", "user", *ROT, "--name", "x", "--cross-step-rank", "2", "--cross-step-dims", "1"], {"cross_step_dims": [1], "step_rank": None}),
    ([*POOLED, "--obstacle", IMAGE], True),                                        # --pooled carries its own obstacles
    ([*VIEWS_TASK, "--jitter", "0.02"], True),                                     # the picture would show the cursor elsewhere
    ([*DISCS_TASK, "--scene-rank", "8"], True),                                    # discs have no tokens
    ([*DISCS_TASK, "--token-source", "vlm_prefix", "--scene-rank", "8", "--scene-center", "no", "--scene-store", "s"],
     {"scene_rank": 8, "scene_center": "no", "scene_store": "s"}),
    ([*VIEWS_TASK], {"scene_rank": 256}),
])
def test_the_parser_refuses_what_makes_no_sense(argv, outcome, tmp_path):
    entries = {"POOLED": ROT[1]}
    for name, corruption in entries.items():
        (tmp_path / f"{name}.yaml").write_text(f"entries:\n  - {{obstacle: {IMAGE}, user_module: u, corruption: {corruption}}}\n")
    argv = [str(tmp_path / f"{a}.yaml") if a in entries else a for a in argv]
    if outcome is True:
        with pytest.raises(SystemExit):
            _args(*argv, *COMMON)
    else:
        args = _args(*argv, *COMMON)
        assert {k: getattr(args, k) for k in outcome} == outcome


def test_a_picture_only_base_trains_on_coloured_goal_free_layouts_and_reloads(tmp_path, monkeypatch):
    """train_policy.py --picture: no target tokens, the picture's full-width tokens and the colour prompts; the saved
    policy reloads with its prompts and samples a chunk; --picture refuses a task module's view."""
    from _view_stub import TokenStub
    from cursor_sa.policy import load_policy
    from cursor_sa.steering import observation
    from train import train_policy
    from lerobot.envs.cursor import render_layouts

    class Encoder(TokenStub):  # pi0.5 stand-in: picture tokens, and a word-embedding table
        def word_embeddings(self, texts):
            g = np.random.default_rng(0)
            return g.standard_normal((len(texts), 5, 2048)).astype(np.float16), np.ones((len(texts), 5), bool)

    monkeypatch.setattr(train_policy, "policy_path", lambda name: tmp_path / name)
    monkeypatch.setattr(train_policy, "SceneEncoder", Encoder)
    picture = ["--picture", "--goal_free", "--palette", "6", "--targets", "4", "4", "--reach", "0.3", "0.55",
               "--min_target_sep", "0.25"]
    train_policy.main(["--name", "base", *picture, "--n_demos", "16", "--val_demos", "8", "--steps", "3", "--batch", "8",
                       "--log_every", "3", "--d_model", "16", "--layers", "1", "--heads", "2", "--goal_readout",
                       "--curriculum", "1", "--goal_dropout", "0.25"])
    policy = load_policy(tmp_path / "base")
    assert (policy.config.target_tokens, policy.config.prompt_tokens, len(policy.config.prompts)) == (False, 5, 7)
    assert policy.config.goal_readout is True
    # the curriculum: every sample shows the goal for the first --curriculum steps, then the dropout ramps up as long again
    assert [train_policy.dropout_at(s, 0.25, 4) for s in (1, 4, 6, 8, 40)] == [0.0, 0.0, 0.125, 0.25, 0.25]
    assert train_policy.dropout_at(1, 0.25, 0) == 0.25
    task = TaskConfig(goal_free=True, palette=6, min_target_sep=0.25, min_reach=0.3, max_reach=0.55)
    lay = sample_layouts(np.random.default_rng(1), 1, 4, task)
    lay.scene = {"vlm_image": Encoder().image_tokens(render_layouts(lay))}
    obs = observation(lay, lay.start, np.zeros((1, 4, 2)), goal_given=True)
    assert torch.isfinite(policy.model.sample(obs)).all()
    with pytest.raises(SystemExit):
        train_policy.main(["--name", "x", *picture, "--token_source", "vlm_image", "--scene_from", "m"])


def test_a_post_fusion_base_encodes_each_demonstration_with_its_prompt_and_reloads(tmp_path, monkeypatch):
    """train_policy.py --picture --fusion post: pi0.5's prefix states of each demonstration's picture behind its own
    prompt (the goal's colour where shown, the generic prompt else, drawn per demonstration), no prompt tokens; the saved
    policy carries the prompts and samples a chunk from free-prompt tokens; the goal readout is refused with it."""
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
    train_policy.main(["--name", "post", *post, "--goal_dropout", "0.25", "--n_demos", "40", "--val_demos", "8",
                       "--steps", "3", "--batch", "8", "--log_every", "3", "--d_model", "16", "--layers", "1", "--heads", "2"])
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
    with pytest.raises(SystemExit):
        train_policy.main(["--name", "x", *post, "--goal_readout"])
