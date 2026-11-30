"""Matched full-trajectory two-obstacle imitation and shared-control evaluation."""

import argparse
import copy
import json
import time
from collections import defaultdict
from dataclasses import fields, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from holder_interventions import branch, source
from paired_obstacles import CHECKPOINT, REVISION, PairedGoalScene
from route_validation import (
    CONFIG_DIR,
    OUT as EVAL,
    Session,
    TrialSpec,
    load_experiment_settings,
    snapshot_download,
)
from train_visual_task import DemoChunks, LearnedTaskModule, episode, save_json

from lerobot.envs import preprocess_observation
from lerobot.policies.steering.modeling_steering import AdapterModules

OUT = Path("outputs/pi05_libero_full_route_training")
PAIRS = Path("outputs/pi05_libero_two_obstacle_pilot/pairs")
PROMPTS = {
    1: "put the bowl on the stove, avoiding any obstacles",
    8: "put the bowl on the plate, avoiding any obstacles",
}
SHARED = "put the bowl somewhere, avoiding any obstacles"


def capture(s, scene, operation, *args):
    frames, states, actions = [], [], []
    reset, step = scene.reset, scene.step
    obs = None

    def reset_obs(*a):
        nonlocal obs
        obs = reset(*a)
        return obs

    def execute(action):
        nonlocal obs
        if len(actions) % 10 == 0:
            frames.append(np.stack([obs["pixels"][k][0, ::-1, ::-1] for k in ("image", "image2")]))
            states.append(
                s.env_preprocessor(preprocess_observation(obs))["observation.state"][0].cpu().numpy()
            )
        actions.append(action.copy())
        obs, end, ok = step(action)
        return obs, end, ok

    with patch.object(scene, "reset", reset_obs), patch.object(scene, "step", execute):
        result = operation(s, scene, *args)
    return result, dict(
        action=actions, state=states, stride=10, **{f"frame_{i}": v for i, v in enumerate(frames)}
    )


def collect(s):
    s.adapter.load_modules(task_path=CHECKPOINT, device=s.policy.config.device)
    scene = PairedGoalScene(s.vec_env.envs[0], "two_obstacles")
    folder = OUT / "demos"
    folder.mkdir(exist_ok=True)
    rows = []
    for p in sorted(PAIRS.glob("*.npz")):
        r = json.loads(p.with_suffix(".json").read_text())
        dest = folder / p.name
        info = {"trial": p.stem, "goal": r["task_id"], "rescue": r["rescue"], "prompt": PROMPTS[r["task_id"]]}
        if not dest.exists():
            case = (TrialSpec(**{f.name: r[f.name] for f in fields(TrialSpec)}), r["route"], r["layout_seed"])
            (records, acts, hit, ok), data = capture(s, scene, source, case)
            win = next((b for b in r["branches"] if b["joint"]), None)
            t = win["start"] if win else sorted(records)[len(records) // 2]
            with np.load(p) as saved:
                match = (
                    t in records
                    and str(saved["state_hash"]) == records[t]["state_hash"]
                    and bool(hit) == bool(r["contact"])
                    and ok == r["success"]
                )
                if match and hit:
                    match = all(hit[k] == r["contact"][k] for k in ("step", "obstacle", "geom"))
                if match and win:
                    rr, data = capture(s, scene, branch, case, acts, records, t, saved["action"])
                    match = rr["joint"] and rr["end_step"] == win["end_step"]
                    if not match:
                        print("rescue replay differs", p.stem, rr, flush=True)
                elif not match:
                    print("source replay differs", p.stem, t, hit, ok, flush=True)
            if match and (win or (ok and not hit)):
                tmp = dest.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, **data)
                tmp.replace(dest)
            print("reconstruction", p.stem, dest.exists(), flush=True)
        rows.append(dict(info, accepted=dest.exists()))
    save_json(OUT / "dataset.json", rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["collect", "task", "expert", "eval", "fc"])
    parser.add_argument("--updates", type=int, default=1000)
    a = parser.parse_args()
    if a.updates < 1:
        parser.error("--updates must be positive")
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_experiment_settings(CONFIG_DIR / "visual_task.yaml", {}).session
    cfg.control.n_reversal_steps, cfg.control.pinned_steps = 4, 10
    if a.stage == "fc":
        cfg.control.mode = "shared_flow_control"
        cfg.control.ic_gain = 3.0
        cfg.control.tau = 10
        cfg.control.zeroed_dims = ["rotation"]
    if a.stage == "collect":
        cfg = replace(cfg, policy_operator=replace(cfg.policy_operator, let_go_cosine=None))
    path = snapshot_download(cfg.policy_path, revision=REVISION, local_files_only=True)
    s = Session(replace(cfg, policy_path=path, n_action_steps=10, headless=True))
    try:
        s.policy.requires_grad_(False).eval()
        s.set_scene("libero_goal", 1)
        if a.stage == "collect":
            collect(s)
        elif a.stage in ("eval", "fc"):
            evaluate(s, fc=a.stage == "fc")
        else:
            train(s, a.stage, updates=a.updates)
    finally:
        s.close()


def windows(updates=1000):
    rows = [r for r in json.loads((OUT / "dataset.json").read_text()) if r["accepted"]]
    prompts = {}
    groups = defaultdict(list)
    for r in rows:
        p = OUT / "demos" / (r["trial"] + ".npz")
        prompts[p] = r["prompt"]
        groups[r["goal"], r["rescue"]].append(p)
    assert len(groups) == 4
    dataset = DemoChunks(sorted(prompts), 50, prompts)
    rng = np.random.default_rng(0)
    schedule = []
    for _ in range(updates):
        batch = []
        for key in sorted(groups):
            paths = groups[key]
            p = paths[rng.integers(len(paths))]
            i = int(rng.integers(len(dataset.states[p])))
            batch.append((p, i, 10 * i))
        schedule.append(batch)
    return dataset, schedule


def new_task(device):
    return LearnedTaskModule(
        horizon=50,
        n_dims=3,
        d=64,
        heads=4,
        layers=1,
        camera_stage="post",
        **LearnedTaskModule.spec("pi05_cameras"),
    ).to(device)


def expert_parameters(policy):
    """The action transformer and its projections. The causal LM vocabulary head is unused."""
    return {
        n: p
        for n, p in policy.named_parameters()
        if n.startswith(
            (
                "model.paligemma_with_expert.gemma_expert.model.",
                "model.action_in_proj.",
                "model.action_out_proj.",
                "model.time_mlp_in.",
                "model.time_mlp_out.",
            )
        )
    }


def save_weights(arm, task, params, path):
    tmp = path.with_suffix(".tmp")
    if arm == "task":
        AdapterModules.save_module(task, tmp, "task", {"revision": REVISION, "training": "full_two_obstacle"})
    else:
        torch.save({n: p.detach().cpu() for n, p in params.items()}, tmp)
    tmp.replace(path)


def load_expert(policy, path):
    weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    params = expert_parameters(policy)
    assert weights.keys() == params.keys()
    with torch.no_grad():
        for n, p in params.items():
            p.copy_(weights[n])


def train(s, arm, *, updates=1000):
    dataset, schedule = windows(updates)
    torch.manual_seed(0)
    device = s.policy.config.device
    model = s.policy.model
    task = new_task(device) if arm == "task" else None
    if task is None:
        params = expert_parameters(s.policy)
        for p in params.values():
            p.requires_grad_(True)
        model.paligemma_with_expert.train_expert_only = True
        s.policy.train()
        s.policy.config.mask_padded_actions = True
        model.gradient_checkpointing_enable()
    else:
        params = dict(task.named_parameters())
    # FP32 AdamW master weights retain updates smaller than a BF16 rounding unit.
    # Keep dense expert Adam moments and master gradients in host RAM on a 16 GB GPU.
    masters = [
        p.detach().to("cpu", torch.float32).requires_grad_() if task is None else p for p in params.values()
    ]
    opt = torch.optim.AdamW(masters, lr=3e-4 if task else 2.5e-5, foreach=False)
    dest = OUT / (arm + ".pt")
    start = time.monotonic()
    log = []
    torch.cuda.reset_peak_memory_stats()
    for step, items in enumerate(schedule, 1):
        opt.zero_grad(set_to_none=True)
        for p in params.values():
            p.grad = None
        total = 0.0
        # Accumulate the four windows with equal weight per valid action position.
        valid_total = sum(min(50, len(dataset.actions[p]) - offset) for p, i, offset in items)
        for row in items:
            raw, mask = dataset.collate([(dataset, row)])
            batch = s.preprocessor(raw)
            mask = mask.to(device)
            if task is None:
                batch["action_is_pad"] = ~mask
                loss, _ = s.policy(batch)
            else:
                acts = s.policy.prepare_action(batch)
                vel, patches = s.policy.camera_field(batch, stage="post")
                loss = task.pi05_field_loss(
                    vel,
                    patches,
                    acts,
                    model.sample_noise(acts.shape, device),
                    model.sample_time(1, device),
                    mask,
                    0.01,
                )
            loss = loss * (int(mask.sum()) / valid_total)
            loss.backward()
            total += loss.detach().item()
        for p, m in zip(params.values(), masters, strict=True):
            if m is not p and p.grad is not None:
                m.grad = p.grad.to(m)
                p.grad = None
        grad = torch.nn.utils.clip_grad_norm_(masters, 1.0, error_if_nonfinite=True)
        assert grad > 0 and not any(
            p.grad is not None for p in model.paligemma_with_expert.paligemma.parameters()
        )
        opt.step()
        with torch.no_grad():
            for p, m in zip(params.values(), masters, strict=True):
                if m is not p:
                    p.copy_(m)
        if step == 1 or step % 100 == 0 or step == updates:
            print(arm, step, total, flush=True)
            log.append({"step": step, "loss": total, "seconds": time.monotonic() - start})
            save_json(
                OUT / (arm + "_log.json"),
                {
                    "samples": step * 4,
                    "parameters": sum(p.numel() for p in params.values()),
                    "peak_bytes": torch.cuda.max_memory_allocated(),
                    "history": log,
                },
            )
        if step == updates:
            save_weights(arm, task, params, dest)
        elif step == 1000:
            save_weights(arm, task, params, OUT / f"{arm}_1000.pt")
        if step == 1:
            path = OUT / f"{arm}_smoke.pt"
            save_weights(arm, task, params, path)
            if task is None:
                load_expert(s.policy, path)
            else:
                check = AdapterModules.read_checkpoint(path, mmap=True)
                new_task("cpu").load_state_dict(check["state_dict"])
            path.unlink()


def evaluate(s, *, fc=False):
    import contextlib

    folder = OUT / ("eval_fc" if fc else "eval")
    folder.mkdir(exist_ok=True)
    scene = PairedGoalScene(s.vec_env.envs[0], "two_obstacles")
    schedule = json.loads((EVAL / "manifest.json").read_text())["schedule"]
    results = {}
    arms = ("base", "expert") if fc else ("base", "task", "expert")
    for arm in arms:
        if arm == "task":
            s.adapter.load_modules(task_path=OUT / "task.pt", device=s.policy.config.device)
        else:
            s.adapter.task = None
        operator = s.policy
        if arm == "expert":
            tuned = {id(p) for p in expert_parameters(operator).values()}
            # Only the fine-tuned parameters need a second copy on the GPU.
            executor = copy.deepcopy(
                operator, {id(p): p for p in operator.parameters() if id(p) not in tuned}
            )
            load_expert(executor, OUT / "expert.pt")
            s.policy = executor.eval()
            s._steering = None

        def operator_chunk(obs, prompt, operator=operator):
            with torch.inference_mode(), s.autocast_ctx:
                return operator.predict_action_chunk(s.policy_batch(obs, prompt))

        for mode in (("active",) if fc else ("auto", "active")):
            rows = []
            with contextlib.ExitStack() as stack:
                if mode == "auto":
                    stack.enter_context(patch.object(s, "_refresh_operator"))
                    stack.enter_context(patch.object(s, "chunk_command", return_value=torch.zeros(1, 3)))
                else:
                    stack.enter_context(patch.object(s, "policy_chunk", operator_chunk))
                for i, item in enumerate(schedule):
                    for g in PROMPTS:
                        path = folder / f"{arm}-{mode}-{i}-{g}.json"
                        if not path.exists():
                            spec = replace(TrialSpec(**item["spec"]), task_id=g)
                            r, _ = episode(
                                s,
                                scene,
                                spec,
                                item["holder"],
                                item["seed"],
                                "visual",
                                prompt=PROMPTS[g] if mode == "auto" else SHARED,
                            )
                            ref = json.loads((EVAL / f"{i}-{g}-B.json").read_text())
                            assert (
                                r["initial_state_hash"] == ref["initial_state_hash"]
                                and scene.image_hash == ref["image_hash"]
                            )
                            r.update(
                                layout=i,
                                goal=g,
                                model=arm,
                                input_mode=mode,
                                image_hash=scene.image_hash,
                                route_object="utensil_holder" if item["holder"] == g else "pepper_mill",
                            )
                            if fc:
                                r.update(controller=s.mode, zeroed_dims=s.zeroed_dims, **s.metrics())
                            save_json(path, r)
                        rows.append(json.loads(path.read_text()))

            def counts(rr, mode=mode):
                scores = {k: sum(r[k] for r in rr) for k in ("joint", "success", "violation")}
                gained = lost = 0
                for r in rr:
                    ref = json.loads((folder / f"base-{mode}-{r['layout']}-{r['goal']}.json").read_text())
                    gained += r["joint"] and not ref["joint"]
                    lost += ref["joint"] and not r["joint"]
                return dict(trials=len(rr), **scores, paired={"gained": gained, "lost": lost})

            metrics = counts(rows)
            for key in ("goal", "route_object"):
                metrics[key] = {
                    str(v): counts([r for r in rows if r[key] == v]) for v in sorted({r[key] for r in rows})
                }
            results[f"{arm}-{mode}"] = metrics
            save_json(OUT / ("results_fc.json" if fc else "results.json"), results)
            print(arm, mode, metrics, flush=True)


if __name__ == "__main__":
    main()
