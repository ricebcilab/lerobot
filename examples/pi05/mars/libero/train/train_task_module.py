#!/usr/bin/env python
"""Train a MARS task module for pi0.5 on LIBERO from demonstrations (README, "Obstacles: a task module").

The task module T(x_t, t, v; cameras) gives a matrix A and a bias b for each step of the chunk, and the policy's
translation velocity v becomes A v + b in the FORWARD pass, the policy itself frozen. It reads the two camera
views as the frozen language model leaves them after reading images and instruction together (512 tokens,
`PI05Policy.camera_field`), so it sees the scene the policy sees, and it reuses the prefix pass the action expert
attends to.

Fitted by flow matching on the demonstrated translations, in pi0.5's time convention (t = 1 noise, t = 0 action):

    A v(x_t, t) + b = noise - action,   x_t = (1 - t) action + t noise,   t ~ pi0.5's own time distribution

on the steps a demonstration executed, with `LAMBDA_ID` times the squared distance of (A, b) from the identity map.
Every update takes one example from each (goal, rescue) group of the demonstrations (`demos.py`), each
weighted by the steps it executed.

    ./run.sh python examples/pi05/mars/libero/train/train_task_module.py --config study_obstacles.yaml \
        --out examples/pi05/mars/checkpoints/adapters/libero_obstacles/n32_s0 --budget 32 --steps 2000

Writes <out>/task.pt (load it with `control.reversal_adapter: {task: <out>/task.pt}`) and train_log.json (the
demonstrations used, the parameter count, the loss and the seconds elapsed at every `--log-every` updates).
`finetune_expert.py` is the baseline on the same demonstrations and the same examples.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the example's folder

from demos import Demonstrations, add_arguments, chosen_rows  # noqa: E402

from lerobot.policies.steering import AdapterModules, LearnedTaskModule  # noqa: E402

LAMBDA_ID = 0.01  # the pull of (A, b) toward the identity map
LR = 3e-4


def build_task_module(horizon: int) -> LearnedTaskModule:
    """The study's task module: one 64-wide attention layer over the camera tokens, on the translation."""
    return LearnedTaskModule(
        horizon=horizon,
        n_dims=3,
        d=64,
        heads=4,
        layers=1,
        camera_stage="post",
        **LearnedTaskModule.spec("pi05_cameras"),
    )


def train(args) -> None:
    from config import CONFIG_DIR, load_experiment_settings
    from session import Session

    config = args.config if Path(args.config).exists() else CONFIG_DIR / args.config
    settings = load_experiment_settings(config, {}, args.sets)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = chosen_rows(args)
    session = Session(settings.session)
    try:
        policy = session.policy.requires_grad_(False).eval()
        model, device = policy.model, policy.config.device
        demos = Demonstrations(args.demos, rows, policy.config.chunk_size)
        schedule = demos.balanced_schedule(args.steps, args.seed)
        torch.manual_seed(args.seed)
        task = build_task_module(policy.config.chunk_size).to(device)
        parameters = list(task.parameters())
        optimizer = torch.optim.AdamW(parameters, lr=LR, foreach=False)
        meta = {
            "config": str(args.config),
            "sets": list(args.sets),
            "policy_path": settings.session.policy_path,
            "policy_revision": settings.session.policy_revision,
            "trials": [row["trial"] for row in rows],
            "steps": args.steps,
            "seed": args.seed,
            "lr": LR,
            "lambda_id": LAMBDA_ID,
            "parameters": sum(p.numel() for p in parameters),
        }
        log: list[dict] = []
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        for step, examples in enumerate(schedule, 1):
            optimizer.zero_grad(set_to_none=True)
            executed = sum(demos.valid_steps(*example) for example in examples)
            total = 0.0
            for example in examples:
                raw, mask = demos.window(*example)
                batch, mask = session.preprocessor(raw), mask.to(device)
                actions = policy.prepare_action(batch)
                velocity, cameras = policy.camera_field(batch, stage=task.camera_stage)
                # pi0.5's flow runs from the action (t = 0) to noise: the loss's start and end
                loss, _ = LearnedTaskModule.field_loss(
                    task.bind({"scene": {"pi05_cameras": cameras}}),
                    velocity,
                    actions,
                    model.sample_noise(actions.shape, device),
                    model.sample_time(1, device),
                    LAMBDA_ID,
                    task.n_dims,
                    valid=mask,
                )
                loss = loss * (int(mask.sum()) / executed)  # every executed step weighs the same
                loss.backward()
                total += loss.detach().item()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            if step == 1 or step % args.log_every == 0 or step == args.steps:
                print(f"step {step}  loss {total:.5f}", flush=True)
                log.append({"step": step, "loss": total, "seconds": time.monotonic() - started})
            if step == 1:
                # Written and read back once, so a run that cannot save its module stops here and not after the
                # last update. The module it is read into draws its initial weights from the generator, which
                # pi0.5's time sampling shares: the check is part of what a seed reproduces.
                check = AdapterModules.save_module(task, out / "task_check.pt", kind="task", meta=meta)
                saved = AdapterModules.read_checkpoint(check, mmap=True)["state_dict"]
                build_task_module(policy.config.chunk_size).load_state_dict(saved)
                check.unlink()
        meta["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
        tmp = AdapterModules.save_module(task.cpu(), out / "task.tmp", kind="task", meta=meta)
        tmp.replace(out / "task.pt")
        (out / "train_log.json").write_text(json.dumps({"meta": meta, "log": log}, indent=1))
        print(f"saved {out / 'task.pt'}")
    finally:
        session.close()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--config", required=True, help="the study file: its policy and prompt (bare name = shipped)"
    )
    p.add_argument("--out", required=True)
    p.add_argument(
        "--set",
        dest="sets",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a key of the study file, as experiment.py does (repeatable)",
    )
    add_arguments(p)
    p.add_argument(
        "--steps", type=int, default=1000, help="updates, one example per (goal, rescue) group each"
    )
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    if args.steps < 1:
        p.error("--steps must be positive")
    return args


if __name__ == "__main__":
    train(parse_args())
