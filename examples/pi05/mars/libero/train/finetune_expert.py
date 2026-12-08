#!/usr/bin/env python
"""Fine-tune pi0.5's action expert on the obstacle study's demonstrations: the task module's baseline (README,
"Obstacles: a task module").

The comparison is matched to `train_task_module.py`: the same demonstrations, the same examples at every update
(the schedule both draw from `--seed`), the same 50-step chunks under the same instructions. What differs is what
is trained: here the action expert (the action transformer and its projections, `PI05Policy.action_expert_parameters`)
with pi0.5's own flow-matching loss on the executed steps, the vision-language backbone frozen; there a small
module on the frozen policy.

The optimizer's master weights and their Adam moments are kept in float32 in host memory: an update smaller than a
bfloat16 rounding unit would be lost on the model's own weights, and a 16 GB GPU has no room for the moments.

    ./run.sh python examples/pi05/mars/libero/train/finetune_expert.py --config study_obstacles.yaml \
        --out examples/pi05/mars/checkpoints/policies/libero_obstacles/n32_s0 --budget 32 --steps 2000

Writes <out>/expert.pt (the fine-tuned parameters by name; run them with `policy.action_expert: <out>/expert.pt`)
and train_log.json (as the task module's).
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

LR = 2.5e-5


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
        expert = policy.action_expert_parameters()
        for p in expert.values():
            p.requires_grad_(True)
        model.paligemma_with_expert.train_expert_only = True
        policy.train()
        policy.config.mask_padded_actions = True
        model.gradient_checkpointing_enable()
        masters = [p.detach().to("cpu", torch.float32).requires_grad_() for p in expert.values()]
        optimizer = torch.optim.AdamW(masters, lr=LR, foreach=False)
        meta = {
            "config": str(args.config),
            "sets": list(args.sets),
            "policy_path": settings.session.policy_path,
            "policy_revision": settings.session.policy_revision,
            "trials": [row["trial"] for row in rows],
            "steps": args.steps,
            "seed": args.seed,
            "lr": LR,
            "parameters": sum(p.numel() for p in expert.values()),
        }
        log: list[dict] = []
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        for step, examples in enumerate(schedule, 1):
            optimizer.zero_grad(set_to_none=True)
            for p in expert.values():
                p.grad = None
            executed = sum(demos.valid_steps(*example) for example in examples)
            total = 0.0
            for example in examples:
                raw, mask = demos.window(*example)
                batch, mask = session.preprocessor(raw), mask.to(device)
                batch["action_is_pad"] = ~mask
                loss, _ = policy(batch)
                loss = loss * (int(mask.sum()) / executed)  # every executed step weighs the same
                loss.backward()
                total += loss.detach().item()
            for p, master in zip(expert.values(), masters, strict=True):
                if p.grad is not None:
                    master.grad = p.grad.to(master)
                    p.grad = None
            torch.nn.utils.clip_grad_norm_(masters, 1.0, error_if_nonfinite=True)
            if any(p.grad is not None for p in model.paligemma_with_expert.paligemma.parameters()):
                raise RuntimeError("the vision-language backbone received a gradient: only the expert trains")
            optimizer.step()
            with torch.no_grad():
                for p, master in zip(expert.values(), masters, strict=True):
                    p.copy_(master)
            if step == 1 or step % args.log_every == 0 or step == args.steps:
                print(f"step {step}  loss {total:.5f}", flush=True)
                log.append({"step": step, "loss": total, "seconds": time.monotonic() - started})
        meta["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
        tmp = out / "expert.tmp"
        torch.save({name: p.detach().cpu() for name, p in expert.items()}, tmp)
        tmp.replace(out / "expert.pt")
        (out / "train_log.json").write_text(json.dumps({"meta": meta, "log": log}, indent=1))
        print(f"saved {out / 'expert.pt'}")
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
