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

With `--reversal-weight` beta > 0 (the composition study, README "Composition") the loss is the paper's whole task
loss, L = L_FM + beta L_FR + LAMBDA_ID (||A - I||^2 + ||b||^2). L_FR is the user trainer's regression with the task
module inserted and one user's module frozen (`--user-module`, calibrated for reversal depth d, its meta's; the full
reversal when it has none):

    U(x_t, t) (A v + b) = (z - a_bci) / t_d   on   x_t = a_bci + (t / t_d)(z - a_bci),   t ~ U(0, t_d),   t_d = d / N

where a_bci is the reference chunk of the command that user's readout (`--user-readout`, a study file: its
corruption, gain and translation noise) serves at the demonstration's state for the training user's push there, noised
afresh. In training the user is a person who goes around the obstacles: the push is what the demonstration does next
(`reversal_commands`). The test's operator goes around them too, along the demonstrator's route (`CarryIntent`).
z is the demonstrated chunk
reversed d steps through the task-adapted flow with the module as it is at that update, held constant. It covers the
pinned steps' translation for d < N (`depth_loss`) and the module's dims for d = N (`LearnedUserModule.field_loss`).
What it needs from a session: the demonstrations and one calibrated user's commands as served. Without the flag the trainer is the recipe above, its random draws included.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the example's folder

from demos import Demonstrations, add_arguments, chosen_rows  # noqa: E402
from train_user_module import (  # noqa: E402
    calibration_control,
    depth_loss,
    operator_command,
    readout_cores,
    serve,
)

from lerobot.policies.steering import (  # noqa: E402
    GRIPPER_DIM,
    N_ACTION_DIMS,
    AdaptedField,
    AdapterModules,
    Flow,
    FlowControlSteering,
    LearnedTaskModule,
    LearnedUserModule,
)
from lerobot.teleoperators import readout  # noqa: E402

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


def load_user(path: str | Path, prompts: set[str], device) -> tuple[LearnedUserModule, int | None]:
    """The training user's module, frozen, and the reversal depth it was calibrated for (None: the full reversal).
    Raises `ValueError` when the checkpoint holds a task module, or when it was calibrated under another prompt than
    the demonstrations are trained under: the reversal term reads the policy's field under that prompt."""
    module, kind, meta = AdapterModules.load_module(path, device)
    if kind != "user":
        raise ValueError(f"{path} holds a {kind} module, not the user module the reversal term needs")
    if prompts != {meta.get("prompt")}:
        raise ValueError(
            f"{path} was calibrated under the prompt {meta.get('prompt')!r}, but the demonstrations are trained "
            f"under {sorted(prompts)}: the reversal term needs the one prompt both read"
        )
    return module.requires_grad_(False).eval(), meta.get("depth")


def reversal_commands(
    demos: Demonstrations, control, mean: np.ndarray, std: np.ndarray, n_action_steps: int
) -> dict[tuple[str, int], tuple[np.ndarray, float]]:
    """For each (trial, replan) of the demonstrations, what the readout of `control` serves before noise for the
    training user's push there, (3,), and the user's gripper, normalized. In training the user is a person who goes
    around the obstacles: their push is what the demonstration does next, `PolicyOperator`'s rule
    (`operator_command`) on the actions it executed from that replan (env units). The readout reads once per chunk,
    a curl field carried along the trial (`readout_cores`)."""
    commands = {}
    for trial, actions in demos.actions.items():
        pushes, grippers = [], []
        replans = len(demos.states[trial])
        for replan in range(replans):
            start = replan * demos.stride[trial]
            push, gripper = operator_command(actions[start : start + n_action_steps], n_action_steps)
            pushes.append(push)
            grippers.append((gripper - mean[GRIPPER_DIM]) / std[GRIPPER_DIM])
        steps = [replan * demos.stride[trial] for replan in range(replans)]
        cores = readout_cores(pushes, [trial] * replans, steps, control)
        for replan in range(replans):
            commands[(trial, replan)] = (cores[replan], float(grippers[replan]))
    return commands


def reversal_loss(
    user,
    task,
    velocity,
    actions: torch.Tensor,
    reference: torch.Tensor,
    active: torch.Tensor,
    depth: int,
    n_steps: int,
    n_action_steps: int,
) -> torch.Tensor:
    """L_FR for one example: `actions` (the demonstrated chunk, normalized and padded) reversed `depth` of the
    `n_steps` steps through the task-adapted flow (held constant), then the user's regression from `reference`
    (a_bci) to it, the bound task module `task` inside it; `active` (B,) weighs the commands FRS steers on."""
    with torch.no_grad():
        flow = Flow(
            lambda x, t: velocity(x, t).float(), AdaptedField(None, task_module=task), batch_time=True
        )
        z = flow.reverse(actions.float(), n_steps, None if depth == n_steps else depth)
    t_end = depth / n_steps
    t = torch.rand(actions.shape[0], device=actions.device) * t_end
    if depth < n_steps:
        return depth_loss(user, velocity, reference, z, t, t_end, n_action_steps, weight=active, task=task)
    return LearnedUserModule.field_loss(user, velocity, reference, z, t, task=task, weight=active)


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
        term = {}
        if (
            args.reversal_weight
        ):  # the reversal term's inputs, before today's seed: today's draws stay as they are
            cfg = policy.config
            user, depth = load_user(args.user_module, {row["prompt"] for row in rows}, device)
            depth = depth or cfg.num_inference_steps
            if not 1 <= depth <= cfg.num_inference_steps:
                raise ValueError(
                    f"{args.user_module} is calibrated for reversal depth {depth}, outside 1..{cfg.num_inference_steps}"
                )
            readout_file = (
                args.user_readout if Path(args.user_readout).exists() else CONFIG_DIR / args.user_readout
            )
            control = calibration_control(load_experiment_settings(readout_file, {}).session.control)
            mean, std = FlowControlSteering.action_mean_std(session.postprocessor)
            mean, std = mean[:N_ACTION_DIMS], std[:N_ACTION_DIMS]
            term = {
                "user": user,
                "depth": depth,
                "control": control,
                "mean": mean,
                "std": std,
                "commands": reversal_commands(demos, control, mean, std, cfg.n_action_steps),
                "noise_rng": np.random.default_rng([args.seed, 3]),
            }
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
        if term:
            meta.update(
                reversal_weight=args.reversal_weight,
                user_module=str(args.user_module),
                user_readout=str(args.user_readout),
                depth=term["depth"],
                translation_noise=term["control"].translation_noise,
            )
        log: list[dict] = []
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        for step, examples in enumerate(schedule, 1):
            optimizer.zero_grad(set_to_none=True)
            executed = sum(demos.valid_steps(*example) for example in examples)
            total = fr_total = 0.0
            for example in examples:
                raw, mask = demos.window(*example)
                batch, mask = session.preprocessor(raw), mask.to(device)
                actions = policy.prepare_action(batch)
                velocity, cameras = policy.camera_field(batch, stage=task.camera_stage)
                bound = task.bind({"scene": {"pi05_cameras": cameras}})
                # pi0.5's flow runs from the action (t = 0) to noise: the loss's start and end
                loss, _ = LearnedTaskModule.field_loss(
                    bound,
                    velocity,
                    actions,
                    model.sample_noise(actions.shape, device),
                    model.sample_time(1, device),
                    LAMBDA_ID,
                    task.n_dims,
                    valid=mask,
                )
                loss = loss * (int(mask.sum()) / executed)  # every executed step weighs the same
                if term:  # L_FR at the user's served command for this state, every example weighing the same
                    core, gripper = term["commands"][example]
                    served = serve(core, term["control"].translation_noise, term["noise_rng"])
                    reference = Flow.uniform_reference(
                        served,
                        np.array([gripper]),
                        term["mean"],
                        term["std"],
                        cfg.chunk_size,
                        cfg.max_action_dim,
                    ).to(device)
                    active = torch.as_tensor(readout.is_active(served), device=device)
                    fr = reversal_loss(
                        term["user"],
                        bound,
                        velocity,
                        actions,
                        reference,
                        active,
                        term["depth"],
                        cfg.num_inference_steps,
                        cfg.n_action_steps,
                    ) / len(examples)
                    loss = loss + args.reversal_weight * fr
                    fr_total += fr.detach().item()
                loss.backward()
                total += loss.detach().item()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            if step == 1 or step % args.log_every == 0 or step == args.steps:
                print(f"step {step}  loss {total:.5f}" + (f"  fr {fr_total:.5f}" if term else ""), flush=True)
                entry = {"step": step, "loss": total, "seconds": time.monotonic() - started}
                log.append({**entry, "fr": fr_total} if term else entry)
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
    p.add_argument(
        "--reversal-weight",
        type=float,
        default=0.0,
        help="beta, the weight of the paper's reversal term L_FR (0: flow matching alone, the obstacle study's recipe)",
    )
    p.add_argument(
        "--user-module",
        default=None,
        help="the training user's frozen user.pt; its meta's depth is the reversal term's (none: the full reversal)",
    )
    p.add_argument(
        "--user-readout",
        default=None,
        help="that user's study file (bare name = shipped): its corruption, gain and translation noise",
    )
    args = p.parse_args(argv)
    if args.steps < 1:
        p.error("--steps must be positive")
    if args.reversal_weight < 0:
        p.error("--reversal-weight must not be negative")
    paths = (args.user_module, args.user_readout)
    if args.reversal_weight > 0 and None in paths:
        p.error("--reversal-weight above 0 needs --user-module and --user-readout")
    if args.reversal_weight == 0 and any(path is not None for path in paths):
        p.error("--user-module and --user-readout go with a --reversal-weight above 0")
    return args


if __name__ == "__main__":
    train(parse_args())
