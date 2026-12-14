"""Train the cursor flow policy, or the regression baseline, on synthetic demos.

    python train/train_policy.py --mode flow
    python train/train_policy.py --mode regress
    python train/train_policy.py --mode flow --name flow_goaldrop --goal_dropout 0.25   # the study's policy
    python train/train_policy.py --name flow_goaldrop_disc_large --goal_dropout 0.25 --targets 4 4 --reach 0.35 0.5 \
        --obstacle '{kind: disc, radius: 0.08, along: 0.5, offset: [0.012, 0.024]}'

--obstacle trains on one obstacle task, a share --p_free of the layouts without the obstacle, as that
task's module is trained (train_adapter.py, same geometry and demonstrations), and gives the policy
obstacle tokens: the grid's retrained policy for that task (`retrained_mars_user`), against the frozen
policy steered onto it by the task module. --init fine-tunes a trained policy instead of starting from
scratch: its architecture, weights and action scale, with an obstacle head new to it (the obstacle
tokens' input layer and type embedding) starting fresh (the study's policy fine-tuned this way did worse
in closed loop than one trained from scratch under the study's controller: README, the grid's checks).
--token_source vlm_image --scene_from <task module> gives the policy the task module's view of the scene in place of
the obstacle tokens: pi0.5's vision tokens of a picture of each layout (render_scene_array, --vlm), reduced by that
module's own fixed linear map (copied into the policy, so both read the same features) and placed at their patches'
centres, and trains on the module's rigid copies of the demonstrations (`augment_demos` from default_rng([seed, 11]),
--rigid_motions copies each, mirrored unless the module's were not), so policy and module learn from the same data.
--scene_geometry relative places each patch as that module places it (its offset from the cursor, half width and
distance in units of the module's scale; the grid's and the demo-time fine-tunes since 2026-11-28): with the default
geometry (centre, offset and half width in the policy's units) the fine-tune on T2 stopped near 56% alone with the goal
given at any budget past 2 min, with this one it reached 74% at 1 h.
--picture (with --goal_free and --palette) trains the goal-free redo's base (docs/superpowers/specs/
2026-12-08-cursor-goal-free-redo-design.md, 4): no target tokens; the picture of each layout (its targets coloured) as
pi0.5's full-width image tokens (--vlm), each patch placed by its offset from the cursor (relative geometry, scale
0.2); and a language prompt as pi0.5's word embeddings, the goal's colour named where the goal is shown and "go to a
target" where --goal_dropout hides it. No rigid copies; the layouts have no obstacle (the base never sees one).
--fusion post reads the prompt as pi0.5 does: its language model run over the picture behind the prompt (vlm_prefix,
the image positions of its last hidden state), so the picture's tokens carry what the prompt names; the policy reads
no prompt tokens. Each demonstration is encoded once, behind its goal's colour or the generic prompt (shown in a share
1 - --goal_dropout of the demonstrations, drawn per demonstration; the goal flag then sits on exactly those, with no
further dropout). --goal_readout adds the goal readout token and its regression loss (FlowPolicy goal_readout, weight
--readout_weight) on the samples with the goal shown; --curriculum N (pre fusion) shows the goal in every sample for the first N steps, then reaches --goal_dropout linearly over N more.
--init of a post-fusion picture policy (the goal-free base, base_v2) with --copies_from <task module> fine-tunes it on
that module's data: its demonstrations and rigid copies (`augment_demos` from default_rng([seed, 11]), mirrored as the
module's were), every layout read from the module's scene store behind its goal's colour prompt and behind the generic
one (`train_adapter.prompt_rows`; nothing is encoded anew when the draws match, and a draw unlike the module's is
refused), the goal shown per sample as --goal_dropout draws it. The base's inputs are kept (picture, prompts, goal
readout and its loss; no new head); the scorer names every goal by its colour.
--demo_seconds trains on as many demonstrations as fit in that much demonstrating, drawn as the adapter
trainer draws them (train_adapter.budget_demos), so a task module given the same budget and seed sees the same
ones. --eval_steps picks how long the policy trains: at those steps and the last it scores the EMA weights alone
with the goal given on layouts of its task (`goal_given_scorer`, apart from the sweeps' trials) and keeps the best.

Saves the EMA weights (with --eval_steps, the best scored) as the lerobot policy directory
checkpoints/policies/<name>/ (`CursorFlowPolicy.save_pretrained`: config.json + model.safetensors, and the policy's
processor pipelines, `make_cursor_flow_pre_post_processors`: policy_preprocessor.json, policy_postprocessor.json and
the unnormalizer's statistics), which `policy.load_policy` reads, and the loss curve (and the scores, and the run's
arguments) to checkpoints/policies/<name>/train_log.json. A policy.pt left in that folder by an earlier trainer (the
cursor format) is removed, as that trainer would have overwritten it.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from cursor_sa import config
from cursor_sa.agents import make_agent
from cursor_sa.demos import DemoSampler, augment_demos, copy_rng, draw_layouts, load_draws, make_demos
from lerobot.envs.cursor import SCENE_SIZE, TARGET_COLORS, obstacle_spec
from lerobot.policies.cursor_flow import make_cursor_flow_pre_post_processors
from lerobot.policies.cursor_flow.modeling_cursor_flow import layout_prompts, prompt_texts
from lerobot.policies.cursor_flow.processor_cursor_flow import render_scene_array
from lerobot.policies.steering import AdapterModules, SceneEncoder
from lerobot.policies.steering.processor_steering import SCENE_VLM_PATH
from cursor_sa.paths import adapter_dir, adapter_path, policy_path
from cursor_sa.policy import CursorFlowPolicy, FlowPolicy, load_policy
from cursor_sa.dataset import SceneDataset, encoder_digest
from cursor_sa.session import arm_task, readout_for, run_trials
from train.train_adapter import budget_demos, layout_task, layouts_for, prompt_rows

ENCODE_CHUNK = 4096                # layouts rendered, encoded and reduced at a time (a 3 h budget's copies: 343 GB full width)
RESIDENT_SCENE_BYTES = 4 << 30     # a split's reduced scene tokens past this stay on the host, gathered per batch
THROTTLED_ENCODE_CHUNK = 256       # with GPU_DUTY below 1: short bursts of encoding


def dropout_at(step, dropout, curriculum):
    """The goal dropout at training step `step` (from 1) under --curriculum: none for the first `curriculum` steps, then
    rising linearly to `dropout` over as many again; `dropout` throughout without one (0)."""
    if curriculum <= 0:
        return dropout
    return dropout * min(1.0, max(0.0, (step - curriculum) / curriculum))


class Throttle:
    """GPU_DUTY (environment, default 1): the share of the time this run keeps its GPU busy (a GPU that also drives a
    desktop). Below 1, `pause()` after a unit of work (a training step, an encoded chunk) sleeps so the work since
    the last pause fills that share; the results do not depend on it."""

    def __init__(self, device):
        self.duty = float(os.environ.get("GPU_DUTY", "1"))
        self.cuda = torch.device(device).type == "cuda"
        self.tic = time.perf_counter()

    def pause(self):
        if self.duty >= 1:
            return
        if self.cuda:
            torch.cuda.synchronize()
        time.sleep((time.perf_counter() - self.tic) * (1 / self.duty - 1))
        self.tic = time.perf_counter()


# kept free on the device for a fine-tune's training, beside the tokens held there: base_v2 at batch 1024 under bf16
# peaks at 8.1 GiB allocated, 11.7 GiB with the allocator's cache
TRAINING_BYTES = 14 * 2**30


def device_free(device):
    """The bytes free on a CUDA device now (this process's unused cache returned first); None on any other device."""
    if torch.device(device).type != "cuda":
        return None
    torch.cuda.empty_cache()
    return torch.cuda.mem_get_info(device)[0]


def hold_tokens(samplers, device):
    """--scene_on_device: every split's store tokens onto `device` (`DemoSampler.hold`) when they fit there with
    TRAINING_BYTES left for the training; otherwise the batches stay gathered from the store (the same tokens, about
    four times slower a step). Says which."""
    needed, free = sum(s.store_bytes() for s in samplers.values()), device_free(device)
    if free is not None and needed + TRAINING_BYTES > free:
        print(f"scene tokens gathered from the store: {needed / 2**30:.1f} GiB do not fit on {device} beside the "
              f"training ({free / 2**30:.1f} GiB free, {TRAINING_BYTES / 2**30:.0f} GiB kept for the training)", flush=True)
        return
    for sampler in samplers.values():
        sampler.hold(device)
    print(f"scene tokens held on {device}: {needed / 2**30:.1f} GiB", flush=True)


def goal_given_scorer(args, device, attach=None):
    """The share of --eval_trials layouts of the task (its obstacle placed as --eval_obstacle says) that a policy alone
    hits with the goal given (the expert_chunk agent with the readout off: grid_task_check's oracle) under --eval_arm's
    controller. The layouts and the trials' noise come from --eval_seed, and scoring leaves the training's random
    state as it was. `attach(layouts)` gives the layouts the scene a policy reading one needs."""
    limit = {} if getattr(args, "eval_time_limit", None) is None else {"time_limit_s": args.eval_time_limit}
    arm = config.load_arm(args.eval_arm, {"mode": "teleop", "obstacle": args.eval_obstacle, **limit})
    layouts = draw_layouts(np.random.default_rng(args.eval_seed), args.eval_trials, tuple(arm["targets"]), arm_task(arm))
    if attach is not None:
        attach(layouts)

    def score(policy):
        with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
            torch.manual_seed(args.eval_seed + 1)
            readout = readout_for(arm, np.random.default_rng(args.eval_seed + 1), off=True)
            records = run_trials(arm, layouts, make_agent("expert_chunk"), readout, policy.eval(), {}, device)
        policy.train()
        return float(np.mean([r["outcome"] == "hit" for r in records]))

    return score


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", default="flow", choices=["flow", "regress"])
    p.add_argument("--name", help="output folder name (default: the mode)")
    p.add_argument("--n_demos", type=int, default=20000)
    p.add_argument("--demo_seconds", type=float, help="instead of --n_demos, as many demonstrations as fit in this much "
                   "demonstrating (train_adapter.budget_demos)")
    p.add_argument("--eval_steps", type=int, nargs="+", default=[], help="score the EMA weights at these steps and the "
                   "last, alone with the goal given (goal_given_scorer), and save the best (on a tie, the later)")
    p.add_argument("--eval_trials", type=int, default=200, help="with --eval_steps: the layouts scored")
    p.add_argument("--eval_seed", type=int, default=900, help="with --eval_steps: their seed, apart from the sweeps' "
                   "trials (800 and 810)")
    p.add_argument("--eval_arm", default="condition_grid.yaml", help="with --eval_steps: the controller and task geometry "
                   "they run under")
    p.add_argument("--eval_obstacle", type=yaml.safe_load, help="with --eval_steps: the obstacle spec the layouts scored "
                   "are drawn with (default: --obstacle's); a policy trained on `decoy: any` layouts is scored on the "
                   "task's own placement, the obstacle about the goal, or the score would favour early weights")
    p.add_argument("--eval_time_limit", type=float, help="with --eval_steps: the trials' time limit in seconds "
                   "(default: --eval_arm's)")
    p.add_argument("--copies_from", help="with --init of a post-fusion picture policy: the task module (under "
                   "checkpoints/adapters/) whose demonstrations, rigid copies and scene store the fine-tune trains on; "
                   "this run's draw (seed, counts, layouts' flags, obstacle) must be the module's")
    p.add_argument("--picture", action="store_true", help="the goal-free base: the picture (full-width tokens) and the "
                   "colour prompts in place of target tokens; needs --goal_free and --palette")
    p.add_argument("--fusion", choices=["pre", "post"], default="pre", help="with --picture: pre, the prompt as pi0.5's "
                   "word embeddings beside the image tokens; post, pi0.5's language model over the picture behind each "
                   "demonstration's prompt (vlm_prefix)")
    p.add_argument("--goal_readout", action="store_true", help="with --picture: the goal readout token and its "
                   "loss on the samples with the goal shown")
    p.add_argument("--readout_weight", type=float, default=1.0, help="with --goal_readout: the weight of its loss")
    p.add_argument("--curriculum", type=int, default=0, help="with --picture (pre): the goal shown in every sample for "
                   "this many steps, then --goal_dropout reached linearly over as many again")
    p.add_argument("--goal_free", action="store_true", help="layouts drawn without the goal (every target --reach from "
                   "the start), the goal drawn last")
    p.add_argument("--palette", type=int, default=0, help="the targets' colours: the first this many of TARGET_COLORS")
    p.add_argument("--min_target_sep", type=float, default=0.12, help="targets at least this far apart")
    p.add_argument("--targets", type=int, nargs=2, default=[1, 8], help="min and max targets per trial")
    p.add_argument("--reach", type=yaml.safe_load, nargs=2, default=[0.2, None], help="min and max reach (null: none)")
    p.add_argument("--obstacle", type=yaml.safe_load, help="an obstacle task to train on; gives the policy obstacle tokens")
    p.add_argument("--p_free", type=float, default=0.25, help="with --obstacle: share of layouts without it (as a task module)")
    p.add_argument("--init", help="fine-tune this policy (under checkpoints/policies/): its architecture, weights and "
                   "action scale; an obstacle (or scene) head new to it starts fresh")
    p.add_argument("--token_source", choices=["vlm_image"], help="with --obstacle and --scene_from: the policy reads the "
                   "task module's scene tokens in place of obstacle tokens, and trains on its rigid copies")
    p.add_argument("--scene_from", help="with --token_source: the task module (under checkpoints/adapters/) whose token "
                   "reduction, picture size and rigid copies the policy takes")
    p.add_argument("--rigid_motions", type=int, help="with --token_source: copies per demonstration (default: the "
                   "module's)")
    p.add_argument("--vlm", default=SCENE_VLM_PATH, help="with --token_source: the pi0.5 checkpoint whose vision tokens "
                   "the scene is read through (the module's)")
    p.add_argument("--scene_geometry", choices=["relative"], help="with --token_source: each patch placed as the task "
                   "module with relative token geometry places it (offset from the cursor, half width and distance in "
                   "units of the module's scale) in place of its centre, offset and half width")
    p.add_argument("--val_demos", type=int, default=2000)
    p.add_argument("--log_every", type=int, default=1000)
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument("--hist", type=int, default=4)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--goal_dropout", type=float, default=0.0,
                   help="fraction of samples trained with no goal flag (goal-free policy)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--scene_on_device", action="store_true", help="a fine-tune reading its task module's store "
                   "(--copies_from): each split's tokens loaded onto the device once and picked there per batch, the same "
                   "tokens without the per-batch copy from the store; loaded once the encoder has left the device, and "
                   "only when they fit there beside the training (hold_tokens), else gathered from the store as without")
    p.add_argument("--bf16", action="store_true", help="the losses under bfloat16 autocast (the weights, the EMA and "
                   "the scoring stay float32): a policy reading scene tokens trains 2.3x faster")
    args = p.parse_args(argv)
    base = None
    if args.init:  # the base policy's architecture (and its weights, below)
        init = load_policy(policy_path(args.init)).model
        base = dict(config=init.config, state_dict=init.state_dict())
        for key in ("horizon", "hist", "d_model", "layers", "heads", "mode"):
            setattr(args, key, base["config"][key])
    picture_init = base is not None and base["config"].get("scene_source") == "vlm_prefix" and bool(
        base["config"].get("prompts"))
    if args.copies_from and not picture_init:
        p.error("--copies_from goes with --init of a post-fusion picture policy")
    if args.picture:
        if not (args.goal_free and args.palette):
            p.error("--picture needs --goal_free and --palette")
        if args.token_source or args.scene_from or args.obstacle is not None or args.init:
            p.error("--picture trains a base from scratch on the open field: no --token_source, --scene_from, "
                    "--obstacle or --init")
        if args.eval_arm == "condition_grid.yaml":  # scored layouts must be coloured, goal-free ones
            args.eval_arm = "condition_goal_free.yaml"
        if args.fusion == "post" and args.curriculum:
            p.error("--fusion post encodes each demonstration behind one prompt: no --curriculum")
    elif args.fusion == "post" or args.goal_readout or args.curriculum:
        p.error("--fusion post, --goal_readout and --curriculum go with --picture")
    args.obstacle = obstacle_spec(args.obstacle, "--obstacle", goal_free=args.goal_free)
    args.eval_obstacle = (args.obstacle if args.eval_obstacle is None
                          else obstacle_spec(args.eval_obstacle, "--eval_obstacle", goal_free=args.goal_free))
    if picture_init:  # the module's data and store; the base's inputs and readout kept
        if args.token_source or args.scene_from or args.fusion == "post":
            p.error("--init of a picture policy keeps its inputs: no --token_source, --scene_from or --fusion")
        if not (args.goal_free and args.palette and args.copies_from and args.obstacle is not None):
            p.error("--init of a picture policy trains on a task module's data: needs --goal_free, --palette, "
                    "--obstacle and --copies_from")
        made = json.loads((adapter_dir(args.copies_from) / "train_log.json").read_text())["args"]
        same = lambda v: json.loads(json.dumps(v))  # noqa: E731  (tuples and lists alike)
        draw = ["seed", "val_demos", "demo_seconds", "p_free", "obstacle", "goal_free", "palette",
                "min_target_sep", "targets", "reach", "vlm"] + (["rigid_motions"] if args.rigid_motions is not None else [])
        if args.demo_seconds is None:  # a time budget decides its own count (the module's log holds what it kept)
            draw.append("n_demos")
        differ = [k for k in draw if same(made.get(k)) != same(getattr(args, k))]
        if differ or made.get("token_source") != "vlm_prefix" or not made.get("scene_store"):
            p.error(f"--copies_from {args.copies_from}: not a vlm_prefix task module with a scene store drawing as this "
                    f"run does (differs in {differ})")
        if made.get("render_size", SCENE_SIZE) != base["config"]["image_size"]:
            p.error(f"--copies_from {args.copies_from}: its pictures are not the base's size")
        args.rigid_motions, args.rigid_mirror = made.get("rigid_motions") or 0, made.get("rigid_mirror") is not False
        args.copies_per_demo = bool(made.get("copies_per_demo"))  # the module's copies, drawn as it drew them
        args.scene_store, args.goal_readout = made["scene_store"], bool(base["config"].get("goal_readout"))
        if args.eval_arm == "condition_grid.yaml":  # scored layouts must be coloured, goal-free ones
            args.eval_arm = "condition_goal_free.yaml"
    module = None
    if args.token_source:  # the task module's view of the scene, and its rigid copies
        if args.obstacle is None or not args.scene_from:
            p.error("--token_source needs --obstacle and --scene_from")
        module = AdapterModules.load(adapter_path(args.scene_from)).task
        made = json.loads((adapter_dir(args.scene_from) / "train_log.json").read_text())["args"]
        if module is None or module.token_source != args.token_source or module.scene_rank is None:
            p.error(f"--scene_from {args.scene_from}: not a reduced {args.token_source} task module")
        if made.get("vlm", SCENE_VLM_PATH) != args.vlm:
            p.error(f"--scene_from {args.scene_from} read the scene through {made.get('vlm')}, not --vlm {args.vlm}")
        args.rigid_motions = (made.get("rigid_motions") or 0) if args.rigid_motions is None else args.rigid_motions
        args.rigid_mirror = made.get("rigid_mirror") is not False
        args.copies_per_demo = bool(made.get("copies_per_demo"))
    out = policy_path(args.name or args.mode)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    tic = time.time()
    data = {}
    for split, n in [("train", args.n_demos), ("val", args.val_demos)]:
        drawn = adapter_dir(args.copies_from) / f"draws_{split}.npz" if args.copies_from else None
        if drawn is not None and drawn.exists():  # the module's very draws: what it trained on, not drawn again
            layouts, *demos = load_draws(drawn)
            task = layout_task(args, args.obstacle)
            if split == "train":
                args.n_demos = len(layouts)
            data[split] = (layouts, *demos)
        elif split == "train" and args.demo_seconds is not None:  # a time budget; n_demos becomes the count it held
            layouts, task, *demos = budget_demos(args, args.obstacle, rng, args.demo_seconds, args.p_free)
            args.n_demos = len(layouts)
            data[split] = (layouts, *demos)
        else:
            layouts, task = layouts_for(args, args.obstacle, rng, n, args.p_free)
            data[split] = (layouts, *make_demos(rng, layouts, task, allow_failed=args.obstacle is not None))
        if split == "train" and (module is not None or picture_init) and args.rigid_motions:  # the module's copies
            copies = copy_rng(args.seed, len(data[split][0]), args.copies_per_demo)
            layouts, actions, lengths, kept, _ = augment_demos(copies, *data[split], args.rigid_motions, task,
                                                               mirror=args.rigid_mirror)
            data[split], args.rigid_kept = (layouts, actions, lengths), int(kept.sum())
            print(f"train: {len(kept)} demonstrations and {kept.sum()} moved copies ({kept.min()}-{kept.max()} per "
                  f"demonstration{'' if args.rigid_mirror else ', no mirror'})", flush=True)
    attach, throttle = None, Throttle(device)
    prompts = None
    shown = {}  # post fusion: the demonstrations encoded behind their goal's colour, the rest behind the generic one
    if args.picture:  # every split's scenes at full width (on the host when large), and the prompts
        encoder = SceneEncoder(args.vlm, device)
        texts = prompt_texts([name for name, _ in TARGET_COLORS[: args.palette]])
        source = "vlm_image" if args.fusion == "pre" else "vlm_prefix"
        prompts = (texts, *encoder.word_embeddings(texts)) if args.fusion == "pre" else (texts,)
        if args.fusion == "post":
            draw = np.random.default_rng([args.seed, 13])
            shown = {split: draw.random(len(layouts)) >= args.goal_dropout for split, (layouts, *_) in data.items()}
            args.shown_share = {split: float(v.mean()) for split, v in shown.items()}

        def attach(layouts, shown=None):  # shown None: every layout's goal named (post), as the scorer's are
            parts, step = [], ENCODE_CHUNK if throttle.duty >= 1 else min(ENCODE_CHUNK, THROTTLED_ENCODE_CHUNK)
            for lo in range(0, len(layouts), step):
                part = layouts[lo:lo + step]
                said = None if args.fusion == "pre" else layout_prompts(
                    texts, part.colors, part.goal, None if shown is None else shown[lo:lo + step])
                parts.append(render_scene_array(part, source, SCENE_SIZE, encoder, prompts=said))
                throttle.pause()
            layouts.scene = {source: np.concatenate(parts)}

        for split, (layouts, *_) in data.items():
            started = time.time()
            attach(layouts, shown.get(split))
            print(f"{split}: {len(layouts)} scenes encoded at full width ({source}, {time.time() - started:.0f}s)",
                  flush=True)
    stores = {}  # a picture policy's fine-tune: each split's rows in the module's store, both prompts
    if picture_init:
        encoder, source, texts = SceneEncoder(args.vlm, device), "vlm_prefix", base["config"]["prompts"]
        store = SceneDataset(args.scene_store, source, base["config"]["image_size"], encoder_digest(args.vlm), args.vlm)
        for split, (layouts, *_) in data.items():
            started = time.time()
            try:  # the module's draws, so its store holds every row: a missing one means other data
                stores[split] = (store, prompt_rows(store, layouts, encoder, texts, encode=False), source)
            except LookupError as e:
                raise SystemExit(f"--copies_from {args.copies_from}: the {split} split's layouts are not in the task "
                                 f"module's store ({e}): the draws differ from the module's (the code or the store "
                                 "changed since it ran), and the fine-tune would train on other data") from e
            print(f"{split}: {len(layouts)} scenes, {store.encoded} newly encoded ({time.time() - started:.0f} s), "
                  f"store {store.path}", flush=True)

        def attach(layouts):  # the scorer's layouts, every goal named by its colour: the goal given
            prompts_ = layout_prompts(texts, layouts.colors, layouts.goal)
            layouts.scene = {source: render_scene_array(layouts, source, base["config"]["image_size"], encoder,
                                                        prompts=prompts_)}
    if module is not None:  # every split's scene tokens, reduced as the module reduces them, resident
        encoder = SceneEncoder(args.vlm, device)
        mean, basis = module.scene_mean.to(device), module.scene_basis.to(device)

        def attach(layouts, chunk=256):
            parts, step = [], ENCODE_CHUNK if throttle.duty >= 1 else min(ENCODE_CHUNK, THROTTLED_ENCODE_CHUNK)
            for lo in range(0, len(layouts), step):
                full = render_scene_array(layouts[lo:lo + step], args.token_source, module.image_size, encoder)
                parts += [((torch.as_tensor(full[i:i + chunk], device=device).float() - mean) @ basis).half().cpu().numpy()
                          for i in range(0, len(full), chunk)]
                throttle.pause()
            layouts.scene = {args.token_source: np.concatenate(parts)}

        for split, (layouts, *_) in data.items():
            started = time.time()
            attach(layouts)
            print(f"{split}: {len(layouts)} scenes encoded and reduced to width {module.scene_rank} "
                  f"({time.time() - started:.0f}s)", flush=True)
    actions = data["train"][1]
    moving = actions[np.linalg.norm(actions, axis=-1) > 0]
    action_scale = float(np.sqrt((moving ** 2).mean()))
    big = lambda layouts: sum(a.nbytes for a in (layouts.scene or {}).values()) > RESIDENT_SCENE_BYTES  # noqa: E731
    samplers = {k: DemoSampler(*v, args.horizon, args.hist, device, scene_device="cpu" if big(v[0]) else None,
                               shown=shown.get(k), store=stores.get(k))
                for k, v in data.items()}
    if shown:  # post fusion: the goal flag where the scene names the goal, as encoded (the readout's loss reads it)
        print("goal flagged in " + ", ".join(f"{k} {s.goal.any(1).float().mean().item():.4f}" for k, s in samplers.items())
              + f" of demonstrations (shown share {args.shown_share})", flush=True)
    flag_dropout = 0.0 if shown else args.goal_dropout  # post fusion's goal was hidden at encoding
    print(f"{args.n_demos} demos ({data['train'][2].sum()} samples, {data['train'][2].sum() * task.dt:.0f} s of "
          f"demonstrating) in {time.time() - tic:.0f}s; action scale {action_scale:.4f}", flush=True)

    inputs = dict(obstacle_tokens=args.obstacle is not None and module is None)  # obstacle tokens, or the module's scene
    if picture_init:  # the picture shows the obstacles: the base's inputs as they are
        inputs = {}
    if prompts is not None:  # the picture and the prompt, no target tokens
        inputs.update(target_tokens=False, scene_source=source, scene_dim=2048, scene_rank=None, scene_tokens=256,
                      image_size=SCENE_SIZE, scene_geometry="relative", scene_scale=0.2, prompts=prompts[0],
                      goal_readout=args.goal_readout)
        if args.fusion == "pre":  # the prompt's own tokens; post fusion's are in the scene's
            inputs.update(prompt_tokens=prompts[2].shape[1], prompt_dim=prompts[1].shape[2])
    if module is not None:
        inputs.update(scene_source=args.token_source, scene_dim=module.scene_dim, scene_rank=module.scene_rank,
                     scene_tokens=module.scene_tokens, image_size=module.image_size)
        if args.scene_geometry:
            inputs.update(scene_geometry=args.scene_geometry, scene_scale=module.scale)
    if base is None:
        model = FlowPolicy(horizon=args.horizon, hist=args.hist, d_model=args.d_model, layers=args.layers,
                           heads=args.heads, mode=args.mode, action_scale=action_scale, **inputs).to(device)
    else:  # its weights and action scale (the units its users' modules work in); a new obstacle or scene head starts fresh
        model = FlowPolicy(**{**base["config"], **inputs}).to(device)
        missing, unexpected = model.load_state_dict(base["state_dict"], strict=False)
        assert not unexpected and all(k.startswith(("obstacle_", "scene_")) for k in missing), (missing, unexpected)
        action_scale = float(model.action_scale)
        print(f"fine-tuning {args.init} (action scale {action_scale:.4f}); new: {sorted(missing)}", flush=True)
    if module is not None:
        model.set_reduction(module.scene_mean, module.scene_basis)
    if prompts is not None and args.fusion == "pre":
        model.set_prompts(torch.as_tensor(prompts[1]), torch.as_tensor(prompts[2]))
    ema = copy.deepcopy(model).requires_grad_(False)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / args.warmup)
                                              * 0.5 * (1 + math.cos(math.pi * s / args.steps)))

    scored = set(args.eval_steps) | ({args.steps} if args.eval_steps else set())
    score = goal_given_scorer(args, device, attach) if scored else None
    if module is not None or args.picture or picture_init:
        encoder.close()  # pi0.5 leaves the GPU before training
    if stores and args.scene_on_device:  # after pi0.5: it and a task's tokens do not fit on one card together
        hold_tokens(samplers, device)
    scores, best = [], None  # best: (success, step, the EMA weights then)
    # the readout's loss trains, the logged validation loss is the flow's alone (comparable with a policy without it)
    readout, flow_only = ({"readout_weight": args.readout_weight}, {"readout_weight": 0}) if args.goal_readout else ({}, {})
    log, running, tic = [], 0.0, time.time()
    autocast = lambda: torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=args.bf16)  # noqa: E731
    for step in range(1, args.steps + 1):
        with autocast():
            loss = model.loss(*samplers["train"].sample(args.batch, dropout_at(step, flag_dropout, args.curriculum)),
                              **readout)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - args.ema)
        throttle.pause()
        running += loss.item()
        if step in scored:
            success = score(ema)
            scores.append(dict(step=step, success=success))
            if best is None or success >= best[0]:
                best = (success, step, copy.deepcopy(ema.state_dict()))
            print(f"step {step:6d}  alone with the goal given {100 * success:.1f}%  {time.time() - tic:.0f}s", flush=True)

        if step % args.log_every == 0:
            with torch.no_grad(), autocast():
                val = np.mean([ema.loss(*samplers["val"].sample(args.batch, flag_dropout), **flow_only).item()
                               for _ in range(10)])
            log.append(dict(step=step, train=running / args.log_every, val=float(val)))
            print(f"step {step:6d}  train {running / args.log_every:.4f}  val(ema) {val:.4f}  "
                  f"{time.time() - tic:.0f}s", flush=True)
            running = 0.0

    weights = ema.state_dict() if best is None else best[2]
    save_policy(ema, weights, out)
    scored_log = {} if best is None else dict(eval=scores, best_step=best[1])
    with open(out / "train_log.json", "w") as f:
        json.dump(dict(args=vars(args), action_scale=action_scale, log=log, **scored_log), f, indent=1)
    print(f"saved {out}" + ("" if best is None else f" (step {best[1]}: {100 * best[0]:.1f}% alone, goal given)"))


def save_policy(model, weights, out):
    """`model` with `weights` (a FlowPolicy state dict) as the lerobot policy directory `out`: config.json and
    model.safetensors (`CursorFlowPolicy.save_pretrained`, on the CPU) and the policy's processor pipelines
    (`make_cursor_flow_pre_post_processors`); a stale policy.pt there (an earlier trainer's) is removed."""
    model = copy.deepcopy(model).cpu()
    model.load_state_dict(weights)
    policy = CursorFlowPolicy.wrapping(model)
    policy.save_pretrained(out)
    for pipeline in make_cursor_flow_pre_post_processors(policy.config):
        pipeline.save_pretrained(out)
    (Path(out) / "policy.pt").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
