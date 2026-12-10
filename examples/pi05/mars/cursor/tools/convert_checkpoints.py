"""Convert the cursor project's checkpoints, in place, to the formats lerobot loads.

    python examples/pi05/mars/cursor/tools/convert_checkpoints.py [--checkpoints DIR] [--steering [--base-policy P]]

DIR defaults to examples/pi05/mars/checkpoints (cursor_sa.paths.CHECKPOINTS).

- every policies/**/policy.pt (the cursor trainer's {config, state_dict, args}, `read_policy_pt`) becomes a lerobot
  `CursorFlowPolicy` directory beside it: config.json + model.safetensors (`save_pretrained`) and the policy's
  two processor pipelines (policy_preprocessor.json, policy_postprocessor.json and the unnormalizer's statistics:
  `make_cursor_flow_pre_post_processors`, which the factory's `make_pre_post_processors(config, pretrained_path=folder)`
  reloads, so a steering policy that loads the folder by path has the action statistics). The policy.pt is kept as
  policy.pt.orig. A policy folder converted before the pipelines (config.json, no pipelines) is given them.
- every adapters/**/adapter.pt (the cursor's {kind?, config, state_dict, args, obstacle}) is rewritten in
  the `AdapterModules.save_module` format (`from_cursor_checkpoint`; kind, config, weights, meta). The original is
  kept as adapter.pt.orig.
- with --steering, every adapters/**/adapter.pt (once in that format) also becomes a lerobot `SteeringPolicy`
  directory beside it: config.json + model.safetensors (`save_pretrained`; MARS, mode frs, the module in its slot,
  its config and scene settings recorded so the folder loads without adapter.pt) and the policy's two processor
  pipelines (policy_preprocessor.json, policy_postprocessor.json: `cursor_sa.steering.cursor_steering_pre_post_processors`'
  for that config, lerobot's with the cursor's render step before an image task module's scene-tokens step, so the
  pre-processor reads the trials' layouts; the factory's `make_pre_post_processors(config, pretrained_path=folder)`
  reloads them), `--base-policy` the policy folder it steers (the config's base_policy_path; unset by default).
  adapter.pt stays, and stays loadable by AdapterModules.load.

Each converted file is written to a temporary name, loaded back and its weights compared with the
original; only then is the original copied to *.orig and the new file moved into place (one atomic
replace for an adapter; a policy's policy.pt is removed last), so an interrupted run leaves every checkpoint
convertible and can simply be run again. An existing *.orig that differs from the file is never overwritten:
that file is skipped with a warning. Files already in the new format are left untouched, so re-running is a
no-op. The trainers write lerobot's formats themselves (the policy trainer `CursorFlowPolicy.save_pretrained` and
the pipelines, the adapter trainer `AdapterModules.save_module`), and the loaders read only those
(`cursor_sa.policy.load_policy` refuses a folder holding a policy.pt): this is the one reader of the cursor
project's policy.pt.
"""

import argparse
import filecmp
import json
import os
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

import torch

from lerobot.configs import PreTrainedConfig
from lerobot.policies.cursor_flow import CursorFlowConfig, CursorFlowPolicy, make_cursor_flow_pre_post_processors
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.steering import AdapterModules, LearnedTaskModule, LearnedUserModule, SteeringConfig, SteeringPolicy
from lerobot.utils.constants import POLICY_POSTPROCESSOR_DEFAULT_NAME, POLICY_PREPROCESSOR_DEFAULT_NAME

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # cursor_sa sits one folder up
from cursor_sa.paths import CHECKPOINTS  # noqa: E402
from cursor_sa.steering import MAX_SPEED, cursor_steering_pre_post_processors  # noqa: E402


def _same_weights(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)


def backup(path):
    """Keep path's original as path.orig (a copy, so path stays loadable until it is replaced). False, with a
    warning, when a different .orig is already there: that backup is never overwritten."""
    orig = path.with_name(path.name + ".orig")
    if orig.exists():
        if filecmp.cmp(path, orig, shallow=False):  # an interrupted earlier conversion of the same file
            return True
        print(f"warning: skipping {path}: {orig.name} exists and differs from it; move the old backup aside to "
              f"convert this file")
        return False
    shutil.copy2(path, orig)
    return True


POLICY_FILES = ("config.json", "model.safetensors")
PIPELINE_FILES = (f"{POLICY_PREPROCESSOR_DEFAULT_NAME}.json", f"{POLICY_POSTPROCESSOR_DEFAULT_NAME}.json")


def save_pipelines(config, folder):
    """The cursor policy's pipelines (`make_cursor_flow_pre_post_processors(config)`) saved into folder and verified:
    reloaded as the factory reloads them, the postprocessor scales a normalized action by the config's action_scale
    exactly. Returns the names of the files written (the two JSONs and the unnormalizer's statistics)."""
    folder = Path(folder)
    before = {f.name for f in folder.iterdir()}
    for pipeline in make_cursor_flow_pre_post_processors(config):
        pipeline.save_pretrained(folder)
    _, post = make_pre_post_processors(config, pretrained_path=str(folder))
    x = torch.ones(1, 1, 2)
    if not torch.equal(post(x), x * torch.tensor(config.action_scale)):
        raise RuntimeError(f"{folder}: the saved postprocessor does not unnormalize by action_scale {config.action_scale}")
    return sorted(f.name for f in folder.iterdir() if f.name not in before)


def read_policy_pt(path):
    """The cursor trainer's policy.pt: its {config, state_dict} (FlowPolicy's constructor config and weights; the
    file's other keys, the run's args, are left out), on the CPU."""
    ckpt = torch.load(Path(path), map_location="cpu")
    return {"config": ckpt["config"], "state_dict": ckpt["state_dict"]}


def convert_policy(path):
    """policies/<name>/policy.pt (`read_policy_pt`) -> policies/<name>/{config.json, model.safetensors, the
    pipelines' files}; True if converted. The new files are written and verified in a temporary folder and only then
    moved into place; policy.pt is removed last, after its backup, so a crash leaves a folder this converts again."""
    path = Path(path)
    ckpt = read_policy_pt(path)
    state = ckpt["state_dict"]
    config = CursorFlowConfig(**ckpt["config"], action_scale=float(state["action_scale"]), device="cpu")
    policy = CursorFlowPolicy(config)
    policy.model.load_state_dict(state)
    tmp = Path(tempfile.mkdtemp(prefix=".convert-", dir=path.parent))
    try:
        policy.save_pretrained(tmp)
        loaded = CursorFlowPolicy.from_pretrained(tmp, strict=True)
        if loaded.model.config != ckpt["config"] or not _same_weights(loaded.model.state_dict(), state):
            raise RuntimeError(f"{path}: the converted policy does not reproduce the checkpoint")
        names = [*POLICY_FILES, *save_pipelines(config, tmp)]
        if not backup(path):
            return False
        for name in names:
            os.replace(tmp / name, path.parent / name)
        path.unlink()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return True


def add_pipelines(folder):
    """A converted policy folder (config.json of a cursor_flow policy, no policy.pt) given the policy's pipelines
    (`save_pipelines`) when it lacks them; True if added. Written and verified in a temporary folder, then moved into
    place; the folder's other files are left as they are."""
    folder = Path(folder)
    if all((folder / name).exists() for name in PIPELINE_FILES):
        return False
    config = PreTrainedConfig.from_pretrained(folder)  # the registry reads its type: a CursorFlowConfig
    tmp = Path(tempfile.mkdtemp(prefix=".convert-", dir=folder))
    try:
        for name in save_pipelines(config, tmp):
            os.replace(tmp / name, folder / name)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return True


def _policy_folders(root):
    """The converted cursor policy folders under root/policies: config.json of type cursor_flow, no policy.pt."""
    for config in sorted((Path(root) / "policies").rglob("config.json")):
        if not (config.parent / "policy.pt").exists() and json.loads(config.read_text()).get("type") == "cursor_flow":
            yield config.parent


def converted(ckpt):
    """The `AdapterModules.save_module` format: a kind and a meta (the cursor formats have neither, or no meta)."""
    return "kind" in ckpt and "meta" in ckpt


def from_cursor_checkpoint(ckpt: dict) -> dict:
    """A cursor example module checkpoint (``{kind?, config, state_dict, args, obstacle}``; the first
    adapters, saved without ``kind``, are user modules) in the ``save_module`` format. A user
    module becomes a ``LearnedUserModule`` over 2 dims (same layers, same state-dict keys; its time
    embedding computes the same frequencies, so outputs agree to float rounding; its ``step_rank`` and
    ``cross_step_rank``, when set, carry over, and ``cross_step_dims``, which the cursor never had, stays
    None: the coupling covers both dims), a task module a ``LearnedTaskModule`` (over 2 dims).
    ``args`` and ``obstacle`` go into ``meta``."""
    kind = ckpt.get("kind", "user")
    config = dict(ckpt["config"])
    meta = {"args": ckpt.get("args"), "obstacle": ckpt.get("obstacle")}
    if kind == "user":
        ranks = {k: config[k] for k in ("step_rank", "cross_step_rank") if config.get(k)}  # only when set
        config = {
            "horizon": config["horizon"],
            "n_dims": 2,
            "d": config["d"],
            "tdim": config["tdim"],
            **ranks,
        }
        return {"kind": "user", "config": config, "state_dict": ckpt["state_dict"], "meta": meta}
    if kind == "task":
        config["n_dims"] = 2
        return {
            "kind": "task",
            "config": config,
            "state_dict": ckpt["state_dict"],
            "meta": meta,
        }
    raise ValueError(f"unknown cursor module kind {kind!r}; expected 'user' or 'task'")


def convert_adapter(path):
    """adapters/**/adapter.pt in place to the `AdapterModules.save_module` format. Returns its kind ("user" or
    "task"), "skipped" for a differing backup, or None when the file is already converted."""
    path = Path(path)
    ckpt = torch.load(path, map_location="cpu")
    if converted(ckpt):
        return None
    if "n_dims" not in ckpt["config"]:  # the cursor project's format
        new = from_cursor_checkpoint(ckpt)
    else:  # the cursor trainer since the port: the core's module configs, the cursor's keys
        new = {"kind": ckpt["kind"], "config": dict(ckpt["config"]), "state_dict": ckpt["state_dict"],
               "meta": {"args": ckpt.get("args"), "obstacle": ckpt.get("obstacle")}}
    kind = new["kind"]
    if kind == "task" and ckpt.get("arch", "obstacle") != "obstacle":
        raise ValueError(f"{path}: task module arch {ckpt['arch']!r}; only LearnedTaskModule is left")
    module = (LearnedTaskModule if kind == "task" else LearnedUserModule)(**new["config"])
    module.load_state_dict(new["state_dict"])
    tmp = path.with_name(path.name + ".tmp")
    try:
        AdapterModules.save_module(module, tmp, kind, meta=new["meta"])
        loaded, loaded_kind, _ = AdapterModules.load_module(tmp)
        if loaded_kind != kind or not _same_weights(loaded.state_dict(), ckpt["state_dict"]):
            raise RuntimeError(f"{path}: the converted module does not reproduce the checkpoint")
        if not backup(path):
            return "skipped"
        os.replace(tmp, path)  # the one step that changes adapter.pt, atomic: old or new, never neither
    finally:
        tmp.unlink(missing_ok=True)
    return kind


STEERING_FILES = ("config.json", "model.safetensors", f"{POLICY_PREPROCESSOR_DEFAULT_NAME}.json",
                  f"{POLICY_POSTPROCESSOR_DEFAULT_NAME}.json")  # the files a converted folder has


def convert_adapter_to_policy(path, base_policy_path=None):
    """adapters/<name>/adapter.pt (in the `AdapterModules.save_module` format) -> adapters/<name>/{config.json,
    model.safetensors, the two processor JSONs}, a lerobot `SteeringPolicy` (MARS: mode frs, the module in its slot,
    its config and scene settings recorded) and its pipelines (`cursor_steering_pre_post_processors`); True if
    converted, False when the folder already has them all. Written and verified (the module's weights reproduced by
    `SteeringPolicy.from_pretrained`) in a temporary folder, then moved into place; adapter.pt is left as it is."""
    path = Path(path)
    if all((path.parent / name).exists() for name in STEERING_FILES):
        return False
    adapter = AdapterModules.load(path)
    kind = adapter.kind
    slot = {"adapter_user": str(path)} if kind == "user" else {"adapter_task": str(path)}
    config = SteeringConfig(mode="frs", **slot, base_policy_path=None if base_policy_path is None else str(base_policy_path),
                            max_speed=MAX_SPEED, device="cpu")  # FRS's reference at the cursor's full-deflection speed
    policy = SteeringPolicy(config)
    tmp = Path(tempfile.mkdtemp(prefix=".convert-", dir=path.parent))
    try:
        policy.save_pretrained(tmp)
        for pipeline in cursor_steering_pre_post_processors(policy.config):
            pipeline.save_pretrained(tmp)
        loaded = SteeringPolicy.from_pretrained(tmp, strict=True)
        module = getattr(loaded.adapter, kind)
        if module.config != getattr(adapter, kind).config or not _same_weights(module.state_dict(), getattr(adapter, kind).state_dict()):
            raise RuntimeError(f"{path}: the steering policy does not reproduce the module")
        for file in sorted(tmp.iterdir()):  # the policy's files and the pipelines' (with any step state)
            os.replace(file, path.parent / file.name)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return True


def convert_tree(root=CHECKPOINTS, steering=False, base_policy_path=None):
    """Convert every policy and adapter checkpoint under root. Returns the counts converted (policies: a policy.pt
    converted, or a converted folder given the pipelines it lacked; adapters, of which task modules) and of the files
    skipped for a differing .orig backup; with `steering`, also the count of adapters given a SteeringPolicy folder
    (`convert_adapter_to_policy`)."""
    root = Path(root)
    done = [convert_policy(p) for p in sorted((root / "policies").rglob("policy.pt"))]
    done += [add_pipelines(folder) or None for folder in _policy_folders(root)]  # None: nothing to add
    kinds = Counter(convert_adapter(p) for p in sorted((root / "adapters").rglob("adapter.pt")))
    kinds.pop(None, None)
    skipped = done.count(False) + kinds.pop("skipped", 0)
    counts = {"policies": done.count(True), "adapters": sum(kinds.values()), "tasks": kinds["task"], "skipped": skipped}
    if steering:
        adapters = sorted(p for p in (root / "adapters").rglob("adapter.pt") if converted(torch.load(p, map_location="cpu")))
        counts["steering"] = sum(convert_adapter_to_policy(p, base_policy_path) for p in adapters)
    return counts


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoints", type=Path, default=CHECKPOINTS, help="the checkpoints folder")
    p.add_argument("--steering", action="store_true", help="also write a SteeringPolicy folder beside every adapter.pt")
    p.add_argument("--base-policy", type=Path, default=None, help="with --steering: the policy folder the adapters steer")
    args = p.parse_args(argv)
    counts = convert_tree(args.checkpoints, args.steering, args.base_policy)
    print(f"converted {counts['policies']} policies and {counts['adapters']} adapters "
          f"({counts['tasks']} task modules; skipped {counts['skipped']}) under {args.checkpoints}"
          + (f"; {counts['steering']} steering policies" if args.steering else ""))
    return counts


if __name__ == "__main__":
    main()
