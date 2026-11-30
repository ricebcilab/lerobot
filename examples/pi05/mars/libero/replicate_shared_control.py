"""Paired controller replication on fresh layouts of the 16 held-out reset states."""

import copy
import json
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import torch
from full_route_training import (
    CONFIG_DIR,
    EVAL,
    OUT,
    PROMPTS,
    REVISION,
    SHARED,
    PairedGoalScene,
    Session,
    TrialSpec,
    episode,
    expert_parameters,
    load_experiment_settings,
    load_expert,
    save_json,
    snapshot_download,
)


def main():
    directory = OUT / "replication"
    directory.mkdir(exist_ok=True)
    schedule = json.loads((EVAL / "manifest.json").read_text())["schedule"]
    cfg = load_experiment_settings(CONFIG_DIR / "visual_task.yaml", {}).session
    cfg.control.n_reversal_steps, cfg.control.pinned_steps = 4, 10
    path = snapshot_download(cfg.policy_path, revision=REVISION, local_files_only=True)
    s = Session(replace(cfg, policy_path=path, n_action_steps=10, headless=True))
    try:
        s.set_scene("libero_goal", 1)
        scene = PairedGoalScene(s.vec_env.envs[0], "two_obstacles")
        operator = s.policy.requires_grad_(False).eval()

        def command(obs, prompt):
            with torch.inference_mode(), s.autocast_ctx:
                return operator.predict_action_chunk(s.policy_batch(obs, prompt))

        for arm in ("task_frs", "expert_frs", "expert_fc"):
            if arm == "task_frs":
                s.adapter.load_modules(task_path=OUT / "task.pt", device=s.policy.config.device)
            elif arm == "expert_frs":
                s.adapter.task = None
                tuned = {id(p) for p in expert_parameters(operator).values()}
                s.policy = copy.deepcopy(
                    operator, {id(p): p for p in operator.parameters() if id(p) not in tuned}
                )
                load_expert(s.policy, OUT / "expert.pt")
                s._steering = None
            else:
                s.apply_control(
                    replace(
                        cfg.control, mode="shared_flow_control", ic_gain=3.0, tau=10, zeroed_dims=["rotation"]
                    )
                )
            with patch.object(s, "policy_chunk", command):
                for i, item in enumerate(schedule):
                    for rep in (1, 2):
                        seeds = np.random.SeedSequence([item["seed"], 92741, rep]).generate_state(5).tolist()
                        seed, env, policy, operator_seed, noise = seeds
                        spec = replace(
                            TrialSpec(**item["spec"]),
                            env_seed=env,
                            policy_seed=policy,
                            operator_seed=operator_seed,
                            input_noise_seed=noise,
                        )
                        holder = item["holder"] if rep == 1 else 9 - item["holder"]
                        for goal in PROMPTS:
                            key = f"{i}-{rep}-{goal}.json"
                            dest = directory / f"{arm}-{key}"
                            if dest.exists():
                                continue
                            row, _ = episode(
                                s, scene, replace(spec, task_id=goal), holder, seed, "visual", prompt=SHARED
                            )
                            row.update(
                                controller=arm,
                                layout=i,
                                replicate=rep,
                                goal=goal,
                                image_hash=scene.image_hash,
                            )
                            if arm != "task_frs":
                                ref = json.loads((directory / f"task_frs-{key}").read_text())
                                assert all(row[k] == ref[k] for k in ("initial_state_hash", "image_hash"))
                            save_json(dest, row)
    finally:
        s.close()


if __name__ == "__main__":
    main()
