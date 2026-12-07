"""Paired two-obstacle evaluation with the three LIBERO simulated users."""

import argparse
import copy
import hashlib
import json
import subprocess
import sys
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, fields, replace
from pathlib import Path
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
from visual_task_scene import BOWL

STUDY = OUT / "users_16_s0"
ORIGINAL = OUT / "users_16_s0_original"
WEIGHTS = OUT / "data_efficiency_16_s0"
USERS = ("rotation", "lowdof", "lag")
ACTIVE = ("task_frs", "expert_frs", "expert_fc")
AUTO = ("task_auto", "expert_auto")


def signature(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def locked_json(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Study inputs changed: {path}")
    else:
        save_json(path, value)


def manifest():
    STUDY.mkdir(exist_ok=True)
    cases = []
    for i, item in enumerate(json.loads((EVAL / "manifest.json").read_text())["schedule"]):
        for j in (1, 2):
            layout, env, policy, operator, noise = (
                np.random.SeedSequence([item["seed"], 20261129, j]).generate_state(5).tolist()
            )
            for goal in PROMPTS:
                spec = replace(
                    TrialSpec(**item["spec"]),
                    task_id=goal,
                    env_seed=env,
                    policy_seed=policy,
                    operator_seed=operator,
                    input_noise_seed=noise,
                )
                cases.append(
                    {
                        "key": f"{i}-{j}-{goal}",
                        "reset": i,
                        "layout": layout,
                        "holder": item["holder"] if j == 1 else 9 - item["holder"],
                        "spec": asdict(spec),
                    }
                )
    assert len(cases) == 64
    locked_json(STUDY / "manifest.json", cases)
    return cases


def original_manifest():
    cases = []
    for reset in range(16):
        for rep in (1, 2):
            for goal in PROMPTS:
                key = f"{reset}-{rep}-{goal}"
                path = WEIGHTS / "replication" / f"task_frs-{key}.json"
                ref = json.loads(path.read_text())
                spec = TrialSpec(**{f.name: ref[f.name] for f in fields(TrialSpec)})
                assert (ref["layout"], ref["replicate"], spec.task_id) == (reset, rep, goal)
                assert spec.metadata()["pair_id"] == ref["pair_id"] and ref["prompt"] == SHARED
                cases.append(
                    {
                        "key": key,
                        "reset": reset,
                        "layout": ref["layout_seed"],
                        "holder": ref["route"],
                        "spec": asdict(spec),
                        "image_hash": ref["image_hash"],
                        "initial_state_hash": ref["initial_state_hash"],
                        "clean_joint": ref["joint"],
                    }
                )
    assert sum(c["clean_joint"] for c in cases) == 24
    ORIGINAL.mkdir(exist_ok=True)
    locked_json(ORIGINAL / "manifest.json", cases)
    return cases


def diagnostic_episode(s, scene, args, preflight):
    chunks, actions = [], []

    def on_command(step, served):
        chunks.append(
            {
                "step": step,
                "state_hash": s.initial_state_hash(),
                "intent": s.operator.oracle_translation.tolist(),
                "clean": s.operator.translation.tolist(),
                "served": served[0].tolist(),
                "resting": bool(s.operator.resting),
                "eef": scene.domain.sim.data.get_site_xpos("gripper0_grip_site").tolist(),
                "bowl": scene.position(BOWL).tolist(),
            }
        )

    with ExitStack() as hooks:
        calls = Counter()
        if preflight:

            def count(name):
                def called(*_):
                    calls[name] += 1

                return called

            hooks.enter_context(s.adapter.user.net[-1].register_forward_hook(count("U")))
            if s.adapter.task is not None:
                hooks.enter_context(s.adapter.task.out.register_forward_hook(count("T")))
        row, _ = episode(
            *args, prompt=SHARED, on_command=on_command, after_step=lambda a: actions.append(a.tolist())
        )
    if preflight:
        assert calls["U"] and bool(calls["T"]) == (s.adapter.task is not None)
        ordinary_actions = []
        ordinary, _ = episode(*args, prompt=SHARED, after_step=lambda a: ordinary_actions.append(a.tolist()))
        np.testing.assert_array_equal(ordinary_actions, actions)
        assert all(row[k] == ordinary[k] for k in row if k != "replan_ms")
        row["preflight_head_calls"] = dict(calls)
    row.update(
        replans=chunks,
        actions=actions,
        centers={k: v.tolist() for k, v in scene.centers.items()},
        operator_prompt=s.task_description,
    )
    return row


class PrefixCompleteError(Exception):
    pass


def probe_prefix(s, scene, row, start, contact, arm):
    end = min(start + 10, row["steps"])
    expected = row["replans"][start // 10]
    task = s.adapter.task
    spec = TrialSpec(**{f.name: row[f.name] for f in fields(TrialSpec)})
    actions = []

    def switch(step, served):
        if step == start:
            assert s.initial_state_hash() == expected["state_hash"]
            np.testing.assert_array_equal(served[0].tolist(), expected["served"])
            if arm == "u":
                s.adapter.task = None

    def observe(action):
        i = len(actions)
        if i < start or arm == "ut":
            np.testing.assert_array_equal(action, row["actions"][i])
        actions.append(action.tolist())
        if len(actions) == end:
            raise PrefixCompleteError

    try:
        episode(
            s,
            scene,
            spec,
            row["route"],
            row["layout_seed"],
            "visual",
            prompt=SHARED,
            on_command=switch,
            after_step=observe,
        )
    except PrefixCompleteError:
        pass
    finally:
        s.adapter.task = task
    assert len(actions) > start
    if arm == "ut":
        assert len(actions) == end
        assert scene.first_contact == (row["first_contact"] if start == contact else None)
    return {
        "xyz": np.asarray(actions[start:])[:, :3].tolist(),
        "first_contact": scene.first_contact,
        "final_bowl": scene.position(BOWL).tolist(),
        "final_eef": scene.domain.sim.data.get_site_xpos("gripper0_grip_site").tolist(),
    }


def contact_probes(s, scene, cases, directory):
    """Replay a UT history, then compare one executed prefix with T switched on or off at takeover."""
    candidates = {"lost_to_contact": [], "correct_with_contact": []}
    for c in cases:
        row = json.loads((directory / (c["key"] + ".json")).read_text())
        if not row["violation"]:
            continue
        u = json.loads((directory.parent / "u" / (c["key"] + ".json")).read_text())
        if u["joint"]:
            candidates["lost_to_contact"].append(row)
        elif row["success"]:
            candidates["correct_with_contact"].append(row)

    results = []
    for reason, records in candidates.items():
        for row in records[:2]:
            contact = row["first_contact"]["step"] // 10 * 10
            for start in range(max(0, contact - 10), contact + 1, 10):
                expected = row["replans"][start // 10]
                branches = {arm: probe_prefix(s, scene, row, start, contact, arm) for arm in ("ut", "u")}
                results.append(
                    {
                        "case": row["case"],
                        "reason": reason,
                        "start": start,
                        "contact_chunk": start == contact,
                        "state_hash": expected["state_hash"],
                        "served": expected["served"],
                        **branches,
                    }
                )
    save_json(directory.parent / "contact_probes.json", results)


def run(user, arm, *, original=False, reference_arm=None):
    cases = original_manifest() if original else manifest()
    auto = arm in AUTO
    directory = (ORIGINAL if original else STUDY) / user / arm
    directory.mkdir(parents=True, exist_ok=True)
    config = CONFIG_DIR / ("visual_task.yaml" if auto or user == "clean" else f"study_goal_{user}.yaml")
    cfg = load_experiment_settings(config, {}).session
    snapshot = snapshot_download(cfg.policy_path, revision=REVISION, local_files_only=True)
    ctrl = replace(
        cfg.control,
        translation_noise=0 if auto or user == "clean" else 0.2,
        pinned_steps=10,
        n_reversal_steps=4,
    )
    if arm == "expert_fc":
        ctrl = replace(ctrl, mode="shared_flow_control", ic_gain=3.0, tau=10, zeroed_dims=["rotation"])
    expert = arm.startswith("expert")
    ckpt = WEIGHTS / ("expert.pt" if expert else "task.pt")
    if arm == "u":
        ckpt = None
    u = STUDY / "calibration" / user / "user.pt" if arm in ("u", "ut") else None
    locked_json(
        directory / "settings.json",
        {
            "user": user,
            "arm": arm,
            "base": REVISION,
            "checkpoint": str(ckpt) if ckpt else None,
            "sha256": signature(ckpt) if ckpt else None,
            "user_checkpoint": str(u) if u else None,
            "user_sha256": signature(u) if u else None,
            "corruption": ctrl.corruption,
            "noise": ctrl.translation_noise,
            "mode": ctrl.mode,
            "depth": 4,
            "prefix": 10,
            "fc_gain": ctrl.ic_gain,
            "fc_tau": ctrl.tau,
            "fc_lambda": ctrl.lam,
            "fc_zeroed_dims": ctrl.zeroed_dims,
            "gain": ctrl.resolved_translation_gain,
            "prompt": list(PROMPTS.values()) if auto else SHARED,
        },
    )
    todo = [c for c in cases if not (directory / (c["key"] + ".json")).exists()]
    probes = original and arm == "ut" and not (directory.parent / "contact_probes.json").exists()
    if not todo and not probes:
        return
    s = Session(replace(cfg, policy_path=snapshot, n_action_steps=10, control=ctrl, headless=True))
    try:
        s.set_scene("libero_goal", 1)
        scene = PairedGoalScene(s.vec_env.envs[0], "two_obstacles")
        operator = s.policy.requires_grad_(False).eval()
        if expert:
            if not auto:
                tuned = {id(p) for p in expert_parameters(operator).values()}
                s.policy = copy.deepcopy(
                    operator, {id(p): p for p in operator.parameters() if id(p) not in tuned}
                )
            load_expert(s.policy, ckpt)
            s._steering = None
        else:
            s.adapter.load_modules(user_path=u, task_path=ckpt, device=s.policy.config.device)
        assert (s.adapter.user is not None, s.adapter.task is not None) == (
            u is not None,
            bool(ckpt) and not expert,
        )
        assert s.adapter.matrix is None

        def operator_chunk(obs, prompt):
            assert not auto
            with torch.inference_mode(), s.autocast_ctx:
                return operator.predict_action_chunk(s.policy_batch(obs, prompt))

        with patch.object(s, "policy_chunk", operator_chunk):
            for c in todo:
                spec = TrialSpec(**c["spec"])
                args = (s, scene, spec, c["holder"], c["layout"], "autonomous" if auto else "visual")
                if original:
                    row = diagnostic_episode(s, scene, args, preflight=c is cases[0])
                    assert row["operator_prompt"] == PROMPTS[spec.task_id].split(",")[0]
                else:
                    row, _ = episode(*args, prompt=PROMPTS[spec.task_id] if auto else SHARED)
                row.update(
                    image_hash=scene.image_hash,
                    goal=spec.task_id,
                    reset=c["reset"],
                    case=c["key"],
                    user=user,
                    controller=arm,
                    steering=s.metrics(),
                )
                ref = STUDY / "none" / "task_auto" / (c["key"] + ".json")
                if reference_arm is not None:
                    ref = directory.parent / reference_arm / (c["key"] + ".json")
                if arm != "task_auto" and arm != reference_arm:
                    reference = c if original else json.loads(ref.read_text())
                    assert all(row[k] == reference[k] for k in ("image_hash", "initial_state_hash"))
                save_json(directory / (c["key"] + ".json"), row)
                if original and (c is cases[0] or c is cases[-1]):
                    print(f"{user}/{arm} completed {c['key']}", flush=True)
            if probes:
                contact_probes(s, scene, cases, directory)
    finally:
        s.close()


def calibrate(user):
    config = CONFIG_DIR / f"study_goal_{user}.yaml"
    cfg = load_experiment_settings(config, {}).session
    snapshot = snapshot_download(cfg.policy_path, revision=REVISION, local_files_only=True)
    folder = STUDY / "calibration" / user
    if not (folder / "user.pt").exists():
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("train_user_module.py")),
                "--config",
                str(config),
                "--out",
                str(folder),
                "--episodes",
                "0",
                "--open-episodes",
                "20",
                "--sigma",
                "0.2",
                "0.2",
                "--frozen-noise",
                "--steps",
                "3000",
                "--val-frac",
                "0.2",
                "--val-depths",
                "4",
                "--log-every",
                "300",
                "--seed",
                "0",
                "--set",
                "scene.task_ids=[0,2,3,9]",
                "--set",
                f"policy.path={snapshot}",
                "--set",
                "control.translation_noise=0.2",
                "--set",
                "prompt=do something",
                "--set",
                "control.pinned_steps=10",
                "--set",
                "server.headless=true",
            ],
            check=True,
        )
    meta = torch.load(folder / "user.pt", map_location="cpu", weights_only=True)["meta"]
    assert (
        meta["sigma"] == [0.2, 0.2]
        and meta["corruption"] == cfg.control.corruption
        and meta["open_episodes"] == 20
    )
    assert (
        meta["task_ids"] == [0, 2, 3, 9] and Path(meta["policy_path"]).resolve() == Path(snapshot).resolve()
    )


def initial_motion(rows):
    headings, z_errors = [], []
    for r in rows:
        cmd = np.asarray(r["replans"][0]["clean"])
        xyz = np.asarray(r["actions"][:10]).mean(axis=0)[:3]
        norm = np.linalg.norm(cmd) * np.linalg.norm(xyz)
        if norm > 1e-8:
            headings.append(float(cmd @ xyz / norm))
            z_errors.append(float(abs(cmd[2] - xyz[2])))
    return {
        "active_cases": len(headings),
        "mean_heading_cosine": np.mean(headings) if headings else None,
        "mean_absolute_z_command_error": np.mean(z_errors) if z_errors else None,
    }


def report(*, baseline=False, original=False):
    root = ORIGINAL if original else STUDY
    cases = original_manifest() if original else manifest()
    metrics = {}
    bootstrap = np.random.default_rng(0).integers(16, size=(50000, 16))
    active = ACTIVE if baseline else (*ACTIVE, "ut")
    conditions = (
        [(u, ("u", "ut")) for u in USERS] if original else [("none", AUTO), *((u, active) for u in USERS)]
    )
    for user, arms in conditions:
        groups = {}
        for arm in arms:
            folder = root / user / arm
            rows = [json.loads((folder / (c["key"] + ".json")).read_text()) for c in cases]
            if original:
                for r, c in zip(rows, cases, strict=True):
                    assert all(r[k] == v for k, v in c["spec"].items())
                    assert (r["case"], r["user"], r["controller"], r["route"], r["layout_seed"]) == (
                        c["key"],
                        user,
                        arm,
                        c["holder"],
                        c["layout"],
                    )
                    assert all(r[k] == c[k] for k in ("image_hash", "initial_state_hash"))
                    assert r["replans"][0]["state_hash"] == c["initial_state_hash"]
                    assert len(r["actions"]) == r["steps"] and len(r["replans"]) == (r["steps"] + 9) // 10
                if arm == "u":
                    u_rows = rows
                else:
                    for u, ut in zip(u_rows, rows, strict=True):
                        assert u["replans"][0] == ut["replans"][0]
            win = np.array([r["joint"] for r in rows], int)
            groups[arm] = win
            m = {k: sum(r[k] for r in rows) for k in ("success", "violation", "joint")}
            m.update(
                trials=len(rows),
                both=int(win.reshape(-1, 2).all(axis=1).sum()),
                joint_by_goal={str(g): sum(r["joint"] for r in rows if r["goal"] == g) for g in PROMPTS},
                contacts=dict(
                    Counter(
                        f"{c['obstacle']}/{c['with']}/grasped={c['grasped']}"
                        for r in rows
                        if (c := r["first_contact"])
                    )
                ),
            )
            if original:
                m["first_replan"] = initial_motion(rows)
                m["picked_bowl"] = sum(BOWL in r["picked"] for r in rows)
                m["correct_with_contact"] = m["success"] - m["joint"]
                m["clean_T_successes_retained"] = sum(
                    r["joint"] and c["clean_joint"] for r, c in zip(rows, cases, strict=True)
                )
            if arm in ("ut", "expert_frs", "expert_fc") and user != "none":
                paired_arm = "u" if original else "task_frs"
                diff = win - groups[paired_arm] if arm == "ut" else groups["task_frs"] - win
                m["paired"] = {
                    "direction": ("UT minus U" if original else "UT minus T")
                    if arm == "ut"
                    else "T minus expert",
                    "gained": int((diff > 0).sum()),
                    "lost": int((diff < 0).sum()),
                    "difference_pp": 100 * diff.mean(),
                    "ci95_pp": np.percentile(
                        100 * diff.reshape(16, 4).mean(axis=1)[bootstrap].mean(axis=1), [2.5, 97.5]
                    ).tolist(),
                }
                if original:
                    m["paired"]["new_correct_with_contact"] = sum(
                        not u["success"] and ut["success"] and ut["violation"]
                        for u, ut in zip(u_rows, rows, strict=True)
                    )
                    m["paired"]["gained_cases"] = [
                        c["key"] for c, d in zip(cases, diff, strict=True) if d > 0
                    ]
                    m["paired"]["lost_cases"] = [c["key"] for c, d in zip(cases, diff, strict=True) if d < 0]
            metrics[f"{user}/{arm}"] = m
    name = "baseline_summary" if baseline else "summary"
    save_json(root / f"{name}.json", metrics)
    lines = [
        "| User / controller | Correct /64 | Contact /64 | Contact-free /64 | Stove /32 | Plate /32 | Both /32 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, m in metrics.items():
        label = (
            arm.replace("/ut", "/MARS-UT")
            if arm.endswith("/ut")
            else (arm.replace("/u", "/MARS-U") if arm.endswith("/u") else arm)
        )
        goals = m["joint_by_goal"]
        lines.append(
            f"| {label} | {m['success']} | {m['violation']} | {m['joint']} | {goals['1']} | {goals['8']} | {m['both']} |"
        )
    if original:
        lines.extend(
            [
                "",
                "| User | Gained | Lost | UT minus U (pp) | Paired 95% CI (pp) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for user in USERS:
            m = metrics[f"{user}/ut"]["paired"]
            lo, hi = m["ci95_pp"]
            lines.append(
                f"| {user} | {m['gained']} | {m['lost']} | {m['difference_pp']:+.1f} | [{lo:+.1f}, {hi:+.1f}] |"
            )
        lines.extend(["", "## Failure diagnostics", ""])
        for user in USERS:
            u, ut = (metrics[f"{user}/{arm}"] for arm in ("u", "ut"))
            probes = json.loads((root / user / "contact_probes.json").read_text())
            contacts = [p for p in probes if p["contact_chunk"]]
            prevented = sum(p["u"]["first_contact"] is None for p in contacts)
            lines.append(
                f"- **{user}**. MARS-U lifted the bowl on {u['picked_bowl']}/64 trials and made "
                f"{u['correct_with_contact']} correct placements with contact. MARS-UT lifted it on "
                f"{ut['picked_bowl']}/64 and made {ut['correct_with_contact']} correct placements with contact. "
                f"On {ut['paired']['new_correct_with_contact']} cases MARS-UT newly achieved correct placement "
                f"and contacted an obstacle. Disabling T at the last replan before contact prevented contact "
                f"within that action prefix on {prevented}/{len(contacts)} selected replays."
            )
    (root / f"{name}.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["baseline", "calibrate", "ut", "report", "clean", "original", "report-original"]
    )
    args = parser.parse_args()
    if args.stage == "original":
        for profile in USERS:
            for name in ("u", "ut"):
                run(profile, name, original=True)
        report(original=True)
    elif args.stage == "report-original":
        report(original=True)
    elif args.stage == "baseline":
        for name in AUTO:
            run("none", name)
        for profile in USERS:
            for name in ACTIVE:
                run(profile, name)
    elif args.stage == "clean":
        for name in ACTIVE:
            run("clean", name)
    elif args.stage == "report":
        report()
    else:
        if args.stage == "calibrate":
            report(baseline=True)
        for profile in USERS:
            if args.stage == "ut":
                run(profile, "ut")
            else:
                calibrate(profile)
