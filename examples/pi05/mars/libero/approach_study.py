"""Paired approach-window study. Run after scaled_updates_results.json exists for 64 demos."""

import fcntl
import json
from collections import defaultdict
from dataclasses import asdict, fields, replace
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import full_route_training as ft
from holder_interventions import lateral, perturb
from two_obstacle_users import original_manifest, signature
from visual_task_scene import BOWL

ROOT = ft.OUT
OUT = ROOT / "approach_study"
BASE = {48: ROOT / "data_efficiency_48_s1_u3000", 64: ROOT / "data_efficiency_64_s0_u4000"}
OBJECTS = ("pepper_mill", "utensil_holder")


def read(p):
    return json.loads(p.read_text())


def case_from(row):
    return (
        ft.TrialSpec(**{f.name: row[f.name] for f in fields(ft.TrialSpec)}),
        row["route"],
        row["layout_seed"],
    )


def measure(scene, case, actions):
    scene.reset(case[0], case[2], case[1])
    obstacle = OBJECTS[int(case[1] == 8)]
    sim = scene.domain.sim
    pairs = [
        (i, j)
        for i, g in scene.contact_groups.items()
        if g == "bowl" and sim.model.geom_contype[i]
        for j, o in scene.obstacle_geoms.items()
        if o == obstacle
    ]
    positions = [scene.start.copy()]
    gaps = []
    for i, action in enumerate(actions):
        _, done, ok = scene.step(action)
        held = scene.domain._check_grasp(
            scene.domain.robots[0].gripper, scene.domain.objects_dict[BOWL].contact_geoms
        )
        gaps.append(
            min(mujoco.mj_geomDistance(sim.model._model, sim.data._data, a, b, 0.15, None) for a, b in pairs)
            if held
            else np.inf
        )
        positions.append(scene.position(BOWL))
        if done:
            break
    assert ok and not scene.violation and i + 1 == len(actions)
    minimum = min(gaps)
    tags = []
    if np.isfinite(minimum):
        closest = int(np.argmin(gaps))
        axis = (scene.goal - scene.start)[:2]
        normal = np.array([-axis[1], axis[0]]) / np.linalg.norm(axis)
        for t in range(0, len(actions) - 9, 10):
            if 10 <= closest - t <= 40:
                a, b = positions[t], positions[t + 10]
                side = lambda p: abs((p[:2] - scene.center) @ normal)
                if max(b[2] - a[2], side(b) - side(a)) >= 0.005:
                    tags.append(t // 10)
    return dict(tags=tags, obstacle=obstacle, gap=float(minimum) if np.isfinite(minimum) else None)


def fit(s, scene, n, name, rows, files):
    out = OUT / f"{n}_{name}"
    out.mkdir(exist_ok=True)
    folder = out / "demos"
    folder.mkdir(exist_ok=True)
    for r in rows:
        dest = folder / (r["trial"] + ".npz")
        if not dest.exists():
            dest.symlink_to(files[r["trial"]].resolve())
    ft.save_json(out / "dataset.json", rows)
    labels = {}
    for r in rows:
        if r["goal"] == 8:
            key = r["trial"]
            source = (
                OUT / "collection" / (key + ".json")
                if key.startswith("wide-")
                else ft.PAIRS / (key + ".json")
            )
            with np.load(files[key]) as d:
                labels[key] = measure(scene, case_from(read(source)), d["action"])
    ft.save_json(out / "labels.json", labels)
    original = ft.windows

    def weighted(updates):
        ds, schedule = original(updates)
        rng = np.random.default_rng(701)
        counts = defaultdict(lambda: [0, 0, 0])
        for batch in schedule:
            for j, (p, i, t) in enumerate(batch):
                if p.stem not in labels:
                    continue
                tags = labels[p.stem]["tags"]
                size = len(ds.states[p])
                # Mixture with the original uniform draw gives each tagged start weight three.
                new = (
                    int(rng.choice(tags))
                    if tags and rng.random() < 2 * len(tags) / (size + 2 * len(tags))
                    else i
                )
                batch[j] = (p, new, 10 * new)
                c = counts[p.stem]
                c[0] += 1
                c[1] += i in tags
                c[2] += new in tags
        ft.save_json(out / "sampling.json", dict(counts))
        return ds, schedule

    if not (out / "task.pt").exists():
        print("Training", out, flush=True)
        with patch.object(ft, "OUT", out), patch.object(ft, "windows", weighted):
            ft.train(s, "task", updates=n * 125 // 2)
    return out, labels


def evaluate(s, scene, model, cases, path):
    path.mkdir(parents=True, exist_ok=True)
    s.adapter.load_modules(task_path=model / "task.pt", device=s.policy.config.device)
    rows = {}
    for c in cases:
        dest = path / (c["key"] + ".json")
        if not dest.exists():
            for _ in range(3):
                row, _ = ft.episode(
                    s, scene, ft.TrialSpec(**c["spec"]), c["holder"], c["layout"], "visual", prompt=ft.SHARED
                )
                row["image_hash"] = scene.image_hash
                if all(row[k] == c.get(k, row[k]) for k in ("image_hash", "initial_state_hash")):
                    break
            else:
                raise RuntimeError(c["key"])
            ft.save_json(dest, row)
        rows[c["key"]] = read(dest)
    return rows


def compare(old, new):
    report = {}
    for group in (
        "all",
        "plate",
        "stove",
        *OBJECTS,
        "plate/pepper_mill",
        "plate/utensil_holder",
        "stove/pepper_mill",
        "stove/utensil_holder",
    ):
        pairs = []
        for k, r in new.items():
            a = old[k]
            assert all(a[x] == r[x] for x in ("initial_state_hash", "image_hash", "pair_id", "prompt"))
            g = "plate" if r["task_id"] == 8 else "stove"
            o = OBJECTS[int(r["task_id"] == r["route"])]
            if group in ("all", g, o, g + "/" + o):
                pairs.append((a, r))
        report[group] = dict(
            count=len(pairs),
            joint=sum(b["joint"] for a, b in pairs),
            placed=sum(b["success"] for a, b in pairs),
            gain=sum(b["joint"] and not a["joint"] for a, b in pairs),
            loss=sum(a["joint"] and not b["joint"] for a, b in pairs),
        )
    return report


def collect(s, scene, rows):
    folder = OUT / "collection"
    folder.mkdir(exist_ok=True)
    s.adapter.load_modules(task_path=ft.CHECKPOINT, device=s.policy.config.device)
    specs = list({r["init_state_id"]: case_from(r)[0] for r in rows}.values())
    heldout = {c["spec"]["init_state_id"] for c in original_manifest()}
    assert not heldout.intersection(x.init_state_id for x in specs)
    accepted = []
    for oi, o in enumerate(OBJECTS):
        kept = 0
        for i in range(20):
            spec = replace(specs[i % len(specs)], task_id=8)
            seed = int(np.random.SeedSequence([812731, oi, i]).generate_state(1)[0])
            case = spec, (1, 8)[oi], seed
            key = f"wide-{oi}-{i}"
            dest = folder / (key + ".json")
            if not dest.exists():
                records, acts, hit, _ = ft.source(s, scene, case)
                row = dict(**asdict(spec), route=case[1], layout_seed=seed, accepted=False, contact=hit)
                if hit and hit["obstacle"] == o and hit["with"] == "bowl" and hit["grasped"]:
                    for t in sorted((t for t in records if 20 <= hit["step"] - t <= 40), reverse=True):
                        prefix = records[t]["action"]
                        side = lateral(prefix, scene)
                        for direction in (side, -side, [0, 0, 1]):
                            v = perturb(prefix, np.asarray(direction), 0.30)
                            result, data = ft.capture(s, scene, ft.branch, case, acts, records, t, v)
                            if result["joint"]:
                                m = measure(scene, case, data["action"])
                                if m["gap"] is not None and m["gap"] >= 0.015:
                                    np.savez_compressed(folder / (key + ".npz"), **data)
                                    row.update(accepted=True, start=t, measurement=m)
                                    break
                        if row["accepted"]:
                            break
                ft.save_json(dest, row)
            if read(dest)["accepted"]:
                accepted.append(dict(trial=key, goal=8, rescue=True, prompt=ft.PROMPTS[8], accepted=True))
                kept += 1
                if kept == 2:
                    break
    return accepted


def run(s, scene):
    cases = original_manifest()
    budgets = {}
    need = []
    models = {}
    summary = {}
    for n, base in BASE.items():
        rows = [r for r in read(base / "dataset.json") if r["accepted"]]
        files = {r["trial"]: base / "demos" / (r["trial"] + ".npz") for r in rows}
        assert len(files) == len(rows) == n
        model, labels = fit(s, scene, n, "weighted", rows, files)
        old = {c["key"]: read(base / "replication" / ("task_frs-" + c["key"] + ".json")) for c in cases}
        new = evaluate(s, scene, model, cases, model / "pilot")
        rep = compare(old, new)
        delta = lambda group: rep[group]["gain"] - rep[group]["loss"]
        covered = {m["obstacle"] for m in labels.values() if m["tags"]}
        if delta("all") < 3 or delta("plate") < 2 or delta("stove") < -1 or len(covered) < 2:
            need.append(n)
        budgets[n] = rows, files, labels, old, new
        models[n] = model
        summary[n] = {"weighted": rep, "needs_collection": n in need}
        ft.save_json(OUT / "pilot.json", summary)
    if need:
        pair_rows = [read(ft.PAIRS / (r["trial"] + ".json")) for r in budgets[64][0]]
        with patch.object(s.operator, "settings", replace(s.operator.settings, let_go_cosine=None)):
            added = collect(s, scene, pair_rows)
        counts = {
            o: sum(
                read(OUT / "collection" / (r["trial"] + ".json"))["contact"]["obstacle"] == o for r in added
            )
            for o in OBJECTS
        }
        attempts = {
            o: len(list((OUT / "collection").glob(f"wide-{i}-*.json"))) for i, o in enumerate(OBJECTS)
        }
        ft.save_json(OUT / "collection_counts.json", dict(accepted=counts, attempts=attempts))
        # Keep replacements balanced even when collection exhausts its cap.
        available = min(counts.values())
        added = [
            r for i in range(2) for r in [r for r in added if r["trial"].startswith(f"wide-{i}-")][:available]
        ]
        if added:
            anchor = min(need)
            rows, _, labels, _, _ = budgets[anchor]
            removed = set()
            for o in OBJECTS:
                choices = sorted(
                    (labels[r["trial"]]["gap"], r["trial"])
                    for r in rows
                    if r["goal"] == 8
                    and r["rescue"]
                    and labels[r["trial"]]["obstacle"] == o
                    and labels[r["trial"]]["gap"] is not None
                )
                assert len(choices) > available
                removed.update(k for _, k in choices[:available])
            for n in need:
                rows, files, _, old, new = budgets[n]
                assert removed <= files.keys()
                updated = [r for r in rows if r["trial"] not in removed] + added
                assert len(updated) == n
                files.update({r["trial"]: OUT / "collection" / (r["trial"] + ".npz") for r in added})
                model, _ = fit(s, scene, n, "wide", updated, files)
                test = evaluate(s, scene, model, cases, model / "pilot")
                summary[n].update(wide_vs_original=compare(old, test), wide_vs_weighted=compare(new, test))
                models[n] = model
                ft.save_json(OUT / "pilot.json", summary)

    curve = {
        f"{n}_s{i}": ROOT / f"data_efficiency_{n}_s{i}"
        for n, draws in ((8, 1), (16, 3))
        for i in range(draws)
    }
    curve.update({"32": ROOT / "data_efficiency_32_s1_u2000", **{str(n): p for n, p in models.items()}})
    fresh = []
    for c in cases:
        seed, env, policy, operator, noise = (
            np.random.SeedSequence([c["layout"], 831527]).generate_state(5).tolist()
        )
        spec = replace(
            ft.TrialSpec(**c["spec"]),
            env_seed=env,
            policy_seed=policy,
            operator_seed=operator,
            input_noise_seed=noise,
        )
        fresh.append(dict(key=c["key"], holder=c["holder"], spec=asdict(spec), layout=seed))
    ft.save_json(
        OUT / "confirmation_lock.json",
        dict(models={k: signature(p / "task.pt") for k, p in curve.items()}, cases=fresh),
    )
    scores = {}
    ref = None
    for key, model in curve.items():
        rows = evaluate(s, scene, model, fresh, OUT / "confirmation" / key)
        if ref is None:
            ref = rows
            for c in fresh:
                for field in ("initial_state_hash", "image_hash"):
                    c[field] = ref[c["key"]][field]
        compare(ref, rows)
        scores[key] = np.array([rows[c["key"]]["joint"] for c in fresh]).reshape(16, 4).mean(axis=1)
    points = {
        n: np.mean([v for k, v in scores.items() if k.split("_")[0] == str(n)], axis=0)
        for n in (8, 16, 32, 48, 64)
    }
    sample = np.random.default_rng(813).integers(16, size=(10000, 16))
    result = {}
    prev = None
    for n, x in points.items():
        result[n] = dict(
            percent=100 * x.mean(), ci=(100 * np.quantile(x[sample].mean(1), [0.025, 0.975])).tolist()
        )
        if prev is not None:
            result[n]["paired_change_pp"] = 100 * (x - prev).mean()
            result[n]["paired_change_ci"] = (
                100 * np.quantile((x - prev)[sample].mean(1), [0.025, 0.975])
            ).tolist()
        prev = x
    ft.save_json(
        OUT / "results.json",
        dict(curve=result, draw_percent={k: 100 * v.mean() for k, v in scores.items()}, pilot=summary),
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for n, p in BASE.items():
            assert read(p / "scaled_updates_results.json")["trials_per_method"] == 64
        cfg = ft.load_experiment_settings(ft.CONFIG_DIR / "visual_task.yaml", {}).session
        path = ft.snapshot_download(cfg.policy_path, revision=ft.REVISION, local_files_only=True)
        s = ft.Session(
            replace(
                cfg,
                policy_path=path,
                control=replace(cfg.control, n_reversal_steps=4, pinned_steps=10),
                n_action_steps=10,
                headless=True,
            )
        )
        try:
            s.policy.requires_grad_(False).eval()
            s.set_scene("libero_goal", 1)
            run(s, ft.PairedGoalScene(s.vec_env.envs[0], "two_obstacles"))
        finally:
            s.close()
