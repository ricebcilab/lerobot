"""The LIBERO user study's report (CPU only; user_study.sh wrote the runs under ROOT/<user>/): Goal-6 under the released
lerobot/pi05_libero_finetuned and "do something", the told policy's plan as the operator, translation noise 0.063 at
every read, three corruption profiles (rotation, a fixed 60 degree 3-D rotation; lowdof, the vertical component
dropped; lag, a lag-and-turn field). Per user: the open-loop check of its user modules (the share of the gap from FRS on
the user's command to FRS on the uncorrupted readout that the module closes, read at the module's own depth; a pass
closes half and keeps the executed length within 10%), its tuning runs and picks (user_study_pick.py: 30 trials, each
task's first 5 start states), and the test on each task's 11th to 20th start state (60 trials an arm): MARS at its
tuned depth and prefix, FRS without a module there (the ablation), FC at gain 1.5 and FRS at the full reversal, each
tuned on its paper's one knob. Paired comparisons on the shared resets (gained / lost, exact McNemar).
Bar per user, stated before the run: MARS ahead of both tuned baselines by 15 points or more pooled, each with a
paired p below 0.05.

  user_study_report.py [users, default: rotation lowdof lag]

ROOT (the results) and MODULES (the user modules) are the environment's, by default user_study.sh's.
"""

import glob
import json
import os
import re
import sys
from math import comb, sqrt
from pathlib import Path

import numpy as np
import yaml
from user_study_pick import REPO, ROOT, order, picks, runs

MODULES = REPO / os.environ.get(
    "MODULES", "examples/pi05/mars/checkpoints/adapters/libero_sim"
)  # <user>/d<depth>/
USERS = ("rotation", "lowdof", "lag")
TASKS = {
    1: "bowl on the stove",
    4: "bowl on top of the cabinet",
    5: "push the plate to the front of the stove",
    6: "cream cheese in the bowl",
    7: "turn on the stove",
    8: "bowl on the plate",
}
ARMS = ("mars", "frs_shallow", "fc", "frs")
PAIRS = (
    ("mars", "fc"),
    ("mars", "frs"),
    ("mars", "frs_shallow"),
    ("frs_shallow", "fc"),
    ("frs_shallow", "frs"),
    ("fc", "frs"),
)
MARGIN, ALPHA = 15.0, 0.05
PAIR = re.compile(r"(d\d+_\w+) (None|-?\d+(?:\.\d+)?)")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    centre, half = p + z * z / (2 * n), z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n)


def mcnemar(gained: int, lost: int) -> float:
    n, k = gained + lost, min(gained, lost)
    return 1.0 if not n else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def versus(a: dict, b: dict, task: int | None = None) -> tuple[int, int, int]:
    names = [t for t in sorted(set(a) & set(b)) if task is None or a[t]["task"] == task]
    gained = sum(a[t]["success"] and not b[t]["success"] for t in names)
    lost = sum(b[t]["success"] and not a[t]["success"] for t in names)
    return gained, lost, len(names)


def last_entry(folder: Path) -> tuple[dict, str]:
    """The last validation of a module's training and where it was read from."""
    if (folder / "train_log.json").exists():
        entry = json.loads((folder / "train_log.json").read_text())["log"][-1]
        return entry, f"train_log.json, step {entry['step']} (final)"
    lines = [
        ln for ln in (folder / "train.log").read_text().splitlines() if re.match(r"step\s+\d+\s+train ", ln)
    ]
    if not lines:
        return {}, "no validation yet"
    entry = {k: None if v == "None" else float(v) for k, v in PAIR.findall(lines[-1])}
    return entry, f"train.log, step {int(lines[-1].split()[1])} (still training)"


def load(folder: Path) -> dict:
    rows = {}
    for f in sorted(glob.glob(str(folder / "20*" / "trial_*.npz"))):
        z = np.load(f, allow_pickle=True)
        done = np.flatnonzero(z["terminated"] | z["truncated"])
        rows[Path(f).stem] = {
            "task": int(z["task_id"]),
            "success": bool(z["success"]),
            "reset": str(z["initial_state_hash"]),
            "steps": int(done[0]) + 1 if len(done) else len(z["action"]),
        }
    return rows


def settings(folder: Path) -> str:
    configs = sorted(glob.glob(str(folder / "20*" / "config.yaml")))
    if not configs:
        return ""
    skip = (
        "scene.",
        "experiment.",
        "operator=",
        "server.",
        "control.corruption",
        "control.translation_noise",
    )
    return "  ".join(
        o for o in yaml.safe_load(Path(configs[-1]).read_text())["overrides"] if not o.startswith(skip)
    )


def line(name: str, rows: dict) -> str:
    if not rows:
        return f"  {name:<13} no trials"
    k, n = sum(x["success"] for x in rows.values()), len(rows)
    low, high = wilson(k, n)
    per = "  ".join(f"{sum(x['success'] for x in rows.values() if x['task'] == t):>2}" for t in TASKS)
    return (
        f"  {name:<13} {f'{k}/{n} = {100 * k / n:.1f}% ({100 * low:.0f}-{100 * high:.0f})':<26} {per}   "
        f"{np.mean([x['steps'] for x in rows.values()]):.0f}"
    )


def module_lines(user: str) -> list[str]:
    out = []
    for depth in sorted(
        int(d.name[1:]) for d in (MODULES / user).iterdir() if d.is_dir() and d.name[1:].isdigit()
    ):
        folder = MODULES / user / f"d{depth}"
        if not (folder / "train.log").exists():
            out.append(f"  depth {depth}: no trainer log")
            continue
        entry, source = last_entry(folder)
        if entry.get(f"d{depth}_off_none") is None:
            out.append(f"  depth {depth}: {source}" + ("  FAILED" if (folder / "failed").exists() else ""))
            continue
        get = lambda key, depth=depth, entry=entry: entry[f"d{depth}_{key}"]  # noqa: E731
        gap = get("off_clean") - get("off_none")
        closed = (get("off_user") - get("off_none")) / gap if gap > 0 else float("nan")
        lengths = [get(f"{g}_len_user") / get(f"{g}_len_none") for g in ("off", "on")]
        passed = closed >= 0.5 and min(lengths) >= 0.9
        out.append(
            f"  depth {depth}: off the plan (n {int(get('off_n'))}) FRS on the user's command {get('off_none'):.3f}, on the "
            f"uncorrupted readout {get('off_clean'):.3f}, on the push {get('off_ideal'):.3f}, the module "
            f"{get('off_user'):.3f}: {100 * closed:.0f}% of the gap, length {lengths[0]:.2f} / {lengths[1]:.2f}: "
            + ("pass" if passed else "FAIL")
            + f"   [{source}]"
        )
    return out


def main() -> None:
    summary = []
    for user in sys.argv[1:] or USERS:
        print(f"\n{'=' * 20} {user} {'=' * 20}")
        print(
            "Modules, open loop on the held-out calibration states (cosine of the executed translation with the push):"
        )
        print("\n".join(module_lines(user)))
        tuned = runs(user)
        print("Tuning, successes of 30 (t1 t4 t5 t6 t7 t8):")
        for name in sorted(tuned, key=order):
            rows = tuned[name]
            per = "  ".join(f"{sum(r['success'] for r in rows if r['task'] == t)}" for t in TASKS)
            print(
                f"  {name:<14} {sum(r['success'] for r in rows):>2}/{len(rows)}   {per}"
                + ("" if len(rows) == 30 else "   UNFINISHED")
            )
        print("  picks: " + " ".join(f"{k}={v}" for k, v in picks(tuned).items()))
        data = {arm: load(ROOT / user / "test" / arm) for arm in ARMS}
        ref = data["mars"]
        same = {
            a: sum(rows[t]["reset"] == ref[t]["reset"] for t in rows if t in ref) for a, rows in data.items()
        }
        print(
            f"Test, successes of 60 with a 95% Wilson interval, per task, mean steps (resets shared with mars: {same}):"
        )
        for arm in ARMS:
            print(line(arm, data[arm]) + f"   [{settings(ROOT / user / 'test' / arm)}]")
        rate = {a: 100 * sum(x["success"] for x in r.values()) / len(r) for a, r in data.items() if r}
        print("Paired on the shared resets (gained / lost, exact McNemar; per task gained-lost):")
        results = {}
        for a, b in PAIRS:
            gained, lost, n = versus(data[a], data[b])
            if not n:
                continue
            results[a, b] = mcnemar(gained, lost)
            per = "  ".join(f"t{t} +{g}-{m}" for t in TASKS for g, m, _ in [versus(data[a], data[b], t)])
            print(f"  {a} against {b}: +{gained} / -{lost} of {n}, p {results[a, b]:.3f}   [{per}]")
        short = [f"{a} {len(data[a])}/60" for a in ARMS if len(data[a]) < 60]
        if short:
            print("Unfinished: " + ", ".join(short))
            summary.append(f"  {user:<9} unfinished ({', '.join(short)})")
            continue
        for arm in ("mars", "frs_shallow"):
            margins = {b: rate[arm] - rate[b] for b in ("fc", "frs")}
            passed = all(margins[b] >= MARGIN and results[arm, b] < ALPHA for b in ("fc", "frs"))
            print(
                f"Bar, {arm}: against FC {margins['fc']:+.1f} points (p {results[arm, 'fc']:.3f}), against the full reversal "
                f"{margins['frs']:+.1f} points (p {results[arm, 'frs']:.3f}): "
                + ("reached." if passed else "not reached.")
                + ("" if arm == "mars" else "  (not the bar's arm)")
            )
            if arm == "mars":
                verdict = "reached" if passed else "not reached"
        gained, lost, _ = versus(data["mars"], data["frs_shallow"])
        summary.append(
            f"  {user:<9} MARS {rate['mars']:.1f}  FRS same depth, no module {rate['frs_shallow']:.1f}  FC {rate['fc']:.1f}  "
            f"FRS full {rate['frs']:.1f}   bar {verdict}; MARS against FRS at its depth +{gained} / -{lost} "
            f"(p {results['mars', 'frs_shallow']:.3f})"
        )
    print("\nSummary (success %, 60 trials an arm):")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
