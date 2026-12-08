"""A user's tuned settings for user_study.sh's test (CPU only), from its finished tuning runs (30 trials each)
under ROOT/<user>/tune/: FC's tau and FRS's pinned prefix with the most successes, the larger on a tie; MARS's
depth x prefix with the most successes, the shallower depth and then the shorter prefix on a tie.

  user_study_pick.py USER     the last line is "FC_TAU=.. FRS_PREFIX=.. MARS_DEPTH=.. MARS_PREFIX=.." (a key is left
                              out when none of its runs finished); the lines before it are each run's successes

ROOT is the environment's (user_study.sh exports it), by default the study's results folder.
"""

import glob
import os
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[5]
ROOT = REPO / os.environ.get("ROOT", "examples/pi05/mars/results/libero_sim/replication/users")
TASKS = (1, 4, 5, 6, 7, 8)


def runs(user: str) -> dict[str, list[dict]]:
    out = {}
    root = ROOT / user / "tune"
    for folder in sorted(root.iterdir()) if root.is_dir() else ():
        if not folder.is_dir():
            continue
        rows = []
        for f in sorted(glob.glob(str(folder / "20*" / "trial_*.npz"))):
            z = np.load(f, allow_pickle=True)
            done = np.flatnonzero(z["terminated"] | z["truncated"])
            rows.append(
                {
                    "task": int(z["task_id"]),
                    "success": bool(z["success"]),
                    "steps": int(done[0]) + 1 if len(done) else len(z["action"]),
                }
            )
        out[folder.name] = rows
    return out


def picks(found: dict[str, list[dict]]) -> dict[str, int]:
    wins = {name: sum(r["success"] for r in rows) for name, rows in found.items() if len(rows) == 30}
    out = {}
    for key, pattern in (("FC_TAU", r"fc_tau(\d+)"), ("FRS_PREFIX", r"frs_p(\d+)")):
        cells = {int(m[1]): k for name, k in wins.items() if (m := re.fullmatch(pattern, name))}
        if cells:
            out[key] = max(v for v, k in cells.items() if k == max(cells.values()))
    mars = {
        (int(m[1]), int(m[2])): k
        for name, k in wins.items()
        if (m := re.fullmatch(r"mars_d(\d+)_p(\d+)", name))
    }
    if mars:
        out["MARS_DEPTH"], out["MARS_PREFIX"] = min(key for key, k in mars.items() if k == max(mars.values()))
    return out


def order(name: str) -> list:
    return [re.sub(r"[\d.]+", "", name), *(float(x) for x in re.findall(r"[\d.]+", name))]


def main() -> None:
    found = runs(sys.argv[1])
    for name in sorted(found, key=order):
        rows = found[name]
        per = "  ".join(f"{sum(r['success'] for r in rows if r['task'] == t)}" for t in TASKS)
        k = sum(r["success"] for r in rows)
        steps = f"{np.mean([r['steps'] for r in rows]):.0f}" if rows else "-"
        print(
            f"  {name:<14} {k:>2}/{len(rows)}   {per}   mean steps {steps}"
            + ("" if len(rows) == 30 else "   UNFINISHED")
        )
    print(" ".join(f"{key}={value}" for key, value in picks(found).items()))


if __name__ == "__main__":
    main()
