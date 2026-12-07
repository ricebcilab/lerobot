"""The obstacle study's demonstrations, as both trainers read them (README, "Obstacles: a task module").

A demonstration is one trial that placed the bowl where it was asked without touching an obstacle, stored as
`<trial>.npz`:

    action     (T, 7)                 the env actions executed
    state      (K, 8)                 the policy's state input at each replan
    stride     ()                     env steps between replans (10)
    frame_<k>  (2, H, W, 3) uint8     the overhead and wrist views at replan k, oriented as the policy sees them

and listed in a dataset file, one row per trial: `{"trial", "goal" (1 the stove, 8 the plate), "rescue", "prompt"
(the instruction it is trained under, the destination named), "accepted"}`. `rescue` says where it came from: the
collecting controller's own trial (false), or a trial it touched an obstacle in, replayed with the translation of
one ten-step prefix changed until it went through clean (true). The files the paper's models were trained on came
out of the pilots (README, research notes) and are kept as data: this module reads them, nothing here collects.

A training example is a replan of a demonstration: the two views and the state there, and the `horizon` actions
executed from it (the last action repeated past the trial's end, those steps masked).
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

DEMOS = Path("examples/pi05/mars/results/libero_sim/obstacles/demos")  # the *.npz files and dataset.json


def read_rows(dataset: Path) -> list[dict]:
    """A dataset file's accepted demonstrations, in its order."""
    return [row for row in json.loads(Path(dataset).read_text()) if row["accepted"]]


def draw_subset(rows: list[dict], n: int, seed: int) -> list[dict]:
    """`n` of `rows`, a quarter from each (goal, rescue) group, drawn with `seed`: a demonstration budget."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["goal"], row["rescue"]].append(row)
    if n < len(groups) or n % len(groups):
        raise ValueError(f"a budget is a multiple of the {len(groups)} (goal, rescue) groups, got {n}")
    each = n // len(groups)
    short = {key: len(group) for key, group in groups.items() if len(group) < each}
    if short:
        raise ValueError(f"{each} demonstrations per group asked, but (goal, rescue) groups hold {short}")
    rng = np.random.default_rng([seed, n])
    return [
        group[i] for _, group in sorted(groups.items()) for i in sorted(rng.permutation(len(group))[:each])
    ]


class Demonstrations:
    """The demonstrations `rows` name in `folder`, their actions and states in memory, their frames read as asked."""

    def __init__(self, folder: Path, rows: list[dict], horizon: int):
        self.horizon = horizon
        self.paths = {row["trial"]: Path(folder) / f"{row['trial']}.npz" for row in rows}
        self.prompts = {row["trial"]: row["prompt"] for row in rows}
        self.groups = defaultdict(list)  # (goal, rescue) -> its trials, in the dataset file's order
        for row in rows:
            self.groups[row["goal"], row["rescue"]].append(row["trial"])
        self.actions, self.states, self.stride = {}, {}, {}
        for trial, path in sorted(self.paths.items()):
            with np.load(path) as data:
                self.actions[trial] = data["action"].astype(np.float32)
                self.states[trial] = data["state"]
                self.stride[trial] = int(data["stride"])

    def valid_steps(self, trial: str, replan: int) -> int:
        """How many of the window's `horizon` steps the trial executed."""
        return min(self.horizon, len(self.actions[trial]) - replan * self.stride[trial])

    def window(self, trial: str, replan: int) -> tuple[dict, torch.Tensor]:
        """One training example as the policy's raw batch (size 1), and the mask of its executed steps (1, horizon)."""
        with np.load(self.paths[trial]) as data:
            views = data[f"frame_{replan}"]
        start = replan * self.stride[trial]
        chunk = self.actions[trial][start : start + self.horizon]
        actions = np.pad(chunk, ((0, self.horizon - len(chunk)), (0, 0)), mode="edge")
        cameras = torch.from_numpy(views[None]).permute(1, 0, 4, 2, 3).float() / 255
        batch = {
            "observation.images.image": cameras[0],
            "observation.images.image2": cameras[1],
            "observation.state": torch.from_numpy(self.states[trial][replan][None]),
            "action": torch.from_numpy(actions[None]),
            "task": [self.prompts[trial]],
        }
        return batch, torch.from_numpy(np.arange(self.horizon) < len(chunk))[None]

    def balanced_schedule(self, updates: int, seed: int) -> list[list[tuple[str, int]]]:
        """The examples of each update, decided up front so both trainers see the same ones: one (trial, replan)
        per (goal, rescue) group, the trial and then its replan drawn uniformly."""
        rng = np.random.default_rng(seed)
        schedule = []
        for _ in range(updates):
            batch = []
            for key in sorted(self.groups):
                trials = self.groups[key]
                trial = trials[rng.integers(len(trials))]
                batch.append((trial, int(rng.integers(len(self.states[trial])))))
            schedule.append(batch)
        return schedule


def add_arguments(parser) -> None:
    """The flags both trainers share: where the demonstrations are and which of them to train on."""
    parser.add_argument(
        "--demos", type=Path, default=DEMOS, help="the folder of demonstration files (<trial>.npz)"
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="the dataset file naming the demonstrations to train on (default: <demos>/dataset.json, all of them)",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=None,
        help="train on this many of the dataset's demonstrations, a quarter from each (goal, rescue) group",
    )
    parser.add_argument(
        "--draw", type=int, default=0, help="which draw of --budget demonstrations (its seed)"
    )


def chosen_rows(args) -> list[dict]:
    """The demonstrations the flags name."""
    rows = read_rows(args.dataset or args.demos / "dataset.json")
    return rows if args.budget is None else draw_subset(rows, args.budget, args.draw)
