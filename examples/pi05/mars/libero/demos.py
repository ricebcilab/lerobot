"""Demonstrations: trials kept for training, as experiment.py records them and the trainers read them (README,
"Obstacles: a task module").

A demonstration is one trial that did its task and, in a scene with obstacles, touched none, stored as
`<trial>.npz`:

    action     (T, 7)                 the env actions executed
    state      (K, 8)                 the policy's state input at each replan
    stride     ()                     env steps between replans (10)
    frame_<k>  (2, H, W, 3) uint8     the overhead and wrist views at replan k, oriented as the policy sees them

and listed in the folder's `dataset.json`, one row per trial: `{"trial", "goal" (the trial's task), "rescue",
"prompt" (the instruction it is trained under), "accepted"}`. `experiment.py --record-demos DIR` adds every such
trial of a run to DIR (`DemoRecorder`), whatever arm drove it, under the study file's `experiment.demo_prompt`.
`rescue` is false for those; it is true in the files the paper's models were trained on for a trial that touched
an obstacle and was replayed with one ten-step prefix changed until it went through (the pilots' search, README,
research notes; not rebuilt here). The trainers draw one example per (goal, rescue) group at every update.

A training example is a replan of a demonstration: the two views and the state there, and the `horizon` actions
executed from it (the last action repeated past the trial's end, those steps masked).
"""

import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

DEMOS = Path("examples/pi05/mars/results/libero_sim/obstacles/demos")  # the *.npz files and dataset.json
VIEWS = ("image", "image2")  # the overhead and the wrist view of an observation


class DemoRecorder:
    """A rollout's recorder (`Session.rollout(recorder=...)`) that keeps what a demonstration stores: every
    executed action, and at each replan (every `stride` steps) the two views as the policy sees them and its state
    input (`state_of(observation)`, `Session.policy_state`). `save` writes the trial and lists it."""

    def __init__(self, state_of: Callable, stride: int):
        self.state_of, self.stride = state_of, stride
        self.actions: list[np.ndarray] = []
        self.states: list[np.ndarray] = []
        self.frames: list[np.ndarray] = []

    def __call__(self, step, observation, action, **_) -> None:
        if (step - 1) % self.stride == 0:  # `observation` is what the policy planned this chunk from
            self.frames.append(np.stack([observation["pixels"][view][0, ::-1, ::-1] for view in VIEWS]))
            self.states.append(np.asarray(self.state_of(observation), dtype=np.float32))
        self.actions.append(np.asarray(action, dtype=np.float32)[0].copy())

    def save(self, folder: Path, trial: str, goal: int, prompt: str, identity: dict | None = None) -> dict:
        """Write `<folder>/<trial>.npz` and add the trial's row to `<folder>/dataset.json`; returns the row.
        `identity` (which trial this was and what drove it: its arm, `pair_id`, initial state, layout) goes into
        the row; a trial of that identity already in the dataset is not written again, and its row is returned."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        dataset = folder / "dataset.json"
        rows = json.loads(dataset.read_text()) if dataset.exists() else []
        row = {"trial": trial, "goal": goal, "rescue": False, "prompt": prompt, "accepted": True}
        if identity:
            row.update(identity)
            for earlier in rows:
                if earlier.get("goal") == goal and all(earlier.get(k) == v for k, v in identity.items()):
                    return earlier
        frames = {f"frame_{k}": frame for k, frame in enumerate(self.frames)}
        np.savez_compressed(
            folder / f"{trial}.npz", action=self.actions, state=self.states, stride=self.stride, **frames
        )
        tmp = dataset.with_suffix(".tmp")
        tmp.write_text(json.dumps([*rows, row], indent=1))
        tmp.replace(dataset)
        return row


class Demonstrations:
    """The demonstrations `rows` name in `folder`, their actions and states in memory, their frames read as asked.
    `read_rows` gives a dataset file's rows and `draw_subset` a budget of them."""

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

    @staticmethod
    def read_rows(dataset: Path) -> list[dict]:
        """A dataset file's accepted demonstrations, in its order."""
        return [row for row in json.loads(Path(dataset).read_text()) if row["accepted"]]

    @staticmethod
    def draw_subset(rows: list[dict], n: int, seed: int) -> list[dict]:
        """`n` of `rows`, the same number from each (goal, rescue) group, drawn with `seed`: a demonstration budget."""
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
            group[i]
            for _, group in sorted(groups.items())
            for i in sorted(rng.permutation(len(group))[:each])
        ]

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
        help="train on this many of the dataset's demonstrations, the same number from each (goal, rescue) group",
    )
    parser.add_argument(
        "--draw", type=int, default=0, help="which draw of --budget demonstrations (its seed)"
    )


def chosen_rows(args) -> list[dict]:
    """The demonstrations the flags name."""
    rows = Demonstrations.read_rows(args.dataset or args.demos / "dataset.json")
    return rows if args.budget is None else Demonstrations.draw_subset(rows, args.budget, args.draw)
