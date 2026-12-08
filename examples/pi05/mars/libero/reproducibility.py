"""Explicit scene assignments and independent random streams for matched trials."""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, fields

import numpy as np


@dataclass(frozen=True)
class TrialSpec:
    suite: str
    task_id: int
    init_state_id: int
    env_seed: int
    policy_seed: int
    operator_seed: int
    input_noise_seed: int
    # A scene with obstacles (lerobot.envs.libero_scene): the seed their places are drawn from, and which
    # obstacle stands at which place (None: each at its own)
    layout_seed: int | None = None
    assignment: tuple[int, ...] | None = None

    def metadata(self) -> dict:
        """The trial's identity for its record. `pair_id` names the trial across arms: the hash of the scene's
        task, initial state and seeds, the same with or without a layout (a layout follows from them or from
        the study's trial list). The layout's two fields are there only when set."""
        values = {f.name: getattr(self, f.name) for f in fields(self)[:7]}
        values["pair_id"] = hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()
        if self.layout_seed is not None:
            values["layout_seed"] = self.layout_seed
        if self.assignment is not None:
            values["assignment"] = list(self.assignment)
        return values

    @classmethod
    def from_dict(cls, row: dict) -> "TrialSpec":
        """A trial from a trial list's row (the fields by name)."""
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(row) - names)
        if unknown:
            raise ValueError(f"a trial has no field {unknown[0]!r} (its fields: {', '.join(sorted(names))})")
        row = dict(row)
        if row.get("assignment") is not None:
            row["assignment"] = tuple(int(i) for i in row["assignment"])
        return cls(**row)

    @classmethod
    def for_schedule(
        cls,
        schedule: list[int],
        suite: str,
        seed: int,
        state_counts: dict[int, int],
        first_occurrence: int = 0,
        layouts: bool = False,
    ) -> "list[TrialSpec]":
        """Match each task's kth occurrence across methods, depth blocks and task orders.

        Each task receives a seeded permutation of its available initial states,
        reshuffled after each complete pass. Prefixes are stable when trial count
        or task order changes. Different seeds can share states; they do not define
        disjoint development and evaluation sets. `first_occurrence` does: a task's
        kth trial is its occurrence `first_occurrence + k`, with the state and seeds
        a longer run would give that occurrence, so a run from 5 continues where a
        5-per-task run stopped (disjoint states within a pass of a task's states).
        With `layouts` each trial also gets a `layout_seed`, the next word of its seed
        stream (the other seeds are those of a run without layouts).
        """
        counts: Counter = Counter()
        rngs = {task: np.random.default_rng([seed, task, 0x53544154]) for task in set(schedule)}
        permutations = {}
        for task_id in rngs:  # draw each task's permutations through the passes the offset skips
            n_states = state_counts[task_id]
            if n_states < 1:
                raise ValueError(f"Task {task_id} has no initial states")
            for skipped in range(first_occurrence):
                if skipped % n_states == 0:
                    permutations[task_id] = rngs[task_id].permutation(n_states)
            counts[task_id] = first_occurrence
        specs = []
        for task_id in schedule:
            n_states = state_counts[task_id]
            occurrence = counts[task_id]
            if occurrence % n_states == 0:
                permutations[task_id] = rngs[task_id].permutation(n_states)
            state_id = int(permutations[task_id][occurrence % n_states])
            counts[task_id] += 1
            words = np.random.SeedSequence([seed, task_id, occurrence, 0x54524941]).generate_state(
                5 if layouts else 4
            )
            specs.append(cls(suite, task_id, state_id, *(int(s) for s in words)))
        return specs
