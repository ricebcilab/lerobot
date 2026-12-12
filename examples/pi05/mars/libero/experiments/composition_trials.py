"""The composition study's three trial lists (README, "Composition"), drawn once and kept under configs/trials/.

Every list runs on task 1's environment of LIBERO-Goal, each initial state with both layouts (the obstacles swap
places) and each layout under both destinations (task 1, the stove; task 8, the plate), as `trials/obstacles.json`:

  composition_demos.json   24 states, 96 trials   the demonstrator's runs
  composition_tune.json    10 states, 40 trials   every pick
  composition_test.json    16 states, 64 trials   the reported result: the states and seeds of trials/obstacles.json

The demonstration and tuning states are drawn from the states the test does not use, without overlap; their seeds
come from one `SeedSequence` per state and layout. The study files set `scene.fixtures: avoid`, so a layout whose
obstacle would stand in a fixture is redrawn when the trial runs: the test trials are the paper's scenes, not
always its layouts.

  composition_trials.py [--seed 0] [--out configs/trials]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEMO_STATES = 24
TUNE_STATES = 10
LIST_SALT = 0x434F4D50  # "COMP": these lists' seeds are not any other draw's
SUITE = "libero_goal"
ENVIRONMENT = 1  # the environment every trial runs on (the bowl, the stove and the plate)
TASKS = (1, 8)  # the destinations, run one after the other on the same scene
LAYOUTS = ([0, 1], [1, 0])  # the obstacles' assignment to the two routes, then swapped


def draw_lists(test_rows: list[dict], n_states: int, seed: int) -> dict[str, list[dict]]:
    """The three lists: "demos" and "tune" drawn from the states `test_rows` does not use, "test" `test_rows`.

    Raises `ValueError` when fewer than DEMO_STATES + TUNE_STATES states are left."""
    test_states = sorted({row["init_state_id"] for row in test_rows})
    rest = [s for s in range(n_states) if s not in test_states]
    if len(rest) < DEMO_STATES + TUNE_STATES:
        raise ValueError(
            f"{n_states} initial states leave {len(rest)} beside the test's {len(test_states)}, fewer than the "
            f"{DEMO_STATES + TUNE_STATES} the demonstrations and the tuning need"
        )
    order = np.random.default_rng(seed).permutation(rest)
    drawn = {"demos": order[:DEMO_STATES], "tune": order[DEMO_STATES : DEMO_STATES + TUNE_STATES]}
    lists = {}
    for name, states in drawn.items():
        rows = []
        for state in states:
            for layout, assignment in enumerate(LAYOUTS):
                seeds = np.random.SeedSequence([seed, int(state), layout, LIST_SALT]).generate_state(5)
                env, policy, operator, noise, layout_seed = (int(v) for v in seeds)
                for task in TASKS:
                    rows.append(
                        {
                            "suite": SUITE,
                            "task_id": task,
                            "init_state_id": int(state),
                            "env_seed": env,
                            "policy_seed": policy,
                            "operator_seed": operator,
                            "input_noise_seed": noise,
                            "layout_seed": layout_seed,
                            "assignment": list(assignment),
                        }
                    )
        lists[name] = rows
    lists["test"] = test_rows
    return lists


def write_list(rows: list[dict], path: Path) -> None:
    """A trial list as trials/obstacles.json is written: one trial per line."""
    path.write_text("[\n" + ",\n".join("  " + json.dumps(row) for row in rows) + "\n]\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=HERE.parent / "configs" / "trials")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(HERE.parent))
    from session import Session  # LIBERO's reset states, read without building an environment

    n_states = Session.initial_state_count(SUITE, ENVIRONMENT)
    print(f"{n_states} initial states")
    test_rows = json.loads((args.out / "obstacles.json").read_text())
    for name, rows in draw_lists(test_rows, n_states, args.seed).items():
        path = args.out / f"composition_{name}.json"
        write_list(rows, path)
        print(path)


if __name__ == "__main__":
    main()
