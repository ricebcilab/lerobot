# LIBERO composition study Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (the author's choice: one engineer, inline, one session). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build everything the composition study's three gates need: the trial lists and study files, the per-depth user-module jobs, the repaired user loss, the task trainer's reversal term, the phase demonstrator, the launcher with its report, and the README section. Nothing is run.

**Architecture:** The study is defined by config files, like the obstacle and user studies. `study_composition*.yaml` extends `study_obstacles.yaml`'s scene. One launcher, `experiments/composition_study.sh`, has the stages `gate1`, `demos-pilot`, `demos`, `gate2` and `gate3`. It schedules `experiment.py`, `train_user_module.py`, `train_task_module.py` and `finetune_expert.py` on `user_study.sh`'s worker queues, and ends each stage with `experiments/composition_report.py`.

- The reversal term reuses two losses, both given the task module through `AdaptedField`: steering's `LearnedUserModule.field_loss` (full reversal) and the user trainer's `depth_loss` (partial reversal).
- The demonstrator is a policy wrapper plus an action hook. `Session._rollout_kwargs` installs it in mode `policy`. It is the only code that reads `LiberoScene`.

**Tech Stack:** Python 3.12, PyTorch, numpy, pandas (`notebooks/analyze.py`), bash (launcher), pytest, LIBERO/MuJoCo through `examples/pi05/mars/libero/run.sh`, `uv run`.

**Spec:** `docs/superpowers/specs/2026-12-10-libero-composition-study-design.md` (approved 2026-12-10). Sections 1-7 of its Design are cited below as "spec §n".

## Global Constraints

- **Git.** Work on main, uncommitted: no `git commit`, no branch, no worktree. Every task's last step is "No commit (the author's rule: uncommitted on main)".
- **Nothing is launched by this plan.** Each gate is started later, by hand, on the author's go.
- **Lean tests.**
  - One behaviour test per feature.
  - Tiny trainings only for a path the study uses.
  - Reuse the existing stubs: `test_analyze.write_run / config / scene_records`, `test_demos._demos`, `test_experiment.FakeSession / run_block / _settings`, `test_adapter_modules._camera_module`.
- **Helpers.** A helper that only one class uses becomes that class's method. Whatever another script calls stays a module function.
- **Separate trainers.** The LIBERO example keeps its own trainers: nothing is merged with `examples/pi05/mars/cursor/train/train_adapter.py`. Shared pieces live in `lerobot.policies.steering`.
- **Cursor results are pinned.** The cursor's pinned tests keep passing bit for bit: `tests/examples/pi05_mars_cursor/test_steering_equivalence.py`, `test_training.py` and `test_steering_policy_cursor.py`.
- **The obstacle study and the user study do not change.**
  - `train/train_task_module.py` without the new flags is today's recipe: the same loss, the same torch RNG draws, the same log entries and meta keys.
  - These files are not edited: `experiments/obstacle_study.sh`, `experiments/user_study.sh`, `configs/study_obstacles*.yaml`, `configs/study_users*.yaml`, `configs/users/*.yaml`, `configs/trials/obstacles.json`.
- **How to run things.**
  - Python runs through `uv run`; LIBERO scripts through `examples/pi05/mars/libero/run.sh`.
  - Tests run one at a time: `CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 MARS_TEST_THREADS=6 uv run pytest <file>::<test> -q`.
  - Never run the whole suite: the machine is shared.
- **Pre-commit.**
  - Run `uv run pre-commit run --files <touched files>`: ruff and ruff-format on all Python, and mypy where it is strict.
  - Mypy is strict for `src/lerobot/envs/libero.py`.
  - While a job of this tree runs, run pre-commit on a throwaway clone and copy back only the formatting fixes.
- **Long jobs.** They run headless (the study files carry `server.headless: true`) on GPU 1 (`GPUS=1`). The launcher exports `OMP_NUM_THREADS=6 OMP_WAIT_POLICY=PASSIVE`.
- **Naming.** Settings are named for the part they act on. Never write "clean" for a readout: write "no corruption, noise 0.063".
- **No simulator-only quantity in training.** Only `demonstrator.py` reads `LiberoScene`. The trainers see only:
  - the demonstrations,
  - the frozen policy's plan under the destination's instruction,
  - the readout's served command.
- **Spec values, verbatim:**

| What                      | Value                                                                                                                                                  |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Policy                    | `lerobot/pi05_libero_finetuned`, revision `7152f13e34c6c115d808aea0e5d08aca74eac14b`                                                                   |
| Flow                      | N = 10 Euler steps, t = 0 the action, t = 1 noise; depth d ends at t_d = d / N                                                                         |
| Depths                    | 1, 2, 4, 10 (10 = the full reversal, passed as `control.n_reversal_steps=null`)                                                                        |
| Prefixes                  | MARS family: 10, 25, 50. FRS: 5, 10, 25, 50                                                                                                            |
| FC                        | gain 1.5, rotation zeroed; tau 5, 10, 20, 30, 40, 50                                                                                                   |
| beta                      | 0.03 and 1; 0 is the reference arm                                                                                                                     |
| Task-module training      | `LAMBDA_ID` 0.01, `LR` 3e-4, 62.5 updates per demonstration (`--steps 2000` for 32), the balanced schedule                                             |
| Users                     | rotation, lowdof, lag. Translation noise 0.063 at every read. Training user: rotation                                                                  |
| Executing policy's prompt | "do something" (the demonstrator's pi0.5 phases are told the task)                                                                                     |
| Operator                  | the user study's: `let_go_cosine: null`                                                                                                                |
| Scene                     | `scene.fixtures: avoid`                                                                                                                                |
| Lists                     | demos 24 states / 96 trials; tune 10 / 40; test 16 / 64 (the states of `trials/obstacles.json`)                                                        |
| Bars                      | gate 1: 60% placed (24 of 40). Gate 2: 24 demonstrations per destination, then 70% `joint` (28 of 40). Gate 3: 15 points with the 95% interval above 0 |
| Draws                     | `--draw k --seed k`, k = 0, 1, 2                                                                                                                       |

## Review Focus

1. **A stopped or relaunched tuning run.** An incomplete run folder may sit beside a complete one of the same name, or two complete ones may exist. Expected: only complete runs (40 records) are counted, and two complete runs of one name are an error, not a double count. Pinned in Task 2 (`test_gate_one_keeps_a_depth_where_two_users_place_the_bowl_in_60_percent`).
2. **A user module that does not fit the task term it is given.** This covers a module calibrated under another prompt than the demonstrations, a depth outside 1..N, and the reversal flags given without a weight. Expected: refused before any update, with a message naming the mismatch. Pinned in Task 4 (`test_a_tiny_training_with_the_reversal_term_saves_a_module_steering_loads`).
3. **A carry that never reaches its waypoint** (blocked, or the grip slipped). Expected: control goes back to pi0.5 after `max_carry_steps`, rather than the script holding the robot until the episode ends. Pinned in Task 5 (`test_the_demonstrator_hands_over_at_the_grasp_and_past_the_obstacle_with_the_clearance`).
4. **Fewer than 24 kept demonstrations for a destination** after the full demonstrator run. Expected: gate 2 stops before any training and prints the counts. Pinned in Task 6 (`test_gates_two_and_three_state_their_bars`).
5. **Drawn arms whose draws differ** (a draw missing on one arm, or a drawn arm without draws). Expected: the comparison is refused, not paired over different sets. Pinned in Task 6 (`test_the_report_pairs_an_arm_over_its_draws`).

## Decisions shared by several tasks

**Disk layout.** The launcher's environment defaults:

- `ROOT` = `examples/pi05/mars/results/libero_sim/composition`
  - `<readout>/tune/<YYYYmmdd_HHMMSS>_<run>/`: tuning runs. A readout is `rotation`, `lowdof`, `lag` or `uncorrupted`.
  - `<user>/test/<YYYYmmdd_HHMMSS>_<arm>/`: test runs. All of a user's arms share this one parent, so `build_report` pairs them.
  - `demos_pilot/`, `demo_runs/` (trial records), `demos/` (the kept demonstrations, `dataset.json`), `report/<stage>.md`, `logs/<stage>/`.
- `MODULES` = `examples/pi05/mars/checkpoints/adapters/libero_composition`
  - `users/<readout>/d<D>/user.pt`
  - `task/d<D>_b<B>_s<k>/task.pt`
  - `task/b0_s<k>/task.pt`
- `USER_STUDY_MODULES` = `examples/pi05/mars/checkpoints/adapters/libero_sim`
  - holds the existing `<user>/d1/user.pt`, `<user>/d2/user.pt` and `<user>/d1/states.pt`; they are read, never written.
- `EXPERTS` = `examples/pi05/mars/checkpoints/policies/libero_composition/s<k>/expert.pt`

**User module of a readout at depth D** (the launcher's `user_module READOUT D`):

- rotation, lowdof or lag at D = 1 or 2: the user study's own module, `USER_STUDY_MODULES/<user>/d<D>/user.pt`.
- Every other pair: `MODULES/users/<readout>/d<D>/user.pt`.

**Study file of a readout:**

- `uncorrupted`: `configs/study_composition.yaml`, which is no corruption at noise 0.063.
- `<user>`: `configs/study_composition_<user>.yaml`.

**Run names.**

- Tuning:
  - `frs_d<D>_p<P>` (uncorrupted, gate 1)
  - `mars_u_d<D>_p<P>`, `mars_d<D>_p<P>_b<B>`, `mars_ref_d<D>_p<P>`, `ft_mars_u_d<D>_p<P>`
  - `fc_tau<T>`, `frs_p<P>`, `ft_fc_tau<T>`, `ft_frs_p<P>`
  - B is written `0.03` or `1`.
- Test:
  - over the draws: `mars_s<k>`, `mars_t_s<k>`, `mars_ref_s<k>`, `ft_fc_s<k>`, `ft_frs_s<k>`, `ft_mars_u_s<k>`
  - single runs: `mars_u`, `fc`, `frs`
- A run folder matches its name exactly, `[0-9]{8}_[0-9]{6}_<name>`, so `frs_p10` never matches `ft_frs_p10`.

**Arm settings** (`--set` items, each beside `--config <readout's study file> --name <run>`):

| Arm                         | Settings                                                                                                      |
| --------------------------- | ------------------------------------------------------------------------------------------------------------- |
| `frs_d<D>_p<P>`, `frs_p<P>` | `control.n_reversal_steps=<D, or null for 10 and for frs_p>`, `control.pinned_steps=<P>`                      |
| `mars_u_*`                  | `control.reversal_adapter={user: '<U>'}`, depth, prefix                                                       |
| `mars_*_b<B>` / `mars_s<k>` | `control.reversal_adapter={user: '<U>', task: 'MODULES/task/d<D>_b<B>_s<k>/task.pt'}`, depth, prefix          |
| `mars_ref_*`                | `control.reversal_adapter={user: '<U>', task: 'MODULES/task/b0_s<k>/task.pt'}`, depth, prefix                 |
| `mars_t_s<k>`               | `control.reversal_adapter={task: 'MODULES/task/d<D>_b<BETA>_s<k>/task.pt'}` at MARS's picked depth and prefix |
| `fc_tau<T>`, `fc`           | `control.mode=shared_flow_control control.zeroed_dims=[rotation] control.ic_gain=1.5 control.tau=<T>`         |
| `ft_*`                      | the same arm's settings plus `policy.action_expert=EXPERTS/s<k>/expert.pt`                                    |

---

### Task 1: Trial lists and study files

**Files:**

- Create: `examples/pi05/mars/libero/experiments/composition_trials.py`
- Create (written by the script, Step 6): `examples/pi05/mars/libero/configs/trials/composition_demos.json`, `composition_tune.json`, `composition_test.json`
- Create: `examples/pi05/mars/libero/configs/study_composition.yaml`, `study_composition_rotation.yaml`, `study_composition_lowdof.yaml`, `study_composition_lag.yaml`
- Modify: `examples/pi05/mars/libero/experiment.py:96-109` (the listed-trials branch of `plan_trials`) and its docstring at 77-91
- Test: `tests/examples/pi05_mars_libero/test_composition_study.py` (new)

**Interfaces:**

- Consumes: `reproducibility.TrialSpec.from_dict(row).metadata()["pair_id"]`; `Session.initial_state_count(suite, task_id)`; `experiment._refuse_held_out(settings, specs)`.
- Produces:
  - `composition_trials.draw_lists(test_rows: list[dict], n_states: int, seed: int) -> dict[str, list[dict]]`, with keys `"demos"`, `"tune"`, `"test"`. Constants: `DEMO_STATES = 24`, `TUNE_STATES = 10`, `LIST_SALT = 0x434F4D50`.
  - `composition_trials.write_list(rows: list[dict], path: Path) -> None`: one row per line, as `obstacles.json`.
  - `composition_trials.main(argv: list[str] | None = None) -> None`, with `--seed` (default 0) and `--out` (default `configs/trials`).
  - Study-file keys: see Step 4.
  - `plan_trials` refuses a listed `experiment.trials` other than `experiment.held_out` when a listed trial starts from a held-out state.

- [ ] **Step 1: Write the failing test**

```python
import json, sys
from pathlib import Path
import pytest

EXPERIMENTS = Path(__file__).resolve().parents[3] / "examples/pi05/mars/libero/experiments"
if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))
import composition_trials  # noqa: E402
from config import CONFIG_DIR, load_experiment_settings  # noqa: E402
from experiment import plan_trials  # noqa: E402
from reproducibility import TrialSpec  # noqa: E402


def test_the_composition_trial_lists_and_study_files(tmp_path):
    obstacles = json.loads((CONFIG_DIR / "trials/obstacles.json").read_text())
    lists = composition_trials.draw_lists(obstacles, n_states=50, seed=0)
    states = {name: {r["init_state_id"] for r in rows} for name, rows in lists.items()}
    assert {n: (len(states[n]), len(rows)) for n, rows in lists.items()} == {
        "demos": (24, 96), "tune": (10, 40), "test": (16, 64)}
    assert not states["demos"] & states["tune"]
    assert not (states["demos"] | states["tune"]) & states["test"]
    assert lists["test"] == obstacles  # the paper's 16 states and seeds; `avoid` redraws some layouts
    for rows in lists.values():  # per state: layout [0, 1] then [1, 0], each run for task 1 then task 8
        for a1, a8, b1, b8 in zip(*[iter(rows)] * 4):
            assert [r["task_id"] for r in (a1, a8, b1, b8)] == [1, 8, 1, 8]
            assert (a1["assignment"], b1["assignment"]) == ([0, 1], [1, 0])
            for one, eight in ((a1, a8), (b1, b8)):
                assert {**one, "task_id": 8} == eight
    pair_ids = [TrialSpec.from_dict(r).metadata()["pair_id"] for rows in lists.values() for r in rows]
    assert len(set(pair_ids)) == 200
    shipped = {n: json.loads((CONFIG_DIR / f"trials/composition_{n}.json").read_text()) for n in lists}
    assert shipped == lists  # the files are the script's seed-0 draw

    settings = load_experiment_settings(CONFIG_DIR / "study_composition_rotation.yaml", {})
    s = settings.session
    assert (settings.prompt, settings.demo_prompt, settings.n_trials) == ("do something", "do something", 40)
    assert (settings.trials.name, settings.held_out.name) == ("composition_tune.json", "composition_test.json")
    assert (s.scene["fixtures"], s.policy_operator.let_go_cosine, s.control.translation_noise) == ("avoid", None, 0.063)
    assert (s.control.n_reversal_steps, s.control.pinned_steps) == (None, None)
    assert s.control.corruption_matrix is not None
    assert s.policy_revision == "7152f13e34c6c115d808aea0e5d08aca74eac14b"

    leak = tmp_path / "leak.json"
    leak.write_text(json.dumps(lists["tune"][:3] + [obstacles[0]]))
    with pytest.raises(ValueError, match="held out"):
        plan_trials(load_experiment_settings(CONFIG_DIR / "study_composition.yaml", {}, [f"experiment.trials={leak}"]))
    test = load_experiment_settings(
        CONFIG_DIR / "study_composition.yaml", {}, ["experiment.trials=trials/composition_test.json"])
    assert len(plan_trials(test)[1]) == 64  # the held-out list itself runs
```

- [ ] **Step 2: Run the test and check that it fails**

Run: `CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 MARS_TEST_THREADS=6 uv run pytest tests/examples/pi05_mars_libero/test_composition_study.py::test_the_composition_trial_lists_and_study_files -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'composition_trials'`.

- [ ] **Step 3: Implement `draw_lists`, `write_list` and `main` in `experiments/composition_trials.py`**

The test fixes the counts and the four-row pattern. The algorithm below fixes the rest.

```python
test_states = sorted({r["init_state_id"] for r in test_rows})
rest = [s for s in range(n_states) if s not in test_states]   # ValueError if len(rest) < DEMO_STATES + TUNE_STATES
order = np.random.default_rng(seed).permutation(rest)
demos, tune = order[:DEMO_STATES], order[DEMO_STATES:DEMO_STATES + TUNE_STATES]
# per state s, in that order, and per layout j, assignment in enumerate(([0, 1], [1, 0])):
env, policy, operator, noise, layout = np.random.SeedSequence([seed, int(s), j, LIST_SALT]).generate_state(5)
# then two rows, task_id 1 and 8, with suite "libero_goal" and these seeds (as int)
```

- The `"test"` list is `test_rows`, unchanged.
- `main` gets `n_states` from `Session.initial_state_count("libero_goal", 1)`, imported from `session`. It prints that count and writes the three files with `write_list`.

- [ ] **Step 4: Write the study files**

`configs/study_composition.yaml` is the cell with no corruption at noise 0.063. Open it with a comment in the style of `study_obstacles.yaml`, citing spec §1.

```yaml
extends: study_obstacles.yaml # its shapes, obstacles, contact, task ids, environment, revision, headless
experiment:
  output_dir: examples/pi05/mars/results/libero_sim/composition
  trials: trials/composition_tune.json
  held_out: trials/composition_test.json
  demo_prompt: "do something"
scene:
  fixtures: avoid
prompt: "do something"
policy_operator:
  let_go_cosine: null # the user study's operator: it always pushes
control:
  n_reversal_steps: null # the arm's depth comes from the launcher
  pinned_steps: null
  translation_noise: 0.063
```

The three user files follow `study_obstacles_rotation.yaml`'s form: `extends: [study_composition.yaml, users/<user>.yaml]`, with one comment line.

- [ ] **Step 5: Add the listed-trials check in `experiment.plan_trials`**

In the listed branch, after the task check, call `_refuse_held_out(settings, specs)` when `settings.held_out is not None and settings.trials.resolve() != settings.held_out.resolve()`. The obstacle study lists its held-out file itself, so it is unaffected. Add one sentence about this to the docstring.

- [ ] **Step 6: Write the lists**

Run: `examples/pi05/mars/libero/run.sh python examples/pi05/mars/libero/experiments/composition_trials.py`
Expected output: `50 initial states`, then the three file paths. `git status --short examples/pi05/mars/libero/configs/trials` lists the three new files.

- [ ] **Step 7: Run the test and check that it passes**

Run the Step 2 command. Expected: `1 passed`. Then run the existing guard: `... uv run pytest tests/examples/pi05_mars_libero/test_experiment.py::test_the_obstacle_studys_trials_are_the_recorded_list -q`. Expected: `1 passed`.

- [ ] **Step 8: Pre-commit**

Run: `uv run pre-commit run --files examples/pi05/mars/libero/experiments/composition_trials.py examples/pi05/mars/libero/experiment.py examples/pi05/mars/libero/configs/study_composition*.yaml examples/pi05/mars/libero/configs/trials/composition_*.json tests/examples/pi05_mars_libero/test_composition_study.py`
Expected: every hook `Passed` or `Skipped`.

- [ ] **Step 9: No commit (the author's rule: uncommitted on main)**

---

### Task 2: The launcher's gate 1 and the report's counts

**Files:**

- Create: `examples/pi05/mars/libero/experiments/composition_study.sh` (executable)
- Create: `examples/pi05/mars/libero/experiments/composition_report.py`
- Test: `tests/examples/pi05_mars_libero/test_composition_study.py`

**Interfaces:**

- Consumes:
  - `analyze.find_runs(root) -> list[Path]` and `analyze.load_run(run_dir) -> (DataFrame, dict)`. Records carry `success` (placed), `violation` (touched) and `joint`.
  - Task 1's study files.
- Produces, in `composition_report.py`:
  - Constants: `TUNE_TRIALS = 40`, `TEST_TRIALS = 64`, `PLACED_SHARE = 0.6`, `JOINT_SHARE = 0.7`, `DEMO_FLOOR = 24`, `LEAD_POINTS = 15`, `USERS = ("rotation", "lowdof", "lag")`.
  - `tuning_counts(folder: Path, trials: int = TUNE_TRIALS) -> dict[str, dict[str, int]]`: run name to `{"trials", "placed", "touched", "joint"}`. Only complete runs are counted; a second complete run of one name raises `ValueError` ("twice").
  - `gate1(counts: dict[str, dict[str, dict[str, int]]], trials: int = TUNE_TRIALS) -> dict`: `counts` is keyed by user. Returns `{"kept_depths": list[int], "stop": bool, "best_placed": {user: {depth: int}}}`.
  - `table(counts: dict[str, dict[str, int]]) -> str`: a markdown table of run, placed, touched and joint.
  - `main(argv: list[str] | None = None) -> None`: subcommands. Task 2 adds `gate1`; Task 6 adds the others. Each prints markdown, with a `KEY=value` line last.
- Produces, in `composition_study.sh`: `composition_study.sh STAGE [--dry-run]`.

- [ ] **Step 1: Write the failing test**

Append to `test_composition_study.py`:

```python
from .test_analyze import config, scene_records, write_run  # noqa: E402
import composition_report  # noqa: E402


def test_gate_one_keeps_a_depth_where_two_users_place_the_bowl_in_60_percent(tmp_path):
    placed = {"rotation": {1: 3, 2: 1, 4: 4}, "lowdof": {1: 3, 2: 2, 4: 1}, "lag": {1: 1, 2: 2, 4: 3}}
    for user, cells in placed.items():
        for depth, k in cells.items():
            run = f"mars_u_d{depth}_p10"
            joints = [True] * k + [False] * (5 - k)
            write_run(tmp_path / user / "tune", f"20261210_10000{depth}_{run}", config(arm=run), scene_records(joints))
    write_run(tmp_path / "lag" / "tune", "20261210_090000_mars_u_d2_p25", config(arm="mars_u_d2_p25"),
              scene_records([True, True]))  # stopped after two trials
    counts = {user: composition_report.tuning_counts(tmp_path / user / "tune", trials=5) for user in placed}
    assert "mars_u_d2_p25" not in counts["lag"]
    assert counts["rotation"]["mars_u_d4_p10"] == {"trials": 5, "placed": 4, "touched": 0, "joint": 4}
    gate = composition_report.gate1(counts, trials=5)
    assert (gate["kept_depths"], gate["stop"]) == ([1, 4], False)
    assert composition_report.gate1({u: counts[u] for u in ("lowdof", "lag")}, trials=5)["stop"] is True
    write_run(tmp_path / "lag" / "tune", "20261210_110000_mars_u_d4_p10", config(arm="mars_u_d4_p10"),
              scene_records([True] * 5))  # the same run complete twice
    with pytest.raises(ValueError, match="twice"):
        composition_report.tuning_counts(tmp_path / "lag" / "tune", trials=5)
```

- [ ] **Step 2: Run the test and check that it fails**

Run: `CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 MARS_TEST_THREADS=6 uv run pytest tests/examples/pi05_mars_libero/test_composition_study.py::test_gate_one_keeps_a_depth_where_two_users_place_the_bowl_in_60_percent -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'composition_report'`.

- [ ] **Step 3: Implement `tuning_counts`, `gate1`, `table` and `main` (subcommand `gate1`) in `experiments/composition_report.py`**

- Imports: insert `notebooks/` into `sys.path` (as `test_analyze.py` does), then `import analyze`.
- Paths: `ROOT` comes from `--root`, else the environment's `ROOT`, else the default, all resolved against `REPO = Path(__file__).resolve().parents[5]` (as in `user_study_pick.py`).
- Names: a run's name is its config's `arm`, else the folder name with the timestamp removed.
- Depths: the depth is read with `re.fullmatch(r"mars_u_d(\d+)_p(\d+)", name)`.
- Gate 1's rule: a depth is kept when at least 2 users have `placed >= ceil(PLACED_SHARE * trials)` at some prefix. `stop` holds when no depth is kept.
- `gate1` subcommand: it prints one `table` for each of `USERS` and one for `uncorrupted`, under headings that state the readout ("lag, noise 0.063", "no corruption, noise 0.063"). Then it prints the kept depths, and last `DEPTHS=<d d ...>` or `STOP`.

- [ ] **Step 4: Run the test and check that it passes**

Run the Step 2 command. Expected: `1 passed`.

- [ ] **Step 5: Write `experiments/composition_study.sh` with the scheduling and stage `gate1`**

Header and structure:

- `set -uf -o pipefail`. `cd` to the repository root, as `user_study.sh:41-43` does.
- The usage comment lists each stage, its jobs and its report.

Environment:

| Variable                                           | Default                                         |
| -------------------------------------------------- | ----------------------------------------------- |
| `USERS`                                            | `rotation lowdof lag`                           |
| `GPUS`                                             | `1`                                             |
| `WORKERS`                                          | `4`                                             |
| `TRAINERS`                                         | `3` (trainer slots per GPU, as `user_study.sh`) |
| `BASE_PORT`                                        | `9200` (the user study uses 9100)               |
| `ROOT`, `MODULES`, `USER_STUDY_MODULES`, `EXPERTS` | as in "Decisions shared by several tasks"       |

Also export `OMP_NUM_THREADS=6 OMP_WAIT_POLICY=PASSIVE`.

Scheduling, copied from `user_study.sh:57-63, 93-129, 205-233`:

- `SLOT_GPUS`, `TRAINER_SLOTS`, the `flock`ed queue indices in a `mktemp -d`, `next_job`, `await FILE FAILED_MARKER`, `run_job`, `worker`.
- Trainer slots empty `TRAIN_JOBS` first; then every slot takes `RUN_JOBS`.
- Job kinds: `train-user READOUT dD`, `tune READOUT RUN`. Task 6 adds `train-task NAME`, `train-expert sK`, `demos PART` and `test USER ARM`.

Run guard, as `obstacle_study.sh:116-130`:

- A live `.<run>.running` marker skips the run.
- A run folder with at least `TRIALS` lines in `trials.jsonl` (40 for tuning) is complete and skipped.
- Any other folder of that name moves to `incomplete/`.
- A tune job touches `<dir>/<run>.ended` when it ends. At launch, the stage removes the `.ended` markers of its own tune jobs.

`--dry-run` prints each job's full command as `dry: <kind> <args> :: <command>`, plus the report command. It runs nothing and creates no folder.

`train-user READOUT dD` runs `user_study.sh:149-153`'s command line with these changes:

```bash
mkdir -p "${dir}"; ln -sfn "$(realpath "${USER_STUDY_MODULES}/${states_user}/d1/states.pt")" "${dir}/states.pt"
CUDA_VISIBLE_DEVICES=${gpu} MUJOCO_EGL_DEVICE_ID=${gpu} examples/pi05/mars/libero/run.sh python \
    examples/pi05/mars/libero/train/train_user_module.py --config "${user_config}" \
    --set 'scene.task_ids=[0,2,3,9]' --set "server.port=$((BASE_PORT + slot))" \
    --set policy.revision=7152f13e34c6c115d808aea0e5d08aca74eac14b --out "${dir}" --states "${dir}/states.pt" \
    --episodes 0 --open-episodes 20 --sigma 0.063 0.063 --frozen-noise --steps 3000 --val-frac 0.2 \
    --log-every 3000 --val-depths "${D}" --seed 0 ${depth_flag} >"${dir}/train.log" 2>&1 || touch "${dir}/failed"
```

In that command:

- `dir` = `MODULES/users/<readout>/d<D>`.
- `user_config` = `examples/pi05/mars/libero/configs/study_users_<readout>.yaml`, the user study's own file. For `uncorrupted` it is `study_users.yaml`.
- `states_user` is the readout, or `rotation` for `uncorrupted`.
- `depth_flag` is `--depth D` for D < 10 and empty for 10.
- The link makes the trainer's own guard (`train_user_module.py:550`) skip writing a copy of the 456 MB states.

`tune READOUT RUN` decides the arm's settings from the table in "Decisions shared by several tasks". For a run that needs a module, it first calls `await` on the module and its `failed` marker. It then runs:

`run.sh experiment --config <readout's study file> --name RUN --output-dir ROOT/<readout>/tune --port $((BASE_PORT + slot)) <sets>`

Stage `gate1`:

- `TRAIN_JOBS` = `train-user <u> d4` for the 3 users, then `d10`.
- `RUN_JOBS`, in this order:
  - `tune uncorrupted frs_d<D>_p<P>`, D in 1 2 4 10 and P in 10 25 50;
  - `tune <u> mars_u_d<D>_p<P>`, d1 and d2 first, since their modules exist.
- After `wait`: `uv run python examples/pi05/mars/libero/experiments/composition_report.py gate1 | tee ROOT/report/gate1.md`.
- Stages that Task 6 builds exit 2 with "stage <name> is not built yet".

- [ ] **Step 6: Check the launcher without running anything**

Run: `bash -n examples/pi05/mars/libero/experiments/composition_study.sh`. Expected: no output.

Run, with `D=examples/pi05/mars/libero/experiments/composition_study.sh`: `$D gate1 --dry-run | grep -c '^dry: train-user'`, then `$D gate1 --dry-run | grep -c '^dry: tune'`.
Expected: `6` and `48`.

Then check two lines:

- `$D gate1 --dry-run | grep 'dry: tune lag mars_u_d4_p50 '` shows `{user: 'examples/pi05/mars/checkpoints/adapters/libero_composition/users/lag/d4/user.pt'}`, `control.n_reversal_steps=4` and `control.pinned_steps=50`.
- `$D gate1 --dry-run | grep 'dry: tune uncorrupted frs_d10_p25 '` shows `--config examples/pi05/mars/libero/configs/study_composition.yaml` and `control.n_reversal_steps=null`.

- [ ] **Step 7: Validate one arm's settings end to end, light (no simulator, no GPU)**

Run: `CUDA_VISIBLE_DEVICES= examples/pi05/mars/libero/run.sh experiment --config study_composition_lag.yaml --name mars_u_d1_p10 --set "control.reversal_adapter={user: 'examples/pi05/mars/checkpoints/adapters/libero_sim/lag/d1/user.pt'}" --set control.n_reversal_steps=1 --set control.pinned_steps=10 --dry-run`
Expected: exit 0. The block's 40 trials are listed, all on tasks 1 and 8. No "held out" error.

- [ ] **Step 8: Pre-commit**

Run: `uv run pre-commit run --files examples/pi05/mars/libero/experiments/composition_report.py examples/pi05/mars/libero/experiments/composition_study.sh tests/examples/pi05_mars_libero/test_composition_study.py`
Expected: `Passed` or `Skipped`.

- [ ] **Step 9: No commit (the author's rule: uncommitted on main)**

> **Gate 1 is runnable from here**, on the author's go only:
>
> `GPUS=1 examples/pi05/mars/libero/experiments/composition_study.sh gate1`
>
> It trains 6 user modules and runs 48 tuning runs of 40 trials. Its report ends in `DEPTHS=...` or `STOP`. Tasks 3-7 do not depend on its result.

---

### Task 3: `LearnedUserModule.field_loss` takes a task module narrower than the velocity

**Files:**

- Modify: `src/lerobot/policies/steering/modeling_steering.py:275-277`, the `if task is not None:` block of `LearnedUserModule.field_loss`, and one sentence of its docstring.
- Test: `tests/policies/steering/test_adapter_modules.py`

**Interfaces:**

- Consumes: `AdaptedField(matrix, user_module=None, task_module=None, n_dims=None).adapt(x_t, t, v, backward) -> Tensor`, which acts on the task's own `n_dims` (`_BoundTaskModule.n_dims`).
- Produces: `LearnedUserModule.field_loss(user, velocity, latent, target, t, task=None, weight=None) -> Tensor`. The signature is unchanged. A task with `n_dims` = 3 now works on a 32-wide velocity. Task 4 relies on this.

- [ ] **Step 1: Write the failing test**

```python
def test_the_user_loss_takes_a_task_module_narrower_than_the_velocity():
    """pi0.5's velocity is 32 wide, the LIBERO task module adapts 3 dims and the user module 7: the task's dims
    are adapted and put back before the user acts, as `AdaptedField.adapt` does in steering."""
    torch.manual_seed(0)
    user = LearnedUserModule(H, n_dims=N_ACTION_DIMS, d=8, tdim=8)
    task = _camera_module()
    with torch.no_grad():
        user.net[-1].weight.normal_(std=0.1)
        for p in task.parameters():
            p.add_(0.1 * torch.randn_like(p))
    bound = task.bind({"scene": {"pi05_cameras": torch.randn(2, 8, 12)}})
    latent, target, t = torch.randn(2, H, 32), torch.randn(2, H, 32), torch.tensor([0.25, 0.75])
    velocity = lambda x, tt: 0.5 * x - 0.3 * tt[:, None, None]  # noqa: E731
    loss = LearnedUserModule.field_loss(user, velocity, latent, target, t, task=bound)
    x = (1 - t[:, None, None]) * latent + t[:, None, None] * target
    expect = AdaptedField(None, user, bound).adapt(x, t, velocity(x, t), backward=True)[..., :N_ACTION_DIMS]
    torch.testing.assert_close(loss, ((expect - (target - latent)[..., :N_ACTION_DIMS]) ** 2).mean())
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in task.parameters())
```

- [ ] **Step 2: Run the test and check that it fails**

Run: `CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 MARS_TEST_THREADS=6 uv run pytest tests/policies/steering/test_adapter_modules.py::test_the_user_loss_takes_a_task_module_narrower_than_the_velocity -q`
Expected: FAIL with `RuntimeError` from `torch.einsum`, because the module's 3x3 matrices meet a 32-wide velocity.

- [ ] **Step 3: Replace the block**

Replace the `a, b = task(x, t, v)` / `einsum` lines with:
`v = AdaptedField(None, task_module=task).adapt(x, t, v, backward=False)`

`AdaptedField` is defined later in the same module and resolved at call time. On the cursor both widths are 2, so the head is the whole velocity and the casts are float32 to float32. The result there is bit for bit as before. Write the file in one edit: running cursor jobs import this module.

- [ ] **Step 4: Run the test and the pinned cursor tests, and check that they pass**

Run the Step 2 command. Expected: `1 passed`.

Then run, one file at a time:

- `... uv run pytest tests/examples/pi05_mars_cursor/test_steering_equivalence.py -q`
- `... tests/examples/pi05_mars_cursor/test_training.py -q`
- `... tests/examples/pi05_mars_cursor/test_steering_policy_cursor.py -q`
- `... tests/policies/steering/test_steering_core.py -q`

Expected: all pass. That includes `test_core_user_field_loss_matches_the_reference` and `test_field_loss_matches_the_reference`, which compare exactly.

- [ ] **Step 5: Pre-commit**

Run: `uv run pre-commit run --files src/lerobot/policies/steering/modeling_steering.py tests/policies/steering/test_adapter_modules.py`
Expected: `Passed` or `Skipped`.

- [ ] **Step 6: No commit (the author's rule: uncommitted on main)**

---

### Task 4: The task trainer's reversal term

**Files:**

- Modify: `examples/pi05/mars/libero/train/train_user_module.py:231-252` (`depth_loss` gains `task=None`)
- Modify: `examples/pi05/mars/libero/train/train_task_module.py:1-24` (docstring), `59-136` (`train`), `138-165` (`parse_args`)
- Test: `tests/examples/pi05_mars_libero/test_train_task_module.py` (new)

**Interfaces:**

- Consumes:
  - Task 3's `LearnedUserModule.field_loss(..., task=bound)`.
  - From the user trainer: `operator_command(chunk_env, n_action_steps)`, `readout_cores(pushes, episodes, steps, control)`, `serve(core, sigma, rng)`, `calibration_control(control)`.
  - `Flow(velocity, adapter).reverse(x, num_steps, n_reversal_steps)` and `Flow.uniform_reference(command, gripper_normalized, mean, std, chunk_size, max_action_dim)`.
  - `FlowControlSteering.action_mean_std(postprocessor)`, `readout.is_active(served)`, `AdapterModules.load_module(path, device) -> (module, kind, meta)`.
  - The user module's meta `"depth"` (None = full) and `"prompt"`.
- Produces:
  - `train_user_module.depth_loss(user, velocity, start, end, t, t_end: float, steps: int, weight=None, task=None) -> Tensor`. With `task`, the velocity passes through `AdaptedField(None, task_module=task).adapt(x, t, v, backward=False)` before U, exactly as in Task 3.
  - In `train_task_module.py`:
    - `load_user(path: str | Path, prompts: set[str], device) -> tuple[LearnedUserModule, int | None]`. It raises `ValueError` naming the "prompt" unless `prompts == {meta["prompt"]}`, and `ValueError` when the checkpoint holds a task module.
    - `reversal_commands(session, demos: Demonstrations, instructions: dict[str, str], control, mean: np.ndarray, std: np.ndarray) -> dict[tuple[str, int], tuple[np.ndarray, float]]`: for each (trial, replan), the readout's core (3,) before noise and the normalized gripper.
    - `reversal_loss(user, task, velocity, actions: Tensor, reference: Tensor, active: Tensor, depth: int, n_steps: int, n_action_steps: int) -> Tensor`.
  - Flags:
    - `--reversal-weight` (beta; float, default 0.0)
    - `--user-module PATH` (the training user's frozen `user.pt`; its meta depth is the term's depth)
    - `--user-readout STUDY_FILE` (bare name = shipped; its `control` gives corruption, gain and `translation_noise` = sigma)
  - Meta, only with the term on: `reversal_weight`, `user_module`, `user_readout`, `depth`, `translation_noise`. Log entries then also carry `"fr"`.

- [ ] **Step 1: Write the failing test**

The stub stands in for `session.Session`:

- policy config: chunk 6, max_action_dim 8, n_action_steps 3, N = 4, device cpu;
- velocity: `0.5 x - 0.3 t`; cameras `(1, 512, 2048)`;
- operator plan: a constant 0.4 chunk;
- preprocessor: the identity; postprocessor: stats mean 0, std 1.

```python
import contextlib, json
from types import SimpleNamespace
import numpy as np, pytest, torch
import session as session_module
import train_task_module as ttm
import train_user_module as tum
from lerobot.policies.steering import AdapterModules, LearnedUserModule
from .test_demos import _demos


class _Policy(torch.nn.Module):
    config = SimpleNamespace(chunk_size=6, max_action_dim=8, n_action_steps=3, num_inference_steps=4, device="cpu")

    def __init__(self):
        super().__init__()
        self.model = SimpleNamespace(sample_noise=lambda shape, device: torch.randn(shape),
                                     sample_time=lambda n, device: torch.rand(n))

    def prepare_action(self, batch):
        return torch.nn.functional.pad(batch["action"] / 100, (0, 1))

    def camera_field(self, batch, stage):
        return (lambda x, t: 0.5 * x - 0.3 * t[:, None, None]), torch.full((1, 512, 2048), 0.01)

    def predict_action_chunk(self, batch):
        return torch.full((1, 6, 8), 0.4)


class _Session:
    def __init__(self, settings):
        self.policy = self.operator_policy = _Policy()
        self.preprocessor = lambda batch: batch
        stats = {"action": {"mean": np.zeros(7), "std": np.ones(7)}}
        self.postprocessor = SimpleNamespace(steps=[SimpleNamespace(stats=stats)])
        self.autocast_ctx, self.settings = contextlib.nullcontext(), SimpleNamespace(n_action_steps=3)

    @staticmethod
    def list_tasks(suite):
        return [f"task {i}" for i in range(10)]

    def close(self):
        pass


@pytest.mark.parametrize("weight, depth", [(0.0, None), (1.0, 2), (1.0, None)])
def test_a_tiny_training_with_the_reversal_term_saves_a_module_steering_loads(tmp_path, monkeypatch, weight, depth):
    monkeypatch.setattr(session_module, "Session", _Session)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: 0)
    _demos(tmp_path)
    rows = json.loads((tmp_path / "dataset.json").read_text())
    (tmp_path / "dataset.json").write_text(json.dumps([{**r, "prompt": "do something"} for r in rows]))
    user_path = AdapterModules.save_module(LearnedUserModule(6, n_dims=7, d=8, tdim=8), tmp_path / "user.pt",
                                           kind="user", meta={"depth": depth, "prompt": "do something"})
    flags = ["--config", "study_composition.yaml", "--demos", str(tmp_path), "--out", str(tmp_path / "out"), "--steps", "2"]
    term = ["--reversal-weight", str(weight), "--user-module", str(user_path),
            "--user-readout", "study_composition_rotation.yaml"]
    ttm.train(ttm.parse_args(flags + (term if weight else [])))
    saved = json.loads((tmp_path / "out/train_log.json").read_text())
    if weight:
        assert saved["meta"]["depth"] == (depth or 4) and saved["meta"]["translation_noise"] == 0.063
        assert all("fr" in entry for entry in saved["log"])
    else:  # today's recipe: today's meta and log
        assert set(saved["meta"]) == {"config", "sets", "policy_path", "policy_revision", "trials", "steps",
                                      "seed", "lr", "lambda_id", "parameters", "peak_gpu_bytes"}
        assert all(set(entry) == {"step", "loss", "seconds"} for entry in saved["log"])
    task, kind, _ = AdapterModules.load_module(tmp_path / "out/task.pt")
    torch.manual_seed(0)
    fresh = ttm.build_task_module(6)
    assert kind == "task" and any(not torch.equal(a, b) for a, b in zip(task.state_dict().values(),
                                                                         fresh.state_dict().values()))
    holder = AdapterModules(n_dims=None)
    holder.load_modules(user_path, tmp_path / "out/task.pt")
    assert holder.user is not None and holder.task is not None
    if weight and depth:  # the refusals, once
        with pytest.raises(SystemExit):
            ttm.parse_args(flags + term[2:])  # a user module without a weight
        with pytest.raises(SystemExit):
            ttm.parse_args(flags + term[:2])  # a weight without a user
        with pytest.raises(ValueError, match="prompt"):
            ttm.load_user(user_path, {"put the bowl somewhere"}, "cpu")
        deep = AdapterModules.save_module(LearnedUserModule(6, n_dims=7, d=8, tdim=8), tmp_path / "deep.pt",
                                          kind="user", meta={"depth": 12, "prompt": "do something"})
        with pytest.raises(ValueError, match="depth"):
            ttm.train(ttm.parse_args(flags + term[:2] + ["--user-module", str(deep)] + term[4:]))
```

- [ ] **Step 2: Run the test and check that it fails**

Run: `CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 MARS_TEST_THREADS=6 uv run pytest tests/examples/pi05_mars_libero/test_train_task_module.py -q`
Expected:

- the `0.0-None` case PASSES: today's recipe, the guard that it stays so;
- the other two FAIL with `SystemExit: 2` (`unrecognized arguments: --reversal-weight`).

- [ ] **Step 3: Add `task=None` to `depth_loss`**

Insert `if task is not None: v = AdaptedField(None, task_module=task).adapt(x, t, v, backward=False)` after the no-grad velocity. Import `AdaptedField` in the existing `lerobot.policies.steering` import. Add one line to the docstring.

- [ ] **Step 4: Implement the flags, `load_user`, `reversal_commands`, `reversal_loss` and the term in `train`**

`parse_args`:

- `p.error` when the weight is below 0.
- `p.error` when the weight is above 0 and either path is missing.
- `p.error` when either path is given and the weight is 0.

Order in `train`:

- Everything below happens only when `args.reversal_weight` is set. This keeps today's RNG sequence untouched.
- After `schedule = ...` and **before** today's `torch.manual_seed(args.seed)`:
  - `torch.manual_seed(args.seed)`, so the operator's sampled plans are reproducible;
  - `user, depth = load_user(...)`, with `depth = depth or N`; `ValueError` ("depth") unless `1 <= depth <= N`;
  - `control = calibration_control(load_experiment_settings(<readout file>, {}).session.control)`;
  - `mean, std` = `FlowControlSteering.action_mean_std(session.postprocessor)`, each cut to its first 7 entries, as in `train_user_module.py:535-536`;
  - `instructions = {row["trial"]: Session.list_tasks(settings.session.suite)[row["goal"]] for row in rows}`;
  - `commands = reversal_commands(...)`;
  - `noise_rng = np.random.default_rng([args.seed, 3])`.
- Today's `torch.manual_seed(args.seed)` line then follows unchanged.

`reversal_commands`:

- For each trial and each replan in `range(len(demos.states[trial]))`:
  - under `torch.inference_mode()` and `session.autocast_ctx`: `session.operator_policy.predict_action_chunk(session.preprocessor({**raw, "task": [instructions[trial]]}))`, where `raw` comes from `demos.window`;
  - `env = chunk[0, :, :7].float().cpu().numpy() * std + mean`;
  - `push, gripper = operator_command(env, session.settings.n_action_steps)`.
- Then, per trial: `readout_cores(pushes, [trial] * n, [r * demos.stride[trial] for r in range(n)], control)`.
- The value is `(core, (gripper - mean[6]) / std[6])`.

`reversal_loss` builds the target, then picks the loss:

```python
with torch.no_grad():  # batch_time: t reaches pi0.5's field and the task module as (B,), as in field_loss
    z = Flow(lambda x, t: velocity(x, t).float(), AdaptedField(None, task_module=task), batch_time=True).reverse(
        actions.float(), n_steps, None if depth == n_steps else depth)
t_end = depth / n_steps
t = torch.rand(actions.shape[0], device=actions.device) * t_end
if depth < n_steps:
    return depth_loss(user, velocity, reference, z, t, t_end, n_action_steps, weight=active, task=task)
return LearnedUserModule.field_loss(user, velocity, reference, z, t, task=task, weight=active)
```

Per example in the update loop, after today's `loss = loss * (mask / executed)`:

- `served = serve(core, control.translation_noise, noise_rng)`;
- `reference = Flow.uniform_reference(served, np.array([gripper]), mean, std, cfg.chunk_size, cfg.max_action_dim).to(device)`;
- `active = torch.as_tensor(readout.is_active(served), device=device)`;
- `fr = reversal_loss(user, bound, velocity, actions, reference, active, depth, cfg.num_inference_steps, cfg.n_action_steps) / len(examples)`;
- `loss = loss + args.reversal_weight * fr`.

`bound` is the same `task.bind(...)` the FM term uses. `"fr"` in the log is the update's sum of `fr`. `"loss"` stays the total objective.

Docstring: add one paragraph that states L = L_FM + beta L_FR + lambda_id(...), as spec §3, and what the session gives it.

- [ ] **Step 5: Run the test and check that it passes**

Run the Step 2 command. Expected: `3 passed`.

Then run the existing depth guard: `... uv run pytest tests/examples/pi05_mars_libero/test_train_user_module.py::test_the_depth_loss_counts_the_executed_translation_of_a_partial_reversal -q`. Expected: `1 passed`.

- [ ] **Step 6: Pre-commit**

Run: `uv run pre-commit run --files examples/pi05/mars/libero/train/train_task_module.py examples/pi05/mars/libero/train/train_user_module.py tests/examples/pi05_mars_libero/test_train_task_module.py`
Expected: `Passed` or `Skipped`.

- [ ] **Step 7: No commit (the author's rule: uncommitted on main)**

---

### Task 5: The demonstrator

**Files:**

- Create: `examples/pi05/mars/libero/demonstrator.py`
- Create: `examples/pi05/mars/libero/configs/study_composition_demos.yaml`
- Modify: `src/lerobot/envs/libero.py`: add a typed `scene` property beside `self._scene` (line 138)
- Modify: `examples/pi05/mars/libero/session.py`:
  - a class attribute `demonstrator = None`;
  - a `libero_scene` property beside `_env` (197-203);
  - `_rollout_kwargs` (450-474).
- Modify: `examples/pi05/mars/libero/config.py`:
  - `ExperimentSettings` (96-110): add `demonstrator: DemonstratorSettings | None = None`;
  - `EXPERIMENT_SCHEMA` (144-171): add `"demonstrator": "demonstrator"`, a leaf;
  - `load_experiment_settings` (491-530): parse the block and refuse a misuse.
- Modify: `examples/pi05/mars/libero/experiment.py`: `run_block` (511-668) and `_provenance` (398)
- Test: `tests/examples/pi05_mars_libero/test_demonstrator.py` (new), `tests/examples/pi05_mars_libero/test_experiment.py`

**Interfaces:**

- Consumes, from `LiberoScene` (read only by `demonstrator.py`):
  - attributes: `moved`, `picked`, `on_the_way`, `centres`, `footprints`, `spec["clearance"]["carried"]`, `goals`, `domain.fixtures_dict`, `domain.objects_dict`;
  - methods: `position(name)`, static `segment_distance`;
  - from steering: `GRIPPER_CLOSE`.
- Produces, in `demonstrator.py`:
  - `DemonstratorSettings`, a frozen dataclass. The values below are starting values, tuned on the pilot:
    - `margin: float = 0.02` (m)
    - `lift: float = 0.08` (m above the grasp height)
    - `handback: float = 0.03` (m past the far waypoint, along the route)
    - `gain: float = 20.0` (command per m)
    - `speed: float = 0.6` (largest translation command)
    - `tolerance: float = 0.015` (m)
    - `max_carry_steps: int = 150`
  - `DemonstratorSettings.from_spec(spec: dict | None, where: str) -> DemonstratorSettings | None`: unknown keys raise `ValueError`.
  - `Demonstrator(settings, scene: Callable[[], LiberoScene | None])`:
    - attributes: `policy`, `goal_task: int | None`, `phase` (`"reach"`, `"carry"` or `"place"`), `path: np.ndarray | None`;
    - methods: `reset() -> None`, `select_action(batch) -> Tensor`, `hook(action: np.ndarray) -> np.ndarray`, `summary() -> {"carry_from": int | None, "place_from": int | None, "reached": bool}`;
    - static `waypoints(start, destination, obstacle, clearance: float, avoid: list[np.ndarray], lift: float, handback: float) -> np.ndarray` of shape (4, 3);
    - static `destination(scene, goal_task: int) -> str`.
- Also produced:
  - `LiberoEnv.scene -> LiberoScene | None` and `Session.libero_scene -> LiberoScene | None`;
  - `ExperimentSettings.demonstrator`;
  - the record key `"demonstrator"` and the provenance key `"demonstrator"`.

- [ ] **Step 1: Write the failing tests**

`test_demonstrator.py`:

```python
from types import SimpleNamespace
import numpy as np, torch
from demonstrator import Demonstrator, DemonstratorSettings
from lerobot.envs.libero_scene import LiberoScene

BOWL = "akita_black_bowl_1"


class _Scene:  # what the demonstrator reads of LiberoScene
    moved, on_the_way = BOWL, "utensil_holder"
    centres = {"utensil_holder": np.array([0.2, 0.0, 0.9]), "pepper_mill": np.array([0.2, 0.15, 0.9])}
    footprints = {"utensil_holder": 0.028, "pepper_mill": 0.028}
    spec = {"clearance": {"carried": 0.05}}
    goals = {1: [["On", BOWL, "flat_stove_1_cook_region"]]}
    domain = SimpleNamespace(fixtures_dict={"main_table": 0, "flat_stove_1": 0}, objects_dict={BOWL: 0})

    def __init__(self):
        self.picked, self.bowl = [], np.array([0.0, 0.0, 0.9])

    def position(self, name):
        return {BOWL: self.bowl, "flat_stove_1": np.array([0.4, 0.0, 0.9])}[name]


class _Policy:
    def __init__(self):
        self.calls = self.resets = 0

    def reset(self):
        self.resets += 1

    def select_action(self, batch):
        self.calls += 1
        return torch.ones(1, 7)


def test_the_demonstrator_hands_over_at_the_grasp_and_past_the_obstacle_with_the_clearance():
    start, stove, holder = np.array([0.0, 0.0, 0.9]), np.array([0.4, 0.0, 0.9]), np.array([0.2, 0.0, 0.9])
    path = Demonstrator.waypoints(start, stove, holder, 0.1, [np.array([0.2, 0.15, 0.9])], 0.08, 0.03)
    assert path.shape == (4, 3) and np.allclose(path[:, 2], 0.98) and np.allclose(path[0, :2], 0)
    assert (path[1:3, 1] < 0).all()  # past the holder on the side away from the mill
    for a, b in zip(path, [*path[1:], stove]):
        assert LiberoScene.segment_distance(a[:2], b[:2], holder[:2]) >= 0.1 - 1e-9
    assert Demonstrator.destination(_Scene(), 1) == "flat_stove_1"

    scene, policy = _Scene(), _Policy()
    demo = Demonstrator(DemonstratorSettings(), scene=lambda: scene)
    demo.policy, demo.goal_task = policy, 1
    demo.reset()
    executed = demo.hook(demo.select_action({}).numpy())
    assert demo.phase == "reach" and policy.calls == 1 and np.allclose(executed, 1)
    scene.picked.append(BOWL)  # held and lifted: the script takes the translation
    executed = demo.hook(demo.select_action({}).numpy())
    assert demo.phase == "carry" and executed[0, 2] > 0 and np.allclose(executed[0, 3:6], 0)
    assert executed[0, 6] == 1.0 and np.linalg.norm(executed[0, :3]) <= 0.6 + 1e-9
    clearance = 0.028 + 0.05 + 0.02
    assert np.isclose(LiberoScene.segment_distance(demo.path[1, :2], demo.path[2, :2], holder[:2]), clearance)
    for waypoint in demo.path:  # the bowl arrives at each waypoint in turn
        scene.bowl = waypoint.copy()
        demo.hook(demo.select_action({}).numpy())
    assert demo.phase == "place" and policy.calls == 2 and policy.resets == 2  # pi0.5 again, from a fresh chunk
    assert demo.summary() == {"carry_from": 1, "place_from": 5, "reached": True}

    stuck = Demonstrator(DemonstratorSettings(max_carry_steps=5), scene=lambda: scene)
    stuck.policy, stuck.goal_task = policy, 1
    stuck.reset()
    scene.bowl = np.array([0.0, 0.0, 0.9])
    for _ in range(6):
        stuck.hook(stuck.select_action({}).numpy())
    assert stuck.phase == "place" and stuck.summary()["reached"] is False  # it hands back what it reached
```

In `test_experiment.py`:

```python
def test_the_demonstrations_arm_runs_the_demonstrator(tmp_path, run_block):
    from demonstrator import Demonstrator, DemonstratorSettings

    settings = load_experiment_settings(CONFIG_DIR / "study_composition_demos.yaml", {})
    assert isinstance(settings.demonstrator, DemonstratorSettings) and settings.prompt == "task"
    assert (settings.session.control.mode, settings.trials.name) == ("policy", "composition_demos.json")
    with pytest.raises(ValueError, match="demonstrator"):
        load_experiment_settings(CONFIG_DIR / "study_composition_demos.yaml", {},
                                 ["control.mode=shared_flow_reversal_steering"])
    seen = []
    fake = FakeSession(rollout=lambda session, **kw: seen.append(session.demonstrator.goal_task))
    records = run_block(fake, settings, [1, 8], tmp_path / "run")
    assert seen == [1, 8] and fake.demonstrator is None
    assert records[0]["demonstrator"] == {"carry_from": None, "place_from": None, "reached": False}

    session = _bare_session(_settings(tmp_path, "mode: policy").session.control)
    session.demonstrator = Demonstrator(settings.demonstrator, scene=lambda: None)
    session.env_preprocessor = session.env_postprocessor = session.preprocessor = session.postprocessor = None
    kwargs = session._rollout_kwargs()
    assert kwargs["policy"] is session.demonstrator and kwargs["action_hook"] == session.demonstrator.hook
    assert session.demonstrator.policy is session.policy
```

- [ ] **Step 2: Run the tests and check that they fail**

Run: `CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 MARS_TEST_THREADS=6 uv run pytest tests/examples/pi05_mars_libero/test_demonstrator.py -q`, then `... tests/examples/pi05_mars_libero/test_experiment.py::test_the_demonstrations_arm_runs_the_demonstrator -q`
Expected: both FAIL with `ModuleNotFoundError: No module named 'demonstrator'`.

- [ ] **Step 3: Implement `demonstrator.py`**

`waypoints` decides the geometry. The test does not fully determine it, so here it is:

```python
u = (destination - start)[:2]; s_d = np.linalg.norm(u); u = u / s_d; n = np.array([-u[1], u[0]])
s_o = float((obstacle - start)[:2] @ u)
def at(s, side): return np.array([*(start[:2] + np.clip(s, 0, s_d) * u + side * clearance * n), start[2] + lift])
# side: +1 or -1, whichever keeps its two passing points (s_o - clearance, s_o + clearance) farther from the
# nearest point of `avoid` (2-D distances; +1 when `avoid` is empty)
return np.stack([at(0, 0), at(s_o - clearance, side), at(s_o + clearance, side), at(s_o + clearance + handback, side)])
```

`destination(scene, goal_task)` takes the last argument of the goal's first predicate. If that is the name of an object or fixture, it is returned. Otherwise it returns the object or fixture whose name the argument starts with followed by `_`, the rule `libero_scene.py:695-698` uses. So `flat_stove_1_cook_region` gives `flat_stove_1`.

The carry path is computed once, at the step the carry starts. It is a private method `_carry_path(scene)`, with:

- `start = scene.position(scene.moved)`;
- `clearance = footprints[on_the_way] + spec["clearance"]["carried"] + settings.margin`;
- `avoid` = the other obstacles' centres, plus the positions of `domain.fixtures_dict` minus `main_table` and the destination.

`hook` counts steps from 0 and updates the phase from the scene before it acts:

- **reach to carry:** when `scene.moved in scene.picked` and `scene.on_the_way` is set. With no obstacle on the way, the phase stays `reach`: pi0.5 does the whole trial.
- **carry:**
  - When the bowl is within `tolerance` of the current waypoint, the target moves on to the next one.
  - Past the last waypoint, or after `max_carry_steps` carry steps, the phase becomes `place`: `policy.reset()` is called and `place_from` is recorded. That step's action is still the carry's.
  - The carry's action is: translation `gain * (waypoint - bowl)` with its norm clipped to `speed`; rotation 0; gripper `GRIPPER_CLOSE`.
- **reach and place:** the action passes through unchanged.

`select_action(batch)`:

- In `carry`, it returns `torch.zeros_like(self._last)` and does not call pi0.5.
- Otherwise it returns `self.policy.select_action(batch)`, and stores it as `self._last`.

`reset()` resets the phase, path, counters and summary, and calls `self.policy.reset()`. `__init__` sets the same starting state without touching a policy, so `summary()` before any rollout is `{"carry_from": None, "place_from": None, "reached": False}`.

- [ ] **Step 4: Wire the demonstrator in**

- `libero.py`: `@property def scene(self) -> LiberoScene | None: return self._scene`, typed for mypy's strict mode.
- `session.py`:
  - `libero_scene`: `env = self._env(); return None if env is None else env.scene`.
  - In `_rollout_kwargs`, after the steering line: when `self.mode == "policy" and self.demonstrator is not None`, set `self.demonstrator.policy = kwargs["policy"]`, then `kwargs["policy"], kwargs["action_hook"] = self.demonstrator, self.demonstrator.hook`.
- `config.py`:
  - Add `demonstrator` to `_fields_from_flat`'s `exclude`.
  - Set `settings.demonstrator = DemonstratorSettings.from_spec(flat.get("demonstrator"), where)`.
  - `_fail(where, "demonstrator: ...")` unless `control.mode == "policy"` and `prompt == PROMPT_FROM_TASK`: both of its pi0.5 phases are told the task.
- `experiment.py`:
  - In `run_block`, when `settings.demonstrator` is set:
    - build one `Demonstrator(settings.demonstrator, scene=lambda: session.libero_scene)` per block and set `session.demonstrator`;
    - set `goal_task = spec.task_id` before each rollout;
    - add `record["demonstrator"] = demonstrator.summary()`;
    - restore `session.demonstrator = None` in a `finally`.
  - In `_provenance`, add `"demonstrator": dataclasses.asdict(settings.demonstrator)` when it is set.
- `configs/study_composition_demos.yaml`:
  - `extends: study_composition.yaml`
  - `experiment.trials: trials/composition_demos.json`
  - `prompt: task`
  - `control.mode: policy`
  - `demonstrator:` with the seven settings at their starting values

  Comment it as spec §2: simulator knowledge standing in for a skilled person, never part of the method. `operator: policy` stays, so that no Start button is awaited.

- [ ] **Step 5: Run the tests and check that they pass**

Run the two Step 2 commands. Expected: `1 passed` each.

Then run the neighbours this touches: `... uv run pytest tests/examples/pi05_mars_libero/test_experiment.py::test_the_policy_alone_runs_through_a_loaded_task_module tests/examples/pi05_mars_libero/test_experiment.py::test_a_trial_that_succeeds_without_a_touch_is_kept_as_a_demonstration -q`. Expected: `2 passed`.

- [ ] **Step 6: Pre-commit**

Run: `uv run pre-commit run --files examples/pi05/mars/libero/demonstrator.py examples/pi05/mars/libero/session.py examples/pi05/mars/libero/config.py examples/pi05/mars/libero/experiment.py src/lerobot/envs/libero.py examples/pi05/mars/libero/configs/study_composition_demos.yaml tests/examples/pi05_mars_libero/test_demonstrator.py tests/examples/pi05_mars_libero/test_experiment.py`
Expected: `Passed` or `Skipped`, mypy included.

- [ ] **Step 7: No commit (the author's rule: uncommitted on main)**

No simulator run belongs to this task. The stage `demos-pilot` (Task 6) is the demonstrator's first contact with LIBERO, on the author's go.

---

### Task 6: The launcher's gates 2 and 3, and the report over three draws

**Files:**

- Modify: `examples/pi05/mars/libero/experiments/composition_study.sh`: the stages `demos-pilot`, `demos`, `gate2`, `gate3` and the job kinds `train-task`, `train-expert`, `demos`, `test`.
- Modify: `examples/pi05/mars/libero/experiments/composition_report.py`: `demo_counts`, `picks`, `gate2`, `gate3` and their subcommands.
- Modify: `examples/pi05/mars/libero/notebooks/analyze.py`: `arm_summary` (751), `paired_difference` (776-804), `build_report` (807-832), `main` (878).
- Test: `tests/examples/pi05_mars_libero/test_analyze.py`, `tests/examples/pi05_mars_libero/test_composition_study.py`

**Interfaces:**

- Consumes:
  - Task 2's `tuning_counts`, `table` and scheduling;
  - Task 4's flags;
  - Task 5's `study_composition_demos.yaml`;
  - `finetune_expert.py --config --out --demos --budget --draw --steps --seed`.
- Produces, in `analyze.py`:
  - `build_report(run_dirs, metric="joint", comparisons=(), demo_draws: bool = False) -> dict`. With `demo_draws`, an arm named `<arm>_s<k>` is draw k of `<arm>`: the frame gets a `demo_draw` column.
  - `arm_summary` adds `"per_draw": {k: met}` only for a drawn arm, so today's exact summaries keep their keys.
  - `paired_difference`:
    - A drawn arm enters with each trial's mean over its draws, keyed by `(group, pair_id)`. Each draw must hold the same trials.
    - Two drawn arms must hold the same draw set, else `ValueError` ("draws"). That check runs before the trial check.
    - `gained` and `lost` count the signs of the per-trial mean difference.
    - `difference_pp` and `ci95_pp` are as today.
  - CLI: `analyze.py report --demo-draws`.
- Produces, in `composition_report.py`:
  - `demo_counts(folder: Path) -> dict[int, dict[str, int]]`: per destination, `{"trials", "kept"}`, where kept means `joint` is true, the same rule as `--record-demos`.
  - `picks(counts: dict[str, dict[str, int]], depths: list[int], beta: str | None) -> dict[str, int]`:
    - keys `FC_TAU`, `FRS_PREFIX`, `FT_FC_TAU`, `FT_FRS_PREFIX`, `MARS_DEPTH`, `MARS_PREFIX`, `MARS_U_DEPTH`, `MARS_U_PREFIX`, `MARS_REF_DEPTH`, `MARS_REF_PREFIX`, `FT_MARS_U_DEPTH`, `FT_MARS_U_PREFIX`;
    - picked on `joint`: the larger knob on a tie for a baseline; the shallower depth, then the shorter prefix, for the MARS family;
    - only kept depths count, and for `mars` only `_b<beta>`; a key with no run is left out.
  - `gate2(counts: dict[str, dict[str, int]], kept: dict[int, int], trials: int = TUNE_TRIALS) -> dict`: returns `{"floor_met", "best": {beta: (run, joint)}, "bar_met", "beta"}`.
    - Its `counts` are rotation's.
    - The kept beta has the higher best cell; on a tie, `"0.03"`, the cursor's value.
  - `gate3(reports: dict[str, dict]) -> dict`: `reports` holds one `build_report` result per user.
    - Per user: `{"best_baseline", "lead_pp", "lead_bar", "over_mars_u", "over_mars_t"}`.
    - Plus `"composition"`: lead_bar, over_mars_u and over_mars_t all hold for both lowdof and lag.
  - Subcommands:
    - `demos FOLDER [--floor N]`: exits 1 below the floor; default `DEMO_FLOOR`.
    - `picks USER --depths D... --beta B`: the `KEY=value` line last.
    - `gate2 --depths D...`: ends `BETA=<b>` or `STOP`.
    - `gate3 --depths D... --beta B`.

- [ ] **Step 1: Write the failing tests**

In `test_analyze.py`:

```python
def test_the_report_pairs_an_arm_over_its_draws(tmp_path):
    joints = ([1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0])
    a = [write_run(tmp_path, f"t{k}_a_s{k}", config(arm=f"a_s{k}"), scene_records(j)) for k, j in enumerate(joints)]
    b = write_run(tmp_path, "t9_b", config(arm="b"), scene_records([0] * 8))
    report = analyze.build_report([*a, b], comparisons=[("a", "b")], demo_draws=True)
    assert (report["arms"]["a"]["trials"], report["arms"]["a"]["per_draw"]) == (24, {0: 4, 1: 2, 2: 1})
    assert "per_draw" not in report["arms"]["b"]
    paired = report["paired"]["a - b"]
    assert (paired["gained"], paired["lost"]) == (4, 0)
    assert paired["difference_pp"] == pytest.approx(100 * 7 / 24)
    c = [write_run(tmp_path, f"t{5 + k}_c_s{k}", config(arm=f"c_s{k}"), scene_records(j)) for k, j in enumerate(joints[:2])]
    with pytest.raises(ValueError, match="draws"):
        analyze.build_report([*a, *c], comparisons=[("a", "c")], demo_draws=True)
```

In `test_composition_study.py`:

```python
def _cell(joint, placed=30):
    return {"trials": 40, "placed": placed, "touched": 0, "joint": joint}


def test_the_picks_follow_the_user_studys_rules_on_joint():
    counts = {
        "fc_tau10": _cell(8), "fc_tau30": _cell(8), "fc_tau50": _cell(7), "frs_p10": _cell(6), "frs_p25": _cell(6),
        "ft_fc_tau5": _cell(9), "ft_frs_p50": _cell(4),
        "mars_d1_p25_b0.03": _cell(20), "mars_d2_p10_b0.03": _cell(20), "mars_d1_p50_b0.03": _cell(20),
        "mars_d1_p10_b1": _cell(30),        # another beta
        "mars_d10_p10_b0.03": _cell(35),    # a depth gate 1 dropped
        "mars_u_d4_p10": _cell(12, placed=20), "mars_u_d1_p10": _cell(11, placed=35),  # joint decides
        "mars_ref_d2_p50": _cell(3), "ft_mars_u_d1_p10": _cell(5),
    }
    assert composition_report.picks(counts, depths=[1, 2, 4], beta="0.03") == {
        "FC_TAU": 30, "FRS_PREFIX": 25, "FT_FC_TAU": 5, "FT_FRS_PREFIX": 50, "MARS_DEPTH": 1, "MARS_PREFIX": 25,
        "MARS_U_DEPTH": 4, "MARS_U_PREFIX": 10, "MARS_REF_DEPTH": 2, "MARS_REF_PREFIX": 50,
        "FT_MARS_U_DEPTH": 1, "FT_MARS_U_PREFIX": 10}


def test_gates_two_and_three_state_their_bars(tmp_path):
    write_run(tmp_path, "20261210_100000_demos", config(arm="demos"), scene_records([1, 1, 0, 1]))
    assert composition_report.demo_counts(tmp_path) == {1: {"trials": 2, "kept": 1}, 8: {"trials": 2, "kept": 2}}
    with pytest.raises(SystemExit):  # below 24 kept for a destination: gate 2 stops before any training
        composition_report.main(["demos", str(tmp_path)])
    rotation = {"mars_d1_p10_b0.03": _cell(27), "mars_d2_p25_b1": _cell(28), "mars_ref_d1_p10": _cell(30)}
    assert composition_report.gate2(rotation, {1: 24, 8: 23})["floor_met"] is False
    gate = composition_report.gate2(rotation, {1: 24, 8: 31})
    assert (gate["floor_met"], gate["bar_met"], gate["beta"]) == (True, True, "1")  # mars_ref carries no bar
    tie = composition_report.gate2({"mars_d1_p10_b0.03": _cell(27), "mars_d1_p10_b1": _cell(27)}, {1: 24, 8: 24})
    assert (tie["bar_met"], tie["beta"]) == (False, "0.03")

    def report(lead, lead_low, over_u_low):
        arms = {name: {"trials": 64, "joint": j} for name, j in
                {"fc": 10, "frs": 20, "ft_fc": 12, "ft_frs": 25, "mars_u": 30, "mars_t": 15}.items()}
        arms["mars"] = {"trials": 192, "joint": 100}  # the bars read the paired differences, not this count
        pair = lambda d, low: {"difference_pp": d, "ci95_pp": [low, low + 20]}  # noqa: E731
        return {"arms": arms, "paired": {"mars - ft_frs": pair(lead, lead_low), "mars - mars_u": pair(20, over_u_low),
                                         "mars - mars_t": pair(30, 10)}}
    result = composition_report.gate3({"rotation": report(30, 12, 5), "lowdof": report(14, 2, 5), "lag": report(30, 9, -1)})
    assert result["rotation"]["best_baseline"] == "ft_frs" and result["rotation"]["lead_bar"] is True
    assert (result["lowdof"]["lead_bar"], result["lag"]["over_mars_u"], result["composition"]) == (False, False, False)
```

- [ ] **Step 2: Run the tests and check that they fail**

Run, one at a time:

- `CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 MARS_TEST_THREADS=6 uv run pytest tests/examples/pi05_mars_libero/test_analyze.py::test_the_report_pairs_an_arm_over_its_draws -q`
- `... tests/examples/pi05_mars_libero/test_composition_study.py::test_the_picks_follow_the_user_studys_rules_on_joint -q`
- `... tests/examples/pi05_mars_libero/test_composition_study.py::test_gates_two_and_three_state_their_bars -q`

Expected: FAIL with, in order:

- `TypeError: build_report() got an unexpected keyword argument 'demo_draws'`;
- `AttributeError: ... 'picks'`;
- `AttributeError: ... 'demo_counts'`.

- [ ] **Step 3: Implement the draws in `analyze.py`**

- `build_report`: with `demo_draws`, split the arm name with `re.fullmatch(r"(.+)_s(\d+)", arm)`. Pool the draws under the base name and add the `demo_draw` column.
- `paired_difference`: for a frame with `demo_draw`:
  - check that each draw holds the same `(group, pair_id)` set once;
  - average `metric` per `(group, pair_id)`, keeping the first row's scene keys;
  - compare the draw sets of two drawn arms (`ValueError` "draws") before today's trial check.
- The undrawn path stays numerically as today: the two existing report tests still assert exact values.
- `main`: add `--demo-draws` to `report`.

- [ ] **Step 4: Implement `demo_counts`, `picks`, `gate2`, `gate3` and the subcommands in `composition_report.py`**

`gate3`:

- The best baseline is the one of `fc`, `frs`, `ft_fc`, `ft_frs` with the highest `joint / trials`.
- `lead_bar`: `paired["mars - <best>"]["difference_pp"] >= LEAD_POINTS` and its `ci95_pp[0] > 0`.
- `over_mars_u` and `over_mars_t`: the `ci95_pp[0] > 0` of their pair.

The `gate3` subcommand calls, per user, `analyze.build_report(<complete runs of ROOT/<user>/test>, "joint", [("mars", x) for x in ("fc", "frs", "ft_fc", "ft_frs", "mars_u", "mars_t", "mars_ref", "ft_mars_u")], demo_draws=True)`. It then prints `analyze.report_markdown` and the gate's lines.

- [ ] **Step 5: Run the tests and check that they pass**

Run the Step 2 commands. Expected: `1 passed` each.

Then run the existing report tests: `... uv run pytest tests/examples/pi05_mars_libero/test_analyze.py::test_the_report_counts_each_arm_and_compares_arms_on_shared_scenes tests/examples/pi05_mars_libero/test_analyze.py::test_the_report_reads_a_drawn_schedule_and_a_study_without_a_scene -q`. Expected: `2 passed`.

- [ ] **Step 6: Add the remaining stages to `composition_study.sh`**

Stage `demos-pilot`:

- one job: `experiment --config study_composition_demos.yaml --name demos_pilot --n-trials 16 --output-dir ROOT/demos_pilot`;
- then `composition_report.py demos ROOT/demos_pilot --floor 0`;
- the target is three quarters kept.

Stage `demos`:

- one job: `experiment --config study_composition_demos.yaml --name demos --output-dir ROOT/demo_runs --record-demos ROOT/demos`, all 96 trials;
- then `composition_report.py demos ROOT/demo_runs`.

Stage `gate2`:

- `DEPTHS` is required: without it, exit 2 with "DEPTHS=... from gate 1's report".
- First `composition_report.py demos ROOT/demo_runs`. On exit 1 the stage stops before queueing anything.
- `TRAIN_JOBS`:
  - per D: `train-user uncorrupted d<D>`;
  - per D: `train-task d<D>_b0.03_s0` and `train-task d<D>_b1_s0`;
  - `train-task b0_s0`;
  - `train-expert s0`.
- `RUN_JOBS`, for readout in `rotation uncorrupted`, D in `DEPTHS`, P in 10 25 50: `mars_d<D>_p<P>_b0.03`, `mars_d<D>_p<P>_b1` and `mars_ref_d<D>_p<P>`.
- Report: `gate2 --depths ${DEPTHS}`.

Stage `gate3`:

- `DEPTHS` and `BETA` are required.
- `TRAIN_JOBS`, for k in 1 2: `train-task d<D>_b${BETA}_s<k>` for every D in `DEPTHS`, `train-task b0_s<k>` and `train-expert s<k>`.
- Tuning `RUN_JOBS`, per user:
  - `mars_*_b${BETA}`, `mars_ref_*`, `mars_u_*`. Runs that gates 1 and 2 completed are found complete and skipped.
  - `fc_tau{5,10,20,30,40,50}`, `frs_p{5,10,25,50}`, `ft_fc_tau*`, `ft_frs_p*` and `ft_mars_u_d<D>_p<P>`, all on expert s0.
- Test `RUN_JOBS`, per user, `test <user> <arm>`, 21 per user:
  - drawn arms over k = 0, 1, 2: `mars`, `mars_t`, `mars_ref`, `ft_fc`, `ft_frs`, `ft_mars_u`;
  - single runs: `mars_u`, `fc`, `frs`.
- Report: `gate3 --depths ${DEPTHS} --beta ${BETA}`.

`train-task NAME` runs `run.sh python examples/pi05/mars/libero/train/train_task_module.py --config study_composition.yaml --demos ROOT/demos --budget 32 --draw k --seed k --steps 2000 --out MODULES/task/NAME`. For `d<D>_b<B>_s<k>` it adds:

- `--reversal-weight B`
- `--user-module <user_module rotation D>`, after `await` on that module
- `--user-readout study_composition_rotation.yaml`

`train-expert sK` runs `finetune_expert.py` with the same `--config --demos --budget --draw --seed --steps` and `--out EXPERTS/sK`.

Trainers that fail touch `failed` in their output folder.

`test USER ARM`:

- Wait, as `user_study.sh:184-189`, until every tune run of the user in this launch has its `.ended` marker.
- `eval` the last line of `composition_report.py picks USER --depths ${DEPTHS} --beta ${BETA}`. Return 1 when the arm's key is missing.
- Run in `ROOT/<user>/test` with `--set experiment.trials=trials/composition_test.json` and `TRIALS=64` in the run guard.

- [ ] **Step 7: Check the new stages without running anything**

Run:

```
cd /home/user/Projects/lerobot
D=examples/pi05/mars/libero/experiments/composition_study.sh
DEPTHS="1 4" $D gate2 --dry-run | grep -c '^dry: train-task'
DEPTHS="1 4" $D gate2 --dry-run | grep -c '^dry: tune'
DEPTHS="1 4" BETA=0.03 $D gate3 --dry-run | grep -c '^dry: test'
```

In dry-run, gate2's demo check is printed as a `dry: report demos ...` line and not run.

Expected: `5`, then `36` (2 readouts x 2 depths x 3 prefixes x 3 arms), then `63`.

Then run `$D gate2 --dry-run`. Expected: exit 2 and the DEPTHS message.

- [ ] **Step 8: Pre-commit**

Run: `uv run pre-commit run --files examples/pi05/mars/libero/experiments/composition_study.sh examples/pi05/mars/libero/experiments/composition_report.py examples/pi05/mars/libero/notebooks/analyze.py tests/examples/pi05_mars_libero/test_analyze.py tests/examples/pi05_mars_libero/test_composition_study.py`
Expected: `Passed` or `Skipped`.

- [ ] **Step 9: No commit (the author's rule: uncommitted on main)**

---

### Task 7: The README section

**Files:**

- Modify: `examples/pi05/mars/libero/README.md`:
  - a new `### Composition: the user module and the task module together`, inserted after `### Obstacles: a task module` and before `## Analysis` (line 890);
  - one row for `demonstrator` in the configuration table (401-450), after `experiment.demo_prompt` (line 417).

**Interfaces:**

- Consumes: the names, flags, stages and paths of Tasks 1-6.
- Produces: documentation only.

- [ ] **Step 1: Write the section**

Content, in this order, in the README's register: no colon-led sentences, and every readout named by its corruption and noise. Each part is one short paragraph or table:

1. What the study is (spec Intent), and that it crosses the two modules alone before together.
2. The files: the study files, the three lists and `composition_trials.py`, `demonstrator.py`, the launcher and the report.
3. The stages, with their literal commands, each run on the author's go:
   `GPUS=1 examples/pi05/mars/libero/experiments/composition_study.sh gate1`, `demos-pilot`, `demos`, `DEPTHS=... gate2`, `DEPTHS=... BETA=... gate3`, plus `--dry-run`.
4. The gates' bars, as in Global Constraints.
5. The layout under `ROOT`, `MODULES` and `EXPERTS`, and the run names.
6. The demonstrator, stated as simulator knowledge standing in for a skilled person. It is never used by a module's training.
7. `train_task_module.py`'s three new flags, and that without them the trainer is the obstacle study's recipe.
8. The disk note: the calibration states are linked, not copied. The rest stays under 10 GB; the experts dominate, so measure the first one.

- [ ] **Step 2: Format and check**

Run: `uv run pre-commit run --files examples/pi05/mars/libero/README.md`
Expected: `prettier`, `typos` and the whitespace hooks are `Passed`. Then run `grep -n "^### Composition" examples/pi05/mars/libero/README.md`. Expected: one line, numbered between the Obstacles section and `## Analysis`.

- [ ] **Step 3: No commit (the author's rule: uncommitted on main)**
