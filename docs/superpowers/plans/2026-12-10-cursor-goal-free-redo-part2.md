# Cursor goal-free redo, part 2 (seed 0 of the grid on base_v2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build everything the goal-free grid (Fig. 2b) needs on `goal_free/base_v2` and run its seed 0 on GPU 1, stopping for the user afterwards (design 7, stop 2).

**Architecture:** base_v2 reads the picture through pi0.5's language model behind a prompt (post fusion, `vlm_prefix`, 256 x 2048, relative geometry, goal readout). Everything built on it reads those same tokens: user modules and refits behind the generic prompt only, task modules and fine-tunes behind the goal's colour prompt or the generic one, chosen per sample. Each task's layouts (demonstrations, their 32 rigid copies, the val split) are encoded once per prompt into a store that the task module and its fine-tune share. A driver script runs seed 0's jobs in dependency order on GPU 1.

**Tech Stack:** Python 3.12, PyTorch, numpy, the cursor example (`examples/pi05/mars/cursor`), `lerobot.envs.cursor` (mypy-strict), uv, pytest.

**Spec:** `docs/superpowers/specs/2026-12-08-cursor-goal-free-redo-design.md` (sections 3.2, 6, 7, 8), with the user's decisions of 2026-12-10 recorded there (validity rule, time limits) and base_v2 = the round-3 base (`results/cursor_goal_free/check_base/report.md`).

## Calls this plan makes (post fusion was not in the design; the user reviews these)

1. Task modules read base_v2's own `vlm_prefix` tokens at full width with relative geometry, not pre-fusion `vlm_image` tokens. At test the sweep encodes each trial's picture once, behind the generic prompt, and the base and the module share it (`run_sweep.scene_prompt`).
2. Every training layout of a task module or fine-tune is encoded behind both prompts, so the goal dropout stays per sample (0.25, design 4.2) and the task module's field term runs hidden on every layout, as today.
3. Fine-tunes keep base_v2's goal readout and its loss (weight 1.0), as base_v2 was trained.
4. The validity rule (every target demonstrable) applies to every goal-free task, T1 included, through one hook in the generator.

## Global Constraints

- GPU 1 only. GPU 0 runs LIBERO gate 1 (the user's word for that run only).
- Every job runs with `OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0`; the user's dpca jobs are never touched.
- Disk is estimated before the run and the driver stops starting jobs below 100 GB free (842 GB free on 2026-12-10).
- New names only, under `goal_free/` (checkpoints/policies, checkpoints/adapters), `checkpoints/scene/goal_free/`, `results/cursor_goal_free/`. Old results and checkpoints stay untouched (design 8).
- No new arms, users or tuning rules: arms, tune grids, trials (tune 200, test 500), seed 800 and noise 1.0 at every read as `configs/grid.yaml` (design 2).
- Recipes as the old grid's (their train_log args): user modules 100 demonstrations, 500 steps, batch 512, lr 1e-3, sigma 1.0, frozen noise, val 2000; task modules 300 demonstrations, 32 rigid copies, 20000 steps, p_free 0.25, goal dropout 0.25, lambda_field 0.03, the grid's user in the loop (T2 U1, T3 U2, T4 U3, T5 U4); fine-tunes 300 demonstrations, 32 copies, 40000 steps, batch 1024, bf16, eval steps 1000 2500 5000 10000 20000 on 200 trials seed 900, best goal-given step kept.
- Goal-free layouts everywhere: `--goal_free`, palette 6, targets 4 4, reach 0.3 0.55, min target separation 0.25 (`configs/condition_goal_free.yaml`); tasks as `configs/goal_free_tasks.yaml`.
- Time limits: 4.0 s for T1, T2, T3; 6.0 s for T4, T5 (user, 2026-12-10).
- `lerobot.envs` is mypy-strict: full annotations there.
- Lean tests: one behaviour test per feature; tiny trainings only for paths the study runs; the pi0.5 stand-ins of `tests/examples/pi05_mars_cursor/test_training.py` (`Encoder`, `TokenStub`) instead of pi0.5.
- Work on main, uncommitted; pre-commit on the throwaway clone (`scratchpad/precommit_clone.sh`), formatting copied back atomically.

## Review Focus

1. A hidden batch that still carries the colour prompt's tokens (field term, `expert_check`, the hidden half of validation, refits, the sweep) leaks the goal. Expected: every hidden path reads column 1 (generic) only. Pinned by Task 3's sampler test and Task 2's refit-prompt test.
2. Two jobs appending to one scene store at once. Expected: one writer per store at a time (the driver orders writers; Task 7's dry-run test checks the order).
3. Training demonstrations still dropped by `allow_failed` after the validity rule (they would drop by goal). Expected: the trainers print the count; it should be 0, and a non-zero count is reported to the user. Task 1's test pins that drawn layouts are demonstrable to every target.
4. A fine-tune whose layouts differ from its task module's (seed, flags or draw order), so the "matched" baseline trains on other data. Expected: the fine-tune encodes nothing new in the module's store. Pinned by Task 4's test.
5. The sweep encoding fine-tuned policies or modules behind different prompts. Expected: one generic prompt for every policy (`scene_prompt` raises otherwise); Task 8's smoke run exercises every arm.

---

### Task 1: The validity rule (the demonstrator completes a reach to every target)

**Files:**

- Modify: `src/lerobot/envs/cursor.py` (`goal_free_layout` ~l.794, `_sample_goal_free` ~l.826, `sample_layouts` ~l.885)
- Modify: `examples/pi05/mars/cursor/cursor_sa/demos.py`
- Modify (call sites to `draw_layouts`): `run_sweep.py:1115-1116`, `tools/check_base.py:52,81`, `train/train_adapter.py:164,166,564`, `cursor_sa/session.py:95`, `train/train_policy.py:119`
- Test: `tests/examples/pi05_mars_cursor/test_goal_free.py`

**Interfaces:**

- Produces: `sample_layouts(rng, n_trials, n_targets, cfg=TaskConfig(), accept=None)`, where `accept: Callable[[np.ndarray, np.ndarray, np.ndarray], bool] | None` receives (start [2], targets [n, 2], discs [k, 3]) after `_goal_free_valid` and before colours and goals; ValueError when given for a task that is not goal-free.
- Produces: `cursor_sa.demos.every_target_demonstrable(task: TaskConfig) -> Callable[[np.ndarray, np.ndarray, np.ndarray], bool]` and `cursor_sa.demos.draw_layouts(rng, n_trials, n_targets, task) -> Layouts` (the hook on for goal-free tasks).

- [ ] **Step 1: Write the failing tests**

```python
def test_accept_hook_refuses_layouts_without_touching_the_streams():
    task = TaskConfig(goal_free=True, palette=6, min_target_sep=0.25, min_reach=0.3, max_reach=0.55)
    plain = sample_layouts(np.random.default_rng(3), 20, (4, 4), task)
    same = sample_layouts(np.random.default_rng(3), 20, (4, 4), task, accept=lambda s, t, d: True)
    assert np.array_equal(plain.start, same.start) and np.array_equal(plain.goal, same.goal)
    seen = []
    right = sample_layouts(np.random.default_rng(3), 20, (4, 4), task,
                           accept=lambda s, t, d: seen.append(len(t)) or s[0] >= 0.5)
    assert (right.start[:, 0] >= 0.5).all() and set(seen) == {4}
    with pytest.raises(ValueError):
        sample_layouts(np.random.default_rng(3), 2, (4, 4), TaskConfig(), accept=lambda s, t, d: True)


def test_drawn_layouts_are_demonstrable_to_every_target():
    task = arm_task(config.load_arm("condition_goal_free.yaml", {"obstacle": GOAL_FREE_TASKS["T4"]}))
    layouts = draw_layouts(np.random.default_rng(0), 20, (4, 4), task)
    for b in range(len(layouts)):
        each = Layouts.concat([layouts[[b]]] * 4)
        each.goal = np.arange(4)
        _, lengths = make_demos(np.random.default_rng(1), each, task, allow_failed=True)
        assert (lengths > 0).all(), b
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/examples/pi05_mars_cursor/test_goal_free.py -k "accept_hook or demonstrable" -v`
Expected: FAIL (`sample_layouts() got an unexpected keyword argument 'accept'`; `draw_layouts` not importable).

- [ ] **Step 3: Implement the hook in `lerobot.envs.cursor`** (annotated; `accept` threaded from `sample_layouts` through `_sample_goal_free` to `goal_free_layout`, tested next to `_goal_free_valid`).

- [ ] **Step 4: Implement `every_target_demonstrable` and `draw_layouts` in `cursor_sa/demos.py`.** The check builds the layout four times (goal = each target) and runs `make_demos(np.random.default_rng(DEMONSTRABLE_SEED), ..., allow_failed=True)` with its own fixed stream, so the generator's per-trial streams are untouched; True when every length is positive. Then switch the listed call sites to `draw_layouts`.

- [ ] **Step 5: Run the tests and the goal-free suite**

Run: `uv run pytest tests/examples/pi05_mars_cursor/test_goal_free.py tests/envs -q`
Expected: PASS. Then `uv run mypy src/lerobot/envs/cursor.py`: no errors.

---

### Task 2: User modules and refits on a goal-free picture base

**Files:**

- Modify: `examples/pi05/mars/cursor/train/train_adapter.py` (`parse_args`, `policy_scene`)
- Modify: `examples/pi05/mars/cursor/cursor_sa/dataset.py` (`layout_digests`, `SceneDataset.rows_for`)
- Test: `tests/examples/pi05_mars_cursor/test_dataset.py`, `tests/examples/pi05_mars_cursor/test_training.py`

**Interfaces:**

- Produces: `SceneDataset.rows_for(layouts, encoder, prompts: Sequence[str] | None = None) -> np.ndarray` (int64 [B]); with prompts (vlm_prefix only, one per layout) a row is keyed by the layout and its prompt; without, keys are unchanged (existing stores stay valid).
- Produces: train_adapter flags `--goal-free`, `--palette N`, `--min-target-sep D` (read by `layouts_for` through `args`).
- Produces: `policy_scene` encodes a prompted post-fusion policy's scene behind `policy.prompts[-1]` ("go to a target").

- [ ] **Step 1: Write the failing tests**

```python
def test_store_keeps_a_row_per_layout_and_prompt(tmp_path):   # test_dataset.py
    store = SceneDataset(tmp_path, "vlm_prefix", 224, "stub")
    rows_a = store.rows_for(layouts, PromptStub(), prompts=["go to the red target"] * len(layouts))
    rows_b = store.rows_for(layouts, PromptStub(), prompts=["go to a target"] * len(layouts))
    assert store.n_rows == 2 * len(layouts) and not set(rows_a) & set(rows_b)
    store.rows_for(layouts, PromptStub(), prompts=["go to a target"] * len(layouts))
    assert store.encoded == 0


def test_user_module_on_a_picture_base_reads_the_generic_prompt(tmp_path, monkeypatch):   # test_training.py
    # tiny post-fusion picture policy saved under checkpoints/policies (prompts, goal_readout), the Encoder stand-in recording prompts
    train_adapter.main(["--kind", "user", "--model", base, "--name", name, "--n-demos", "2", "--val-demos", "2",
                        "--steps", "1", "--goal-free", "--palette", "6", "--min-target-sep", "0.25",
                        "--reach", "0.3", "0.55", "--policy-scene-store", str(tmp_path / "store")])
    assert Encoder.prompts and set(Encoder.prompts) == {"go to a target"}
    assert meta(name)["args"]["goal_free"] is True
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/examples/pi05_mars_cursor/test_dataset.py tests/examples/pi05_mars_cursor/test_training.py -k "row_per_layout_and_prompt or generic_prompt" -v`
Expected: FAIL (`rows_for() got an unexpected keyword argument 'prompts'`; unrecognized `--goal-free`).

- [ ] **Step 3: Implement** the prompt-keyed rows, the three flags and the generic prompt in `policy_scene` (resident and stored paths alike).

- [ ] **Step 4: Run them to verify they pass, then the two files whole**

Run: `uv run pytest tests/examples/pi05_mars_cursor/test_dataset.py tests/examples/pi05_mars_cursor/test_training.py -q`
Expected: PASS.

---

### Task 3: Task modules on a picture base (both prompts, the goal shown per sample)

**Files:**

- Modify: `examples/pi05/mars/cursor/cursor_sa/demos.py` (`DemoSampler`)
- Modify: `examples/pi05/mars/cursor/train/train_adapter.py` (`expert_splits`, `train_task`, `expert_check`, argument checks)
- Modify: `src/lerobot/policies/steering/modeling_steering.py:377` (relative geometry for vlm_prefix)
- Test: `tests/examples/pi05_mars_cursor/test_training.py`, `tests/policies/steering/test_adapter_modules.py`

**Interfaces:**

- Consumes: `SceneDataset.rows_for(..., prompts=...)` (Task 2), `layout_prompts`, `prompt_texts` (`lerobot.policies.cursor_flow.modeling_cursor_flow`).
- Produces: `prompt_rows(store, layouts, encoder, texts) -> np.ndarray` int64 [B, 2] in `train_adapter.py` (column 0 behind the goal's colour prompt, column 1 behind the generic one).
- Produces: `DemoSampler(store=(SceneDataset, rows [B, 2], source), ...)`: `sample(n, goal_dropout)` shows the goal per sample (uniform >= dropout), gathers column 0 there and column 1 elsewhere, goal flag on the shown samples only; `DemoSampler.hide(obs, i) -> dict` gives the same samples with column 1's tokens and no goal flag (a sampler with one column: `hide_goal(obs)`).
- Produces: with a prompted post-fusion policy, `--kind task` requires `--token-source vlm_prefix` and `--scene-store` (else `p.error`); `policy_scene` is skipped (the policy and the module read one tensor under the key `vlm_prefix`); every hidden path calls `sampler.hide`.

- [ ] **Step 1: Write the failing tests**

```python
def test_two_prompt_rows_show_the_goal_per_sample_and_hide_it_whole():   # test_training.py
    # a stand-in store whose row r holds tokens filled with r; rows[:, 0] = 2 * arange(B), rows[:, 1] = 2 * arange(B) + 1
    obs, _, i, _ = sampler.sample(4096, 0.25, indexed=True)
    shown = obs["goal"].any(1)
    assert abs(shown.float().mean().item() - 0.75) < 0.03
    row = obs["scene"]["vlm_prefix"][:, 0, 0].long()
    assert torch.equal(row, torch.where(shown, 2 * i, 2 * i + 1))
    hidden = sampler.hide(obs, i)
    assert torch.equal(hidden["scene"]["vlm_prefix"][:, 0, 0].long(), 2 * i + 1) and not hidden["goal"].any()


def test_task_module_on_a_picture_base_encodes_both_prompts(tmp_path, monkeypatch):   # test_training.py
    # tiny run: --kind task, T2 goal-free, --n-demos 2 --val-demos 2 --rigid-motions 1 --steps 1, vlm_prefix, relative, a store
    texts = Encoder.prompts_by_layout   # recorded per encoded picture
    assert store.n_rows == 2 * n_layouts and Encoder.calls == store.n_rows   # no separate encoding for the policy
    assert all(set(p) == {colour_prompt(b), "go to a target"} for b, p in texts.items())


def test_relative_geometry_reads_prefix_tokens():   # test_adapter_modules.py
    task = LearnedTaskModule(16, token_source="vlm_prefix", token_geometry="relative", **LearnedTaskModule.spec("vlm_prefix", 224))
    assert task.token_geometry == "relative"
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/examples/pi05_mars_cursor/test_training.py tests/policies/steering/test_adapter_modules.py -k "two_prompt or both_prompts or prefix_tokens" -v`
Expected: FAIL (rows must be [B]; ValueError "relative token_geometry needs token_source vlm_image or cnn").

- [ ] **Step 3: Implement** the two-column sampler, `prompt_rows`, the trainer's wiring and the geometry check (`token_source in ("vlm_image", "vlm_prefix", "cnn")`).

- [ ] **Step 4: Run them to verify they pass, then the steering and cursor suites**

Run: `uv run pytest tests/policies/steering tests/examples/pi05_mars_cursor -q`
Expected: PASS.

---

### Task 4: Fine-tunes from the picture base

**Files:**

- Modify: `examples/pi05/mars/cursor/train/train_policy.py` (argument checks, the data and scene sections, the docstring)
- Test: `tests/examples/pi05_mars_cursor/test_training.py`

**Interfaces:**

- Consumes: `prompt_rows`, `DemoSampler` with rows [B, 2] (Task 3), `draw_layouts` through `layouts_for` (Task 1).
- Produces: `train_policy.py --init <picture policy> --obstacle SPEC --goal_free --palette 6 --min_target_sep 0.25 --targets 4 4 --reach 0.3 0.55 --rigid_motions 32 --scene_store DIR --goal_dropout 0.25 ...`: the base's inputs kept from its config (scene source, width, geometry, prompts, readout; no new head); copies drawn as `expert_splits` draws them (`augment_demos(default_rng([seed, 11]), ..., mirror=True)`, no `--scene_from`); every split encoded behind both prompts into the store; goal dropout per sample; the readout's loss on the shown samples; the scorer shows the goal by the colour prompt. `p.error` when `--scene_store` or the goal-free flags are missing.

- [ ] **Step 1: Write the failing test**

```python
def test_finetune_of_a_picture_base_reuses_its_task_modules_scenes(tmp_path, monkeypatch, capsys):
    # tiny task module (Task 3's run) into store S, then the fine-tune with the same seed and flags into S
    train_policy.main(["--init", base, "--name", ft, "--obstacle", T2, "--n_demos", "2", "--val_demos", "2",
                       "--rigid_motions", "1", "--scene_store", str(S), "--steps", "2", "--goal_dropout", "0.25",
                       "--goal_free", "--palette", "6", "--min_target_sep", "0.25", "--targets", "4", "4",
                       "--reach", "0.3", "0.55"])
    assert "0 newly encoded" in capsys.readouterr().out
    cfg = load_policy(policy_path(ft)).model.config
    assert cfg["scene_source"] == "vlm_prefix" and cfg["prompts"] == base_prompts and cfg["goal_readout"]
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/examples/pi05_mars_cursor/test_training.py -k reuses_its_task_modules_scenes -v`
Expected: FAIL (`--picture trains a base from scratch ... no --init`, or unrecognized `--scene_store`).

- [ ] **Step 3: Implement** the path (a branch beside `--picture` and `--token_source`, sharing their encoding and sampler code).

- [ ] **Step 4: Run it to verify it passes, then the training file**

Run: `uv run pytest tests/examples/pi05_mars_cursor/test_training.py -q`
Expected: PASS.

---

### Task 5: The goal-shown checks for stop 2

**Files:**

- Modify: `examples/pi05/mars/cursor/tools/check_base.py` (`goal_given_hits`, the goal-given parser)
- Test: `tests/examples/pi05_mars_cursor/test_goal_free.py`

**Interfaces:**

- Produces: `check_base.py goal-given --policy P [--obstacle SPEC] [--task-module M] --time-limit S --out DIR` writes `<out>/goal_given_<policy>[_<module>].json` with `{policy, task_module, obstacle, arm, hits, trials, seed}`: the policy alone, or steered by the task module in the forward flow (as the sweep binds `reversal_adapter.task`), the goal shown by the colour prompt. These are the old grid check's `oracle` and `oracle_task`.

- [ ] **Step 1: Write the failing test** `test_goal_given_check_takes_a_task_and_a_module`: tiny picture policy and tiny vlm_prefix task module (Task 3's fixtures), 3 trials of T2 with the stand-in encoder; the JSON has `task_module` and `obstacle` set and `0 <= hits <= 3`.
- [ ] **Step 2: Run it to verify it fails** (`unrecognized arguments: --obstacle`).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run it to verify it passes.** Run: `uv run pytest tests/examples/pi05_mars_cursor/test_goal_free.py -q`. Expected: PASS.

---

### Task 6: The goal-free grid config, and `blocked` in the records

**Files:**

- Create: `examples/pi05/mars/cursor/configs/grid_goal_free.yaml`
- Modify: `examples/pi05/mars/cursor/cursor_sa/session.py` (`run_trials` records)
- Modify: `examples/pi05/mars/cursor/configs/check_base.yaml` (its methods name deleted bases: one FRS method on `goal_free/base_v2`)
- Test: `tests/examples/pi05_mars_cursor/test_grid.py`, `tests/examples/pi05_mars_cursor/test_session.py`

**Interfaces:**

- Produces: `grid_goal_free.yaml` = `grid.yaml`'s methods, tune grids, trials and seed, with `arm: condition_goal_free.yaml`; tasks T1-T5 from `goal_free_tasks.yaml`, `time_limit_s` 4.0 / 4.0 / 4.0 / 6.0 / 6.0; models T1 `goal_free/base_v2`, T2-T5 `goal_free/ft_<kind>_n300_s0` (kinds `disc`, `clutter`, `ring_target`, `ring_start`); users `goal_free/user_<gain025y|gain025x|rot60|curl20>_n100_s0`; task modules `goal_free/task_<kind>_n300_s0_with_<user>`; refits `goal_free/user_<user>_n100_s0_on_ft_<kind>_n300`. The `_n<demos>_s0` pattern keeps `--module-seed` working for seeds 1-4.
- Produces: every trial record has `blocked` (bool, `straight_blocked(layouts)[b]`).

- [ ] **Step 1: Write the failing tests**

```python
def test_goal_free_grid_matches_the_design():   # test_grid.py
    sweep, old = config.load_sweep("grid_goal_free"), config.load_sweep("grid")
    tasks = sweep["grid"]["tasks"]
    assert {t: tasks[t]["time_limit_s"] for t in tasks} == {"T1": 4.0, "T2": 4.0, "T3": 4.0, "T4": 6.0, "T5": 6.0}
    assert {t: tasks[t]["obstacle"] for t in tasks} == GOAL_FREE_TASKS
    assert sweep["tune"] == old["tune"] and sweep["trials"] == old["trials"] and set(sweep["methods"]) == set(old["methods"])
    assert all(name.startswith("goal_free/") for name in model_and_adapter_names(sweep))


def test_records_say_whether_the_straight_line_is_blocked():   # test_session.py
    records = run_trials(arm_T3, layouts, make_agent("expert"), readout, FlowPolicy(), {}, "cpu")
    assert [r["blocked"] for r in records] == straight_blocked(layouts).tolist()
```

- [ ] **Step 2: Run them to verify they fail** (no such sweep; KeyError `blocked`).
- [ ] **Step 3: Write the config and add the record field.**
- [ ] **Step 4: Run them to verify they pass, then the cursor suite.** Run: `uv run pytest tests/examples/pi05_mars_cursor -q`. Expected: PASS.

---

### Task 7: The seed-0 driver

**Files:**

- Create: `examples/pi05/mars/cursor/experiments/goal_free_grid.sh`
- Test: `tests/examples/pi05_mars_cursor/test_goal_free_grid.py`

**Interfaces:**

- Consumes: the commands of Tasks 2-6 with the Global Constraints' recipes.
- Produces: `GPUS=1 JOBS=2 experiments/goal_free_grid.sh seed0` runs, in order, (1) user module U1 (writes `checkpoints/scene/goal_free/users`), then U2-U4; (2) per task, its module (writes `checkpoints/scene/goal_free/<kind>`), then its fine-tune (reads that store); (3) the 16 refits (read the users' store); (4) the Task 5 checks (base alone, base + module, fine-tune alone, per task, 500 trials, seed 820); (5) the sweep in parts of cells, one part at a time, then `--merge` into `grid_s0` under `results/cursor_goal_free`. A job whose output exists (`train_log.json`, `ranking.csv`, the check's JSON) is skipped; no job starts below 100 GB free; thread caps exported; logs in `results/cursor_goal_free/grid/logs/`. `DRY=1` prints the commands instead; `SMOKE=1` shrinks every size (demonstrations 4, steps 2, trials 4) into `results/cursor_goal_free/smoke`.

- [ ] **Step 1: Write the failing test** `test_seed0_dry_run_lists_the_recipe`: run the script with `DRY=1`; the printed commands hold 4 user modules, 4 task modules with the pairs (disc U1, clutter U2, ring_target U3, ring_start U4), 4 fine-tunes, 16 refits, 12 checks, the sweep parts and one merge; every training command has `--seed 0` and the goal-free flags; U1 comes before U2-U4 and every module before its fine-tune; no command names GPU 0.
- [ ] **Step 2: Run it to verify it fails** (no such script).
- [ ] **Step 3: Write the script** (bash, in the style of `examples/pi05/mars/libero/experiments/composition_study.sh`).
- [ ] **Step 4: Run it to verify it passes.** Run: `uv run pytest tests/examples/pi05_mars_cursor/test_goal_free_grid.py -v`. Expected: PASS.

---

### Task 8: Smoke run, the whole suite, then seed 0 on GPU 1

- [ ] **Step 1: Smoke run on GPU 1.** Run: `SMOKE=1 GPUS=1 examples/pi05/mars/cursor/experiments/goal_free_grid.sh seed0`. Expected: every stage ends without error; the merged smoke sweep has all 20 cells and every arm; its records carry `blocked`; each task store holds 2 rows per layout; the trainers report 0 dropped demonstrations.
- [ ] **Step 2: Whole suite and pre-commit.** Run: `uv run pytest tests/examples/pi05_mars_cursor tests/policies/steering tests/envs -q`, then `scratchpad/precommit_clone.sh`. Expected: PASS; formatting fixes copied back atomically.
- [ ] **Step 3: Final review** of the whole change by one fresh reviewer (executing-plans), its Critical and Important findings fixed test-first.
- [ ] **Step 4: Disk estimate and launch.** About 23 GB per task store (about 9,200 training layouts with their copies and 2,000 val, 2 prompts, 1 MB each), 2 GB for the users' store, about 5 GB of sweep and check caches: about 100 GB for seed 0. Then `GPUS=1 setsid nohup experiments/goal_free_grid.sh seed0 > results/cursor_goal_free/grid/logs/seed0_driver.out 2>&1 &`, and check the first steps' rate.
- [ ] **Step 5: Stop 2.** When seed 0 ends, the report (grid table per cell and arm, the checks, the dropped-demonstration counts, T3 split by `blocked`) goes to the user. Seeds 1-4 and the curve wait for their go.

Compute estimate on GPU 1 alone: encoding about 40 min per task (0.106 s per picture and prompt, as base_v2's encoding ran); task modules and fine-tunes about 2-3 h each, two at a time; refits about 5 min each; the sweep several hours. About a day for seed 0.
