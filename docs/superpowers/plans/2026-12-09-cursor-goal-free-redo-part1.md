# Cursor goal-free redo, part 1: the task, the picture-reading base policy, the first check

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the goal-free cursor layouts, one cursor speed, coloured targets, colour prompts and a base policy that reads only the picture, then run the design's first check and stop for the user.

**Architecture:** The layout generator in `lerobot.envs.cursor` gains a goal-free path (every rule over every target, the goal drawn last) and per-trial target colours. `FlowPolicy` gains a picture-only mode (no target tokens) and prompt tokens: pi0.5's word embeddings of "go to the <colour> target" / "go to a target", chosen per row from the goal flag and the colours, so the example's goal plumbing (`goal` flags, `hide_goal`, goal dropout) is unchanged. The speed gain goes; the demonstrator records at the study's speed. Today's base is measured on the new T1 layouts before the speed changes, so the check compares like with like.

**Tech Stack:** Python 3.12, numpy, PyTorch, lerobot (`envs.cursor`, `policies.cursor_flow`, `policies.steering`), pi0.5 (`lerobot/pi05_base`, SigLIP + projector, PaliGemma tokenizer), pytest, mypy (strict for `lerobot.envs`).

**Spec:** `docs/superpowers/specs/2026-12-08-cursor-goal-free-redo-design.md`

**Part 2** (user modules, task modules, fine-tunes, refits, the grid, the curve, the study window and protocols, the archive of the old results) is planned after the user has the first check's numbers (design section 7, stop 1).

## Global Constraints

- Work on `main`, uncommitted: no commit or push unless the user asks. Wherever a task would commit, run `task-done` and ledger it instead.
- GPU jobs on GPU 1 only (`CUDA_VISIBLE_DEVICES=1`); GPU 0 only on the user's word. Estimate disk before every long run; keep more than 100 GB free.
- Run Python through `uv run` from the repo root (tests) or from `examples/pi05/mars/cursor` (scripts); pi0.5 loads offline (`HF_HUB_OFFLINE=1`; `lerobot/pi05_base` and `google/paligemma-3b-pt-224` are in `~/.cache/huggingface/hub`).
- `lerobot.envs` is mypy-strict: `src/lerobot/envs/cursor.py` changes are fully annotated and pass `uv run mypy src/lerobot/envs`.
- Lean tests: one behaviour test per feature, no real training in tests (tiny stubbed trainings only for the shipped trainer path).
- Old checkpoints, results and people sessions are never overwritten. New policies are named `goal_free/<name>` (under `checkpoints/policies/`); new results go to `examples/pi05/mars/results/cursor_goal_free/`.
- Old configs and old layouts must reproduce bit for bit where the goal-free options are off (`goal_free: false`, `palette: 0`): every new field defaults to off, and the old sampling path draws exactly the random numbers it drew before.
- Numbers from the spec, verbatim: 4 targets; target radius 0.05; targets at least 0.25 apart; every target 0.3–0.55 from the start; T2 one disc per target, radius 0.05, along 0.5, offset 0.008–0.015; T3 12 discs, radius 0.035, within 0.45 of the start; T4 one ring per target, ring radius 0.10, disc radius 0.015, gap 0.12, gap_angle 15–30°; T5 one ring round the start, ring radius 0.14, disc radius 0.02, gap 0.16; goal shown in 75% of training samples (dropout 0.25); full-width scene tokens (no PCA); route check with clearance 0.05, then 0.03, then 0.015, the other targets avoided, 12 planner angles; MAX_SPEED 0.6 screens/s.

## Review Focus

1. A goal cue entering through a helper that reads the goal (`Layouts.distractors`, `goal_pos`, `_passable`, `_ring_crowded`) from the goal-free path: the goal must be uniform over targets on every statistic of the layout. Pinned by Task 1's uniformity test.
2. A scene-token cache or store keyed without the colours (`run_sweep.scene_digest`, `dataset.layout_digests`) silently serving tokens of differently coloured pictures. Pinned by Task 2's digest test.
3. Colours lost on the way through `Layouts.__getitem__`, `tile`, `concat`, `move_layouts` (rigid copies): copies would render with the old palette. Pinned in Task 1's colour test.
4. A goal flag on a padding row, or a batch mixing shown and hidden goals, picking the wrong prompt row; and old checkpoints (target tokens, no prompts) changing output when observations now carry `colors`. Pinned by Task 7's tests.
5. Full-width tokens of 22,000 scenes (about 22 GB) held in GPU memory instead of on the host. Not cheaply testable; checked by Task 9's smoke run (`scene_device="cpu"` path taken, peak GPU memory logged).

---

### Task 1: Goal-free layouts and target colours in `lerobot.envs.cursor`

**Files:**

- Modify: `src/lerobot/envs/cursor.py` (`TaskConfig`, `Layouts`, `obstacle_spec`, `obstacle_count`, `sample_layouts`, `move_layouts`; new `goal_free_layout`, `straight_blocked`, `TARGET_COLORS`)
- Test: `tests/examples/pi05_mars_cursor/test_goal_free.py` (new)

**Interfaces:**

- Produces:
  - `TaskConfig.goal_free: bool = False`, `TaskConfig.palette: int = 0`.
  - `TARGET_COLORS: tuple[tuple[str, tuple[int, int, int]], ...]` = `(("red", (220, 40, 40)), ("blue", (40, 90, 220)), ("green", (40, 170, 70)), ("yellow", (235, 200, 20)), ("purple", (150, 60, 190)), ("cyan", (20, 190, 210)))`.
  - `Layouts.colors: np.ndarray | None = None` — `[B, N]` int64 index into `TARGET_COLORS`, -1 on padding rows; the last field (after `scene`), carried by `__getitem__`, `tile`, `concat` (padding -1; all parts or none) and `move_layouts`.
  - `obstacle_spec(spec, where="task.obstacle", goal_free=False)`: under `goal_free` it accepts `disc` (placed on every target's reach), `ring` with `around: target` (every target) or `around: start` (gap angle drawn, see below; a non-zero `gap_angle` refused), and new kind `clutter` `{count: int, radius: float, within: float}`; it refuses `wall`, `around: goal`, `decoy`. Without `goal_free` it refuses `clutter` and `around: target`. `OBSTACLE_KINDS` gains `"clutter"`.
  - `obstacle_count(spec, n_targets: int = 1) -> int`: rows per layout (a per-target spec times `n_targets`).
  - `goal_free_layout(rng, n, cfg, max_tries=20_000, rounds=20) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]`: start `[2]`, targets `[n, 2]`, obstacles `[k, 3]`, mask `[k]`. Takes no goal.
  - `straight_blocked(layouts: Layouts) -> np.ndarray`: `[B]` bool, the start-to-goal segment within a real disc's radius.
  - `GAP_PATIENCE = 200` (T5 angle draws per start), `CLUTTER_SPACING = 0.02` (between clutter disc edges), `CLUTTER_EDGE = 0.02` (clutter centres inside `[0.02, 0.98]^2`).

- [ ] **Step 1: Write the failing tests** in `test_goal_free.py`, with the five task specs as module constants (`T2 = {"kind": "disc", "radius": 0.05, "along": 0.5, "offset": [0.008, 0.015]}`, `T3 = {"kind": "clutter", "count": 12, "radius": 0.035, "within": 0.45}`, `T4 = {"kind": "ring", "around": "target", "ring_radius": 0.10, "radius": 0.015, "gap": 0.12, "gap_angle": [15, 30]}`, `T5 = {"kind": "ring", "around": "start"}`) and `cfg(obstacle) = TaskConfig(goal_free=True, palette=6, min_target_sep=0.25, min_reach=0.3, max_reach=0.55, obstacle=obstacle_spec(obstacle, goal_free=True))`:

```python
def test_the_goal_is_drawn_after_a_layout_that_never_saw_it():
    assert "goal" not in inspect.signature(goal_free_layout).parameters
    for spec in (None, T2):  # the goal is drawn after every layout whatever the obstacles; two specs keep it fast
        lay = sample_layouts(np.random.default_rng(0), 600, 4, cfg(spec))
        d = np.linalg.norm(lay.targets - lay.start[:, None], axis=-1)
        assert ((d >= 0.3) & (d <= 0.55)).all()                      # every target in the band
        for rank in (d.argmin(1), d.argmax(1)):                      # nearest, farthest: no better than chance
            assert abs(np.mean(rank == lay.goal) - 0.25) < 0.05

def test_every_obstacle_task_is_passable_to_every_target_and_blocks_as_designed():
    for spec, always in ((T2, True), (T4, True), (T5, True), (T3, False)):
        lay = sample_layouts(np.random.default_rng(1), 40, 4, cfg(spec))
        blocked = []
        for t in range(4):  # every target as the goal in turn
            lay.goal[:] = t
            blocked.append(straight_blocked(lay))
            for b in range(len(lay)):
                discs, others = lay.real_obstacles(b), np.delete(lay.targets[b], t, 0)
                avoid = np.concatenate([others, np.full((3, 1), 0.05)], 1)
                assert any(plan_route(lay.start[b], lay.targets[b, t], discs, c, avoid=avoid) is not None
                           for c in (0.05, 0.03, 0.015))
        share = np.mean(blocked)
        assert share == 1.0 if always else 0.25 < share < 0.55

def test_goal_free_refuses_what_needs_the_goal_and_colours_follow_the_layout():
    for bad in ({"kind": "ring", "around": "goal"}, {"kind": "wall", "along": 0.5, "gap": 0.16},
                {"kind": "disc", "radius": 0.05, "along": 0.5, "decoy": "any"}):
        with pytest.raises(ValueError):
            obstacle_spec(bad, goal_free=True)
    with pytest.raises(ValueError):
        obstacle_spec(T3)                                            # clutter needs goal_free
    lay = sample_layouts(np.random.default_rng(2), 50, 4, cfg(T2))
    assert all(len(set(row)) == 4 and row.min() >= 0 and row.max() < 6 for row in lay.colors)
    moved = move_layouts(lay, np.full(50, 0.3), np.zeros((50, 2)), np.zeros(50, bool))
    for other in (moved, lay[3:7], lay.tile(2), Layouts.concat([lay, lay[:5]])):
        assert other.colors is not None and other.colors.shape == other.mask.shape
    old = sample_layouts(np.random.default_rng(3), 20, (2, 8), TaskConfig())
    assert old.colors is None                                        # the old path is untouched
```

Also a pin of the old path: today's `sample_layouts(np.random.default_rng(3), 20, (2, 8), TaskConfig())` arrays saved before the change (in the test as a sha256 of `start`, `targets`, `goal` bytes, computed with the unmodified code in Step 2) and asserted equal after.

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/examples/pi05_mars_cursor/test_goal_free.py -q`
Expected: FAIL (`goal_free_layout` / `TaskConfig(goal_free=...)` unknown), except the old-path pin, whose hash is recorded now from the unmodified code.

- [ ] **Step 3: Implement** in `cursor.py`:
  - `goal_free_layout`: per round, draw `n` targets uniformly in `[margin, 1 - margin]^2`, pairwise ≥ `min_target_sep` (as `_layout` does); then up to `max_tries` starts uniformly in the same square, accepted when every target is within `[min_reach, max_reach]` and ≥ `2 * target_radius`; for an accepted start, place the obstacles and keep the layout if it is valid, else try the next start; redraw the targets after `max_tries` starts or, for rings, after `RING_PATIENCE` refusals. Raise `ValueError` naming the spec after `rounds`.
  - Placement: `disc` — `place_obstacles(rng, start, target, spec)` for every target in index order; `ring` `around: target` — the same with the ring placed about that target (`place_obstacles`'s `around: goal` geometry, `goal` = that target); `ring` `around: start` — draw a uniform angle, place the ring with its gap facing it, redraw the angle up to `GAP_PATIENCE` times while any target's start-to-target segment misses every ring disc (`segment_distance` ≥ disc radius); `clutter` — up to 20,000 uniform draws in the disc of radius `within` about the start (radius `within * sqrt(u)`), each centre inside `[CLUTTER_EDGE, 1 - CLUTTER_EDGE]^2`, clear of every target (`radius + target_radius + TARGET_CLEARANCE`), of the start (`radius + START_CLEARANCE`) and of the discs already placed (`2 * radius + CLUTTER_SPACING`), until `count` are placed (else refuse the start).
  - Validity (all four kinds): every disc clear of every target by `radius + target_radius + TARGET_CLEARANCE` and of the start by `radius + START_CLEARANCE`; and for every target `t`, `plan_route(start, targets[t], discs, c, avoid=<the other targets as discs of target_radius>)` is not None for some `c` in `(0.05, 0.03, 0.015)` (12 angles, the default). No helper that reads a goal is called.
  - `sample_layouts`: when `cfg.goal_free`, draw every trial's layout with `goal_free_layout`, then, if `cfg.palette`, every trial's colours (`rng.permutation(cfg.palette)[:count]`), then all goals (`rng.integers(0, counts)`) last. `palette` must be ≥ the trial's target count. The old path is unchanged.
  - `move_layouts` copies `colors`; `Layouts.__getitem__`, `tile`, `concat` carry it.

- [ ] **Step 4: Run the tests and mypy**

Run: `uv run pytest tests/examples/pi05_mars_cursor/test_goal_free.py tests/examples/pi05_mars_cursor/test_obstacles.py -q && uv run mypy src/lerobot/envs`
Expected: PASS; mypy shows only the two errors it showed before (`vlabench.py`, `robotwin.py`).

- [ ] **Step 5: Checkpoint** — `task-done` with `uv run pytest tests/examples/pi05_mars_cursor tests/envs -q`.

### Task 2: The goal-free task in the arm files, and digests that see the colours

**Files:**

- Modify: `examples/pi05/mars/cursor/cursor_sa/config.py` (`ARM_KEYS`, `LAYOUT_KEYS`, `validate_arm`), `examples/pi05/mars/cursor/cursor_sa/session.py` (`arm_task`), `examples/pi05/mars/cursor/configs/base.yaml`, `examples/pi05/mars/cursor/run_sweep.py` (`scene_digest`), `examples/pi05/mars/cursor/cursor_sa/dataset.py` (`layout_digests`)
- Create: `examples/pi05/mars/cursor/configs/condition_goal_free.yaml`
- Test: `tests/examples/pi05_mars_cursor/test_goal_free.py`

**Interfaces:**

- Consumes: Task 1's `TaskConfig.goal_free`, `TaskConfig.palette`, `Layouts.colors`, `obstacle_spec(..., goal_free=)`.
- Produces: arm keys `task.goal_free` (bool) and `task.palette` (int, 0 to `len(TARGET_COLORS)`, ≥ the arm's max targets when > 0); `base.yaml` gains `goal_free: false` and `palette: 0` under `task`; `arm_task(arm)` passes both; `validate_arm` calls `obstacle_spec(..., goal_free=params["goal_free"])`; `condition_goal_free.yaml` extends `condition_grid.yaml` with `task: {goal_free: true, palette: 6, targets: [4, 4], min_target_sep: 0.25, reach: [0.3, 0.55]}`. `scene_digest` and `layout_digests` hash `colors` too when it is not None (so every existing digest is unchanged).

- [ ] **Step 1: Write the failing test**

```python
def test_a_goal_free_arm_draws_coloured_layouts_and_its_tokens_are_keyed_by_colour():
    arm = config.load_arm("condition_goal_free.yaml")
    task = arm_task(arm)
    assert task.goal_free and task.palette == 6 and task.min_target_sep == 0.25
    lay = sample_layouts(np.random.default_rng(0), 4, tuple(arm["targets"]), task)
    recoloured = lay[:]
    recoloured.colors = lay.colors[:, ::-1].copy()
    assert scene_digest(lay, "vlm_image", 224) != scene_digest(recoloured, "vlm_image", 224)
    assert layout_digests(lay, 224) != layout_digests(recoloured, 224)
    plain = sample_layouts(np.random.default_rng(0), 4, (4, 4), TaskConfig())
    assert scene_digest(plain, "vlm_image", 224) == <the digest the unmodified code gives, recorded in Step 2>
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/examples/pi05_mars_cursor/test_goal_free.py -q -k arm`
Expected: FAIL (`condition_goal_free.yaml` missing / unknown key `goal_free`); the plain digest is recorded from the unmodified code first.

- [ ] **Step 3: Implement** the keys, validation, `arm_task`, both digests, `base.yaml` and `condition_goal_free.yaml` as in Interfaces.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/examples/pi05_mars_cursor/test_goal_free.py tests/examples/pi05_mars_cursor/test_sweep.py tests/examples/pi05_mars_cursor/test_dataset.py -q`
Expected: PASS.

- [ ] **Step 5: Checkpoint** — `task-done` with `uv run pytest tests/examples/pi05_mars_cursor -q`.

### Task 3: Today's base on the new T1 layouts (the check's reference, before the speed changes)

**Files:**

- Create: `examples/pi05/mars/cursor/tools/check_base.py`, `examples/pi05/mars/cursor/configs/check_base.yaml`
- Output: `examples/pi05/mars/results/cursor_goal_free/check_base/reference/`

**Interfaces:**

- Consumes: Task 2's `condition_goal_free.yaml`; `train_policy.goal_given_scorer`'s way of scoring (`run_trials` with the `expert_chunk` agent, readout off).
- Produces:
  - `tools/check_base.py goal-given --policy NAME --arm condition_goal_free.yaml --trials 500 --seed 820 --out DIR` → `DIR/goal_given_<policy>.json` `{"policy", "hits", "trials", "seed"}` (hits alone with the goal shown; scene tokens attached at full width when the policy reads a scene).
  - `tools/check_base.py times --arm condition_goal_free.yaml --tasks <yaml> --trials 500 --seed 821 --out DIR` → `DIR/times.json`: per task the expert's completion time percentiles (50, 95, 99) alone (teleop, readout off) and the proposed limit `ceil(1.5 * p99 / 0.5) * 0.5` s _(the spec's "my call" rule for the proposal; the user decides at stop 1)_. Used in Task 10.
  - `configs/check_base.yaml`: a sweep (`agent: expert`, `arm: condition_goal_free.yaml`), methods `teleop` and `frs` (model `flow_goaldrop`, tuned on `pinned_steps: [2, 4, 8, 16]`), grid users U1–U4 as `configs/grid.yaml` (corruptions only), task `T1: {obstacle: null, adapter: null, time_limit_s: 5.0}`, noises `[1.0]`, trials `{tune: 200, test: 500}`, seed 820.

- [ ] **Step 1: Write the failing test** (one, for the tool): `test_check_base_scores_a_policy_alone_with_the_goal_shown` — on 8 layouts of `condition_goal_free.yaml` with a tiny untrained `FlowPolicy` saved to a tmp checkpoint folder, `goal-given` writes a JSON whose `trials == 8` and `0 <= hits <= 1`.
- [ ] **Step 2: Run it to verify it fails.** Expected: FAIL (no `tools/check_base.py`).
- [ ] **Step 3: Implement** `tools/check_base.py` and `configs/check_base.yaml`.
- [ ] **Step 4: Run the test.** Expected: PASS.
- [ ] **Step 5: Run the reference on GPU 1** (from `examples/pi05/mars/cursor`):

```bash
CUDA_VISIBLE_DEVICES=1 uv run python tools/check_base.py goal-given --policy flow_goaldrop --arm condition_goal_free.yaml --out ../results/cursor_goal_free/check_base/reference
CUDA_VISIBLE_DEVICES=1 uv run python run_sweep.py --sweep check_base --out ../results/cursor_goal_free/check_base/reference/sweep
```

Expected: both finish; `goal_given_flow_goaldrop.json` and the sweep's `test.json` with teleop and FRS per user. Write the numbers into the ledger (they are the first check's reference and cannot be rerun after Task 4).

- [ ] **Step 6: Checkpoint** — `task-done` with `uv run pytest tests/examples/pi05_mars_cursor -q`.

### Task 4: One speed

**Files:**

- Modify: `examples/pi05/mars/cursor/cursor_sa/steering.py` (`MAX_SPEED`, `GAIN_MODES` removed, `SharedController`, `steps_of`), `cursor_sa/agents.py` (`ExpertChunkAgent.step`), `cursor_sa/session.py` (`run_trials`), `cursor_sa/config.py` (keys and validation), `cursor_sa/records.py`, `cursor_sa/demos.py` (`DemoConfig`), `train/train_adapter.py` (`planned_steps`, `teacher_demos`' pacing assertion), configs `base.yaml`, `condition_grid.yaml`, `condition_study.yaml`, `study_T*_U*.yaml`, `check_base.yaml`; tests that pass `speed_gain` or `gain_mode`
- Test: `tests/examples/pi05_mars_cursor/test_goal_free.py`

**Interfaces:**

- Produces: `MAX_SPEED = 0.6` (screens/s at full deflection); `SharedController(policy, layouts, mode, tau=5, n_reverse_steps=None, steps=10, execute=8, dt=0.02, max_speed=MAX_SPEED, adapter=None, device="cpu", ic_gain=1.0, lam=1, pinned_steps=None, scene_fn=None)` — no `speed_gain`, no `gain_mode`; one control step plays one planned step (`cycle == execute`, `steps_of(t) == [(t, 1.0)]` for `t < execute`); arm keys `control.speed_gain` and `control.gain_mode` removed (an arm still giving them is an unknown-key error); `DemoConfig(fitts_a=0.6, fitts_b=0.4, corr_a=0.3, corr_b=0.2)` (every duration doubled: the study's speed, half the old demonstrations'); `planned_steps(path) = np.diff(path, axis=0)`.

- [ ] **Step 1: Write the failing test**

```python
def test_demonstrations_peak_near_full_deflection_and_a_full_push_moves_max_speed():
    task = arm_task(config.load_arm("condition_goal_free.yaml"))
    lay = sample_layouts(np.random.default_rng(0), 500, 4, task)
    _, actions, lengths = make_demos(np.random.default_rng(1), lay, task)
    peak = np.array([np.linalg.norm(a[:n], axis=-1).max() / task.dt for a, n in zip(actions, lengths)])
    assert 0.65 * MAX_SPEED < np.median(peak) < 1.0 * MAX_SPEED
    ctl = SharedController(FlowPolicy(), lay[:1], "teleop")
    assert np.allclose(np.linalg.norm(ctl.act(np.array([[1.0, 0.0]]))), MAX_SPEED * ctl.dt)
```

(adapt the `act` call to `SharedController`'s actual command interface; the assertion is a full push's step length).

- [ ] **Step 2: Run it to verify it fails.** Expected: FAIL (median peak about 2 × MAX_SPEED with today's demos and 1.2).
- [ ] **Step 3: Implement** as in Interfaces. The two equivalence suites (`test_steering_equivalence.py`, `test_ranks_equivalence.py`) keep passing: their frozen references (`_reference_*.py`) keep their own gain code; where a test passes `speed_gain=1.0`/`gain_mode` to the example's controller, drop the argument; a test that exercises a gain below 1 is removed with it. Ledger every such test change as a ruling.
- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/examples/pi05_mars_cursor tests/policies/steering -q`
Expected: PASS.

- [ ] **Step 5: Checkpoint** — `task-done` with `uv run pytest tests/examples/pi05_mars_cursor tests/policies/steering -q`.

### Task 5: Coloured targets in the picture

**Files:**

- Modify: `src/lerobot/envs/cursor.py` (`_draw_window`)
- Test: `tests/examples/pi05_mars_cursor/test_goal_free.py`

**Interfaces:**

- Consumes: Task 1's `Layouts.colors`, `TARGET_COLORS`.
- Produces: with `layouts.colors` set, a target is filled with its colour's RGB and outlined in that RGB × 0.6; without, the old palette (`target_fill`, `target_edge`) as today. Obstacles, background and cursor mark unchanged.

- [ ] **Step 1: Write the failing test** `test_coloured_targets_render_in_their_colours`: a 2-target layout with colours `[0, 1]` rendered by `render_layouts` at 224 px; the pixel at each target's centre equals `TARGET_COLORS[c][1]` within 3 per channel; the same layout with `colors=None` renders byte-identical to the unmodified code (hash recorded in Step 2).
- [ ] **Step 2: Run it to verify it fails.** Expected: FAIL (centre pixel is `target_fill`).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests.** `uv run pytest tests/examples/pi05_mars_cursor/test_goal_free.py tests/examples/pi05_mars_cursor/test_scene.py -q` → PASS.
- [ ] **Step 5: Checkpoint** — `task-done` with `uv run pytest tests/examples/pi05_mars_cursor -q`.

### Task 6: The colour prompts as pi0.5's word embeddings

**Files:**

- Modify: `src/lerobot/policies/steering/processor_steering.py` (`SceneEncoder.word_embeddings`), `src/lerobot/policies/cursor_flow/modeling_cursor_flow.py` (`PROMPT_GOAL`, `PROMPT_FREE`, `prompt_texts`)
- Test: `tests/policies/cursor_flow/test_cursor_flow.py`

**Interfaces:**

- Produces:
  - `PROMPT_GOAL = "go to the {color} target"`, `PROMPT_FREE = "go to a target"`; `prompt_texts(names: Sequence[str]) -> list[str]` = one `PROMPT_GOAL` per name, in order, then `PROMPT_FREE` last.
  - `SceneEncoder.word_embeddings(texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray]`: float16 `[P, L, 2048]` and bool `[P, L]`; each text tokenized as `_load` tokenizes the encoder's prompt (`f"Task: {text};\nAction: "`, pi0.5's tokenizer, padded right to the longest text's length L, no truncation), embedded by `policy.model.paligemma_with_expert.embed_language_tokens` (exactly what `embed_prefix` hands the language model; no scaling added), the mask true on real tokens.

- [ ] **Step 1: Write the failing test** `test_word_embeddings_are_the_language_models_input_rows`: with `SceneEncoder._load` monkeypatched to return a stub whose `embed_language_tokens` is a small `nn.Embedding` and whose tokenizer (`AutoTokenizer.from_pretrained` monkeypatched) splits on spaces into ids, `word_embeddings(prompt_texts(["red", "blue"]))` returns 3 rows, the mask's row sums equal each text's token count, and row 0's first masked-in vectors equal the stub embedding of its ids; `prompt_texts(["red"]) == ["go to the red target", "go to a target"]`.
- [ ] **Step 2: Run it to verify it fails.** Expected: FAIL (no `word_embeddings`).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the test.** `uv run pytest tests/policies/cursor_flow -q` → PASS.
- [ ] **Step 5: Real-encoder check on GPU 1** (not a test): `word_embeddings(prompt_texts([name for name, _ in TARGET_COLORS]))` with `lerobot/pi05_base` gives 7 rows, finite values, and the "red" and "blue" rows differ only at the colour word's positions. Ledger the shapes.
- [ ] **Step 6: Checkpoint** — `task-done` with `uv run pytest tests/policies/cursor_flow tests/policies/steering -q`.

### Task 7: The picture-only policy with prompt tokens

**Files:**

- Modify: `src/lerobot/policies/cursor_flow/modeling_cursor_flow.py` (`FlowPolicy`, `CursorFlowPolicy`), `src/lerobot/policies/cursor_flow/configuration_cursor_flow.py` (`CursorFlowConfig`)
- Test: `tests/policies/cursor_flow/test_cursor_flow.py`

**Interfaces:**

- Consumes: Task 6's `prompt_texts`, the embeddings' shapes.
- Produces:
  - `FlowPolicy(..., target_tokens=True, prompt_tokens=0, prompt_dim=2048, prompts=None)`. `target_tokens=False` builds no `target_in` and adds no target tokens (needs a `scene_source`). `prompt_tokens=L > 0` (needs `prompts`, a list of P ≥ 2 texts, the last the generic one) builds, after every existing module, `prompt_in = nn.Linear(prompt_dim, d)`, `prompt_pos` `[L, d]`, `prompt_emb` `[d]`, and persistent buffers `prompt_embed` float16 `[P, L, prompt_dim]` and `prompt_mask` bool `[P, L]` (zeros until `set_prompts(embed, mask)`). The config gains these keys only when they differ from the defaults (old configs save as before).
  - `FlowPolicy.prompt_rows(obs) -> torch.LongTensor` `[B]`: where `obs["goal"][b]` has a true entry, `obs["colors"][b, that index]`; elsewhere `P - 1`. Raises `ValueError` when a policy with prompts gets no `obs["colors"]`, or a flagged row's colour is -1.
  - `context_tokens` order: cursor, targets (if `target_tokens`), obstacles (if `obstacle_tokens`), scene (if `scene_source`), prompt (if `prompt_tokens`): `prompt_in(prompt_embed[rows].float()) + prompt_pos + prompt_emb`, keys `prompt_mask[rows]`.
  - `CursorFlowConfig` fields `target_tokens: bool = True`, `prompt_tokens: int = 0`, `prompt_dim: int = 2048`, `prompts: list[str] | None = None`; `__post_init__` checks the two requirements above; `CursorFlowPolicy.__init__` and `wrapping` pass them.

- [ ] **Step 1: Write the failing tests**

```python
def test_a_picture_only_policy_reads_the_prompt_not_the_targets():
    torch.manual_seed(0)
    model = FlowPolicy(target_tokens=False, scene_source="vlm_image", scene_dim=8, scene_tokens=4, image_size=32,
                       scene_geometry="relative", prompt_tokens=3, prompt_dim=6, prompts=["a", "b", "free"]).eval()
    model.set_prompts(torch.randn(3, 3, 6).half(), torch.ones(3, 3, dtype=torch.bool))
    obs = <B=4 observation: pos, hist, targets [4, 4, 2], mask, colors [[0, 1, 0, 1], ...], goal flags on target 1 in
           rows 0-1 and none in rows 2-3, scene {"vlm_image": randn(4, 4, 8)}>
    assert model.prompt_rows(obs).tolist() == [<colour of target 1 in rows 0, 1>, ..., 2, 2]
    x, t = torch.randn(4, 16, 2), torch.rand(4)
    v = model(obs, x, t)
    moved = {**obs, "targets": torch.rand_like(obs["targets"])}
    assert torch.allclose(model(moved, x, t), v)                      # target positions are not read
    recoloured = {**obs, "colors": obs["colors"].flip(-1)}
    out = model(recoloured, x, t)
    assert torch.allclose(out[2:], v[2:]) and not torch.allclose(out[:2], v[:2])   # hidden rows ignore colours

def test_prompts_survive_save_and_load_and_old_policies_ignore_colours(tmp_path):
    <a CursorFlowPolicy with prompts saved by save_pretrained and loaded by from_pretrained: config keys and
     prompt_embed / prompt_mask equal>
    <today's default FlowPolicy: identical output with and without obs["colors"]; its saved config has none of the new
     keys>
```

- [ ] **Step 2: Run them to verify they fail.** `uv run pytest tests/policies/cursor_flow -q` → FAIL (unknown `target_tokens`).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests.** `uv run pytest tests/policies/cursor_flow tests/examples/pi05_mars_cursor/test_cursor_flow.py tests/examples/pi05_mars_cursor/test_checkpoint_formats.py -q` → PASS.
- [ ] **Step 5: Checkpoint** — `task-done` with `uv run pytest tests/policies/cursor_flow tests/policies/steering tests/examples/pi05_mars_cursor -q`.

### Task 8: Observations carry the colours

**Files:**

- Modify: `examples/pi05/mars/cursor/cursor_sa/steering.py` (`static_arrays`, `observation`), `cursor_sa/demos.py` (`DemoSampler`)
- Test: `tests/examples/pi05_mars_cursor/test_goal_free.py`

**Interfaces:**

- Consumes: `Layouts.colors`, `FlowPolicy.prompt_rows`.
- Produces: `static_arrays` adds `colors` (int64 tensor) when `layouts.colors` is not None; `observation` puts it in `obs["colors"]`; `DemoSampler` keeps `self.colors` and adds `obs["colors"]` to every sample (when the layouts have colours). `hide_goal` and goal dropout are unchanged: a hidden goal makes the prompt generic through `prompt_rows`.

- [ ] **Step 1: Write the failing test** `test_shown_samples_name_the_goals_colour_and_hidden_ones_the_generic_prompt`: a `DemoSampler` over 20 goal-free coloured demonstrations, `sample(512, goal_dropout=0.25)`; with a picture-only `FlowPolicy` (prompts for 6 colours + generic), `prompt_rows(obs)` equals the goal's colour exactly on the rows whose goal flag is set and 6 elsewhere, and the share of generic rows is 0.25 ± 0.06; `observation(lay, ...)` with `goal_given=True` and `hide_goal` of it give the goal's colour row and row 6.
- [ ] **Step 2: Run it to verify it fails.** Expected: FAIL (`obs` has no `colors`).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests.** `uv run pytest tests/examples/pi05_mars_cursor -q` → PASS.
- [ ] **Step 5: Checkpoint** — `task-done` with `uv run pytest tests/examples/pi05_mars_cursor -q`.

### Task 9: Training the picture-only base

**Files:**

- Modify: `examples/pi05/mars/cursor/train/train_policy.py`, `examples/pi05/mars/cursor/train/train_adapter.py` (`layouts_for`, `budget_demos`: pass `goal_free`, `palette`, `min_target_sep` from `args` with today's values as defaults, so both trainers draw the same layouts)
- Test: `tests/examples/pi05_mars_cursor/test_training.py`

**Interfaces:**

- Consumes: Tasks 1–8.
- Produces: `train_policy.py` options `--goal_free` (flag), `--palette N` (default 0), `--min_target_sep` (default 0.12), `--picture` (flag; needs `--goal_free` and `--palette`, refuses `--token_source`, `--scene_from`, `--obstacle`, `--init`): the policy is `FlowPolicy(target_tokens=False, scene_source="vlm_image", scene_rank=None, scene_geometry="relative", scene_scale=0.2, prompt_tokens=L, prompts=prompt_texts(<the first --palette colour names>))` with `set_prompts(*SceneEncoder(args.vlm).word_embeddings(...))`; every split's layouts get full-width `vlm_image` tokens (`render_scene_array`, no reduction, no rigid copies), held on the host when larger than `RESIDENT_SCENE_BYTES` (`DemoSampler(..., scene_device="cpu")`); `goal_given_scorer`'s `attach` does the same for its layouts. The saved checkpoint loads with `load_policy` and carries the prompts. Training log records `picture`, `palette`, `goal_free`, `min_target_sep`.

- [ ] **Step 1: Write the failing test** `test_a_picture_only_base_trains_on_coloured_goal_free_layouts_and_reloads(tmp_path, monkeypatch)`: `train_policy.main([...])` with `--picture --goal_free --palette 6 --targets 4 4 --reach 0.3 0.55 --min_target_sep 0.25 --n_demos 16 --val_demos 8 --steps 3 --batch 8`, the encoder replaced by the tests' `TokenStub` (and `word_embeddings` by a stub giving `[7, 5, 2048]`); the saved policy reloads with `target_tokens` false, 7 prompt rows, and samples a finite chunk on one goal-free observation. Plus a `test_the_parser_refuses_what_makes_no_sense` case: `--picture` with `--scene_from` exits with an error.
- [ ] **Step 2: Run it to verify it fails.** Expected: FAIL (unknown `--picture`).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests.** `uv run pytest tests/examples/pi05_mars_cursor/test_training.py -q` → PASS.
- [ ] **Step 5: Smoke run on GPU 1 with the real encoder** (from `examples/pi05/mars/cursor`):

```bash
df -h / | tail -1
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 uv run python train/train_policy.py --name goal_free/smoke --picture --goal_free \
  --palette 6 --targets 4 4 --reach 0.3 0.55 --min_target_sep 0.25 --goal_dropout 0.25 --n_demos 500 --val_demos 100 \
  --steps 300 --log_every 100 --bf16
```

Expected: the scenes encode at full width, the log shows the training and validation losses falling between steps 100 and 300, and peak GPU memory stays under 20 GB. Then delete `checkpoints/policies/goal_free/smoke`.

- [ ] **Step 6: Checkpoint** — `task-done` with `uv run pytest tests/examples/pi05_mars_cursor tests/policies/cursor_flow -q`.

### Task 10: The first check, then stop for the user

**Files:**

- Modify: `examples/pi05/mars/cursor/configs/check_base.yaml` (the new bases' FRS methods)
- Create: `examples/pi05/mars/cursor/configs/goal_free_tasks.yaml` (the five tasks of spec 3.3 as `{T1: null, T2: <spec>, ...}`, for `check_base.py times`), `examples/pi05/mars/results/cursor_goal_free/check_base/report.md`

**Interfaces:**

- Consumes: Task 3's reference numbers and tool, Task 9's trainer.

- [ ] **Step 1: Estimate the run**: disk (two runs of 22,000 full-width scenes, about 22 GB each, on the host; checkpoints small) and host memory (about 45 GB for both); write the estimate in the ledger. Both runs share GPU 1.
- [ ] **Step 2: Train the two bases on GPU 1, detached** (from `examples/pi05/mars/cursor`; logs beside each checkpoint):

```bash
COMMON="--picture --goal_free --palette 6 --targets 4 4 --reach 0.3 0.55 --min_target_sep 0.25 --n_demos 20000 --val_demos 2000 --steps 40000 --bf16"
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 nohup uv run python train/train_policy.py --name goal_free/base_picture --goal_dropout 0.25 $COMMON > ../checkpoints/policies/goal_free/base_picture.out 2>&1 &
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 nohup uv run python train/train_policy.py --name goal_free/base_picture_never --goal_dropout 1.0 $COMMON > ../checkpoints/policies/goal_free/base_picture_never.out 2>&1 &
```

Expected: both finish (a few hours); final validation losses in the ledger.

- [ ] **Step 3: Measure** (GPU 1):

```bash
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 uv run python tools/check_base.py goal-given --policy goal_free/base_picture --arm condition_goal_free.yaml --out ../results/cursor_goal_free/check_base/new
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 uv run python run_sweep.py --sweep check_base --out ../results/cursor_goal_free/check_base/new/sweep
CUDA_VISIBLE_DEVICES=1 uv run python tools/check_base.py times --arm condition_goal_free.yaml --tasks configs/goal_free_tasks.yaml --out ../results/cursor_goal_free/check_base/new
```

with `check_base.yaml`'s methods now `teleop`, `frs_picture` (model `goal_free/base_picture`) and `frs_never` (model `goal_free/base_picture_never`), each FRS tuned on `pinned_steps: [2, 4, 8, 16]`.

- [ ] **Step 4: Write `report.md`**: a table per measure (goal shown alone: today's base vs the picture-only base; goal hidden, FRS per user U1–U4 and their mean: today's base, the picture-only base, the never-shown control, teleop beside them), the difference to today's base with the spec's rule ("clearly short" = more than 5 points below on either measure), and the proposed time limits per task with the expert's percentiles and the old limits (5 s T1, 8 s T2–T5) for comparison. State the noise and corruption of every number (noise 1.0 at every read; corruption per user).
- [ ] **Step 5: STOP.** Send the user the report (stop 1 of the design). Nothing else is built on the base before their go; part 2 is planned with these numbers.
