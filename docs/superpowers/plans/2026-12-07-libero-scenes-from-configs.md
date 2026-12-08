# LIBERO scenes, studies and demonstrations from configs: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A LIBERO scene (task, obstacles, their bodies, sizes and places, what counts as a touch) is a spec in the experiment config; one rollout loop, one runner, one demonstration module and one report serve every scene; trainers sit in `train/`; shared parts live in lerobot; the approved idle code is gone.

**Architecture:** The scene moves into lerobot's LIBERO env (`lerobot.envs.libero_scene` plus three hooks in `LiberoEnv`), so `Session.rollout` is the only step loop and `experiment.py` the only runner. Obstacles are fixed (mocap) bodies added through robosuite's XML hook, so LIBERO's recorded initial states stay valid. The obstacle study becomes a study file, a trial-list file and a driver of `--set` lines.

**Tech Stack:** Python 3.12+, PyTorch, robosuite 1.4 / MuJoCo 3.8 / LIBERO, gymnasium vector envs, YAML configs, pytest, ruff, mypy (strict for `lerobot.envs`).

**Spec:** `docs/superpowers/specs/2026-12-07-libero-scenes-from-configs-design.md` (approved 2026-12-07; its "Decisions" section is binding).

## Global Constraints

- No commit and no push: the work stays uncommitted on `main` (the author's standing rule). Every "done" below means tests pass in the working tree.
- Every GPU job runs on GPU 1 (`CUDA_VISIBLE_DEVICES=1 MUJOCO_EGL_DEVICE_ID=1`) through `examples/pi05/mars/libero/run.sh`; GPU 0 drives the desktop.
- Reference outputs are recorded with today's code before a file they exercise is changed (Task 0). If a rollout cannot be made identical, stop and report before removing anything.
- `lerobot.envs` is under strict mypy; `src/lerobot/envs/libero.py` is upstream's file and its diff stays small (the logic goes in `libero_scene.py`).
- A config without the new keys behaves exactly as today.
- The cursor example's pinned tests keep passing bit for bit.
- FC's gain is 1.5 in the obstacle study's driver (was 3.0); the `ft_fc` equality check runs at 3.0, the value its reference was recorded at.
- Kept on the author's word: the keypad (`quantize`), the human path (`interactive.py`, `live_view.py`, readers, mode `teleop`), `camera_stage: pre`.
- Tests are lean: one behaviour test per feature, no training in them.
- LIBERO imports in `libero_scene.py` are lazy (inside functions): the module must import without the `libero` extra.
- Scratch folder (references, check scripts): `/tmp/claude-1000/-home-user-Projects-lerobot/cbdd93a3-cda8-47ad-9816-b128a150bc1c/scratchpad/ref2/`; the 2026-12-07 stand-ins stay in `.../scratchpad/ref/old/`.

## Review Focus

1. An obstacle that names both `shape` and `object`, neither, or more than one place (`at`, `between`, `region`): `scene_spec` raises `ValueError` naming the obstacle and the keys. Test in Task 1.
2. An `assignment` that is not a permutation of the obstacle list: `LiberoScene.reset` raises `ValueError`. Test in Task 1.
3. A fixed place (`at`) that fails a clearance rule or touches something at reset: an error naming the obstacle, never a silent placement. Test in Task 1 (the pure placement function with a `free` callback that says no).
4. A trial-list file that is shorter than `experiment.n_trials`, or holds a trial whose `task_id` is not in `scene.task_ids`: refused when the config loads (so `--dry-run` shows it), not mid-run. Test in Task 3.
5. `scene.environment` naming a task whose scene lacks an object of the drawn task's goal: an error at reset naming the object and both tasks. Checked in Task 2's simulator smoke (LIBERO-Goal task 1's environment asked for a `libero_object` style goal cannot be built in one suite, so the check asks for a goal after renaming one argument).

---

### Task 0: Reference recordings (scratch only, nothing in the repository changes)

**Files:** Create `<scratch>/ref2/record_old.py` and `<scratch>/ref2/old/`.

- [ ] **Step 1:** Dump today's resolved settings: for each of `study_obstacles.yaml`, `study_obstacles_rotation.yaml`, `_lowdof.yaml`, `_lag.yaml`, write `load_experiment_settings(...)` as JSON (dataclasses to dicts, arrays to lists) to `old/settings_<name>.json`. Dump `obstacle_study.cases(50)` (key, reset, holder_route, layout_seed, spec) to `old/cases.json` and check it equals `ref/old/cases.json` field for field.
- [ ] **Step 2:** With today's `obstacle_study.run_trial` and the stand-ins of `ref/old` (`task.pt`, `expert.pt`, `libero_sim/rotation/d2/user.pt`), record with per-step actions: the eleven cases of the spec (trials `0-1-1`, `0-1-8`, `0-2-1` for `mars_t`; `0-1-1` for `frs`, `ft_frs`, `ft_fc` at gain 3.0; `0-1-8` for `mars_t_told`, `ft_told`; `0-1-1` under the rotation user for `mars_t`, `mars_u`, `mars`), plus `mars_t` on `0-1-1` under `lowdof` and `lag` (the loop's clock differs there). Each as `old/<arm>[-<user>]-<key>.json` holding `actions`, `success`, `violation`, `first_contact`, `steps`, `picked`, `max_lift_m`, `bowl_final_on`, `center`, `initial_state_hash`, `image_hash`, `steering`. Expected: the eleven agree with `ref/old/*.json` on `actions` and hashes (the 12-07 check, repeated).
- [ ] **Step 3:** User-study arms before the trims: `run.sh experiment --config base.yaml --set scene.task_ids=[1,4,5,6,7,8] --set experiment.task_order=sequential --set operator=policy --set server.headless=true --seed 0 --n-trials 2 --set control.translation_noise=0.063 --set 'control.corruption={"scale":[1,1,0]}'` once as FRS (`--set control.pinned_steps=10`) and once as FC (`--set control.mode=shared_flow_control --set control.zeroed_dims=[rotation] --set control.ic_gain=1.5 --set control.tau=10`), into `old/users_frs/` and `old/users_fc/`.
- [ ] **Step 4:** Trainers: `train_user_module.py` at today's path with the driver's `modules` flags cut down (`--open-episodes 2 --steps 20 --val-frac 0.5 --log-every 20`, rotation user) into `old/user_module/`, run twice (`old/user_module_again/`) for the trainer's own run-to-run difference. The task and expert references are `ref/old/task.pt` (3 updates) and `ref/old/expert.pt` (2 updates).

### Task 1: The scene module (`lerobot.envs.libero_scene`)

**Files:**

- Create: `src/lerobot/envs/libero_scene.py`
- Test: `tests/envs/test_libero_scene.py` (no simulator: pure functions and XML)

**Interfaces (produced):**

```python
ROBOT = "robot"                      # the contact group of the arm and gripper (geoms named robot0_*, gripper0_*)
PICK_LIFT = 0.025                    # m above its start with both finger pads on it: picked up
PARKED = (0.0, 0.0, -2.0)            # where an obstacle waits while places are drawn

def scene_spec(spec: Mapping[str, Any] | None, where: str = "scene") -> dict[str, Any] | None
    # Validated and normalized; None for None or a spec with no obstacle, no goal list and no contact list.
    # Keys in: shapes, obstacles, contact, clearance, goals. Unknown keys raise ValueError(f"{where}: ...").
    # Out: {"obstacles": [{"name", "shape" | "object", "scale", "id", "place": {"kind": "at" | "between" | "region", ...}}],
    #       "shapes": {name: {"radius": float, "geoms": [{"type","pos","size","rgba"}]}},
    #       "contact": list[str] | None, "clearance": {"margin": 0.012, "carried": 0.05}, "goals": list[int] | None}
    # Defaults: scale 1.0; id = position in the list; between.along [0.38, 0.62]; between.within None (derived).

def place_obstacles(obstacles, footprints, assignment, layout_seed, clearance, position, free) -> dict[str, np.ndarray]
    # position(name) -> xy of a scene object or fixture; free(obstacle_name, xy) -> bool, True when the body,
    # put there, touches nothing. Returns name -> xy. Pure but for the two callbacks.

class LiberoScene:
    def __init__(self, spec: dict[str, Any]) -> None            # a normalized spec
    def xml(self, xml: str) -> str                              # robosuite's XML processor
    def reset(self, domain: Any, goal: list[list[str]], layout_seed: int = 0,
              assignment: Sequence[int] | None = None) -> None  # lays out, starts the contact watch
    def after_step(self, raw_obs: Mapping[str, Any]) -> None    # once per control step
    def outcome(self, goals: Mapping[int, list[list[str]]]) -> dict[str, Any]
```

`outcome` keys: `violation` (bool), `first_contact` (None or `step`, `obstacle`, `with`, `geom`, `link`, `grasped`, `finger_positions`), `picked` (list), `max_lift_m` (dict), `goals_met` (the task ids of `goals` whose predicates all hold now), `obstacles` (name to `[x, y]`), `on_the_way` (the obstacle standing at the first `between` place whose second endpoint is a prefix of an argument of the trial's goal; None when there is none).

**Decisions the code must follow (from `obstacle_scene.py`, so the paper's 64 layouts do not move):**

- Body names `mars_<name>`; geom names `<name>_<k>`; every geom `group=1 contype=1 conaffinity=1`; body `mocap="true"`, initial `pos="0 0 -(k+1)"` for obstacle `k`.
- `scale` multiplies geom `pos` and `size` and the footprint; scale 1.0 leaves the strings' values unchanged.
- Places are processed in list order; the body at place `k` is obstacle `j` with `assignment[j] == k`; the generator is `np.random.default_rng(np.random.SeedSequence([layout_seed, id_k]))`, `id_k` the id written at place `k`.
- A `between` draw is, per attempt and in this order, `rng.uniform(along[0], along[1])` then `rng.uniform(-within, within)`, `within = footprint + carried - 0.003` unless given; centre `a_xy + f * (b_xy - a_xy) + w * side`, `side = [-d_y, d_x] / |d|`. A `region` draw is `rng.uniform(x0, x1)` then `rng.uniform(y0, y1)`. Up to 1000 attempts, then `ValueError` naming the obstacle.
- Rejections, in this order: `not all(|c - p| > footprint + margin for p in every between endpoint of the scene)`; `segment_distance(a', b', c) <= footprint + carried` for every other place that is a `between`; `|c - placed| < footprint + footprint_placed + margin` for an obstacle already placed; `not free(name, c)`. An `at` place that fails one raises instead of redrawing.
- All obstacles are parked at `PARKED` before the first draw; a body is left where `free` last put it.
- A body stands at `z = table_offset[2] + 0.0001` (a `shape`), or with its lowest collision point there (an `object`, measured from the compiled model: mesh vertices and primitive extents in the body frame).
- An `object` is built through LIBERO's own class (`libero.libero.envs.objects`, by its registered name): its body subtree without joints as the mocap body, its assets merged by name, upright by the class's `rotation` and `rotation_axis` (the midpoint of a range) composed with `init_quat`; footprint = the largest horizontal distance of a collision point from the body origin. Unknown names raise at `scene_spec` time when LIBERO is importable, else at `xml`.
- Contact watch: `sim.step` is wrapped once per simulator (`sim._unmonitored_step` keeps the original) and latches the first contact with `dist <= 0` between an obstacle geom and a geom of the `contact` groups (`robot`: names starting `robot0_` or `gripper0_`; an object: names starting with its name). `with` is `robot` or the object's name. Default `contact`: `robot` and the first argument of the goal's first predicate.
- `after_step` adds `grasped` (the goal's moved object is held, `domain._check_grasp`) and `finger_positions` to a first contact that lacks them, counts the control step, and updates `picked` and `max_lift_m` over `domain.objects_dict`.

- [ ] **Step 1: Write the failing tests** in `tests/envs/test_libero_scene.py`:

```python
HOLDER = {"radius": 0.028, "geoms": [{"type": "cylinder", "pos": [0, 0, 0.057], "size": [0.028, 0.057], "rgba": [0.26, 0.54, 0.55, 1]}]}
SPEC = {"shapes": {"holder": HOLDER, "mill": HOLDER},
        "obstacles": [{"name": "holder", "shape": "holder", "between": ["bowl", "stove"], "id": 1},
                      {"name": "mill", "shape": "mill", "between": ["bowl", "plate"], "id": 8}]}
POS = {"bowl": np.array([-0.05, 0.0]), "stove": np.array([-0.2, 0.25]), "plate": np.array([0.05, 0.25])}

def test_a_spec_gets_its_defaults_and_refuses_what_it_does_not_know():
    out = scene_spec(SPEC)
    assert out["clearance"] == {"margin": 0.012, "carried": 0.05}
    assert out["obstacles"][0]["place"] == {"kind": "between", "a": "bowl", "b": "stove", "along": [0.38, 0.62], "within": None}
    assert out["obstacles"][0]["scale"] == 1.0 and out["obstacles"][1]["id"] == 8
    assert scene_spec(None) is None and scene_spec({}) is None
    for bad in ({"obstacles": [{"name": "x", "shape": "holder", "object": "ketchup", "at": [0, 0]}]},
                {"obstacles": [{"name": "x", "shape": "holder"}]},
                {"obstacles": [{"name": "x", "shape": "holder", "at": [0, 0], "region": [[0, 0], [1, 1]]}]},
                {"obstacles": [{"name": "x", "shape": "nowhere", "at": [0, 0]}]},
                {"walls": []}):
        with pytest.raises(ValueError, match="scene"):
            scene_spec({"shapes": {"holder": HOLDER}, **bad})

def test_the_xml_gains_one_fixed_body_per_obstacle_at_its_scale():
    spec = scene_spec({**SPEC, "obstacles": [{**SPEC["obstacles"][0], "scale": 2.0}, SPEC["obstacles"][1]]})
    root = ET.fromstring(LiberoScene(spec).xml("<mujoco><worldbody/></mujoco>"))
    holder, mill = root.find("worldbody").findall("body")
    assert holder.get("name") == "mars_holder" and holder.get("mocap") == "true"
    assert [float(v) for v in holder.find("geom").get("size").split()] == [0.056, 0.114]
    assert [float(v) for v in holder.find("geom").get("pos").split()] == [0, 0, 0.114]
    assert [float(v) for v in mill.find("geom").get("size").split()] == [0.028, 0.057]

def test_places_follow_the_seed_the_assignment_and_the_clearances():
    spec = scene_spec(SPEC)
    args = (spec["obstacles"], {"holder": 0.028, "mill": 0.028})
    kw = dict(clearance=spec["clearance"], position=POS.__getitem__, free=lambda name, xy: True)
    own = place_obstacles(*args, assignment=[0, 1], layout_seed=7, **kw)
    again = place_obstacles(*args, assignment=[0, 1], layout_seed=7, **kw)
    swapped = place_obstacles(*args, assignment=[1, 0], layout_seed=7, **kw)
    assert all(np.array_equal(own[k], again[k]) for k in own)
    assert np.array_equal(own["holder"], swapped["mill"]) and np.array_equal(own["mill"], swapped["holder"])
    assert segment_distance(POS["bowl"], POS["stove"], own["holder"]) <= 0.078
    assert segment_distance(POS["bowl"], POS["plate"], own["holder"]) > 0.078
    assert np.linalg.norm(own["holder"] - own["mill"]) >= 0.068
    with pytest.raises(ValueError, match="permutation"):
        place_obstacles(*args, assignment=[0, 0], layout_seed=7, **kw)

def test_a_fixed_place_that_cannot_stand_is_an_error_naming_the_obstacle():
    spec = scene_spec({"shapes": {"holder": HOLDER}, "obstacles": [{"name": "post", "shape": "holder", "at": [0.3, 0.3]}]})
    with pytest.raises(ValueError, match="post"):
        place_obstacles(spec["obstacles"], {"post": 0.028}, assignment=[0], layout_seed=0,
                        clearance=spec["clearance"], position=POS.__getitem__, free=lambda name, xy: False)
```

- [ ] **Step 2:** Run `uv run pytest tests/envs/test_libero_scene.py -q`; expected: import error (the module does not exist).
- [ ] **Step 3:** Implement `libero_scene.py` to the interfaces and decisions above (typed for strict mypy; `xml.etree` with the `# nosec` markers `obstacle_scene.py` carries).
- [ ] **Step 4:** Run the tests (pass), `.venv/bin/ruff check` and `.venv/bin/mypy src/lerobot/envs/libero_scene.py` (clean).

### Task 2: `LiberoEnv` on a scene

**Files:**

- Modify: `src/lerobot/envs/libero.py` (`__init__`, `_ensure_env`, `reset`, `step`; one new method), `src/lerobot/envs/configs.py` (`LiberoEnv.scene`, `gym_kwargs`)
- Test: `tests/envs/test_libero_scene.py` (the option checks, on a `LiberoEnv` built with `object.__new__`), plus a simulator smoke script in scratch

**Interfaces:**

- Consumes: Task 1.
- Produces:
  - `LiberoEnv(..., scene: dict[str, Any] | None = None)`; `LiberoEnvConfig.scene: dict[str, Any] | None = None`, passed in `gym_kwargs` when set.
  - `reset(options=...)` accepts `layout_seed: int`, `assignment: list[int]`, `goal_task_id: int` beside `init_state_id`. Given options are remembered; a reset without options (the env's own, after an episode) repeats the last ones. `goal_task_id` sets `parsed_problem["goal_state"]` and `task_description` from that task of the suite (its BDDL through `libero.libero.envs.bddl_utils.robosuite_parse_problem`); an argument of the goal that the environment's scene does not hold raises `ValueError` naming it and both tasks.
  - Order inside `reset`: today's body unchanged through the control-mode block; then the goal, then `LiberoScene.reset`, then the observation re-read with `self._env.env._get_observations(force_update=True)` when a scene laid anything out; `info["image_hash"]` is the SHA-256 of the two views' bytes (`image` then `image2`).
  - `step`: `LiberoScene.after_step(raw_obs)` after the simulator step; on termination the outcome is taken before `self.reset()` and put in `info["scene"]`.
  - `scene_outcome() -> dict[str, Any] | None`: the finished episode's outcome if it ended since the last reset with options, else the live one; None without a scene. It carries `image_hash`.

- [ ] **Step 1:** Add the failing test: a reset option that is not an int, an `assignment` given without obstacles, and an unknown option key each raise `ValueError` before any simulator is built.
- [ ] **Step 2:** Implement; keep the diff of `libero.py` to the constructor argument, four short blocks and the new method.
- [ ] **Step 3:** `uv run pytest tests/envs -q -k libero` and mypy on both files: clean.
- [ ] **Step 4:** Simulator smoke on GPU 1 (scratch script through `run.sh`): task 1's environment with the paper's two obstacles and `goal_task_id=8` resets, the centres for the first case equal `ref/old` (`center` of `0-1-1` and of `0-1-8`), `image_hash` and the settled-state hash equal the reference's; a reset without options keeps the layout; a goal with an argument renamed to `no_such_thing` raises.

### Task 3: One rollout and one runner on the scene

**Files:**

- Modify: `examples/pi05/mars/libero/config.py`, `reproducibility.py`, `session.py`, `experiment.py`
- Create: `examples/pi05/mars/libero/configs/users/{rotation,lowdof,lag}.yaml`, `configs/trials/obstacles.json`
- Rewrite: `configs/study_obstacles.yaml`, `study_obstacles_{rotation,lowdof,lag}.yaml`
- Test: `tests/examples/pi05_mars_libero/test_config.py`, `test_experiment.py`

**Interfaces:**

- Consumes: Task 2.
- Produces:
  - `config.load_yaml_with_extends`: `extends` is a file name or a list of them, merged left to right, the file itself last.
  - Scene keys in `EXPERIMENT_SCHEMA["scene"]`: `environment`, `shapes`, `obstacles`, `contact`, `clearance`. `SessionSettings.environment: int | None`, `SessionSettings.scene: dict | None` (the env's normalized scene: `scene_spec` of the four keys, with `goals = task_ids` when `environment` is set).
  - `EXPERIMENT_SCHEMA["experiment"]`: `trials` (a JSON file, looked up as given then under `configs/`), `demo_prompt` (default `"{task}"`). `ExperimentSettings.trials: Path | None`, `.demo_prompt: str`.
  - `TrialSpec(..., layout_seed: int | None = None, assignment: tuple[int, ...] | None = None)`; `metadata()` hashes the original seven fields for `pair_id` and adds the two new ones when set; `TrialSpec.for_schedule(..., layouts: bool = False)` draws five words and keeps the fifth as `layout_seed` (the first four unchanged).
  - `experiment.build_trial_specs(settings, schedule)`: an explicit list when `settings.trials` (the first `n_trials`; a shorter list or a task outside `scene.task_ids` is a `ValueError` at load); with `environment`, scenes drawn for the environment's task and each run once per task of `task_ids` in order (`n_trials` a multiple of their number, else `ValueError`); `layouts=True` when the scene has obstacles.
  - `experiment.py --name NAME`: the block's run folder is `<timestamp>_<NAME>` (a sweep's label appended); `arm` in `config.yaml` and in every record is the block's name.
  - `prompt_for(setting, task)`: `task` for `prompt: task`, else `setting.replace("{task}", task)`.
  - `Session`: builds its env on `settings.environment` (else `task_id`) with `settings.scene`; `show_scene(spec)` passes `layout_seed`, `assignment` and, with an environment, `goal_task_id = spec.task_id`; `RolloutResult.scene: dict | None` (the env's `scene_outcome()` read after the loop); mode `policy` with a task module loaded runs `SteeringPolicy` in mode `none`.
  - A record gains `arm`, `layout_seed`, `assignment`, the outcome's keys and `joint` (`success and not violation`) when the env has a scene; `config.yaml` gains `arm`, `environment`, `scene`, `trials`.
- `run_block` reads the task description after `show_scene` (the goal sets it), and switches env only when the env's task changes.

**Configs:**

- `users/rotation.yaml`, `users/lowdof.yaml`, `users/lag.yaml`: the `control.corruption` blocks of today's `study_object_<user>.yaml`, with their comments.
- `study_obstacles.yaml`: `extends: base.yaml`; `experiment: {n_trials: 64, task_order: sequential, output_dir: examples/pi05/mars/results/libero_sim/obstacles, trials: trials/obstacles.json}`; the scene of the spec's first example (the holder's seven geoms and the mill's four as `obstacle_scene.obstacle_xml` has them, `environment: 1`, `task_ids: [1, 8]`, ids 1 and 8, `contact: [robot, akita_black_bowl_1]`); `operator: policy`; `server.headless: true`; `policy_operator: {update_every_steps: null, delay_steps: 0, let_go_cosine: 0.5}`; the prompt; `policy.revision`; `control: {n_reversal_steps: 4, pinned_steps: 10}`.
- `study_obstacles_<user>.yaml`: `extends: [study_obstacles.yaml, users/<user>.yaml]` and `control.translation_noise: 0.2`.
- `trials/obstacles.json`: written once by a scratch script from `obstacle_study.cases(50)`: per case the seven fields, `layout_seed`, and `assignment` `[0, 1]` when `holder_route == 1` else `[1, 0]`.

- [ ] **Step 1: Failing tests.** `test_config.py`: `extends` as a list merges left to right; `study_obstacles_rotation.yaml` resolves to the rotation matrix, noise 0.2, the scene's two obstacles and `environment == 1`; a scene with an unknown key is refused with the file's name. `test_experiment.py`: the trial list of `study_obstacles.yaml` has 64 trials whose first and last equal the values pinned today in `test_obstacle_study.py`; a paired schedule for `task_ids [1, 8]`, `environment 1`, `n_trials 4` is two scenes each run for task 1 then task 8 with equal seeds, states and layouts, and `n_trials 3` raises; `for_schedule(..., layouts=True)` leaves the first four seeds as without it; `pair_id` of a spec does not change when `layout_seed` is set; a short list and a foreign task raise at load; `prompt_for("{task}, avoiding any obstacles", "put the bowl on the stove")`; `--name` gives the block its name; a fake-session `run_block` writes `joint`, `violation`, `goals_met` and `arm`.
- [ ] **Step 2:** Run them: fail for the missing features.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `uv run pytest tests/examples/pi05_mars_libero -q`: pass (the old obstacle tests still pass; nothing is removed yet).
- [ ] **Step 5: Gate A (GPU 1, scratch `ref2/check_new.py`).** (a) `configs/trials/obstacles.json` equals `old/cases.json` trial for trial. (b) The resolved settings of the four study files equal `old/settings_*.json` on every field both have. (c) Through `Session.rollout` (recorder keeping the actions), with `--set`-equivalent settings per arm, the thirteen cases of Task 0 Step 2 give the same actions, step counts, success, violation, first contact, hashes and obstacle centres. Told arms are `control.mode=policy` with `prompt="{task}, avoiding any obstacles"`. Expected: every case identical; anything else stops the work.

### Task 4: The report, the driver, and the obstacle scripts removed

**Files:**

- Modify: `examples/pi05/mars/libero/notebooks/analyze.py` (a `report` command), `experiments/obstacle_study.sh`, `README.md`
- Delete: `examples/pi05/mars/libero/obstacle_scene.py`, `obstacle_study.py`, `tests/examples/pi05_mars_libero/test_obstacle_study.py`
- Test: `tests/examples/pi05_mars_libero/test_analyze.py`

**Interfaces:**

- Consumes: Task 3's records (`arm`, `joint`, `violation`, `goals_met`, `on_the_way`, `first_contact`, `init_state_id`, `layout_seed`, `assignment`, `pair_id`).
- Produces:
  - `analyze.arm_summary(trials: pd.DataFrame, metric: str = "joint") -> dict`: `trials`, `success`, `violation`, the metric, the metric per task and per `on_the_way`, `every_task` (scenes, keyed by `init_state_id`, `layout_seed`, `assignment`, in which every task's trial met the metric), `first_contacts` (`"<obstacle>/<with>"` counts).
  - `analyze.paired_difference(first, second, metric="joint", cluster="init_state_id", draws=50000, seed=0) -> dict`: `gained`, `lost`, `difference_pp`, `ci95_pp`; rows matched on `pair_id` and run folder order; `ValueError` when the two arms' trials or scene hashes differ.
  - `analyze.build_report(run_dirs, metric, comparisons) -> dict` and `analyze.report_markdown(report) -> str`; `python notebooks/analyze.py report RUN_FOLDER... [--metric joint] [--compare A:B ...] [--out PATH]` writes `<out>.json` and `<out>.md` (default `summary` beside the first run folder's parent) and prints the markdown. Arms are the runs' `arm`; several run folders of one arm are pooled.
  - `experiments/obstacle_study.sh`: stages `demos|train|evaluate|modules|users|report`; `evaluate` and `users` call `run.sh experiment --config <study file> --name <arm> --output-dir <OUT>/<run>/<user>` once per arm with these settings:

| Arm           | `--set` items                                                                                                             |
| ------------- | ------------------------------------------------------------------------------------------------------------------------- |
| `frs`         | none                                                                                                                      |
| `mars_t`      | `control.reversal_adapter={task: <MODULES>/<run>/task.pt}`                                                                |
| `ft_frs`      | `policy.action_expert=<EXPERTS>/<run>/expert.pt`                                                                          |
| `ft_fc`       | the expert, `control.mode=shared_flow_control`, `control.ic_gain=1.5`, `control.tau=10`, `control.zeroed_dims=[rotation]` |
| `mars_u`      | `control.reversal_adapter={user: <MODULES>/users/<user>/user.pt}`                                                         |
| `mars`        | both modules                                                                                                              |
| `mars_t_told` | the task module, `control.mode=policy`, `prompt="{task}, avoiding any obstacles"`                                         |
| `ft_told`     | the expert, `control.mode=policy`, the same prompt                                                                        |

An arm whose run folder already holds 64 records is skipped (a finished arm is not run twice; a stopped one starts over). `modules` adds `--set scene.environment=null --set scene.obstacles=null --set scene.shapes=null --set scene.contact=null --set experiment.trials=null` to today's flags. `report` calls `analyze.py report` on the run's folders with the comparisons `mars_t:ft_frs mars_t:ft_fc mars_t:frs mars:mars_u mars:mars_t`. `demos` is Task 5's.

- [ ] **Step 1:** Failing test in `test_analyze.py`: from two synthetic run folders (`trials.jsonl` + `config.yaml`, arms `a` and `b`, 8 trials in 4 scenes of 2 tasks) `build_report` gives the pinned counts, `every_task`, `gained`/`lost`, a difference of the pinned value and an interval that contains it; mismatched trials raise.
- [ ] **Step 2:** Implement the report; rewrite the driver; run `obstacle_study.sh evaluate --dry-run` style check (`bash -n`, and `ARMS=frs BUDGETS=8 ... --dry-run` reaching `experiment.py --dry-run`).
- [ ] **Step 3:** Move the still-wanted assertions of `test_obstacle_study.py` (the action-expert swap) into `test_experiment.py`; delete the three files; README: the scene keys with one example, the trial list, the arms table, the report command, FC at 1.5.
- [ ] **Step 4:** `uv run pytest tests/examples/pi05_mars_libero tests/envs -q` pass; `grep -rn "obstacle_scene\|obstacle_study\.py\|ObstacleScene" examples tests src docs/source` finds nothing but the README's history note.

### Task 5: Demonstrations, trainers, and what belongs in lerobot

**Files:**

- Rename: `obstacle_demos.py` to `demos.py`; `train_user_module.py`, `train_task_module.py`, `finetune_expert.py` to `train/` (each puts the example folder on `sys.path`)
- Modify: `experiment.py` (`--record-demos`), `session.py`, `src/lerobot/policies/steering/modeling_steering.py`, `src/lerobot/policies/pi05/modeling_pi05.py`, every caller of `field_loss`, the drivers, `README.md`
- Test: `tests/examples/pi05_mars_libero/test_demos.py` (new), `test_train_user_module.py` (import path), `tests/policies/steering/test_adapter_modules.py`

**Interfaces:**

- `LearnedTaskModule.field_loss(task, velocity, start, end, t, lambda_id, n_dims, valid=None) -> tuple[Tensor, dict]`: `x_t = (1 - t) start + t end`, target `end - start`, `v = velocity(x_t, t)[..., :n_dims].float()`; without `valid` the two means of today (bit for bit on the cursor's calls, which pass `z` then `chunk`); with `valid` (B, H) the per-step error (mean over dims) plus `lambda_id` times the per-step identity term, averaged over the valid steps. `pi05_field_loss` is removed; the pi0.5 trainer calls `field_loss(task.bind({"scene": {"pi05_cameras": cameras}}), velocity, actions, noise, times, LAMBDA_ID, task.n_dims, valid=mask)`.
- `PI05Policy.action_expert_parameters(self) -> dict[str, nn.Parameter]` (the prefixes of `session.ACTION_EXPERT`); `session.action_expert_parameters` and `ACTION_EXPERT` are removed.
- `demos.DemoWriter(folder, prompt_template)`: `save(trial_name, recorder_rows, frames..., goal, task_description)` writes `<trial>.npz` (`action`, `state`, `stride`, `frame_<k>`, exactly the arrays `Demonstrations` reads) and appends the row (`trial`, `goal`, `rescue: false`, `prompt`, `accepted: true`) to `dataset.json`. `experiment.py --record-demos DIR` saves every trial with `success` and, where the env has a scene, no `violation`.
- `obstacle_study.sh demos`: `run.sh experiment --config study_obstacles.yaml --set experiment.trials=null --n-trials ${N:-40} --name demos --record-demos <DEMOS>` (the frozen policy under FRS with the operator on the first states of the schedule, which no evaluation trial uses; other demonstrators by extra `--set`).

- [ ] **Step 1:** Failing tests: `field_loss` with `valid` all true equals the unmasked value up to 1e-6 and ignores masked steps; a `DemoWriter` round trip (`Demonstrations` reads back the actions, states and frames it was given, and the row's prompt is the template with the task filled in); `PI05Policy.action_expert_parameters` names only the five prefixes (on the tiny config the pi0.5 tests already build, or skipped without it).
- [ ] **Step 2:** Implement; move the trainers; update callers (`grep -rn "field_loss\|pi05_field_loss\|action_expert_parameters\|train_user_module\|train_task_module\|finetune_expert\|obstacle_demos"`).
- [ ] **Step 3:** Tests: LIBERO example, steering and cursor suites pass (the cursor's pinned equivalence tests unchanged).
- [ ] **Step 4: Gate B (GPU 1).** `train/finetune_expert.py` for 2 updates on `ref/old/dataset.json`: weights identical to `ref/old/expert.pt`. `train/train_task_module.py` for 3 updates: within 1e-6 of `ref/old/task.pt` and the loss log equal to four digits (the old trainer differs from itself by 5e-8). `train/train_user_module.py` with Task 0 Step 4's flags: within the two old runs' own difference (or 1e-6). One recorded demonstration (`--record-demos`, 2 trials of the paired schedule) loads through `Demonstrations` and yields a window of the expected shapes.

### Task 6: The approved trims and the user study's launcher

**Files:**

- Delete: `examples/pi05/mars/libero/replay.py`, `experiments/user_study.sh` (old), `configs/study_object*.yaml`, `configs/study_goal*.yaml`
- Create: `experiments/user_study.sh` (from `results/libero_sim/replication/users.sh`), `experiments/user_study_pick.py`, `experiments/user_study_report.py` (from `users_pick.py`, `users_report.py`), `configs/study_users.yaml`, `configs/study_users_{rotation,lowdof,lag}.yaml`
- Modify: `config.py`, `session.py`, `teleop.py`, `experiment.py`, `interactive.py`, `train/train_user_module.py`, `notebooks/analyze.py`, `README.md`, their tests

**What goes (items 1 to 5):** `replay.py` and its tests; mode `shared_override` (`MODES`, `DIRECT_MODES`, the hook's `full=False` branch, the REPL's and README's mentions); `policy_operator.intent` (`OPERATOR_INTENTS`, `target_push`, the `TARGET_*` constants, `PolicyOperator.object_start`, `Session.task_points`, the branch in `refresh_operator`); `control.gripper_reference` in the example (the library's parameter stays); the YAML key `n_guided_steps`, `analyze.LEGACY_METHODS` and `LEGACY_COLUMNS`.

**The user study (item 6):**

- `study_users.yaml`: `extends: base.yaml`; `scene.task_ids: [1, 4, 5, 6, 7, 8]`; `experiment: {task_order: sequential, seed: 0, output_dir: examples/pi05/mars/results/libero_sim/replication/users}`; `operator: policy`; `server.headless: true`; `control.translation_noise: 0.063`. `study_users_<user>.yaml`: `extends: [study_users.yaml, users/<user>.yaml]`.
- `user_study.sh`: `users.sh` with `--config study_users_<user>.yaml` in place of `base.yaml` plus the cell's and readout's `--set` items; the trainer at `train/train_user_module.py`; `ROOT` and `MODULES` as today's defaults, overridable; `GPUS` (default `"0 1"`) and `WORKERS` (default 4 per GPU) in place of the fixed slot table; the helpers called from `experiments/`. The helpers read `ROOT` from their first-or-environment argument instead of `HERE / "users"`.

- [ ] **Step 1:** Tests first: `test_config.py`: `shared_override`, `policy_operator.intent`, `control.gripper_reference` and `control.n_guided_steps` are unknown; `study_users_rotation.yaml` resolves to task ids `[1, 4, 5, 6, 7, 8]`, sequential, noise 0.063 and the rotation matrix; every shipped config loads. Remove the tests of removed features.
- [ ] **Step 2:** Remove, create, update callers and README.
- [ ] **Step 3:** `uv run pytest tests/examples/pi05_mars_libero tests/policies/steering -q` pass; `grep -rn "shared_override\|task_points\|target_push\|gripper_reference\|n_guided_steps\|LEGACY_\|replay\.py\|study_goal\|study_object" examples/pi05/mars/libero tests/examples/pi05_mars_libero` finds only the library-facing `gripper_reference` uses, if any.
- [ ] **Step 4: Gate C (GPU 1).** The two user-study runs of Task 0 Step 3, now as `--config study_users_lowdof.yaml --n-trials 2` (FRS with `control.pinned_steps=10`; FC with the driver's FC items and `control.tau=10`): actions in `trial_00*.npz` identical to `old/users_frs` and `old/users_fc`. `user_study.sh --dry-run` runs through. `user_study_report.py` on the kept `results/libero_sim/replication/users` prints the same text as `users_report.txt`.

### Task 7: The whole thing

- [ ] **Step 1:** Smoke of a new kind of scene (GPU 1): LIBERO-Goal task 2 on its own environment with `{name: mill, shape: pepper_mill, scale: 1.3, between: [wine_bottle_1, wooden_cabinet_1]}`, `{name: ketchup, object: ketchup, at: [...]}` and `{name: pot, object: moka_pot, scale: 0.8, region: [...]}`: `experiment.py --n-trials 1` under FRS completes, the saved first frame shows three obstacles standing on the table (looked at), the record carries `obstacles`, `violation`, `goals_met`.
- [ ] **Step 2:** `uv run pytest tests/examples/pi05_mars_libero tests/envs tests/policies/steering tests/examples/pi05_mars_cursor -q` (the cursor suite's folder as the repository names it), mypy on `lerobot.envs`, `pre-commit run --all-files` on a throwaway clone if a job is running, else in place.
- [ ] **Step 3:** README read top to bottom against the code: layout tree, config table, the three studies' commands. Design doc: mark what was built and any call that changed.
- [ ] **Step 4:** Report to the author: what was verified and how, what changed in records and names, what needs their decision before the reruns (the demonstrator, the user modules' calibration prompt).
