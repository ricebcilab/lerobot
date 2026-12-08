# LIBERO example: scenes, studies and demonstrations from configs

2026-12-07. Status: approved by the author 2026-12-07, with the decisions listed at the end; built the same
day (plan: `docs/superpowers/plans/2026-12-07-libero-scenes-from-configs.md`). What the build changed is listed
under "As built".

## Intent

The LIBERO example (`examples/pi05/mars/libero/`) should work as the cursor example does: a scene is a spec in the
experiment config, one runner serves every scene and study, one module holds demonstrations, trainers sit in
`train/`, what belongs in lerobot lives there, and nothing idle is kept.

Why: after the obstacle branch was merged (`cb7f5275`), the obstacle study still has its own scene class
(`obstacle_scene.py`), its own rollout loop and report (`obstacle_study.py`) and its own demonstration reader
(`obstacle_demos.py`), each written for one scene: LIBERO-Goal task 1, a utensil holder and a pepper mill, two
routes. The next scenes the author wants are other tasks (for example LIBERO-Goal task 2), other obstacles (other
objects, more or fewer of them, at other sizes) and other places. Each would need a new script today.

## Goals

1. A scene is defined in YAML: the task, any number of obstacles (none included), each one's shape, size and place,
   and what counts as touching it.
2. One rollout loop (`Session.rollout`) and one runner (`experiment.py`) for every scene, with the standard records.
3. One demonstration module that both records and reads demonstrations, for any scene.
4. Trainers under `train/`; one task-module loss in the library; pi0.5's action-expert parameter set in the library.
5. Idle scripts, options and config files removed, as the author decided (the list is below).

## Non-goals

- Obstacles that can be pushed or knocked over (approach B below).
- The Franka, or any robot outside LIBERO.
- A new training recipe, new arms or new results. The existing study is carried over, not changed.
- Turning the flat modules into a package like `cursor_sa/`. Only the trainers move.
- Git branches. None is deleted or renamed.

## Anti-goals

- The obstacle study must not silently change. The 64 evaluation trials, each rollout and the trainers' recipe
  stay what they are, and this is checked, not assumed (see Verification). The one intended change is FC's gain
  (the author's decision, below).
- No general machinery nobody asked for. The spec covers what is listed under Goal 1 and the paper's study; nothing
  else.

## Constraints

- `lerobot.envs` is under strict mypy.
- `src/lerobot/envs/libero.py` is an upstream file the fork has already changed once. Its diff must stay small.
- The cursor example's pinned equivalence tests must keep passing bit for bit (they pin the cursor's task loss).
- The demonstrations and results of the paper's obstacle study are on another machine, in the pre-refactor layout.
  They are not brought over: the study is run again on this machine (the author, 2026-12-07), its demonstrations
  recorded with the new recorder (section 6).
- Work happens on main, uncommitted, unless the author says otherwise.

## Approaches considered

**A. Fixed bodies added to the task's model (chosen by the author, 2026-12-07).** Today's mechanism made general:
an obstacle is a jointless (mocap) body injected into the scene's model through robosuite's XML hook. A fixed body
adds no simulator state, so LIBERO's recorded initial states stay valid on every task and the paper's trials stay
identical. An obstacle cannot be pushed; a touch is only recorded.

**B. Real LIBERO objects through a generated task file.** Obstacles become movable objects placed by LIBERO's own
sampler. Each added object adds simulator state, so every scene would need its own settled initial states and the
paper's trials could not be reproduced. Left as a later option.

**For the runner**, two ways were weighed. Keeping a second loop that steps the simulator directly (as
`obstacle_study.run_trial` does) is the smaller change but keeps two loops and two record formats. Moving the scene
into lerobot's `LiberoEnv` lets the contact and final-placement bookkeeping happen inside `LiberoEnv.step`, before
it resets itself on success, which is the only reason the second loop exists. The second is chosen: one loop, one
record format.

## Design

### 1. The scene spec

Under `scene:` in an experiment config. Everything except `suite` and `task_ids` is optional; a config without the
new keys behaves exactly as today.

```yaml
scene:
  suite: libero_goal
  task_ids: [1, 8] # the tasks a trial is drawn from: its goal and its instruction
  environment:
    1 # every trial runs on this task's environment and initial states, with the drawn
    # task's goal and instruction (for tasks that share a scene, as LIBERO-Goal's do).
    # Absent: each task runs on its own environment, as today.
  shapes: # shapes built from primitives, by name
    utensil_holder:
      radius: 0.028 # footprint, m: what the placement rules measure
      geoms:
        - {
            type: cylinder,
            pos: [0, 0, 0.057],
            size: [0.028, 0.057],
            rgba: [0.26, 0.54, 0.55, 1],
          }
        # ... the holder's other six and the mill's four, as obstacle_scene.py has them today
  obstacles: # fixed bodies; absent or empty: none
    - name: utensil_holder
      shape: utensil_holder # a name under `shapes`
      scale: 1.0 # size factor on every dimension (default 1)
      between: [akita_black_bowl_1, flat_stove_1] # its place: see below
      id: 1
    - name: pepper_mill
      shape: pepper_mill
      between: [akita_black_bowl_1, plate_1]
      id: 8
  contact: [robot, akita_black_bowl_1] # touching an obstacle with any of these voids the trial
  clearance: { margin: 0.012, carried: 0.05 }
```

A second example, the kind of scene the author asked for next:

```yaml
scene:
  suite: libero_goal
  task_ids: [2] # the wine bottle onto the cabinet: its own environment, goal and instruction
  obstacles:
    - {
        name: mill,
        shape: pepper_mill,
        scale: 1.3,
        between: [wine_bottle_1, wooden_cabinet_1],
      }
    - { name: ketchup, object: ketchup, at: [0.05, 0.12] }
    - {
        name: pot,
        object: moka_pot,
        scale: 0.8,
        region: [[-0.10, 0.00], [0.10, 0.20]],
      }
```

**An obstacle's body** is one of:

- `shape: <name>`: the primitives listed under `shapes.<name>.geoms` (MuJoCo `type`, `pos`, `size`, `rgba`), every
  one solid. `radius` is its footprint.
- `object: <name>`: an object of LIBERO's own catalogue (the assets LIBERO installs: about 40, among them ketchup,
  milk, moka_pot, the mugs, the books, wine_bottle). Its meshes, materials and collision geoms are copied into a
  fixed body; its joint is dropped. Its footprint and its resting height are measured from the model, because the
  catalogue files' own `bottom_site` and `horizontal_radius_site` are placeholders (the same values in every file).

`scale` multiplies geom sizes and positions (and a mesh's own scale) and the footprint.

**An obstacle's place** is one of:

- `at: [x, y]`: a fixed point on the table, world coordinates in metres. With `relative_to: <object>` the point is
  an offset from that object's position at reset.
- `between: [a, b]`: on the straight line from object `a` to object or fixture `b`, at a fraction of the way drawn
  uniformly from `along` (default `[0.38, 0.62]`) and off the line by at most `within` metres to either side
  (default: footprint + `clearance.carried` − 0.003, so it blocks something carried along the line). This is
  today's rule.
- `region: [[x0, y0], [x1, y1]]`: drawn uniformly in a rectangle.

A drawn place is redrawn (up to 1000 times, then an error naming the obstacle) until the obstacle is

- more than footprint + `margin` from every `between` endpoint in the scene,
- more than footprint + `carried` from every other obstacle's `between` line,
- at least its footprint + the other's footprint + `margin` from every obstacle already placed, and
- touching nothing where it stands.

A fixed place (`at`) that fails these is an error at reset, not redrawn. With the holder's and mill's footprint of
0.028 the four numbers are today's 0.040, 0.078, 0.068 and a `within` of 0.075.

Obstacles are placed in list order. A draw comes from `SeedSequence([layout_seed, id])`, `id` the obstacle's `id`
(default: its position in the list). The paper's study sets `id: 1` and `id: 8`, the seed words of its runs.

**A layout** is `layout_seed` plus an optional `assignment`, a permutation of the obstacle list: obstacle `j`
stands at the place written under obstacle `assignment[j]`. Default: each at its own. The paper's study swaps the
holder and the mill between a state's two layouts this way.

**Contact.** `contact` names what may not touch an obstacle: `robot` (the arm and gripper) and scene objects by
name. Default: `robot` and the first argument of the task's goal predicate (the thing being moved). A contact that
comes and goes within one control step counts (the simulator's sub-steps are watched, as today).

### 2. Where the scene lives

A new module `src/lerobot/envs/libero_scene.py` holds everything above: the spec's validation
(`scene_spec(spec, where)`, in the manner of `lerobot.envs.cursor.obstacle_spec`), building the bodies, placing
them, watching contacts, and the trial's outcome. `LiberoEnv` gains one constructor argument `scene: dict | None`
and three hooks:

- on creating the simulator: install the scene's XML processor;
- in `reset(options=...)`: accept `layout_seed`, `assignment` and `goal_task_id` beside `init_state_id`, lay the
  obstacles out after the settle steps exactly where today's code does (after the env's own reset, before the
  observation is returned), and set the goal predicate and `task_description` of `goal_task_id` (read from that
  task's BDDL file, which gives the predicates the pilot hard-coded);
- in `step`: before the env resets itself on termination, put the outcome into `info["scene"]`.

`info["scene"]` holds `violation`, `first_contact` (`step`, `obstacle`, `with`, `geom`, `link`, `grasped`,
`finger_positions`), `picked`, `max_lift_m`, `goals_met` (the tasks of `task_ids` whose goal holds at the end;
today's `bowl_final_on`), `obstacles` (name to centre) and `image_hash`. `with` is `robot` or the object's name
(today's records say `bowl`). `LiberoEnv` config and `create_libero_envs` pass `scene` through.

`examples/pi05/mars/libero/obstacle_scene.py` is removed.

### 3. One rollout

`Session` builds its environment with the config's scene and, when `scene.environment` is set, on that task.
`Session.show_scene(trial_spec)` passes the trial's layout and goal as reset options. `Session.rollout` is
otherwise unchanged and returns the scene's outcome in `RolloutResult`.

Two small additions make the study's arms plain settings:

- `control.mode: policy` runs through the steering policy in mode `none` when a task module is loaded (the
  policy's own chunk through the module); without one it runs the policy directly, as today. This is the "told"
  arm (nobody steers, the policy is told the destination).
- `prompt` may contain `{task}`, replaced by the scene's instruction: the told arms' prompt is
  `"{task}, avoiding any obstacles"`. `prompt: task` keeps its meaning.

`obstacle_study.run_trial` is removed.

### 4. One runner

`experiment.py` runs the obstacle study as it runs the user study: an arm is the study file plus `--set` items.

- `TrialSpec` gains `layout_seed` and `assignment` (both optional). `pair_id` stays the hash of the original seven
  fields, so existing records still pair with new runs.
- For a config with obstacles, `TrialSpec.for_schedule` gives each trial a `layout_seed`: the fifth word of the
  seed stream whose first four it already uses (checked: the first four do not change). A generated trial's
  `assignment` is the default (each obstacle at its own place); a study that swaps places writes a trial list.
- With `scene.environment` set, a generated schedule is paired (the builder's call, since sharing a scene is what
  `environment` is for): states, seeds and layouts are drawn for the environment's task, and each drawn scene is
  run once for every task of `task_ids`, one after the other. `n_trials` counts trials and must be a multiple of
  the number of tasks.
- `experiment.trials: <file>` runs an explicit trial list (a JSON list of trial specs) in place of the generated
  schedule. The paper's 64 trials are written once from today's `obstacle_study.cases` into
  `configs/trials/obstacles.json` and checked equal. Their seed arithmetic (the words 13471 and 92741) then lives in
  that file and in no code.
- `--name NAME` names a block's run folder (`<timestamp>_<NAME>`), so an arm's folder is not named after long
  checkpoint paths. The name is recorded as the run's `arm` in `config.yaml` and in every trial's record: the
  analysis tells arms apart by it (its `method_of` cannot: `frs` and `ft_frs` are both FRS to it).
- A trial's record gains the scene's fields and `joint` (`success` and no `violation`). `config.yaml` gains the
  scene spec and the trial list's file.

`experiments/obstacle_study.sh` keeps its stages; `evaluate` and `users` call `run.sh experiment` once per arm with
`--name <arm>` into `results/libero_sim/obstacles/<run>/<user>/`. The arms are these lines in the driver:

| Arm      | Settings over the study file                                                                                                                                       |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `mars_t` | `control.reversal_adapter={task: <run>/task.pt}`                                                                                                                   |
| `ft_frs` | `policy.action_expert=<run>/expert.pt`                                                                                                                             |
| `ft_fc`  | the same, `control.mode=shared_flow_control`, `control.ic_gain=1.5`, `control.tau=10`, `control.zeroed_dims=[rotation]` (the gain is the user study's; it was 3.0) |
| `mars_u` | `control.reversal_adapter={user: <user>/user.pt}`                                                                                                                  |
| `mars`   | `control.reversal_adapter={user: <user>/user.pt, task: <run>/task.pt}`                                                                                             |
| `frs`    | none                                                                                                                                                               |
| told     | `control.mode=policy`, `prompt="{task}, avoiding any obstacles"`, with the task module or the action expert                                                        |

The report stays, with what it holds today (the builder's call: these tables are where the paper's obstacle
numbers are read). `notebooks/analyze.py` gets a command line, `analyze.py report RUN_FOLDER... --metric joint
[--compare mars_t:ft_frs ...] [--out NAME]`, which writes `summary.json` and `summary.md`: per arm the trials,
`success`, `violation` and the metric, the metric per task and per obstacle on the way, the scenes in which every
task's trial met it, the first contacts; each named comparison as gained, lost, the difference in points and its
95% interval from resampling the initial states (new to `analyze.py`); and the same pooled when the folders of
several runs are given. Arms are the runs' `arm` names. `experiments/obstacle_study.sh report` calls it.
`obstacle_study.py` is removed. What is lost: skipping trials already on disk. A stopped arm starts over (64 trials,
about 45 minutes).

### 5. Configs

- `extends` accepts a list, merged left to right.
- A user becomes an overlay that holds only its corruption: `configs/users/rotation.yaml`, `lowdof.yaml`,
  `lag.yaml`. The 60 degree rotation matrix is then written once.
- `study_obstacles.yaml` holds the scene, the prompt, the pinned revision, the depth and the prefix once;
  `study_obstacles_<user>.yaml` is `extends: [study_obstacles.yaml, users/<user>.yaml]` plus the noise.
- What happens to the user study's own files depends on the trim list (item 6).

### 6. Demonstrations

`obstacle_demos.py` becomes `demos.py`, for any scene. The file format does not change (`<trial>.npz` with
`action`, `state`, `stride`, `frame_<k>`; `dataset.json` rows), so the paper's demonstrations stay readable and the
trainers see the same bytes.

- Reading: as today (`Demonstrations`, the balanced schedule, `--budget`, `--draw`, `--dataset`).
- Recording, new: `experiment.py --record-demos DIR` writes every trial that succeeded (and touched nothing, where
  the scene scores contact) as a demonstration and adds its row to `DIR/dataset.json` (`goal` the trial's task,
  `rescue: false`, `prompt` the config's `experiment.demo_prompt`, default `"{task}"`). Any arm can be the
  demonstrator. The pilots' rescue search is not rebuilt.

### 7. Trainers

`train/train_user_module.py`, `train/train_task_module.py`, `train/finetune_expert.py`, each putting the example
folder on `sys.path` as the cursor's trainers do. Their recipes do not change. The drivers, the README and the
tests follow the move.

### 8. Into lerobot

- The scene (section 2).
- One task-module loss. `LearnedTaskModule.field_loss` gains an optional `valid` mask and its arguments are named
  for what they are (`start`, `end`: `x_t = (1 − t) start + t end`, target `end − start`), which covers both time
  conventions: the cursor passes noise then chunk, pi0.5 passes actions then noise. `pi05_field_loss` is removed.
  Without a mask the function computes exactly what it does today (the cursor's pinned tests). For pi0.5 the
  interpolation and the matrix product are then written the cursor's way. Measured after the build (2026-12-07):
  this moves the task trainer more than first written here. The interpolant's last digit changes, the bfloat16
  policy and Adam's first steps amplify it, and after three updates the weights differ from the old trainer's by
  up to 9e-5 (two runs of the old trainer differ by 9e-8). The loss is the same mathematically and the recipe is
  unchanged, but a module is not reproduced bit for bit against the old trainer.
- `PI05Policy.action_expert_parameters()` replaces `session.action_expert_parameters`.

### 9. Trim list (decided by the author, 2026-12-07)

Evidence: the kept LIBERO results (`results/libero_sim/replication/users`, 66 runs) use only FC and FRS with the
synthetic operator on LIBERO-Goal; none sets `gripper_reference`; none predates the renamed keys.

| #   | Item                                                                                                                                        | Why it looks idle                                                                                                                                                                                 | Decision                                                                                                                                                                                           |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | `replay.py`                                                                                                                                 | adds a column to runs recorded before 2026-11; none is kept                                                                                                                                       | remove                                                                                                                                                                                             |
| 2   | mode `shared_override`                                                                                                                      | no result, script or figure                                                                                                                                                                       | remove                                                                                                                                                                                             |
| 3   | `policy_operator.intent: target` (`target_push`, `Session.task_points`)                                                                     | the scripted user of round 3, closed 2026-11-24                                                                                                                                                   | remove                                                                                                                                                                                             |
| 4   | `control.gripper_reference`                                                                                                                 | never set in a kept run                                                                                                                                                                           | remove                                                                                                                                                                                             |
| 5   | old names: `n_guided_steps`, `analyze.py`'s `LEGACY_METHODS` and `LEGACY_COLUMNS`                                                           | no kept run uses them                                                                                                                                                                             | remove                                                                                                                                                                                             |
| 6   | `experiments/user_study.sh` and `study_object*.yaml`, `study_goal*.yaml`                                                                    | the paper's LIBERO figure was launched by `results/libero_sim/replication/users.sh`, an untracked script that uses `base.yaml` and `--set` alone; the tracked driver's stages are earlier rounds' | **replace**: bring `users.sh`, `users_pick.py` and `users_report.py` into the example as the tracked user study (one study file, the user overlays, one driver), and drop the old stages and files |
| 7   | the keypad (`quantize`) in the example's config and readout                                                                                 | dropped from the LIBERO study 2026-11-25; the library keeps it for the cursor                                                                                                                     | **keep**                                                                                                                                                                                           |
| 8   | the human path: `interactive.py`, `live_view.py`, the SpaceMouse and keyboard readers, the human operator in `experiment.py`, mode `teleop` | no kept result                                                                                                                                                                                    | **keep** (it is how a person drives the policy)                                                                                                                                                    |
| 9   | `camera_stage: pre` in the library                                                                                                          | the pilots' comparison; the study reads `post`                                                                                                                                                    | **keep** (the instruction-independent input, as the cursor's module reads)                                                                                                                         |

### 10. Verification

As for the refactor before it: before anything is removed, today's code records reference outputs on GPU 1, and the
new code is compared with them. The comparison needs no model or demonstration of the paper's (none is on this
machine): it runs on stand-ins, as on 2026-12-07, kept in the session's scratch folder (`scratchpad/ref/`): four
trials recorded as demonstrations, a task module trained on them for three updates, an action expert for two, and
the user study's `libero_sim/rotation/d2/user.pt` as the user module. Equal outputs on any models show the code
paths are equal. The eleven rollouts are the first three evaluation trials (`0-1-1`, `0-1-8`, `0-2-1`) for `mars_t`,
the first for `frs`, `ft_frs` and `ft_fc`, the second for both told arms, and the first under the rotation user for
`mars_t`, `mars_u` and `mars`. If the scratch folder is gone, the stand-ins are made again with today's code before
it is changed.

- The 64 trials of `configs/trials/obstacles.json` equal `obstacle_study.cases`.
- Rollouts through `Session.rollout` with the scene in `LiberoEnv` equal `run_trial`'s, action for action, with
  the same hashes and outcomes, for every arm above and one user (the same eleven cases as on 2026-12-07). The
  `ft_fc` comparison is run at gain 3.0, the value the reference was recorded at; the driver's arm then says 1.5.
- Two updates of the expert fine-tune give identical weights; three of the task module agree within its
  run-to-run difference.
- A scene with a catalogue object at a scale other than 1 on task 2 resets, renders and records a contact (a smoke
  run; there is nothing to compare it with).
- The LIBERO, steering and cursor test suites and pre-commit pass.

If a rollout cannot be made identical, the work stops there and the difference is reported before anything is
removed.

### 11. Order

1. Scene into lerobot, `Session` and `experiment.py` on it, verification, then `obstacle_scene.py` and
   `obstacle_study.py` removed.
2. `demos.py` with recording, trainers into `train/`, the library's loss and action-expert method.
3. The trim list, as approved.

Each step leaves the tests passing.

## Left to the builder

- The module's internal structure and names in `libero_scene.py`.
- How a catalogue object's footprint and resting height are measured from the compiled model.
- Whether `libero_scene` reuses `lerobot.envs.cursor.segment_distance` (only if the 64 layouts stay identical).
- An obstacle's orientation: upright as modelled, with an optional `yaw` if it is cheap.
- The tests: one behaviour test per feature, no training in them.

## Decisions (the author, 2026-12-07)

1. The trim list: items 1 to 5 removed, item 6 replaced as proposed, items 7 (the keypad), 8 (the human path) and
   9 (`camera_stage: pre`) kept.
2. FC's gain is the same in the obstacle study and the user study: 1.5, the user study's value. The obstacle
   study's `ft_fc` arm therefore moves from 3.0 to 1.5 and its numbers are made again.
3. No converter for the old per-trial JSON records. The obstacle experiments are run again on this machine.

Still open, not part of this build: the user modules of the obstacle study are calibrated under "do something" and
steer under the study's own prompt (raised 2026-12-07, kept as it is).

## As built (2026-12-07)

Where the build differs from the text above:

- A route's start (the first name of `between`) is read before the obstacles are parked and the simulator's
  kinematics refreshed, everything else after. The first scripts read them in that order, and the two readings of
  a settled object differ in the last digit of a float. With it all 64 scenes equal the old scene class's: places,
  views, settled state, goal and instruction.
- `yaw` was not added. An unknown catalogue name is refused when the model is built, not when the config loads
  (importing LIBERO at load time can stop on its first-run prompt). Unknown reset options are not refused.
- The readout of the obstacle study's `evaluate` stage has the folder `no_corruption` (no corruption, noise 0).
- A stopped arm's partial run folder is set aside under `incomplete/` before the arm starts over.
- `study_obstacles.yaml` sets `experiment.demo_prompt` to `"{task}, avoiding any obstacles"`, the instruction the
  paper's demonstrations were trained under. The driver has a `demos` stage.
- The user study's noise (0.063) stays in the launcher, as in `users.sh`: the calibration trainer reads the same
  study file and ran at readout noise 0.
- The merged task loss moves the task trainer more than section 8 first said (corrected there).
- The trainers draw one example per (goal, rescue) group. Demonstrations recorded here are all `rescue: false`,
  so an update holds two examples where the paper's held four.

- `fixtures: avoid | ignore` (a scene key, default `avoid`). The simulator makes no contact between two fixed
  bodies, so "touches nothing" asks for the distance to the table's fixtures as well. The obstacle study says
  `ignore`: in 34 of the paper's 64 trials the obstacle on the stove's route stands in the stove's base plate (a
  19 cm square, offset from the fixture's origin), and `avoid` would redraw those places and so the trials.
- `experiment.held_out: <trial list>`: a drawn schedule may not start from one of that list's initial states. The
  obstacle study holds out its evaluation's, so the `demos` stage cannot record on them (at most 60 trials lie
  before them). A demonstration's dataset row names its trial and arm; the same one is not kept twice.
- A trial list runs whole; only `--n-trials` (or `--set experiment.n_trials`) on the command line takes its first
  trials. `study_obstacles.yaml` no longer sets `n_trials`.
- The env's own reset after an episode leaves obstacles parked, with a warning, where an explicit reset would
  refuse the layout. A finished episode's outcome is kept until the next episode steps. Every goal a shared
  environment may be asked for is checked at reset.
- `analyze.py report` reads records of a drawn schedule (no `assignment`) and of a study without a scene.
- `obstacle_study.sh` leaves run folders alone under `--dry-run` and while an arm runs (`.<arm>.running`);
  `user_study.sh` refuses arguments it does not know.

An independent review of the whole change (2026-12-07) found no critical issue and six important ones, all fixed
with tests; its minor findings are listed in the hand-over message.

One reference trial (the fine-tuned policy under FC, the second trial, a 300-step failure) is not repeatable from
run to run on this machine, with the code before the change as with the code after it: it comes out identical in
some runs and departs at step 150 or 160 in others, at a chunk boundary with identical simulator state before it.

Checked on GPU 1 against outputs recorded with the code before the change: the 64 trials; all 64 scenes
against the old scene class (places, views, settled state, goal, instruction); 23 rollouts over the eight arms
and four readouts, action for action, with outcomes, places and hashes; the expert fine-tune and the user-module
trainer bit for bit; the user study's FRS and FC arms after the trims; 39 kept user-study runs' settings and
trials against the tracked study files; the user study's report on the kept results.
