# pi0.5 + LIBERO shared autonomy

A reproducible local setup for LeRobot's Pi0.5 policy on the vanilla LIBERO
benchmark, plus a shared-autonomy study: a person (or a synthetic operator)
steers the policy through its flow-matching denoising, and the study compares
how much of the operator's intent each steering method lets through. It uses
the published
[`lerobot/pi05_libero_finetuned`](https://huggingface.co/lerobot/pi05_libero_finetuned)
checkpoint by default.

```text
env.sh                               shared environment (sourced by run.sh)
run.sh                               shared launcher: setup | interactive | experiment | <command>
configure_libero.py                  one-time LIBERO configuration (run by `run.sh setup`)
config.py                            YAML/CLI settings for both runners
session.py                           one loaded policy + LIBERO scene + operator input + live view
teleop.py                            SpaceMouse/keyboard readers, the readout (corruption, noise), the synthetic operator
live_view.py                         the browser page: camera stream, status, keyboard, trial buttons
reproducibility.py                   per-trial seeds, initial states and layouts
interactive.py                       the REPL
experiment.py                        the scripted trial runner: every study's trials, any scene
demos.py                             demonstrations: trials kept for training, as recorded and as the trainers read them
train/train_user_module.py           calibrates a MARS user module for one user's readout
train/train_task_module.py           trains a MARS task module on demonstrations
train/finetune_expert.py             fine-tunes the action expert on them (the task module's baseline)
experiments/user_study.sh            the user study, unattended (with user_study_pick.py, user_study_report.py)
experiments/obstacle_study.sh        the obstacle study, stage by stage
configs/interactive.yaml             REPL settings
configs/base.yaml                    the settings every study file extends
configs/study_*.yaml                 the studies (see Experiments); configs/users/ their users, configs/trials/ fixed trial lists
notebooks/analyze.py                 loading, tables, paired tests, per-trial metrics, plots, a study's report
```

The steering methods themselves live in
[`lerobot.policies.steering`](../../../../src/lerobot/policies/steering/): the
two shared modes are its `SteeringPolicy` over pi0.5 (the policy the cursor
example runs too), given the operator's command in the batch once per chunk.
The corruption and the noise are the shared operator readout
([`lerobot.teleoperators.readout`](../../../../src/lerobot/teleoperators/readout.py),
the cursor's `Readout` in 3-D). A scene's obstacles are lerobot's too
([`lerobot.envs.libero_scene`](../../../../src/lerobot/envs/libero_scene.py),
taken by `LiberoEnv(scene=...)`).

## Install

From the repository root:

```bash
./examples/pi05/mars/libero/run.sh setup
```

This installs the locked `pi` and `libero` extras into `.venv`, writes a
non-interactive LIBERO config under `.cache/libero`, downloads
`lerobot/libero-assets` there and links the installed `hf-libero` package to
those project-local assets. Both `.venv` and `.cache` are ignored by git;
re-running setup is safe.

`run.sh` is the launcher for everything else: `run.sh interactive`,
`run.sh experiment`, or `run.sh <any command>` (such as `lerobot-eval` or
`jupyter`) inside the example's environment. Every form sources `env.sh`, which
sets `LIBERO_CONFIG_PATH`, `MUJOCO_GL=egl`, `HF_HUB_CACHE` and `MPLCONFIGDIR`
to paths under `.cache/` unless you have set them yourself, and runs from the
repo root under `uv run` with the `pi` and `libero` extras. `HF_HOME` is left
alone so your `hf auth login` credential applies.

Pi0.5 needs a CUDA GPU with a working driver; it is too large for a practical
CPU rollout. Its PaliGemma tokenizer is gated: accept the license on the Hub
and run `hf auth login` once. Every process re-checks the tokenizer against the
Hub at start-up, so the token must be valid — an expired one fails with a 401 —
or, with everything cached, set `HF_HUB_OFFLINE=1` to skip the check.

## Smoke evaluation

Batch evaluation is plain `lerobot-eval` run through `run.sh`. This evaluates
task 0 of LIBERO-Spatial for one episode and downloads the checkpoint on first
use:

```bash
./examples/pi05/mars/libero/run.sh lerobot-eval \
  --output_dir=examples/pi05/mars/results/libero_sim/eval \
  --policy.path=lerobot/pi05_libero_finetuned \
  --policy.n_action_steps=10 \
  --policy.compile_model=true \
  --env.type=libero \
  --env.task=libero_spatial \
  --env.task_ids='[0]' \
  --eval.batch_size=1 \
  --eval.n_episodes=1 \
  --env.max_parallel_tasks=1
```

The first rollout may spend several minutes compiling the model; pass
`--policy.compile_model=false` to skip that. For the four standard suites with
10 episodes per task, drop `--env.task_ids` and set
`--env.task=libero_spatial,libero_object,libero_goal,libero_10 --eval.n_episodes=10`.
`--policy.path` accepts a local checkpoint directory as well as a Hub id.

## Interactive prompting

```bash
./examples/pi05/mars/libero/run.sh interactive
```

loads the policy once, opens the live view (`http://localhost:8765`) in your
browser when a display is available — VSCode forwards the port — and drops into
a REPL. The page shows the camera stream, the policy's per-step action vector
(end-effector deltas and gripper command) and, in the teleop modes, the held
keys and gripper state. A tab already polling the port is reused rather than
opened again, and it reconnects by itself when the next run on that port
starts, so a chain of runs keeps a single tab.

Type an instruction (or press Enter for the scene's built-in one) to run a
rollout in the current scene; each rollout is also saved as an MP4 under
`examples/pi05/mars/results/libero_study/interactive/`. `tasks` lists the suite's scenes,
`task <suite> <id>` switches scene, `quit` exits. Settings can also come from
`configs/interactive.yaml` (`run.sh interactive --config`); the command
reference is `interactive.py --help`.

Besides the default `mode policy` (model-only control), four teleop modes let
you drive or steer the arm with a 3Dconnexion SpaceMouse and/or the keyboard.
The policy denoises each action chunk in 10 flow-matching steps; the two
shared-autonomy modes differ in where your command enters that schedule.

- `mode teleop` — you drive x/y/z and the gripper; the model is not involved.
  A synthetic operator turns the hand too (its planned rotation); the devices
  give no rotation.
- `mode shared_flow_control [tau] [lambda]` (**FC**, shared flow control, Kao
  et al. 2026) — while you are pushing, your translation, scaled by `ic_gain`
  into the noise prior's units (a full push writes `ic_gain` sigma; `action`
  writes it in the checkpoint's action units instead), is written into the
  translation dims of the first `tau` of the chunk's 50 steps of `x_t` at the
  start of each of the first `lambda` of the 10 denoising steps; the flow itself
  runs unmodified. `lambda` 1 (the default) writes the initial condition only,
  Kao et al.'s method; 0 is the policy alone; more re-writes as the flow
  proceeds. `tau` null writes the whole chunk;
  with `lambda` 1 and `ic_gain: action` that is the arm the human pilot ran. The
  executed action is entirely the model's output.
- `mode shared_flow_reversal_steering [n]` (**FRS**, Flow Reversal Steering,
  [Tang et al. 2026](https://arxiv.org/abs/2606.13675)) — while you are
  pushing, a reference chunk that servos in your direction at uniform velocity
  is integrated _backward_ through the policy's own velocity field for `n` of
  the 10 steps; the forward flow then runs from that latent instead of random
  noise. With all 10 steps (the default) this is the paper's method: the
  reference goes all the way to noise and you get the policy's action mode
  nearest your intent. Any `n < 10` is a **partial reversal**, this example's
  own variant that the paper does not have: the reference is taken to
  `t = n/10` and denoised back in `n` steps, so most of what is executed is the
  reference itself (about 85% of the command at `n = 1`). Only what you command
  survives the reversal: the rotation and gripper dims, the padding dims and
  every step beyond `pinned_steps` (default: the executed prefix) are delegated
  to the policy — fresh noise for a full reversal, the unsteered flow's state at
  `t = n/10` for a partial one. This is Tang et al.'s noise-space in-painting
  (App. D.1), but the paper pins fewer steps than it executes: a 5-step
  reference (`action_repeats`) in a 15-step chunk, 10 of them executed, so the
  policy fills in half of what runs. Our default pins every executed step;
  `control.pinned_steps` sets another prefix (5 is that interface's ratio; in the
  paper's own LIBERO runs the reference covers its whole 10-step chunk, all of it
  executed, and rotation and gripper stay in the reference instead of being
  handed back: `control.operator_dims=[translation,rotation,gripper]` keeps them;
  the reference then holds the model's last gripper command).
  A steered chunk costs `10 + n` velocity evaluations against 10 for FC or an
  unsteered chunk. After each rollout the REPL prints how many chunks were
  steered and how far the executed translation landed from the reference (in
  action-std units). The mechanics are documented in the
  [steering module](../../../../src/lerobot/policies/steering/).

Idle input means pure policy in every shared mode. Input sources (both active
at once; the SpaceMouse wins while deflected):

- **SpaceMouse** — read directly from `/dev/hidraw`, no extra install; x/y/z
  from the stick, any button toggles the gripper. Connected the first time you
  switch to a teleop mode; without one, the mode works with the keyboard alone.
- **Keyboard** — captured by the live-view page (click it to give it focus):
  <kbd>↑</kbd><kbd>↓</kbd><kbd>←</kbd><kbd>→</kbd> move forward/back/left/right,
  <kbd>PgUp</kbd>/<kbd>PgDn</kbd> (or <kbd>W</kbd>/<kbd>S</kbd>) move up/down,
  <kbd>Space</kbd> toggles the gripper, hold <kbd>Shift</kbd> for full speed
  (keys move at half speed by default). Arrow directions follow the SpaceMouse
  axis tuning in `teleop.py`, so `↑` moves the arm like pushing the stick
  forward.

## Perturbing the operator

Three ways to make the operator's command less than perfect, and one to keep
what is left of it undistorted:

- **Translation noise** — `--translation-noise STD` (or `noise STD` in the REPL) adds
  independent Gaussian noise to Δx, Δy and Δz whenever the command is sampled
  while you are commanding (once per chunk in FC/FRS, once per control step in
  teleop); `0` (the default) is off.
- **Command corruption** — `control.corruption` in a config (or
  `--corruption FILE` / `corruption FILE` in the REPL) left-multiplies your
  Δx/Δy/Δz by a fixed 3×3 matrix `M` before it reaches the policy, or runs it
  through a curl field:

  ```yaml
  corruption: null                      # off
  corruption: {rotation_z_deg: 20}      # rotate the commanded direction about z
  corruption: {scale: [1, 1, 1]}        # per-axis gain
  corruption: {M: [[..3 rows..]]}       # literal (bare rows work too)
  corruption: {curl: 20, tau: 0.1}      # a curl field (1/s, + = clockwise in x-y) on a command with inertia tau (s)
  corruption: {quantize: axes}          # a keypad: the command snapped to the axis of its largest component, at its own length
  ```

  The curl field is the cursor project's dynamic corruption: the served command
  is a velocity driven by your push, `dv/dt = (u − v)/tau + curl·R·v`, stepped
  once per control step (`dt`, default 0.05 s) from rest at every trial. A held
  push comes out turned clockwise by `atan(tau·curl)` and slowed by
  `1/sqrt(1 + (tau·curl)^2)`; the field keeps evolving while you are idle, but an
  idle push is served as is. A curl never lengthens a command, so `translation_gain:
auto` is 1.

- **Reversal adapter (MARS)** — `control.reversal_adapter` (or
  `--reversal-adapter FILE` / `adapter FILE` in the REPL) only affects
  `shared_flow_reversal_steering`; FRS with an adapter is **MARS** (Modular
  Adapters for Reversal Steering, the method this example used to call FRS-RA).
  An adapter has up to two modules: a **user module**, which multiplies the
  velocity field of the reverse integration only (`x_t += h · U · v`), so only
  the latent the forward flow starts from changes, and a **task module**, an
  affine map of the velocity in both directions, which reshapes every chunk the
  policy produces. The user module is a fixed 7×7 **environment-space** matrix
  `F` or a learned `U(x_t, t)` (see [Training a MARS user module](#training-a-mars-user-module)).
  Nothing is inverted by default: `F` is not `M⁻¹`, and a rotation adapter
  rotates the reversal field in the stated sense; `corruption_inverse` is there
  for the curl field, whose steady-state map stands in for `M`.

  ```yaml
  reversal_adapter: null                              # plain FRS
  reversal_adapter:                                   # MARS-U, fixed F
    translation: corruption                           # copy M from control.corruption (error if that is null)
    orientation: zero                                 # identity | zero (missing blocks are identity)
    gripper: zero
  reversal_adapter: {translation: corruption_inverse} # M^-1 (a curl's steady-state map inverted)
  reversal_adapter:
    translation: {rotation_z_deg: 40}                 # or {scale: [...]}, or a 3x3 literal
  reversal_adapter: {F: [[..7 rows..]]}               # literal
  reversal_adapter: {learned: examples/pi05/mars/checkpoints/adapters/libero_sim/<user>/d<k>/user.pt}      # MARS-U, learned
  reversal_adapter: {user: {learned: u.pt}, task: t.pt}                 # MARS: user + task module
  reversal_adapter: {user: {translation: corruption}, task: t.pt}       # a fixed F with a task module
  ```

  Before applying `F` to normalized velocities the steering policy converts it to
  `S⁻¹ F S`, where `S` is the diagonal matrix of action standard deviations
  (velocities have no mean offset); learned modules work in the normalized space
  directly. The matrices and the module paths are saved in the run config.

- **Translation gain** — `control.translation_gain` turns the operator's command down so
  that the corruption can never push it into the env's `[-1, 1]` clip. The
  command is first limited to unit length, keeping its direction (a stick
  pushed on several axes at once can otherwise reach √3), and then multiplied
  by the gain. `auto` picks the largest gain that cannot clip, 1 / the most the
  corruption can lengthen a command (its largest singular value); a number in
  `(0, 1]` is accepted only if it
  cannot clip either. `null` (the built-in default) leaves the command as it
  is, clip included; every shipped config sets `auto`, and in the REPL an
  `auto` gain follows each `corruption` command. The price is speed: with gains up to 4 the gain is 0.25, so an
  unscaled axis tops out at a quarter of full speed, and the idle threshold
  (0.05 in env units) then sits at a fifth of the stick's travel. The recorded
  raw command is the one after the gain.

A file loaded with `--corruption FILE` / `--reversal-adapter FILE` (or live in
the REPL) holds the same spec forms at its top level.

## Experiments

`run.sh experiment` runs scripted, recorded trials from a YAML config with the
same policy, live view and modes as the REPL. Each trial draws a task from the
configured scene, shows **you** the task, and lets you attempt it with the VLA
in the configured shared-autonomy mode. A bare file name is looked up under
`configs/`:

```bash
R=./examples/pi05/mars/libero/run.sh
$R experiment --config base.yaml --dry-run   # validate + print the schedule, run nothing
$R experiment --config base.yaml             # one block of n_trials
```

### The prompt vs. the task

The **human** is always shown the scene's real instruction ("put the bowl on
top of the cabinet"). The **VLA** only ever receives the config's `prompt`,
which defaults to the deliberately uninformative `"do something"` — the policy
contributes manipulation priors while the operator supplies the intent through
the steering command. `prompt: task` gives the VLA the scene's own instruction
instead, the conventional setup where both know the goal, and a prompt with
`{task}` in it puts the instruction there (`"{task}, avoiding any obstacles"`).

### Arms, overrides and sweeps

`configs/base.yaml` holds every setting the experiments share, each
with its default (FRS on LIBERO-Goal, the prompt "do something", no
corruption); the study files (`study_*.yaml`) extend it. An arm is the base
plus a few settings, given with `--set`:

- **FC**, shared flow control (Kao et al.): `control.mode=shared_flow_control`,
  with `tau` null, `lambda` 1 and `ic_gain: action` from the base. Its depth is
  `tau`, in chunk steps.
- **FRS**, Flow Reversal Steering without an adapter: the base's own mode.
  Swept over `n_reversal_steps`: only `n = 10` is the published method, every
  `n < 10` cell is a partial reversal (see [Interactive prompting](#interactive-prompting)).
- **MARS** with a fixed user module (MARS-U, formerly FRS-RA):
  `control.reversal_adapter={translation: corruption, orientation: identity, gripper: identity}`.
  `F`'s translation block is the known corruption `M` and its other blocks are
  identity, so the only difference from FRS is `M` applied to the reversal's
  translation.
- **MARS** with a learned user module:
  `control.reversal_adapter={learned: examples/pi05/mars/checkpoints/adapters/libero_sim/<user>/d<k>/user.pt}`
  (trained as below).
- The policy alone: `control.mode=policy`, with the arm's prompt the **floor**
  of every comparison, with `--set prompt=task` its **ceiling**.
- A corruption: `control.corruption={rotation_z_deg: 20}` (the operator's
  command rotated 20° about z before the policy sees it) or
  `{scale: [2, 1, 1]}` (x twice as sensitive as y and z). A `--set` replaces
  the base's `null` whole, and a later `--set` an earlier one.

The depth of each method (FC's `tau`, the reversal arms' `n_reversal_steps`) is a sweep variable rather than a file. `--set KEY=VALUE`
overrides any YAML key (dotted path, value parsed as YAML) and `--sweep KEY=V1,V2,...`
runs one block of `n_trials` per value with a single policy load:

```bash
$R experiment --config base.yaml --set control.mode=shared_flow_control --sweep control.tau=5,10,25,50
$R experiment --config base.yaml --set control.mode=shared_flow_control --sweep control.ic_gain=1,2,3,5    # Kao's gain, once per condition
$R experiment --config base.yaml --set 'control.corruption={rotation_z_deg: 20}' --sweep control.n_reversal_steps=1,2,4,6,8
$R experiment --config study_users_rotation.yaml --set control.mode=shared_flow_control --sweep control.tau=5,10,25,50   # a study user
```

Each block gets its own run
directory named after the file and the overrides in force, e.g.
`20260903_101500_study_users_rotation_mode-shared_flow_control_tau-5/`, and its
`config.yaml` lists the overrides under `overrides`. `--name ARM` names the
block instead (`<timestamp>_<ARM>/`): an arm of a study is the study file plus a
few `--set` items under one name, which the records carry as `arm`. Keys that
would need a different policy or scene (`policy.*`, `scene.environment` and the
obstacles, `server.port`, `operator`) cannot change between blocks.

### Scenes

A study file's `scene:` names the tasks its trials are drawn from, and may add
to their scenes. Everything but `suite` and `task_ids` is optional.

```yaml
scene:
  suite: libero_goal
  task_ids: [1, 8] # the tasks a trial is drawn from: its goal and its instruction
  environment:
    1 # every trial runs on this task's environment and initial states, with the
    # drawn task's goal and instruction (tasks that share a scene, as LIBERO-Goal's)
  shapes: # bodies built from primitives, by name
    post:
      radius: 0.028 # footprint, m: what the placement rules measure
      geoms:
        - {
            type: cylinder,
            pos: [0, 0, 0.057],
            size: [0.028, 0.057],
            rgba: [0.26, 0.54, 0.55, 1],
          }
  obstacles: # fixed bodies; a touch is recorded, they cannot be pushed
    - { name: post, shape: post, between: [akita_black_bowl_1, flat_stove_1] }
    - { name: ketchup, object: ketchup, scale: 1.2, at: [0.05, 0.12] }
    - {
        name: pot,
        object: moka_pot,
        scale: 0.8,
        region: [[-0.10, 0.00], [0.10, 0.20]],
      }
  contact: [robot, akita_black_bowl_1] # touching an obstacle with any of these voids the trial
  clearance: { margin: 0.012, carried: 0.05 }
  fixtures: avoid # or `ignore`: an obstacle may stand in a fixture's volume
```

An obstacle's body is a `shape` or an `object` of LIBERO's own catalogue
(ketchup, milk, moka_pot, the mugs, the books, wine_bottle, ...), at `scale`
(default 1). Its place is `at` a point of the table (world x, y in metres;
with `relative_to: <object>` an offset from that object), `between` two things
of the scene (on their line, a fraction `along` it, default `[0.38, 0.62]`, at
most `within` metres to either side, by default near enough to block what is
carried along the line), or somewhere in a `region`. A drawn place is redrawn
until the obstacle stands clear of every route's ends, of every other
obstacle's route and of the obstacles already placed, and touches nothing,
neither an object nor a fixture (the stove's plate, the cabinet, the rack); a
fixed place that cannot stand is an error. `fixtures: ignore` lets an obstacle
stand in a fixture's volume, as the obstacle study's layouts were drawn (the
simulator reports no contact between two fixed bodies, so its first scripts
did not see them). The draws come from the trial's `layout_seed`; a trial's
`assignment` can swap obstacles between places. The rules and their numbers
are in
[`lerobot.envs.libero_scene`](../../../../src/lerobot/envs/libero_scene.py).
`contact` defaults to the robot and the thing the task moves.

With `scene.environment` a drawn schedule runs every scene once per task of
`task_ids`, one after the other (so `n_trials` is a multiple of their number),
and the records of one scene share everything but the goal. A study whose
trials are fixed lists them instead: `experiment.trials: <file>` (a JSON list
of trials under `configs/trials/`, each with its task, initial state, seeds,
`layout_seed` and `assignment`). A list runs whole; `--n-trials N` on the
command line takes its first N (a smoke run). `experiment.held_out: <file>`
names a trial list whose initial states a drawn schedule may not start from:
the obstacle study holds out its evaluation's, so demonstrations cannot be
recorded on them.

### Configuration

Everything lives in the YAML file you pass to `--config`. Unknown keys are
rejected and a key set to `null` keeps the built-in default, so a typo fails
immediately instead of silently doing nothing. The run's name is the config
file's stem plus any `--set`/`--sweep` values.

| Key                                  | Default                                             | Meaning                                                                                                                                                                                              |
| ------------------------------------ | --------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `experiment.n_trials`                | `10`                                                | Number of trials                                                                                                                                                                                     |
| `experiment.seed`                    | `0`                                                 | Seeds task order, per-task initial-state permutations, and independent environment, policy, synthetic-operator and noise streams                                                                     |
| `experiment.task_order`              | `random`                                            | `random` (uniform, with replacement), `shuffled` (permuted blocks, each task once per block), `sequential` (cycle in order)                                                                          |
| `experiment.first_occurrence`        | `0`                                                 | Each task's trials start at this occurrence of its initial states: `5` continues where a 5-per-task run stopped, so a development and a test split share no state within a pass                      |
| `experiment.output_dir`              | `examples/pi05/mars/results/libero_sim/experiments` | Parent of the run directory                                                                                                                                                                          |
| `experiment.trials`                  | `null`                                              | A JSON list of trials run in place of a drawn schedule (as given, or under `configs/`); it runs whole unless `--n-trials` asks for its first trials                                                  |
| `experiment.held_out`                | `null`                                              | A trial list whose initial states a drawn schedule may not start from                                                                                                                                |
| `experiment.demo_prompt`             | `"{task}"`                                          | The instruction a trial kept by `--record-demos` is trained under                                                                                                                                    |
| `carry`                              | `null`                                              | The route around the obstacle on the bowl's way (`demonstrator.py`): the synthetic operator pushes along it while it carries the bowl, the demonstrator drives it. Requires `operator: policy`       |
| `demonstrator`                       | `false`                                             | A scripted carry along `carry`'s route between pi0.5's reach and place (`demonstrator.py`); simulator knowledge, for recording demonstrations only                                                   |
| `scene.suite`                        | `libero_goal`                                       | LIBERO suite (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`, `libero_90`, `libero_100`)                                                                                              |
| `scene.task_ids`                     | `null`                                              | Task pool to draw from; `null` = every task in the suite                                                                                                                                             |
| `scene.environment`                  | `null`                                              | The task whose environment and initial states every trial runs on, each with its own task's goal and instruction; `null` = each task on its own (see [Scenes](#scenes))                              |
| `scene.obstacles`                    | `null`                                              | Fixed bodies added to the scene, with `scene.shapes`, `scene.contact` and `scene.clearance` (see [Scenes](#scenes))                                                                                  |
| `prompt`                             | `"do something"`                                    | Instruction handed to the VLA; the literal `task` uses the scene's own instruction                                                                                                                   |
| `policy.path`                        | `lerobot/pi05_libero_finetuned`                     | Hub id or local checkpoint directory                                                                                                                                                                 |
| `policy.revision`                    | `null`                                              | A Hub checkpoint's commit, loaded from that commit's snapshot; `null` = its latest                                                                                                                   |
| `policy.action_expert`               | `null`                                              | A fine-tuned action expert (`finetune_expert.py`'s `expert.pt`) executes in place of the checkpoint's; the synthetic operator keeps the checkpoint's own                                             |
| `policy.n_action_steps`              | `10`                                                | Actions executed per predicted chunk                                                                                                                                                                 |
| `policy.compile`                     | `false`                                             | `torch.compile` the model (slow first trial, faster after)                                                                                                                                           |
| `control.mode`                       | `shared_flow_reversal_steering`                     | `policy`, `teleop`, `shared_flow_control`, `shared_flow_reversal_steering` — see [Interactive prompting](#interactive-prompting)                                                                     |
| `control.tau`                        | `null`                                              | `shared_flow_control`: chunk steps (of 50) the command is written into; `null` = the whole chunk                                                                                                     |
| `control.lambda`                     | `1`                                                 | `shared_flow_control`: denoising steps at whose start it is written (1 = the initial condition, Kao et al.; 0 = policy alone)                                                                        |
| `control.ic_gain`                    | `action`                                            | `shared_flow_control`: the command's scale in the noise prior (a full push writes `ic_gain` sigma), or `action` for the checkpoint's action units                                                    |
| `control.zeroed_dims`                | `[]`                                                | `shared_flow_control`: dim groups (`rotation`, `gripper`) set to 0 in the steps the command is written into; Kao et al. on LIBERO zero rotation                                                      |
| `control.n_reversal_steps`           | `null`                                              | `shared_flow_reversal_steering` only: denoising steps the reference is reversed through; `null` = all the way to noise                                                                               |
| `control.pinned_steps`               | `null`                                              | `shared_flow_reversal_steering` only: leading chunk steps the reference pins, the rest is the policy's; `null` = the executed steps                                                                  |
| `control.translation_noise`          | `0.0`                                               | Std of the Gaussian noise added to the x/y/z command at every read, the operator resting or not                                                                                                      |
| `control.rotation_noise`             | `0.0`                                               | Std of the Gaussian noise added to each axis of the rotation command; only teleop mode executes that command                                                                                         |
| `control.gripper_noise`              | `0.0`                                               | Std of the Gaussian noise added to the gripper command, which is then served as its sign (open or close); only teleop mode executes it                                                               |
| `control.translation_gain`           | `null`                                              | Scale on the operator's command that keeps the corruption out of the clip: `null` (off), `auto` or a number in `(0, 1]` — see [Perturbing the operator](#perturbing-the-operator)                    |
| `control.max_steps`                  | `null`                                              | Rollout length; `null` = the suite's own episode length                                                                                                                                              |
| `control.corruption`                 | `null`                                              | Matrix spec applied to the operator's command, `{curl: b, tau: s}` for a curl field or `{quantize: axes}` for a keypad — see [Perturbing the operator](#perturbing-the-operator)                     |
| `control.reversal_adapter`           | `null`                                              | MARS adapter spec for `shared_flow_reversal_steering`: a fixed `F`, `{learned: path}` or `{user: ..., task: ...}` — see [Perturbing the operator](#perturbing-the-operator)                          |
| `control.operator_dims`              | `[translation]`                                     | Which dim groups the operator commands (`translation`, `rotation`, `gripper`); the rest of the reversed reference is delegated to the policy                                                         |
| `operator`                           | `human`                                             | `human` (SpaceMouse / keyboard) or `policy` — see [Synthetic operator](#synthetic-operator)                                                                                                          |
| `policy_operator.update_every_steps` | `null`                                              | Environment steps between synthetic intent queries; `null` uses `policy.n_action_steps`. Requires `operator: policy`                                                                                 |
| `policy_operator.delay_steps`        | `0`                                                 | Environment steps from observing the scene to delivering that synthetic command                                                                                                                      |
| `policy_operator.let_go_cosine`      | `null`                                              | Under a steering arm (FC, FRS, MARS) the operator rests (zero command) for the next update while the robot's executed motion heads with its intent at this cosine or more; `null` = it always pushes |
| `server.port`                        | `8765`                                              | Live view port                                                                                                                                                                                       |
| `server.headless`                    | `false`                                             | No live view: no page, no frame stream, no browser tab; for runs of the synthetic operator (the study files set it), refused with a human operator                                                   |

`--n-trials`, `--seed`, `--output-dir` and `--port` are aliases for the
corresponding `--set`. `--name ARM` names the block and `--record-demos DIR`
keeps its successes that touched nothing as demonstrations
(see [Obstacles](#obstacles-a-task-module)).

### Running a session

Experiments reset once per trial, to an explicit initial-state ID and
environment seed: the single `seed` draws each task's initial states from a
seeded permutation (reshuffling after a complete pass) and seeds the policy,
operator and noise streams separately, so the assignments are the same
in every block and at every depth. Different seeds can reuse states; they do
not define disjoint development/evaluation sets by themselves.

For each trial the terminal prints the trial number, the scene, **your** task
and the VLA prompt; the live view shows the reset scene with both. While the
run waits for you, two buttons appear under the status line: **Start trial**
starts the rollout and **Skip trial** skips it without recording anything. The
terminal takes no input; `Ctrl+C` there ends the run, keeping everything
recorded so far. Drive with the SpaceMouse and/or the keyboard exactly as in
the REPL — clicking a button also gives the page keyboard focus. The rollout
ends on success, on the episode limit, or at `control.max_steps`.

### What gets recorded

Each run creates `<output_dir>/<YYYYmmdd_HHMMSS>_<config stem>/` containing:

| File            | Contents                                                                                                                                                                    |
| --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `config.yaml`   | The resolved configuration, the trial schedule and seeds, and the corruption / adapter **matrices themselves** — the run is self-describing even if you later edit the YAML |
| `trials.jsonl`  | One JSON object per trial, appended as it finishes                                                                                                                          |
| `trial_XXX.npz` | Per-step arrays for trial `XXX`                                                                                                                                             |
| `trial_XXX.mp4` | The rollout video (30 fps)                                                                                                                                                  |

`trials.jsonl` fields: `trial`, `arm` (the block's name), `suite`, `task_id`, `task_description`,
`vla_prompt`, `operator`, `policy_operator`, `operator_dims`, `mode`,
`tau`, `lambda`, `ic_gain`, `translation_noise`, `translation_gain` (the gain in force, `null` when
off), `corruption`, `reversal_adapter` (a short label
of the spec, e.g. `rotation_z_deg=20`, or the loaded file's name; `null` when
off), `corruption_matrix` and `reversal_adapter_matrix` (the 3×3 `M` and 7×7 `F`
in force on that trial, `null` when off), `success`, `mode_expressed` (the scene element that moved most — an object
or an articulation joint such as `wooden_cabinet_1_middle_level` — or `null`
when nothing moved: the behaviour the policy actually expressed, whether or not
it was the task), `moved` (every element that moved, with its displacement in m
or joint units), `steps`, `duration_s`, `user_reads` (how many times the
operator input was sampled), `video`, `steps_file`, `finished_at`, the reset
identity (`init_state_id`, `env_seed`, `policy_seed`, `operator_seed`,
`input_noise_seed`, `pair_id`, `initial_state_hash` — the hash fingerprints the
settled simulator positions, velocities and actuator state), and the mode's
steering statistics (`guided_steps`, or `n_reversal_steps`, `steered_chunks` and
`reconstruction_error_mean`). In a scene with obstacles or a shared environment
the reset identity also holds `layout_seed` and `assignment` (each when the
trial has one: a drawn schedule has no `assignment`), and the record
what the trial did there: `violation` (an obstacle was touched), `joint`
(`success` without a touch), `first_contact` (the control `step`, the `obstacle`,
what touched it (`with`: `robot` or the object), the touching `geom` and `link`,
whether the moved object was `grasped`, the `finger_positions`), `picked`
(objects picked up, in order), `max_lift_m`, `goals_met` (the tasks of the
scene whose goal held at the end), `obstacles` (where each stood), `on_the_way`
(the obstacle on the route to this trial's goal) and `image_hash` (the two
views at reset: arms that met the same scene agree on it). With
`--record-demos`, `demonstration` names the file a kept trial went to.

`trial_XXX.npz` arrays, one row per control step:

| Array                                                                                 | Shape                      | Contents                                                                                                                                                                           |
| ------------------------------------------------------------------------------------- | -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `t`                                                                                   | `(T,)`                     | Seconds since the rollout started                                                                                                                                                  |
| `action`                                                                              | `(T, 7)`                   | The env action actually executed: `Δx Δy Δz Δroll Δpitch Δyaw gripper`                                                                                                             |
| `user_translation`                                                                    | `(T, 3)`                   | The operator command **as consumed** — after the corruption matrix and the translation noise                                                                                       |
| `user_translation_raw`                                                                | `(T, 3)`                   | The same command **before** corruption and noise, i.e. the operator's true intent                                                                                                  |
| `user_gripper`                                                                        | `(T,)`                     | Operator gripper command (−1 open, +1 close)                                                                                                                                       |
| `user_reads`                                                                          | `(T,)`                     | How many times the input was sampled during that step; `0` = the policy did not consult it (the flow modes read once per chunk)                                                    |
| `policy_translation`                                                                  | `(T, 3)`                   | What the policy would have executed on its own: for a steered chunk, the chunk it produced from the same observation and noise without the operator; otherwise the executed action |
| `oracle_translation`, `operator_translation`                                          | `(T, 3)`                   | Synthetic operator only: its latest computed command, and the one currently delivered (NaN for a human)                                                                            |
| `operator_command_age_steps`, `operator_query_count`                                  | `(T,)`                     | Synthetic operator only: age of the delivered command (−1 before the first delivery) and cumulative queries                                                                        |
| `eef_pos`, `eef_quat`                                                                 | `(T, 3)`, `(T, 4)`         | End-effector pose the policy saw at that step                                                                                                                                      |
| `gripper_qpos`                                                                        | `(T, 2)`                   | Gripper joint positions                                                                                                                                                            |
| `joint_pos`                                                                           | `(T, 7)`                   | Arm joint positions                                                                                                                                                                |
| `reward`, `terminated`, `truncated`                                                   | `(T,)`                     | Environment response                                                                                                                                                               |
| `object_names`, `object_pos`                                                          | `(K,)`, `(T, K, 3)`        | Every scene object / fixture and its position before each step (the state the action was applied to)                                                                               |
| `articulation_names`, `articulation_qpos`                                             | `(J,)`, `(T, J)`           | Every non-robot slide / hinge joint (drawers, knobs, doors) and its value before each step                                                                                         |
| `corruption_matrix`, `reversal_adapter_matrix`, `translation_gain`                    | `(3, 3)`, `(7, 7)`, scalar | The `M`, `F` and translation gain in force on this trial; NaN when off                                                                                                             |
| `task_description`, `vla_prompt`, `mode`, `task_id`, `success` and the reset identity | scalars                    | Trial identity, so a single `.npz` stands alone                                                                                                                                    |

Missing robot-state fields are recorded as `NaN` rather than aborting a trial.
Loading a trial is just:

```python
import json, numpy as np

trials = [json.loads(line) for line in open(run_dir / "trials.jsonl")]
z = np.load(run_dir / "trial_000.npz")
z["user_translation_raw"], z["action"], z["eef_pos"], bool(z["success"])
```

### Synthetic operator

`operator: policy` (or `--set operator=policy`) replaces the SpaceMouse and
keyboard with the policy itself: the same checkpoint is queried with the
scene's **real** instruction, the translation of its planned chunk (mean over
the executed prefix, clipped like a stick) becomes the operator's command, and
that command goes through the same corruption, noise and recorders as a
person's. The executing policy still only sees the arm's prompt. Trials start
without waiting for the button and the 20 Hz pacing is dropped, so a block
runs unattended.

By default the operator is queried at every chunk boundary and delivers
immediately — the _immediate oracle_: task-aware, precise, no reaction delay.
`policy_operator` slows it down to something closer to a person on a
SpaceMouse:

```yaml
operator: policy
policy_operator:
  update_every_steps: 20 # new intent once per second at 20 steps/s
  delay_steps: 4 # delivered 0.2 s after observing the scene
```

It holds the preceding command until delivery, starts idle with the gripper
open, and resets its queue every trial. With `let_go_cosine` (the obstacle
study sets 0.5; the user study's operator always pushes) it watches what the
robot executes: when the robot's mean executed
translation since its last update heads with its new intent at that cosine or
more, it lets go for the next update (zero translation and rotation, its
gripper kept), as a person stops pushing while the robot does the right thing.
The readout still serves its noise then, so the steering acts on a noisy rest.
Under teleop it never lets go, since nothing else moves the robot. This models intent update timing, not
the hardware's sampling rate; the numbers are assumptions, not a validated
human model, and the underlying policy still supplies privileged task
knowledge. FC and FRS consume one command per 10-step chunk, so a command
generated at step 0 and delivered at step 4 is first consumed at step 10:
delays 1 through 10 give the same consumption schedule, and a dense sub-chunk
delay sweep repeats equivalent conditions. Profiles must not be pooled:
`load_runs` refuses to mix synthetic timing profiles and tags every trial with
`operator_profile`. The `oracle_translation`, `operator_translation`,
`operator_command_age_steps` and `operator_query_count` arrays (above) show
what the operator computed versus what the policy actually consumed
(`user_translation_raw` with `user_reads`).

### User study

The study of the MARS user module on LIBERO-Goal, as the paper reports it
([`experiments/user_study.sh`](experiments/user_study.sh); the rounds before it
are in the
[design](../../../../docs/superpowers/specs/2026-11-14-mars-libero-user-study-design.md)
and the repository's history). The released `lerobot/pi05_libero_finetuned` is
told "do something", the synthetic operator's command says which goal is meant
(the policy told the task, its plan read at every chunk, always pushing), and
three users corrupt that command, read at translation noise 0.063. The study
plays LIBERO-Goal's six tasks a translation command can express (1, 4, 5, 6, 7,
8); the other four (0, 2, 3, 9) serve the user modules' calibration.

| Study file                  | User (`configs/users/`)                                                |
| --------------------------- | ---------------------------------------------------------------------- |
| `study_users.yaml`          | the cell itself, no corruption                                         |
| `study_users_rotation.yaml` | decoding error: one random 3-D rotation of 60°, drawn from seed 0      |
| `study_users_lowdof.yaml`   | low-DOF control: the vertical component dropped (`{scale: [1, 1, 0]}`) |
| `study_users_lag.yaml`      | misperception and delay: a lag-and-turn field (`{curl: 2, tau: 0.5}`)  |

```bash
U=./examples/pi05/mars/libero/experiments/user_study.sh
"$U" --dry-run                         # every job's settings and trials, nothing run
"$U"                                   # everything, unattended: modules, tuning, picks, test
USERS=rotation GPUS=1 WORKERS=3 "$U"   # one user on the second GPU, three runs at a time
./examples/pi05/mars/libero/run.sh python examples/pi05/mars/libero/experiments/user_study_report.py
```

Per user the launcher trains two user modules (`train/train_user_module.py`,
below: one calibration of 20 watched rollouts on tasks 0, 2, 3, 9 through the
user's readout, a module for reversal depth 1 and one for depth 2 on the same
states), tunes every method on each task's first 5 start states (30 trials a
run), and tests at the tuned settings on each task's 11th to 20th (60 trials an
arm). The picks ([`user_study_pick.py`](experiments/user_study_pick.py)) and
the bar were stated before any run: a baseline's knob takes the larger value on
a tie, MARS the shallower depth and then the shorter prefix; MARS is to lead
both tuned baselines by 15 points or more pooled, each with a paired p below
0.05. [`user_study_report.py`](experiments/user_study_report.py) prints each
user's modules (their open-loop check), tuning runs, picks, test and paired
comparisons (exact McNemar on the shared resets).

The baselines are their papers' methods, each with its one knob tuned per user,
as on the cursor. FRS (Tang et al.) keeps the full reversal and tunes the pinned
prefix (`control.pinned_steps` over 5, 10, 25, 50). FC (Kao et al.) writes the
initial condition only (`lambda` 1) with rotation set to 0 in the steered steps
(`control.zeroed_dims: [rotation]`, their LIBERO recipe) at gain 1.5 (their
LIBERO value) and tunes `tau` (5 to 50). MARS runs FRS with the user's module
over depth 1, 2 and the same prefixes; FRS without a module at MARS's tuned
depth and prefix is the ablation. What differs from the papers' own LIBERO
runs: the checkpoint (lerobot's conversion, fine-tuned, with 50-step chunks and
mean/std action statistics, against openpi's 10-step chunks and quantiles),
rotation and gripper handed back to the policy in FRS, the command's own length
written in FC (theirs is a unit direction), and a policy that knows the tasks
but is not told which.

The launcher runs several experiments at a time (`GPUS`, default `"0 1"`;
`WORKERS` a GPU, default 4; a worker takes the next run as it finishes one, and
three workers a GPU take the trainers first). Results go to `ROOT` (default
`examples/pi05/mars/results/libero_sim/replication/users/<user>/{tune,test}/`),
the modules to `MODULES` (default
`examples/pi05/mars/checkpoints/adapters/libero_sim/<user>/d<depth>/`), and each
launch's logs and code state to `ROOT/logs/`.

### Training a MARS user module

`train/train_user_module.py` calibrates a learned user module for one operator readout,
the cursor project's recipe ported to pi0.5. It collects states at chunk
boundaries and labels each with the operator's chunk `L` under the real task,
the push that chunk implies (the `PolicyOperator` rule) through the arm's
readout (its corruption or curl, then noise at every read), the reference chunk
`a_bci` FRS builds from that served command, and `z_L`, `L` reversed through the
goal-free field (the arm's prompt). The module `U(x_t, t)` then minimizes the
field regression `U(x_t, t) P(x_t, t) = z_L − a_bci` along `x_t = (1 − t) a_bci +
t z_L`, so that a full reversal of what the readout delivered lands on the latent
of what the operator meant.

The states come from two kinds of rollout. `--episodes N` rolls out the
task-prompted policy. `--open-episodes N` rolls out the policy under the arm's
own prompt, unsteered, with the synthetic operator watching it and pushing or
resting by the arm's let-go rule (`--open-steps` keeps that many control steps
of each); a state's label is then the chunk the operator planned there and its
push the one it would deliver, zero where it rests. Task-prompted states alone
teach a module to discard the command, because there the policy's own plan
already is the label; with the let-go rule the operator pushes only where the
robot heads wrong. Commands get noise of std `sigma ~ U(--sigma)` through the
arm's readout, drawn anew at every batch or once per state with
`--frozen-noise` (as a recorded session has it). `--states <file>` reuses an
earlier run's states for any arm: the rollouts and the frozen draws do not
depend on the user, and the commands are served again through the arm's own
readout.

The log reports, on held-out states, what the rollouts' steering would execute
(`FlowReversalSteering`, the executed prefix pinned) at each of `--val-depths`:
the cosine between the executed steps' mean translation and the operator's
push, for the policy's own plan from the same noise (`plan`), FRS on the
user's command (`none`), the same through the module (`user`), FRS on a
faithful readout's command with the same noise draw (`clean`) and on the push
itself (`ideal`). It splits the states by whether the plan disagrees with the
push (`d<depth>_off_*`), agrees (`d<depth>_on_*`) or the operator rests,
scored there against what it means (`d<depth>_rest_*`), and reports each
group's mean executed length per step (`d<depth>_<group>_len_*`). A module
repairs the command if `off_user` moves from `off_none` toward `off_clean`
without a shorter `len_user`; one that only weakens the steering raises
`on_user` alone.

```bash
python examples/pi05/mars/libero/train/train_user_module.py \
    --config configs/base.yaml --set 'control.corruption={rotation_z_deg: 20}' \
    --out examples/pi05/mars/checkpoints/adapters/libero_sim/<user>/d<k> --episodes 20 --steps 3000      # ~45 min on one GPU
$R experiment --config base.yaml --set 'control.corruption={rotation_z_deg: 20}' \
    --set 'control.reversal_adapter={learned: examples/pi05/mars/checkpoints/adapters/libero_sim/<user>/d<k>/user.pt}' --sweep control.n_reversal_steps=2,4,6,8,10
```

The trainer takes the arm's readout and ignores its reversal adapter, so it starts
from the arm file that names the module it is about to write. `--set KEY=VALUE`
overrides the file as in `experiment.py`; calibrating on other scenes than the
arm evaluates on is `--set scene.suite=libero_spatial` (and `scene.task_ids`).
The episodes cycle through the tasks, each pass from a task's next initial
state. Calibration commands are served by the rollouts' rule: noise at every
read, an idle command included.

**The module's ranks.** Three options set how flexible `U` is; their defaults
are the module as it was, and a fresh module is the identity under every setting:

- `--step-rank r` (default: unset, every chunk step's 7×7 matrix free): every
  step's matrix is `I + Σ_k c_{s,k} B_k` over `r` 7×7 matrices shared by the
  chunk, the coefficients per step (`r = 49` spans every matrix).
- `--cross-step-rank q` (default 0: none): a rank-`q` coupling between the
  chunk's steps on top of the per-step matrices,
  `ṽ_s = A_s v_s + U_s Σ_s′ V_s′ᵀ v_s′`, `U` zero-initialized. Its head on the module's hidden layer has
  `2 · H · n_c · q` outputs (`n_c` the coupled dims): at pi0.5's `H = 50` with all
  7 dims, **700 · q** outputs, i.e. 700 · q · (256 + 1) weights at the default
  width (180 k at q = 1).
- `--cross-step-dims` (default: all 7): the dims the coupling covers, names from
  `ACTION_DIMS` or indices, e.g. `dx,dy,dz` or `0,1,2` (`n_c = 3`: 300 · q
  outputs); the other dims get no cross-step term. Only with `--cross-step-rank`.

The options are saved in `user.pt`'s config (only when they differ from the
defaults), and every place that loads a user module for steering
(`reversal_adapter: {learned: ...}` or `{user: ...}`, `AdapterModules.load_module`)
rebuilds it from that config: there is nothing to set at run time.

The checkpoint carries its kind (`user`), config and meta (corruption, policy,
prompt). A task module (`kind: task`) is trained by `train/train_task_module.py`, from the
executing policy's own camera tokens (the next section).

**A note on partial reversals.** With `n_reversal_steps` < 10 this example runs
the forward flow from `t = n/10` in `n` steps of the policy's own step size
(since commit `b199239a`); the cursor project still runs it in `10 − n` steps,
which its notes flag as the reason `n = 9` fails there. Tuned depths do not
transfer between the two schedules.

### Obstacles: a task module

The study of the MARS task module on LIBERO. The bowl of LIBERO-Goal goes on the
stove (task 1) or on the plate (task 8), with a utensil holder on one straight
route from the bowl and a pepper mill on the other. The scene is a spec in the
study file ([`configs/study_obstacles.yaml`](configs/study_obstacles.yaml), see
[Scenes](#scenes)): both tasks run on task 1's environment, so the two
destinations meet the same scene. The operator knows the destination. The
executing policy is told "put the bowl somewhere, avoiding any obstacles", so
the command alone says where the bowl goes and only the cameras say what stands
in the way. A trial counts when the bowl is placed where it was asked and
neither the robot nor the bowl touched an obstacle on the way, a contact that
comes and goes within one control step included (`joint` in the records).

Two models are trained on the same demonstrations and steered by the same
operator:

- **MARS-T**, a task module on the frozen policy
  ([`train/train_task_module.py`](train/train_task_module.py)). It reads the
  policy's own tokens of the two camera views after the language model has read
  images and instruction together (`token_source: pi05_cameras`,
  `camera_stage: post`, from the prefix pass the action expert attends to), and
  gives a 3×3 matrix and a bias per chunk step for the policy's translation
  velocity. 227,212 parameters. Load it with
  `control.reversal_adapter: {task: <task.pt>}`.
- **The fine-tuned action expert**
  ([`train/finetune_expert.py`](train/finetune_expert.py)): pi0.5's action
  transformer and its projections (`PI05Policy.action_expert_parameters`),
  430,098,464 parameters, the vision-language backbone frozen. Run it with
  `policy.action_expert: <expert.pt>`; the synthetic operator keeps the
  checkpoint as loaded, so a fine-tuned arm is steered by the same operator as
  the others.

Both train on 50-step chunks under the instruction that names the destination
("put the bowl on the stove, avoiding any obstacles"), on the same examples at
every update: one replan from each (goal, rescue) group of the demonstrations.
The task module is fitted by flow matching on the demonstrated translations
with a pull toward the identity map (`LearnedTaskModule.field_loss`), the
expert with pi0.5's own loss.

**The demonstrations** are trials kept as data, in
`examples/pi05/mars/results/libero_sim/obstacles/demos/`: one `<trial>.npz` per
trial and a `dataset.json` naming them ([`demos.py`](demos.py) has the format).
`experiment.py --record-demos DIR` keeps every trial of a run that placed the
bowl without a touch, whatever arm drove it, under the study file's
`experiment.demo_prompt`; the driver's `demos` stage records the frozen policy
under FRS, steered by the operator, on the scene's first initial states. The
evaluation's states start at the 31st, so at most 60 such trials exist (30
scenes, both destinations each), and the study file's `held_out` refuses a
schedule that reaches further. A dataset row names its trial and the arm that
drove it, and the same trial of the same arm is not kept twice. The paper's
files also hold `rescue` demonstrations, trials that touched an obstacle and
were replayed with the translation of one ten-step prefix changed until they
went through; that search belonged to the pilots (the notes below) and is not
rebuilt. `--budget N --draw K` trains on N of a folder's demonstrations, the
same number from each (goal, rescue) group (a recorded set has two groups, the
paper's four, so an update holds two examples where the paper's held four, and
a budget needs N/2 kept trials per destination); `--dataset FILE` trains on
the ones a file names.

```bash
O=./examples/pi05/mars/libero/experiments/obstacle_study.sh
"$O" demos                                  # record demonstrations (N trials, default 40)
"$O" train                                  # per budget (8, 16, 32, 48): task.pt and expert.pt, 62.5 updates per demonstration
"$O" evaluate                               # MARS-T under FRS, the fine-tuned expert under FRS and under FC: 64 trials each
BUDGETS="32" DRAWS="0 1 2 3" "$O" report    # each run's summary, and the four draws pooled
"$O" modules                                # one user module per user (rotation, lowdof, lag) at noise 0.2
BUDGETS="16" "$O" users                     # the arms, MARS-U and MARS through each user's readout
BUDGETS="8" ARMS=frs "$O" evaluate --dry-run   # print an arm's trials and settings, run nothing
```

A run is one draw of a budget, `n<budget>_s<draw>`. The script takes one GPU
(`GPU=1`), runs a stage's steps one after the other and keeps what is already
there: a model that exists is not trained again, and an arm with its 64 records
is not run again (one stopped short is set aside under `incomplete/` and starts
over). `BUDGETS`, `DRAWS`, `USERS` and `ARMS` pick its steps.

**The evaluation** is 64 trials, listed in
[`configs/trials/obstacles.json`](configs/trials/obstacles.json): 16 initial
states of the scene that no demonstration starts from, each with two layouts of
the obstacles (the holder and the mill swap places between them), each layout
for both destinations. Every arm and user meets the same 64 scenes, image for
image, and two trials of opposite destinations share one. The operator is the
synthetic one of the user study, here letting go while the robot heads where it
means. An arm is a study file (`study_obstacles.yaml`, or a user's
`study_obstacles_<user>.yaml`: FRS at depth 4 over a pinned prefix of 10) plus
a few settings under the arm's name (`experiment.py --name <arm> --set ...`,
the driver's `arm_sets`):

| Arm           | Settings over the study file                                                                     |
| ------------- | ------------------------------------------------------------------------------------------------ |
| `frs`         | none: the frozen policy under FRS                                                                |
| `mars_t`      | `control.reversal_adapter={task: <run>/task.pt}`                                                 |
| `ft_frs`      | `policy.action_expert=<run>/expert.pt`                                                           |
| `ft_fc`       | the same under FC as the user study runs it (gain 1.5 sigma, `tau` 10, rotation set to 0)        |
| `mars_u`      | `control.reversal_adapter={user: <user>/user.pt}`                                                |
| `mars`        | `control.reversal_adapter={user: <user>/user.pt, task: <run>/task.pt}`                           |
| `mars_t_told` | `mars_t` with nobody steering (`control.mode=policy`, `prompt="{task}, avoiding any obstacles"`) |
| `ft_told`     | `ft_frs` with nobody steering: the policy is told the destination the same way                   |

The users are the user study's three, each at translation noise 0.2; `evaluate`
reads the command without corruption at noise 0 (its folder is
`no_corruption`). A user's module is calibrated as the user study's are (other
tasks, no obstacles, "do something"), at this study's noise and prefix.

| Where (under `examples/pi05/mars/`)                            | What                                                                          |
| -------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| `results/libero_sim/obstacles/demos/`                          | the demonstrations (`<trial>.npz`, `dataset.json`)                            |
| `checkpoints/adapters/libero_obstacles/<run>/`                 | `task.pt`, `train_log.json`                                                   |
| `checkpoints/policies/libero_obstacles/<run>/`                 | `expert.pt`, `train_log.json`                                                 |
| `checkpoints/adapters/libero_obstacles/users/<user>/`          | `user.pt` and the trainer's log                                               |
| `results/libero_sim/obstacles/<run>/<user>/<timestamp>_<arm>/` | the arm's run, as every run of `experiment.py` ([above](#what-gets-recorded)) |
| `results/libero_sim/obstacles/<run>/<user>/summary.{json,md}`  | `report`: counts per arm, and paired differences over the same trials         |

`train_log.json` holds the demonstrations used, the parameter count, and the
loss and the seconds elapsed every 100 updates. The report
(`notebooks/analyze.py report <run folders> --compare mars_t:ft_frs ...`) counts
per arm the trials placed, those that touched, `joint`, `joint` per destination
and per obstacle on the way, and the scenes in which both destinations were
reached; a paired difference comes with a 95% interval from resampling the 16
initial states, since the trials of one are not independent.

**Research notes: the pilots (2026-11-26 to 2026-12-07).** This study is the
last of a line of pilots whose scripts are in the repository's history (commit
`fa2c6a99`, this folder), not here:

- a marker disk and then the solid utensil holder on one route, with a
  waypoint teacher's demonstrations (`train_visual_task.py`);
- the camera tokens before against after the language model as the module's
  input (its `camera-pilot` stage); everything since reads them after;
- the gripper's place in the overhead view as an extra input, and corrective
  demonstrations (`holder_factorial.py`);
- replaying the approach to a contact and changing one prefix
  (`holder_interventions.py`), where the `rescue` demonstrations come from;
- the two-obstacle scene with paired goals (`paired_obstacles.py`,
  `two_obstacle_pilot.py`, `route_validation.py`) and an audit of the
  demonstrations (`demo_audits.py`);
- training on whole trajectories against the action expert
  (`full_route_training.py`, `replicate_shared_control.py`), which became the
  study above, with the three users (`two_obstacle_users.py`) and a pilot that
  samples the approach to an obstacle more often (`approach_study.py`).

Three options of `lerobot.policies.steering` that only the pilots used went
with them: a task module that ignores its scene tokens (`mask_scene`), the
gripper's projection into the overhead view (`gripper_projection`) and another
view's tokens handed to the module (`adapter_camera_tokens`). A checkpoint
saved with one of the first two no longer loads.

### Composition: the user module and the task module together

The study of MARS's two modules together on LIBERO. The paper shows them apart
on this benchmark (the user module in the user study, the task module on the
obstacle scene with an uncorrupted command) and together only on the cursor.
Here the pair steers the obstacle study's two-obstacle bowl scene under the
user study's three users, beside each module alone and the baselines, all on
the same trials. The design is
[`docs/superpowers/specs/2026-12-10-libero-composition-study-design.md`](../../../../docs/superpowers/specs/2026-12-10-libero-composition-study-design.md).
Nothing in it has been run yet.

The readouts are rotation (a fixed 60 degree rotation), lowdof (the vertical
axis dropped) and lag (a lag-and-turn field), each at translation noise 0.063
at every read, and the readout with no corruption at noise 0.063. The task
module is trained with rotation's user module only, so lowdof and lag test the
pair without co-training.

**The files.**

- [`configs/study_composition.yaml`](configs/study_composition.yaml) is the
  cell. It takes the obstacle study's scene with layouts that avoid the
  fixtures, tells the policy "do something" and keeps the user study's
  operator, which always pushes, made to go around the obstacle (`carry:`);
  alone it is the readout with no corruption at noise 0.063. `study_composition_{rotation,lowdof,lag}.yaml` add a user, and
  `study_composition_demos.yaml` runs the demonstrator.
- `configs/trials/composition_{demos,tune,test}.json`, drawn by
  [`experiments/composition_trials.py`](experiments/composition_trials.py),
  hold 24 initial states and 96 trials for the demonstrations, 10 and 40 for
  tuning, 16 and 64 for the test (the states of `obstacles.json`, its layouts
  drawn again). No two lists share a state, and `experiment.held_out` refuses a
  run that reaches into the test's.
- [`demonstrator.py`](demonstrator.py) records the demonstrations.
- [`experiments/composition_study.sh`](experiments/composition_study.sh) runs
  one stage per gate, and
  [`experiments/composition_report.py`](experiments/composition_report.py)
  writes each stage's report and the line the next stage reads.

**The stages.** Each one is started by hand, on the author's go, and ends in a
report written to `ROOT/report/<stage>.md`. `DEPTHS` comes from gate 1's last
line and `BETA` from gate 2's.

```bash
C=./examples/pi05/mars/libero/experiments/composition_study.sh
GPUS=1 "$C" gate1                           # user modules d4 and d10; FRS with no corruption and MARS-U per user, 40 tuning trials a run
GPUS=1 "$C" demos-pilot                     # the demonstrator on the first 16 demonstration trials, nothing recorded
GPUS=1 "$C" demos                           # the demonstrator on all 96, the kept trials recorded into ROOT/demos
DEPTHS="1 4" GPUS=1 "$C" gate2              # draw 0's task modules (beta 0.03, 1 and 0) and expert; MARS with rotation and with no corruption
DEPTHS="1 4" BETA=0.03 GPUS=1 "$C" gate3    # draws 1 and 2, every arm tuned per user, each user's picks on the 64 test trials
DEPTHS="1 4" BETA=0.03 "$C" gate3 --dry-run # every job's command and the report's, nothing run
```

**The gates** were stated before any run.

| Gate | Bar                                                                                                                                                                                                                            | Below it                         |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------- |
| 1    | MARS-U places the bowl, touch or not, in 24 of 40 tuning trials for at least two users at some prefix; a depth where that holds is kept                                                                                        | `STOP`, the design's fallbacks   |
| 2    | 24 kept demonstrations per destination before any training, then `joint` in 28 of 40 for MARS with rotation at some depth, prefix and beta; the beta with the higher best cell is kept (0.03, the cursor's, on a tie)          | the demonstrator revised, `STOP` |
| 3    | per user, MARS leads the best of FC, FRS and their fine-tuned versions by 15 points with the paired 95% interval above 0, and leads MARS-U and MARS-T with the interval above 0; composition when both hold for lowdof and lag | reported as it stands            |

**The runs.** A tuning run's name carries its knobs. Depth 10 is the full
reversal (`control.n_reversal_steps=null`); the MARS family's prefixes are 10,
25 and 50, FRS's 5, 10, 25 and 50, FC's tau 5, 10, 20, 30, 40 and 50.

| Run                         | Settings                                                                             |
| --------------------------- | ------------------------------------------------------------------------------------ |
| `frs_d<D>_p<P>`             | FRS at depth D over a pinned prefix of P (gate 1, no corruption)                     |
| `mars_u_d<D>_p<P>`          | the user module alone                                                                |
| `mars_d<D>_p<P>_b<B>`       | the user module with the task module trained at beta B                               |
| `mars_ref_d<D>_p<P>`        | the user module with the task module of beta 0, the obstacle study's recipe          |
| `ft_mars_u_d<D>_p<P>`       | the user module on the fine-tuned action expert                                      |
| `fc_tau<T>`, `ft_fc_tau<T>` | FC (gain 1.5 sigma, rotation set to 0) on the frozen policy or the fine-tuned expert |
| `frs_p<P>`, `ft_frs_p<P>`   | FRS at the full reversal, the same two ways                                          |

Tuning uses draw 0's task modules and expert. The picks follow the user study's
rules on `joint` (most trials, a baseline's larger knob on a tie, the MARS
family's shallower depth and then shorter prefix). At the test, `mars`,
`mars_t` (the task module alone at `mars`'s depth and prefix), `mars_ref`,
`ft_fc`, `ft_frs` and `ft_mars_u` run once per draw as `<arm>_s<k>`, each draw
with its own 32 demonstrations and training seed (`--draw k --seed k`), and
`mars_u`, `fc` and `frs` run once. `notebooks/analyze.py report --demo-draws`
pools an arm's draws, counts them per draw, and pairs it trial by trial with
each trial's mean over its draws.

| Where                                                   | What                                                                                                                                     |
| ------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `ROOT/<readout>/tune/<time>_<run>/`                     | the tuning runs, per readout (`rotation`, `lowdof`, `lag`, `uncorrupted`)                                                                |
| `ROOT/<user>/test/<time>_<arm>/`                        | the test runs                                                                                                                            |
| `ROOT/demos_pilot/`, `ROOT/demo_runs/`, `ROOT/demos/`   | the pilot, the demonstration runs and the kept demonstrations                                                                            |
| `ROOT/report/<stage>.md`, `ROOT/logs/<stage>/`          | the reports; each job's log, `times.txt` and `code_state.txt`                                                                            |
| `MODULES/users/<readout>/d<D>/`                         | the user modules this study trains (d4 and d10 per user, every kept depth with no corruption); the users' d1 and d2 are the user study's |
| `MODULES/task/d<D>_b<B>_s<k>/`, `MODULES/task/b0_s<k>/` | the task modules                                                                                                                         |
| `EXPERTS/s<k>/`                                         | the fine-tuned action experts                                                                                                            |

`ROOT` is `examples/pi05/mars/results/libero_sim/composition`, `MODULES`
`examples/pi05/mars/checkpoints/adapters/libero_composition` and `EXPERTS`
`examples/pi05/mars/checkpoints/policies/libero_composition` unless the
environment says otherwise. The launcher runs `WORKERS` jobs per GPU of `GPUS`
(4 on GPU 1 by default), the first `TRAINERS` of them taking the trainings
first. A model on disk is kept, and so is a run with all of its trials launched
at the settings this launch would give it (its `launch_sets.txt`). A run at
other settings (other picks, another `BETA`) is set aside under `superseded/`
and one stopped short under `incomplete/`, and both are run again. The
demonstration runs are made again on every launch, the previous ones and
`ROOT/demos` set aside first. A training that fails leaves `failed` in its
folder so the runs waiting for it stop, and a launch whose jobs need a model
that is neither on disk nor made by one of its trainings is refused before it
starts.

**The demonstrator** stands in for a skilled person demonstrating. pi0.5, told
the task, reaches and grasps. Once the bowl is held and lifted with an obstacle
on its route, a script carries it up, past the obstacle with a clearance on the
side away from the other obstacle and the fixtures, to a hand-back point, and
pi0.5 places it from a fresh chunk. The script reads the simulator's state
(where the obstacles stand, whether the bowl is held), which is simulator
knowledge and not part of the method. No module's training reads it. The
trainers see the demonstrations it leaves, stored under "do something", and
the readout's served command. A study file turns it on with
`demonstrator: true` (in `control.mode: policy`, `prompt: task`). Its route is
the study file's `carry:` block, tuned on the pilot, where the target is three
quarters of the trials kept.

**The test's operator** goes around the obstacle too, as the cursor's expert
does. It is the user study's operator, the policy told the task with its plan
as the command, until the bowl is held and lifted with an obstacle on its
route. From then on it pushes along the demonstrator's route (the `carry:`
block, `CarryIntent` in `demonstrator.py`) toward the first waypoint the bowl
has not passed, at the carry's pace, with rotation still and the gripper
closed. Past the hand-back point, or 150 steps into the carry, it follows the
plan again. The readout corrupts and noises that push like any other. The
route is read from the simulator, standing in for the person's eyes.

**The task module's reversal term.** `train/train_task_module.py` takes three
flags for it. `--reversal-weight B` is the paper's beta in
L = L_FM + beta L_FR + lambda_id (||A - I||² + ||b||²), `--user-module` the
training user's frozen `user.pt` (its depth is the term's, the full reversal
when it has none) and `--user-readout` that user's study file (its corruption,
gain and noise). In training the user is a person who goes around the
obstacles: at each example the user's push is what the demonstration does next
(`operator_command` on the actions it executed from there), and the readout
serves it with the noise drawn afresh. The test's user goes around them too
(above). Then the
demonstration is reversed to the module's depth through the task-adapted flow,
and the user module applied to the task-adapted velocity has to carry the
served command to that point. Each log entry gains `fr`. Without the flags the
trainer is the obstacle study's recipe, unchanged.

**Disk.** The user modules' calibration states are linked from the user
study's folders, not copied. The rest stays under 10 GB. The runs come to about
0.2 MB a trial and a task module to about a megabyte, so the three fine-tuned
experts dominate; measure the first one (`EXPERTS/s0`) before gate 3 trains two
more.

## Analysis

[`notebooks/analyze.py`](notebooks/analyze.py) loads every run directory
that contains a `trials.jsonl` and tags each trial with the run's method
(`FC`, `FRS`, `MARS`, `policy (floor)`, `policy (ceiling)`), depth and
operator:

- `find_runs(root)` / `load_runs(run_dirs)` — the runs under `root` that
  recorded a trial, and their `trials.jsonl` + `config.yaml` as one `DataFrame`
  plus a dict of configs.
- `summary_table(trials, by, metric)` — per group of columns: `n`, the value
  and a 95% interval — the rate with a Wilson interval for a binary metric, the
  mean with a t interval otherwise. `best_depth` is the per-method view.
- `paired_test(trials, by, a, b, pair_on=None, metric)` / `paired_comparisons`
  — a paired test on matching `pair_id` values with verified identical
  initial-state hashes (duplicate or unverified pairs fail): McNemar's exact
  test for a binary metric, the Wilcoxon signed-rank test for a continuous
  one; both report `p`.
- `best_vs_best(trials)` — each steering method at its best depth on the given
  trials, the paired tests between them, and those trials (selection and test
  on the same data: optimistic for every method alike);
  `plot_best_vs_best(selected, ax, metric)` draws any metric on them as a bar
  per method with a significance-starred bracket per pair.
- `build_report(run_dirs, metric, comparisons)` / `report_markdown`, and from
  the shell `analyze.py report RUN_FOLDER... [--metric joint] [--compare A:B ...]
[--out PATH]` — the report of a study whose trials carry a scene's outcome
  (the obstacle study's): per arm (a run's `arm`; several run folders of one arm
  are pooled) the trials, successes, touches and the metric, per task and per
  obstacle on the way, and the scenes in which every task's trial met it; per
  comparison the trials gained and lost, the difference in points and its 95%
  interval from resampling the initial states. Trials pair within a parent
  folder, on `pair_id`, and must agree on the scene's hashes.
- `task_targets` / `task_goals` — which scene element each task is about (what
  the ceiling anchor's successes move most) and where it ends up.
- `wrong_target(trials, targets=None)` — per trial, whether what moved most was
  a scene element other than the task's target (the wrong object in the basket);
  NaN where the target is unknown. Give a frame without the ceiling anchor the
  targets of the stage that ran it (`suite_task_targets`). It cannot see the
  right element put in the wrong place, so it under-counts on LIBERO-Goal, whose
  tasks share the bowl.
- `trial_metrics(trials)` — per-trial metrics from the `.npz` arrays, one read
  per trial: operator engagement (fraction of steps commanding, speed,
  corruption shift, gripper, reads), intent agreement (the cosine between the
  executed translation and the raw vs. the corrupted command), path length and
  efficiency, time to success, task progress against the goal set, and the
  measured authority below. `success_over_time` gives the fraction of trials
  done by step _k_, the censoring-safe view of trial time.
- `step_authority(action, policy, command)` — **user authority** per step:
  with `a` the executed translation, `p` the policy's own plan
  (`policy_translation`) and `r` the operator's command, the barycentric
  coordinate of `a` on the segment from `p` to `r`, `⟨a − p, r − p⟩ / ‖r − p‖²`
  clipped to [0, 1]; policy authority is its complement (swapping `p` and `r`
  gives exactly `1 −` it). 0 whenever the operator is idle or the policy runs
  alone, 1 under teleop. `chunk_authority` takes it per action
  chunk over the steps where the operator pushed, and `trial_metrics` reports
  the mean over a trial's pushing chunks as `user_authority` — what the
  readout delivered while in use (`user_authority_all_steps` is the per-step
  mean over every step, which idle time dilutes). Depth is the knob; this is what it delivered, and
  it is the x-axis of every comparison — equal depths are not equal authority
  across methods (FC's counts steps the operator controls, FRS's steps the
  policy denoises freely).
- `plot_metric(trials, ax, metric, x="user_authority")` — distinct markers per method:
  any per-trial metric against the measured authority (each method/depth cell
  at its mean, with faint 95% intervals on both axes) or against `depth`
  (connected in depth order). Use `legend=False` for a shared figure legend;
  `plot_success_over_time` draws the time curves. Every plot colours a method
  the same way (`METHOD_COLORS`, a colourblind-safe triple for the steered
  arms, neutral for the anchors) and follows `paper.mplstyle`.

## Fine-tuning

A basic Pi0.5 LIBERO fine-tuning job can be launched with:

```bash
uv run --locked --extra pi --extra libero lerobot-train \
  --dataset.repo_id=HuggingFaceVLA/libero \
  --policy.type=pi05 \
  --policy.pretrained_path=lerobot/pi05_libero \
  --policy.dtype=bfloat16 \
  --policy.gradient_checkpointing=true \
  --policy.compile_model=true \
  --policy.device=cuda \
  --output_dir=examples/pi05/mars/checkpoints/policies/libero_train \
  --job_name=pi05_libero_train \
  --steps=6000 \
  --batch_size=1
```

Increase the batch size or use distributed training according to available
VRAM. The published LeRobot result used an effective batch size of 256 on eight
H100 GPUs; the command above deliberately starts with a safer per-process batch
size of 1.

## Troubleshooting

- **401 at the PaliGemma tokenizer** — the `hf auth login` token expired;
  log in again, or set `HF_HUB_OFFLINE=1` when everything is cached.
- **"SpaceMouse unavailable"** — not plugged in, or `/dev/hidraw*` is not
  readable; the mode still works with the keyboard.
- **Keys do nothing** — the browser page needs focus (it shows an orange hint
  until you click it), and a deflected SpaceMouse overrides the keyboard.
- **The arm wanders or goes the wrong way while I hold a direction** — check
  `noise` and `corruption` in the REPL (both are shown in the live view when
  active); `noise 0` and `corruption off` disable them.
- **`shared_flow_reversal_steering` behaves oddly** — check `adapter`; a
  non-identity `F` changes the reversal. `adapter off` restores the plain
  method.
- **A pause every ten steps** — that is the policy's denoising pass at each
  chunk boundary (~200 ms for FC, more for FRS, which adds the reversal), not
  per-step overhead; the steps in between are paced to 20 Hz.
  `policy.compile: true` roughly halves it (measured 351 → 179 ms with the
  synthetic operator's two passes) at the cost of a few minutes of compilation
  in the first trial of each process; `compile` is recorded in the run config.
- **Port already in use** — pass `--port`.
- **First rollout very slow with `--compile`** — expected; compilation takes a
  few minutes and the `No valid triton configs` messages are harmless.
- **Rendering errors** — `env.sh` selects `MUJOCO_GL=egl`; try
  `MUJOCO_GL=osmesa` or make sure EGL drivers are installed.
