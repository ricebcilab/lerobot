# MARS on a Franka arm — design (v2)

Status: interface freeze for Phase A. Owner: lead. Implementers: subagents, one slice each, on their own
branches. This file is the contract; a slice that must change it reports the change instead of making it.

This example runs π0.5-DROID on an N-Droids Franka station through `c3po`, under teleop and six shared
commands (`fc`, `frs`, `mars-f`, `mars-u`, `mars-t`, `mars`; the last three need checkpoints from Phases B/C).
The methods are `lerobot.policies.steering`'s; this folder is plumbing. Replaces the `mars-franka` branch's
example, which drove its own clock and was never brought up.

## Non-goals (Phase A)

- No user-module training (Phase B), no task module, no scene tokens (Phase C).
- No prefetch, no `torch.compile`, no real-time chunking. A chunk pause every `n_action_steps` is expected
  and is measured by `probe`, not hidden.
- No trial protocol, success entry, or analysis. Phase A records nothing but the station's own dataset.
- No sim, no fake policy, no fake robot outside tests and `--dry-run`.

## The control model

**c3po owns the clock.** `robot.step(action)` sends the action and blocks until the station's next
observation; that is the control cycle. The loop never calls `time.sleep`, never counts ticks per action, and
never resends an action. The station is asked for the policy's action rate (`station.rate = 15.0`, one action
per control step), which is what the checkpoint was trained at.

One loop iteration:
```
obs (already in hand) -> command source -> method -> action8 -> obs = station.step(action8)
```
The first action of an episode is computed from the `reset()` observation.

**One action per cycle is the contract, and the drain keeps it.** The station applies at most one action
per cycle (`action = self.latest_action; self.latest_action = None`) and sends the observation *before*
applying that cycle's action, so the observation a client receives cannot reflect the action it sent to
get it: one cycle of inherent latency. `c3po.Robot.step` used to return the oldest observation queued
while the caller computed a chunk, so callers ran ahead and fired 3-5 actions within a millisecond
(8 after the first chunk); the station kept the last and dropped the rest, and the policy steered from a
2-5-cycle-old state. c3po's `fresh-step` branch makes `step` keep the contract: it drains the
observations queued before the send, sends one action, and returns the first observation received after
it. The loop relies on that guarantee.

**The chunk boundary is a pause in the command stream.** Computing a chunk takes 135 ms (autonomous),
260 ms (`fc`) or 322 ms (`frs`; the reversal adds ~60 ms), and the arm holds its last target for that
time. At `n_action_steps = 8` the pause comes every 533 ms. The checkpoint's own chunk is 15, so
`n_action_steps = 15` halves the pause frequency and doubles the compute budget (1000 ms of actions
instead of 533); the steered modes pin 8 of the executed steps, so their mix changes with it. The
shipped default stays 8: the synchronous path does not hide the pause (no compile, no real-time
chunking), and the async variant below is opt-in.

**The async variant overlaps the compute with the motion.** `[policy] prefetch = true` (see
`configs/franka-async.toml`) hands each chunk's compute to one worker thread: the loop executes the
installed chunk while the worker computes the next from an observation taken `d` cycles before the
switch, and at the switch it discards the first `d` actions (their cycles already passed) and
continues from index `d` — no blending. A chunk of `L` actions yields `L - d` usable ones and needs
`d` cycles of compute, so a continuous 15 Hz stream needs `L - d >= d`, i.e. `L >= 2d`; under FRS
`d` is about 5, which rules the 8-action chunk out, so the variant executes the checkpoint's own
15-action chunk (`n_action_steps = 15`, `pinned_steps = 15`). The schedule is dynamic — a chunk
records its observation tick and compute wall time, and the next prefetch starts
`d_est = ceil(seconds / period) + 1` cycles before the installed actions run out — and the first
chunk is synchronous at tick 0 (the initial pause is unavoidable). If `L < 2 d_est` the pipeline
cannot keep up: the loop starts the compute at the next tick anyway, warns once, and the following
switch waits for it; a chunk that is entirely stale is recomputed synchronously. The synchronous
path stays the default, so every existing run and record is unchanged.

## Units and the signal chain

| quantity | unit |
|---|---|
| SpaceMouse axes | deflection in [-1, 1] (raw counts / full scale, permuted by `source`, signed, scaled by `gain`) |
| twist | 3 linear (m/s) + 3 angular (rad/s) |
| joint velocity `qdot` | rad/s |
| **action unit** | the checkpoint's action scale: one unit commands a 0.2 rad target delta per control step at 15 Hz (a 3 rad/s target); the impedance loop realises 0.2-0.28 of that delta |
| normalized action | `(action - mean) / std`, the checkpoint's internal space (steering cores only) |

```
SpaceMouse 6 axes  (translation: command.translation_gain m/s at full deflection,
                    rotation:    command.rotation_gain rad/s at full deflection)
  -> twist6                        (m/s, rad/s)
  -> intent7 = IK(twist6, q)       damped least squares on the 6x7 geometric Jacobian,
                                   divided by ACTION_UNIT        [action units]
  -> served7 = clip(gain * F @ intent7 + sigma * eps, -1, 1)     [action units]
        F      = I + J+(q0) (M6 - I) J(q0), the fixed 7x7 corruption lift; I when corruption is off
        sigma  = noise * action_std, per joint                       (`readout.noise`, std units)
  -> method:
       teleop      action8 = [served7, gripper]                   (no policy)
       autonomous  action8 = policy.select_action(batch)          (no command)
       fc/frs/mars* command = served7 into SteeringPolicy.select_action(batch)
  -> action8 (8,) -> {arm}/joint_velocity = clip(action8[:7], -1, 1),
                      {arm}/gripper_position = 1.0 if action8[7] > 0.5 else 0.0
```

- **Why the corruption is lifted through `J(q0)`.** The command space is 7 joint velocities, but the
  operator only commands a 6-D twist whose image is a 6-D subspace that rotates with `q`. A 3x3 or 6x6
  matrix applied in the twist frame is pose-dependent in joint space, and the MARS user module cannot see
  `q`. Applying `M6` once, in the nominal commanded subspace at `q0`, makes the distortion a **fixed
  invertible 7x7** on the command: `F` is `M6` on `range(J+(q0))` and the identity on its orthogonal
  complement, so its exact inverse is `I + J+(q0)(M6^-1 - I)J(q0)`. The learning problem is then
  well-posed, which is the whole reason we chose command-space corruption.
- `J(q0)`'s linear block is rank 3 and the full 6-row block rank 6 (the arm is 7-DoF, one redundant dim).
- **`gain`** (`command.gain = "auto" | float`): `auto` is `1 / ||F||_2` when corruption is on, else 1.0, so
  the corrupted command cannot clip. Clipping is a nonlinearity that would break the lifting argument.
- **deadband** is in action units (`command.deadband`, shipped 0.0), not deflections: below it the operator
  counts as idle and the row gets the policy's own chunk (`SteeringConfig.deadband`). 0.0 means nothing is
  idle, so the interface's noise is present at rest too; that is the experiment's premise, not a bug.
- **`q0`** is `command.q0` (7 joint angles) when set, else the station's `reset()` pose, captured once at
  connect. `probe` prints it, and the session record names it.
- The **gripper** is the operator's in teleop (button: open/close) and **the policy's** in every shared mode
  (it is dim 7 of an 8-wide action; the command covers dims 0-6 only and the steering core delegates 7+).

### The interface is three layers

The **device** layer is the raw hidraw report: one 13-byte id 1 report on `/dev/hidraw8`, translation at
offset 1 and rotation at offset 7. The **interface** layer maps the device's six channels to the
operator's twist: `[spacemouse]`'s `source` (the permutation), `sign` (strictly ±1 sensor semantics),
`gain` (a per-channel sensitivity applied after the sign), `full_scale`/`rotation_full_scale` and
`tare`, plus `[command]`'s `translation_gain`, `rotation_gain`, `twist_length`, `deadband` and `q0`. The
**experiment** layer is `[readout]`'s corruption, noise and seed and the method knobs. `[readout]` is
the **corrupted condition**: no session runs it unless the operator asks with `--corrupted`, so the
clean readout (corruption off, noise 0) is every condition's default and the faithfulness baseline the
steering arms are checked against before the corrupted condition is layered on.

The middle layer belongs to the experiment, not to comfort. The cue speeds are the recorded deflections
× `translation_gain` (`cues.magnitudes`), and the trainer replays the readout from the config, so a
different permutation, sign, per-channel gain, command gain or readout is a different condition.
`interface.py` hashes those semantic fields; a states file records the digest, and `train-user` and
`validate-user` refuse a file collected under another interface (Phase B).

- **`translation_gain`** and **`rotation_gain`** (0.6 m/s and 1.0 rad/s shipped) set the command's
  magnitude in action units at full deflection, and hence its signal-to-noise ratio against
  `[readout] noise`. Freeze them per study.
- **`twist_length`** is the mixed-unit scale of the 6-row solve. On this 7-DoF arm it is inert: the
  damped solve's weighting cancels, `F7` is the same to float precision, and the command moves <0.1%
  between 0.2 and 1.0 (`test_bridge` pins it). It is a unit, not a feel knob.
- The per-channel **`gain`** is a sensitivity choice (the rz axis needed 1.5 on the shipped device),
  while the **sign** stays strictly ±1: a sensitivity in the sign array would conflate the two.

## Files

```
examples/pi05/mars/franka/
  DESIGN.md          this file
  README.md          runbook: exact commands, config, bring-up order, hardware facts (slice A6)
  config.py          TOML -> frozen dataclasses; unknown keys rejected; `null` does not exist in TOML,
                     so absent = default and `corruption = "none"` / `mode = "none"` are the explicit offs
  bridge.py          pure numpy: Jacobian, IK, units, corruption lift, readout   (no c3po, no torch)
  station.py         c3po port + fake: reset/step/close/record/download, obs -> raw batch dict, action dict
  policy.py          pi0.5 loading, normalization-statistics install, SteeringPolicy per mode, teleop action
  source.py          the operator's device: the DeflectionSource port, the SpaceMouse and a fake
  loop.py            the one control loop, the record loop, the per-tick trace line
  interface.py       pure: the semantic interface's SHA-256 (SpaceMouse mapping, [command], [readout])
  cli.py             `mars-franka <command>`: argument parsing, config load, composition root
  session.py         one station, one source, one load per task checkpoint, one Loop per line
  probe.py           prints what the station and the checkpoint actually are; moves nothing
  configs/franka.toml  the study config (station, cameras, policy, command, readout, steering, [modes.*])
  assets/droid/norm_stats.json   gitignored (assets/.gitignore); from openpi-assets (see assets/README.md)
  assets/user/, assets/task/     Phase B/C checkpoints (gitignored)
src/lerobot/scripts/mars_franka.py   console-script shim (examples/ is not an installed package)
tests/examples/pi05_mars_franka/     offline tests, one file per module above
```

## Module interfaces (frozen)

### `bridge.py` — pure numpy, no I/O, no c3po, no torch

```python
ARM_DIMS = 7
TWIST_DIMS = 6
ACTION_UNIT = 3.0  # rad/s per action unit: a 0.2 rad target delta per control step at 15 Hz

def geometric_jacobian(q: NDArray) -> NDArray          # (6, 7), linear rows then angular
def flange_pose(q: NDArray) -> NDArray                 # (3,), the Jacobian's reference point
def joint_velocity(twist: NDArray, q: NDArray, length: float = 0.2) -> NDArray  # (7,) rad/s
def action_units(qdot: NDArray) -> NDArray             # (7,), rad/s -> action units
def operator_command(twist: NDArray, q: NDArray, length: float = 0.2) -> NDArray  # (7,) action units
def corruption_lift(matrix6: NDArray, q0: NDArray, length: float = 0.2) -> NDArray  # (7, 7)
def lift_inverse(matrix6: NDArray, q0: NDArray, length: float = 0.2) -> NDArray    # (7, 7)
def matrix6_from_spec(spec, rng=None) -> NDArray       # (6, 6); the three families, block-diag with I3
def readout(intent7: NDArray, matrix7: NDArray | None, noise_std7: NDArray | None,
            gain: float = 1.0, rng=None) -> NDArray    # (7,) served, clipped to [-1, 1]
def nominal_pose(obs: dict, arm: str) -> NDArray       # (7,)
```
`length` is the mixed-unit scale of the 6-row solve: the angular rows of `J` *and* the angular part of the
twist are scaled by `length` (a symmetric weighting, `min ||S(J qdot - twist)||`), so metres and radians enter
the least-squares with the same weight and `J qdot = twist` is unchanged. Damping (`lambda = 1e-2`) is used in
`joint_velocity` only; `corruption_lift`/`lift_inverse` use the undamped Moore-Penrose right inverse of the
same scaled Jacobian, because the exact-inverse property below needs `J J+ = I6`. On this 7-DoF arm the
weighting cancels to float precision, so `length` is inert here: `F7` is the same and the command moves
<0.1% between 0.2 and 1.0 (`test_bridge` pins it). It is a unit, not a feel knob.
`matrix6_from_spec` accepts the repo's corruption grammar on the 3x3 translation block — `lerobot.teleoperators.readout.matrix_spec(spec, 3)`'s
forms: `{rotation_z_deg: d}`, `{scale: [sx, sy, sz]}`, `{M: rows}` (or bare rows), and `{random: {...}}` drawn
per trial from `rng` with LIBERO's semantics (`R(axis, angle) @ diag(gains)`, axis uniform on the sphere,
angle uniform in `rotation_deg`, gains log-uniform in `scale`). It lifts the block to 6x6 as `blkdiag(M3, I3)`
and rejects anything else (a curl or a quantize corruption has no matrix). Names follow LIBERO's: `M` is the
literal key, `rotation_z_deg` the 3-D rotation (`rotation_deg` is the 2-D plane's).
The Jacobian is copied from the hardware-validated implementation in `examples-from-unrelated-project/`
(mujoco_menagerie `panda.xml`, hinge about the *child* frame origin). Do not re-derive it.

### `station.py`

```python
@dataclass(frozen=True)
class StationManifest: arms: tuple[str, ...]; cameras: tuple[str, ...]; action_keys: tuple[str, ...]
                       control_rate: float

class Station(Protocol):
    manifest: StationManifest
    arm: str                                          # the single arm, validated
    def reset(self) -> dict[str, NDArray]
    def step(self, action8: NDArray) -> dict[str, NDArray]
    def close(self) -> None
    def cancel_episode(self) -> None                  # the recording loop's re-record
class RecordingStation(Station, Protocol):            # C3poStation; FakeStation is not one
    def record(self, name: str)                       # c3po's recording context manager
    def download(self, name: str, dest: Path) -> Path


class C3poStation:      # lazily imports c3po in __init__, so tests never need it
    def __init__(self, host: str, port: int, rate: float)
    # Station, plus:
    def record(self, name: str)          # c3po robot.recording(name) context manager
    def download(self, name: str, dest: Path) -> Path   # c3po robot.download_dataset, called before close()

class FakeStation:      # deterministic, for tests and --dry-run; records the actions it was sent
def action_dict(action8: NDArray, arm: str) -> dict[str, NDArray]
def observation_batch(obs: dict, *, arm: str, cameras: dict, task: str) -> dict
    # {"observation.images.base_0_rgb": float32 (3,224,224) in [0,1], exterior letterboxed,
    #  "observation.images.left_wrist_0_rgb": ... wrist ...,
    #  "observation.state": float32 (32,) = concat(joint_position (7,), gripper (1,)) then zeros,
    #  "task": task}
    # "observation.images.right_wrist_0_rgb" is OMITTED unless cameras["third"] names a feed.
def resize_with_pad(image: NDArray, size: int = 224) -> NDArray   # openpi's letterbox, PIL bilinear
```

### `policy.py` and `stats.py`

```python
@dataclass(frozen=True)
class Bundle:
    policy; preprocessor; postprocessor          # the real objects on the configured device
    mean: NDArray | None; std: NDArray | None    # action statistics, 8-wide raw units; None without a stats
                                                 # file (fake_bundle carries a stand-in std so dry runs exercise noise)
    deadband: float                              # the operator's deadband, action units
    def prepare(self, raw_batch: dict) -> dict   # the pre-processor: once per chunk, the expensive half
    def act(self, batch: dict, command7: NDArray | None) -> NDArray   # (8,) action units, no preprocessing
    def action(self, raw_batch, command7) -> NDArray                  # act(prepare(...)), the one-shot form
    def reset(self) -> None                      # a new episode: the base policy and the steering policy
def load_bundle(cfg) -> Bundle                   # checkpoint, processors, statistics; device and bf16 from cfg
def make_steering(bundle: Bundle, steering) -> SteeringPolicy   # once per session; knob-checked on build
def steering_batch(bundle: Bundle, raw_batch: dict) -> dict     # preprocessor(raw_batch); the command is added after
def teleop_action(served7: NDArray, gripper_closed: bool) -> NDArray  # (8,)
def fake_bundle() -> Bundle                      # numpy-only stand-in for --dry-run
```
- `stats.py` holds `install_stats(preprocessor, postprocessor, stats_path, dims=8)`: openpi's
  `norm_stats.json` -> the `q01`/`q99` statistics the checkpoint's `QUANTILES` mapping reads, on the
  pre-processor's normalizer for `observation.state` and `action` and the post-processor's unnormalizer for
  `action`, with the `features` entries the mixin needs to normalize an observation key; returns the action
  `(mean, std)` 8-wide via `FlowControlSteering.action_mean_std`.
- The **8 meaningful dims are sliced after** the post-processor: the unnormalizer's per-dim quantiles are what
  turn the model's normalized 32-wide tensor into station units, the gripper (dim 7) included.
- `n_dims = 7` (the command width) and `reference_step = 1.0` (one action unit per control step) are
  properties of this action space, not knobs — they are constants in `policy.py` with their provenance, not
  config fields. `deadband` comes from `[command]`.
- The steering policy is built once by `make_steering` and cached on the bundle; `Bundle.action` reuses it.

### `loop.py`

```python
class DeflectionSource(Protocol):
    def deflection(self) -> NDArray   # (6,) in [-1, 1], device axes [x, y, z, rx, ry, rz]
    def gripper(self) -> bool         # True = closed (a latched toggle)
    def reset(self) -> None           # a new episode: clear the latch
    def close(self) -> None
class SpaceMouseSource:               # wraps SpaceMouseTwist on the node that reports motion;
                                      # tared (rest six-vector subtracted, or zero when the node is
                                      # silent at rest); lerobot import is lazy
class FakeSource:                     # tests and --dry-run
class Loop:
    def __init__(self, *, config, station, mode: str, source=None, bundle=None, steering=None,
                 adapter_from_corruption: str | None = None)   # mode: teleop | autonomous | steered
    def run(self, *, prompt: str, max_steps: int | None = None, trace: bool = False,
            states: statefiles.Recorder | None = None, on_tick: TickHook | None = None,
            initial_obs: Mapping | None = None) -> None
    def run_recording(self, *, name: str, dest: Path, prompt: str, trace: bool = False,
                      states: statefiles.Recorder | None = None, on_tick: TickHook | None = None,
                      initial_obs: Mapping | None = None) -> Path
```
The loop owns the readout, not the caller: it resolves the corruption spec and `q0` at the first episode,
applies gain/noise, and redraws a per-trial `random` family at every episode — including the `mars-f` adapter
matrix, because that matrix *is* the session's corruption.
- The command is read **once per chunk** in the shared modes (at the boundary, or at the prefetch start
  when `[policy] prefetch` is on) and **every tick** in teleop; the steering core reads the batch's command
  only when its queue is empty, so a per-tick read would change nothing. The whole served command — IK at
  the boundary pose, the corruption, the gain and **one noise draw** — is computed at that boundary and
  held for the chunk, so a seeded run's noise sequence does not depend on `n_action_steps`.
- `run_recording` follows c3po's documented `recording()` pattern (`n`/`r`/`q` flags, `cancel_episode`),
  takes a `RecordingStation`, downloads the dataset with its `download` after the recording context exits and
  before `close`, and returns its local path.
- The loop owns the readout and the adapter sync: it resolves the corruption spec and `q0` at the first
  episode, applies `gain = 1/||F7||2` (`auto`) and `sigma = readout.noise * action_std[:7]`, and redraws a
  per-trial `random` family (F7, gain and the `mars-f` adapter matrix) at every episode. It prints the resolved
  corruption, `q0`, `F7` and gain once, when it first resolves them.
- No sleeps, no counters of station ticks. `trace` prints one line per tick: tick, mode, the command in force
  for that chunk, the action, the joint positions before it, and the operator's gripper bit (a dash in the
  shared modes, where the gripper is the policy's).

### `cli.py`

```
mars-franka <command> [--config PATH] [--prompt TEXT] [--record NAME] [--record-states NAME]
           [--steps N] [--trace] [--dry-run] [--corrupted]
commands: autonomous, teleop, fc, frs, mars-f, mars-u, mars-t, mars, session, probe
          (Phases B-D add train-user, validate-user, train-task, study, analyse)
```
`teleop` without `--corrupted` uses the **clean** readout (no corruption, no noise), as does every
other session command: that is the faithfulness baseline and the demonstration-collection path.
`--corrupted` applies `[readout]` unchanged and is accepted on any session command, and `study` takes
it for the whole block. Clean also means `command.gain = "auto"` resolves to 1.0, the seed is inert
and a clean teleop needs no statistics file. `--dry-run` uses `FakeStation` and never imports c3po or
torch, and prints every action. `--config` defaults to `examples/pi05/mars/franka/configs/franka.toml`.
`--prompt` is required by every command that runs a policy or a session (the seven policy commands and
`session`) and optional for `teleop`/`probe`/`analyse`; `--record` and `--record-states` work for every
session command but `probe` and `session`; `--steps` caps a non-recording run, and a session caps each
of its trials. A dry run with a corrupted readout and no statistics file prints that it substituted a
stand-in action std, and only there. `cli.loop_config(corrupted, config)` is the public rule that
returns the config the loop runs under, so the study's provenance describes the effective readout.

### `session.py` — one load, many trials

`mars-franka session` is the operator's compare-methods loop: `policy.load_bundle` is once per process
per distinct task checkpoint, so a killed trial costs a prompt rather than a reload. It opens the
station and the source once and loads the no-checkpoint base bundle before the prompt
(`load_bundle: loading ...`, then `session: base policy ready`), so a teleop-only session pays that one
load and the first policy command is instant; an arm whose table names a task checkpoint still loads
its own bundle on first use. It composes each typed arm through `cli.compose_arm` lazily and caches it,
runs one `Loop` per line, and prints `session: <arm>: ready` when an arm is first composed. A steered
arm's bundle is the shared bundle's `detached()`: one loaded policy per task checkpoint, with each
arm's own steering policy and plan. Every line runs the clean readout unless it says `--corrupted` or
`session --corrupted` is its default; a line's flag is or-ed with the session's, so `frs` and
`frs --corrupted` are two arms with two loop configs, cached separately, and there is no per-line way
to force clean in a corrupted session. The header names the condition.
The prompt uses readline, so arrow keys and line history work. A `reset` line homes the arm at the
prompt and prints the pose the station's reset returned, `session: reset: q[...] grip 0.00`; a fault
there is one stderr line and the prompt. Ctrl-C inside a trial stops that trial and prints its step
count; Ctrl-C at the prompt is a blank line; Ctrl-C during a reset is one line too, and cannot corrupt
the next trial, which resets the station itself; `quit`/`q`/EOF exits 0. A `study` block also loads one
base bundle per distinct task checkpoint, not one per arm.

### `probe.py` — the command calibration at `q0`

After its configuration summary and the noise sigma, `probe` prints a **command calibration at `q0`**:
one row per full-deflection push (`±x, ±y, ±z` at `translation_gain`; `±rx, ±ry, ±rz` at
`rotation_gain`) with the command in action units (`intent`), the served command after the corruption
lift and gain (`served`), and the ratio to the noise floor (`SNR`). The noise floor is `0.35 × action
std` (0.623 on the shipped statistics). A `[WARN]` line prints when the best full-deflection SNR is
below 1.5, naming the fix: lower `[readout] noise` or raise the gains. It is a warning, not a failed
check.

The shipped interface sits at the noise floor: with `||F7||2 = 1.3846` and `gain = 0.7222`, a full push
serves `+x 0.599 / 0.96`, `+y 0.430 / 0.69`, `+z 0.510 / 0.82`, `+rx 0.238 / 0.38`,
`+ry 0.303 / 0.49`, `+rz 0.229 / 0.37` (served / SNR). A full push is statistically indistinguishable
from the jitter, so the de-corruption comparison is only meaningful when the intent is above it. The
operator chooses `[readout] noise` deliberately: near `0.1` the full-push SNR is about 3.4 and a half
push about 1.7.

### What the checkpoint's own code settles (read from the artifact, [V])

These were checked against `lerobot/pi05_droid`'s `config.json`, the cached pre/post-processor JSONs, and
`modeling_pi05.py`; a slice may not re-open them by assumption:

- **Images**: the model does `img = img * 2.0 - 1.0` for SigLIP and then resizes with padding, so a batch
  image must be **float in [0,1]** (uint8 would be multiplied as 0-255 and destroyed). It accepts either
  channel order, and a client-side letterbox to 224 skips its resize. We send float32 `(3,224,224)`.
- **A missing image key is legal**: `PI05Policy._preprocess_images` fills absent `config.image_features` keys with
  an image of -1 and a **zero mask**. That is why the third slot is *omitted*, not filled with zeros — a
  zeros image would carry mask 1 and be a different input. `cameras.third` can name a feed to include it
  instead; the probe prints which convention a session ran.
- **State**: `observation.state` is declared `(32,)` and is **not** padded by the model, while the prompt's
  state tokens are the discretized values of every dim of it. So the station sends the 32-wide vector
  (8 real dims, zeros beyond), and the state statistics must be installed 32 wide.
- **Statistics**: `assets/droid/norm_stats.json` has **both** `state` and `actions`, each 32 wide with
  `q01`/`q99`/`mean`/`std`, meaningful in dims 0-7 and zero beyond. The checkpoint's `normalization_mapping`
  is `QUANTILES` for STATE and ACTION, and `NormalizerProcessorStep`/`UnnormalizerProcessorStep` read the
  stats named by that mode, so the install puts `q01` and `q99` on the pre-processor's normalizer and on the
  post-processor's unnormalizer for `action` and `observation.state` — not `mean`/`std`. `action_mean_std`
  (which the steering cores use) converts quantiles to its affine form itself.
- Actions are padded by the model (`pad_vector(batch[ACTION], max_action_dim)`), so the station sends 8 wide.

## Config schema (`configs/franka.toml`)

```toml
[station]   host = "10.42.0.1" ; port = 9090 ; arm = "follower" ; rate = 15.0
[cameras]   exterior = "scene_zed" ; wrist = "wrist_zed"        # third: absent = omit the third image key
[policy]    path = "lerobot/pi05_droid" ; stats = "assets/droid/norm_stats.json" ; device = "cuda"
            n_action_steps = 8 ; dtype = "bfloat16"
[command]   translation_gain = 0.6 ; rotation_gain = 1.0 ; twist_length = 0.2
            deadband = 0.0 ; gain = "auto"
            q0 = [0.010, -0.629, -0.002, -2.511, -0.010, 1.906, 0.007]   # the probe's reset pose
[readout]   corruption = {rotation_z_deg = 20} ; noise = 0.35 ; seed = 0
            # the corrupted condition: no session runs it unless it asks with --corrupted (`study
            # --corrupted` asks for a whole block). Every condition is clean by default: the built-in
            # defaults are that neutral off state (corruption off, noise 0.0, seed 0), and a variant
            # file overrides the corrupted values or writes "none" to clear one.
[steering]  n_reversal_steps = 10 ; pinned_steps = 8
[modes.fc]      mode = "flow_control" ; tau = 8 ; lam = 1 ; ic_gain = "action"
[modes.frs]     mode = "frs"
[modes.mars-f]  mode = "frs" ; adapter_matrix = "corruption"     # or "corruption_inverse" or 7x7 rows
[modes.mars-u]  mode = "frs" ; adapter_user = "assets/user/<condition>/user.pt"
[modes.mars-t]  mode = "frs" ; adapter_task = "assets/task/<task>/task.pt"
[modes.mars]    mode = "frs" ; adapter_user = ... ; adapter_task = ...
[spacemouse] path = "/dev/hidraw8" ; hid_id = "" ; full_scale = 350.0 ; rotation_full_scale = 350.0
             source = [1, 0, 2, 4, 3, 5] ; sign = [1, 1, -1, 1, 1, -1]
             gain = [1, 1, 1, 1, 1, 1.5] ; tare = true
             # path "" = search for the node that delivers translation reports; the shipped value pins it
             # sign is strictly +1/-1; gain is the per-channel sensitivity, applied after the sign
             # tare subtracts the rest six-vector, or reads a silent-at-rest node as a zero offset
[recording] dir = "outputs/mars_franka"
```
Unknown keys are rejected. Values are the method's own defaults unless the file sets them: FC's `tau=8`
and `lam=1` are Kao et al.'s DROID numbers (flow-steering's constants), and `ic_gain = "action"` writes
`(command - mean) / std` (a numeric gain is in the noise prior's sigma, not action units); FRS's
`n_reversal_steps=10` is the full reversal and `pinned_steps=8` the executed prefix (Tang et al.'s
pin-executed ratio). The `[command]` gains are the 2026-11-30 calibration: the experiment's interface,
not comfort settings (see "The interface is three layers"). The `[readout]` values are the corrupted
condition's, not a default: they apply only under `--corrupted`.

### The station's action contract [V-R]

The action keys are `{arm}/joint_velocity` (7,) and `{arm}/gripper_position` (1,), the gripper a position
binarized at 0.5. That is not a guess: the previous project's client
(`examples-from-unrelated-project/droid.py`) sends exactly these two keys to this station, was run on it, and its
logs are the source of the plant measurements in `flow-steering/docs/plant.md` (bb8 integrates a joint-velocity
unit as `q_d = q + 0.2 v`). The probe prints the manifest's own `action_keys` on every session, so a station that
disagrees is named before anything moves. The camera feed names (`[cameras]`), the gripper's physical ends and
whether `reset()` restores the scene remain probe facts.

**That 0.2 is a target delta, not the realised move.** The executor writes `q_d = q_live + 0.2·v`
(`MAX_JOINT_DELTA = 0.2`, `impedance_loop.py`), holds that target for one 15 Hz cycle and lets DROID's
1 kHz impedance loop chase it. That loop realises 0.2-0.28 of the delta per cycle *by design* — it is the
recorded DROID plant's ratio, and the executor is calibrated to 0.92-1.08x of it — so one action unit
moves the arm ~0.04-0.056 rad in a cycle. The "0.2 rad per unit" in "Units and the signal chain" is the
target, not the displacement to expect; reading the realised motion against it is what made the
operator's first traces look like a 5x attenuation. `jog.py` measures the realised speed directly with
a constant command.

## The one `src/` change

`src/lerobot/policies/steering/`, default-preserving, so the LIBERO and cursor suites are bit-unchanged:

1. `SteeringConfig.reference_step: float | None = None`; `SteeringPolicy.core` passes
   `cfg.reference_step` when set, else today's expression.
2. `FlowControlSteering`'s written dims, when `operator_dims is None`, become `slice(0, cfg.n_dims)`
   instead of `slice(None)`. A no-op for the cursor (`max_action_dim == n_dims == 2`) and for LIBERO
   (`operator_dims = ["translation"]`).
3. `FlowReversalSteering` gains `command_dims: int | None = None` and `delegation_mask` honours it: when
   `operator_dims is None`, the dims from `command_dims` on are **delegated to the policy**. `core` passes
   `cfg.n_dims`. Today's mask with `operator_dims=None` is all-False — every dim pinned, which in a 32-wide
   action space would pin the gripper (dim 7) and the padding to the reference's zeros instead of letting the
   policy choose them. The 7-D operator space hides this because its command is the whole action width. A
   no-op for the cursor (its `mask[:, 2:]` is empty) and for LIBERO (the named-groups branch).

That is all. FRS with a 7-wide command, `reference_step = 1.0` and `n_dims = 7` then builds
`(command - mean) / std` over dims 0-6 on a 32-wide action space, pins those dims for the executed prefix,
and leaves the gripper (dim 7) and the padding to the policy.

## Slices and acceptance (Phase A)

| slice | files | acceptance |
|---|---|---|
| A1 steering patch | `src/lerobot/policies/steering/{configuration,modeling}_steering.py`, `tests/policies/steering/test_steering_action_space.py` | new tests: FRS reference from a 7-wide command on 32-wide stats equals `(command-mean)/std` in dims 0-6 and zero beyond, with `reference_step`; `n_dims=7` delegates dims 7+ and pins dims 0-6 for the executed prefix; FC writes dims 0..6 of `x_t`; cursor and LIBERO masks bit-identical; defaults unchanged (existing suites green) |
| A2 SpaceMouse rotation | `src/lerobot/teleoperators/spacemouse/teleop_spacemouse.py`, `tests/teleoperators/test_spacemouse.py` | report id 2 parses to `(rx, ry, rz)`; `SpaceMouseReader.rotation`; 6-axis mapping class; additive (existing tests untouched and green) |
| A3 config + bridge | `examples/.../config.py`, `bridge.py`, `tests/.../test_config.py`, `test_bridge.py` | config parses the schema from a TOML written in the test, rejects unknown keys, and has neutral defaults; Jacobian agrees with a finite difference of `flange_pose` and with a pinned DROID-reset pose; `lift_inverse(F) @ F == I` for the three families; the three matrix specs equal `readout.matrix_spec`'s; IK round-trips a small twist; readout clips and seeds |
| A4 station | `examples/.../station.py`, `tests/.../test_station.py` | fake station round-trip; `observation_batch` keys/shapes/dtypes and the 32-wide state padding; `action_dict` clip/binarize; c3po never imported at module level |
| A5 policy | `examples/.../policy.py`, `tests/.../test_policy.py` | `install_stats` on the real `norm_stats.json` installs 32-wide `q01`/`q99` for `action` and `observation.state` on the right steps and returns the 8-wide action mean/std; a real `NormalizerProcessorStep`/`UnnormalizerProcessorStep` round-trip an 8-wide action through them; the full end-to-end pipeline test is skipped when the gated PaliGemma tokenizer is not cached (it runs on chopper) |
| A6 integration | `examples/.../loop.py`, `cli.py`, `probe.py`, `configs/franka.toml`, `README.md`, `src/lerobot/scripts/mars_franka.py`, `pyproject.toml` | loop drives a fake station and a fake sampler with exactly one `step` per action and no sleeps; every command and every mode reaches the right composition; `--dry-run` runs offline |

## Verification gates

- **Offline (me, before every merge):** `pytest tests/examples/pi05_mars_franka tests/policies/steering
  tests/teleoperators/test_spacemouse.py -q`, `ruff check`, `ruff format --check`, and `mars-franka <each
  shipped command> --dry-run --steps 4 --prompt ...`. [V]
- **Hardware (you, chopper), in this order:** `probe` -> `autonomous --prompt ...` -> `teleop` (6-DoF, low
  gain) -> `teleop --corrupted` -> `fc` -> `frs` -> `mars-f` (the last three clean, the faithfulness
  baseline); then the same three with `--corrupted`, and `teleop --record <name>` for demos.
  The probe prints the station manifest, `q0`, `F`, the checkpoint facts, the action statistics, the chunk
  time on the 5090, the command calibration at `q0` (with its SNR warning), and the third-camera
  convention, so the session record names what it ran under.

## Decisions record

1. c3po owns the clock: one action per `step`, station asked for 15 Hz, no sleeps, no held actions.
2. The command is 7 joint velocities in action units (IK of a 6-D twist); the gripper is the policy's in
   shared modes and the button's in teleop.
3. Corruption is applied in command space and lifted once through `J(q0)` to a fixed invertible 7x7, so
   MARS's user module has a well-posed target. Stick-space corruption was rejected as pose-dependent.
4. Study defaults: the full 6-DoF operator command (translation and rotation) for teleop, demos and the
   study arms; the 7-DoF arm's redundant dim comes from the IK, not from a dropped axis.
5. Arms: `fc`, `frs`, `mars-f`, `mars-u`, `mars-t`, `mars` (composed), plus `autonomous` and `teleop`
   anchors; two study blocks (S1 de-corruption, S2 task module).
6. Phase B: cue-based target-command calibration on states from pilot rollouts; loss on all 7 dims.
7. Phase C: task module on teleop demonstrations, `n_dims = 8` (the gripper is dim 7), `vlm_image` scene
   tokens first.
8. Branch `mars-franka-v2` off `origin/main`; `origin/mars-franka` stays as the archive of the old attempt.
9. The interface is three layers (device, interface, experiment). The mapping (source/sign/gain/scales,
   the command gains, `twist_length`, `deadband`, `q0`) is part of the experiment because the cue speeds
   and the replayed readout depend on it; `interface.py` hashes the semantic fields and a states file
   collected under another interface is refused.
10. FC writes in action units (`ic_gain = "action"`): `(command - mean) / std`. A numeric `ic_gain` is a
    gain in the noise prior's sigma, and the shipped command is already in action units, so `15` wrote
    ~15 sigma and saturated the station's clip.
11. `twist_length` is a unit on this arm, not a feel knob: the damped solve's weighting cancels and the
    command moves <0.1% between 0.2 and 1.0.
12. `session` and `study` pay one `load_bundle` per distinct task checkpoint, not one per trial or arm;
    the load prints its total and five phases, and π0.5 prints its own build/read/copy line.
13. `probe` prints the command calibration at `q0` and warns when the best full-deflection SNR is below
    1.5. The shipped interface sits at the noise floor, so `[readout] noise` is a deliberate experiment
    choice, not a comfort setting.
14. Every condition runs the clean readout (corruption off, noise 0) unless it asks for `[readout]` with
    `--corrupted`; the flag is accepted on every session command and on `study` for a whole block, and
    the block's arms stay plain command names. A clean block is the faithfulness baseline: each
    steering implementation must behave as its algorithm claims before the corrupted condition is
    layered on, and `mars-f`'s fixed adapter is the identity (the corruption lift of `I`) against a
    clean readout, which is FRS -- the intended equivalence, not a special case.

---

# Phase B: the MARS user module

Status: implemented offline (B1-B4), hardware verification pending. Everything above stays as it is; Phase B
adds files and the commands `--record-states`, `train-user`, `validate-user` and `mars-u`, and never changes
the control loop's semantics.

**What is learned.** `LearnedUserModule` (main's) corrects the velocity field of the *reversal* only:
`x += h U(x_t, t) v`, so it changes the latent the forward flow starts from, not the executed policy. Its
inputs are the reversal state `x_t` and flow time `t`; it cannot see `q` or the image. That is why the
corruption lives in command space (§"Units and the signal chain"): a stick-space corruption is 18-38%
un-representable by a pose-blind module on this arm (measured on the 835-cycle trace), a command-space one is
exact. The module models the *readout*, not a person: it is trained from cues, never from human labels.

**The recipe (the lab's cue-based target-command calibration).** For each state `s` and each of `cues` draws:
1. a cue: a random Cartesian twist at the state's `q` (direction uniform on the sphere, magnitude from the
   pilot's measured deflection distribution), through the operator's bridge → an intent command `c` in action
   units (7,);
2. `served = readout(c)` with the session's corruption, auto gain and a noise draw (the study's σ range);
3. `a_bci = reference(served)` — the constant 7-vector chunk FRS steers toward, `(served - mean)/std` over
   dims 0-6, zeros beyond (the core's `reference_chunk` rule, `reference_step = 1.0`);
4. `path = reversal of reference(intent)` through **the velocity field the study itself steers** — the
   velocity field is conditioned on the prompt, so the module is calibrated in the field it will correct:
   `train-user`/`validate-user` take the same `--prompt` a session command does, and there is no separate
   "generic" prompt (LIBERO's study told the VLA `do something`, which is why its trainer hard-codes one; ours
   does not). `Flow.reverse`, `num_inference_steps` steps, where plain FRS would take a faithful command;
5. at a random reversal step `k`, target the straight-line closure
   `U(x,t) P(x,t) = (path[k+1] - path[k] - (left-after)(a_bci - path[0])) * N` with
   `left = (1 - k/N)`, `after = (1 - (k+1)/N)` (the old LIBERO trainer's `command_target`), on all **7**
   dims (our operator commands every joint; LIBERO's translation-only loss is not ours).
A faithful command leaves `U` the identity: a zero-initialised module is plain FRS.

**Two fail-closed rules the trainer enforces.** It refuses a states file collected under a different
**interface**: `interface.py` hashes the semantic interface fields (`[spacemouse]` source/sign/gain/scales;
`[command]` gains, `twist_length`, `deadband`, `q0`; `[readout]` corruption/noise/seed), the states meta
records the digest, and a file without it warns once and proceeds. Training on a file from another condition
would silently learn that condition's inverse; the mapping is part of the condition because the cue speeds
are the recorded deflections × `translation_gain` (`cues.magnitudes`) and the readout is replayed from the
config. And its active-row weight is `[command] deadband`, the same threshold the control loop steers by,
not the readout module's default.

**State collection.** `mars-franka <any session command> --record-states NAME` writes chunk-boundary states
(the same `prepare` boundary the loop already has) to `assets/states/NAME/states.npz`, alongside whatever the
station records. It adds no control behaviour. Format (frozen; numpy, no pickle):
`image_exterior`/`image_wrist` `(N,3,224,224) uint8`, `joint_position` `(N,7)`, `gripper` `(N,1)`,
`deflection` `(N,6)`, `served` `(N,7)`, `q0` `(7,)` (an `add` argument: only the loop knows the reset pose),
`episode`/`tick` `(N,) int32`, `prompt`/`mode` `(N,)` str, `meta` (JSON: policy path, stats path, station,
corruption spec, config path and digest, noise, seed, the interface and its SHA-256, timestamp, format
version). A re-recorded take retracts its rows (`Recorder.drop_episode`).

**Validation (offline, no arm, no env).** The trainer's own held-out split; one fresh cue per held-out state
(seed `[seed, 2]`, sigma fixed at the middle of `[user] sigma`); for each FRS depth in `val_depths`, every arm
from the *same* seeded flow noise — `plan` (the policy's own chunk), `none` (FRS on the served command),
`clean` (on the faithful command), `ideal` (the intent, no noise), `f` (the fixed lift), `user` (the trained
module) — measured as the mean cosine between the executed translation (the executed joint velocities through
`J(q)` at the state) and the cue's intent twist. Written to `<[user] out>/validation.json` and printed as a
table; no exit status encodes the verdict, because the reader's gate is: **the module is worth the study only
where it moves the heading from `none` toward `clean`** (`|user - clean| < |none - clean|`). The checkpoint
must record the same `--prompt` it was trained under, and its file's interface must match the config's.

**Files.** `interface.py` (the semantic interface's digest; pure), `readout.py` (the session's readout as a
value: `F`, gain, σ, `serve`, `resolve`; the loop uses it), `cues.py` (a pilot's command lengths, cue twists
on the sphere, and their IK'd commands; pure), `statefiles.py` (write/read the npz above), `train_user.py`
(labels, the loss, the loop, `AdapterModules.save_module`), `validate.py` (the offline comparison), and their
tests. The reference vector is the *steering core's own*
`reference_chunk` (`reference_step = 1.0`), not a re-implementation. The CLI gains `--record-states NAME`,
`train-user` and `validate-user`; `[states] dir` says where a session's states land.

**Config additions.**
```toml
[user]    states = "assets/states/pilot"           # a states file, or a directory sharing the format
          out = "assets/user/rotz20"               # train-user writes <out>/user.pt and train_log.json
          checkpoint = "assets/user/rotz20/user.pt"  # validate-user and [modes.mars-u] read this
          cues = 3 ; sigma = [0.2, 0.5]            # noise range in action-std units, as the study's
          horizon = null                           # null = the checkpoint's chunk_size
          d = 256 ; tdim = 64 ; time_embedding = "mars"
          step_rank = null ; cross_step_rank = 0 ; additive = false
          correct_by = null
[training] steps = 3000 ; batch = 8 ; lr = 1e-3 ; val_frac = 0.1 ; seed = 0 ; log_every = 100
          device = "cuda" ; val_depths = [10, 4]
[states]  dir = "assets/states"                     # a session's --record-states NAME lands here
[modes.mars-u]  mode = "frs" ; adapter_user = "assets/user/rotz20/user.pt"
```

**Slices.** B1 readout extraction + cues (pure); B2 state recording; B3 the trainer; B4 validation + the
`mars-u` mode. `train-user`/`validate-user` require `--prompt` (the field's prompt, the study's), `--config`,
and read `[user]`.  Each offline suite must run without CUDA, without a checkpoint and without the station; the
real velocity field, the real statistics and a real session are verification on chopper only.

---

# Phase C: the MARS task module

Status: interface freeze. Adds `demos.py`, `scene.py`, `train_task.py`, the modes `mars-t` and `mars`, the
command `train-task`, and a `[task]` config section. Nothing in Phase A/B changes meaning.

**What it is.** `LearnedTaskModule` (main's) is `A(x_t, t, scene) v + b` per chunk step, applied in **both**
flow directions, so it reshapes every chunk the frozen policy produces. It is trained by flow matching through
the field on **demonstrations**: `||A v + b - (a - z)||^2 + lambda_id (||A - I||^2 + ||b||^2)`, `a` the
demonstrated chunk in action units (normalized by the postprocessor's statistics), `v` the policy's velocity.
A fresh module is the identity. The method is the model's own: this folder supplies the data, the scene tokens
and the wiring. MARS is `user ∘ task`: `forward task(v)`, `backward user(task(v))`.

**Demonstrations.** `teleop --record NAME` (Phase A) writes a LeRobot v3 dataset through c3po and downloads it
to `[recording] dir/NAME`. `[task] demos` names one; the trainer reads it. The loader **discovers** the
station's feature names from the dataset metadata (an arm's `joint_position`/`gripper_position` observation, the
action keys, the cameras) and refuses anything it cannot map, naming the missing feature: the exact schema is
r2d2's and is verified on the first session, not assumed. A sample is (observation raw batch, action chunk):
the action chunk is the next `chunk_size` recorded actions (7 joint velocities in action units + the gripper),
starting at every chunk boundary of the episode and clamped at its end.

**Scene tokens.** The task module's `token_source` is recorded in its checkpoint (`vlm_image` only for now —
the `cnn`/`discs`/`vlm_prefix`/`vlm_views` sources are out of scope). The inference batch therefore carries
`observation.scene_images` — the scene camera (ZED2), letterboxed to `render_size`, uint8 channel-first — which
`SteeringSceneTokensProcessorStep` encodes into `observation.scene_tokens` before the base pre-processor's
normalizer. That step needs `lerobot/pi05_base` (about 14 GB) for its `SceneEncoder`: a **second VLM resident
in the process** at train and at inference time. `scene.from_checkpoint(<checkpoint>)` reads it from the task checkpoint's own recorded
config and `load_bundle(config, task=<checkpoint>)` carries it; the loop includes the scene image iff the
bundle has a scene step. The command surface passes the selected mode's `adapter_task` (and nothing else does).
`SceneEncoder` is injectable, which is how the offline tests exercise the step without the weights.

**Training.** Batches are the prepared observation (with the scene step) plus `kind="task"`, the normalized
chunk, noise and time; `SteeringPolicy.forward` computes the loss main wrote. AdamW + cosine + skip-non-finite
and `AdapterModules.save_module(..., kind="task")`, as Phase B. `[task]` names the token source, the render
size, the demos and the output; `[training]` is shared with the user module.

**Arms and S2.** `mars-t` = FRS + the task module; `mars` = FRS + both modules (the composed method). Both are
policy-level adaptations, so a study block holds the task module constant across its arms and compares it
against the same arms without it: `frs` (no task) vs `mars-t` (task), and `mars-u` (user) vs `mars` (user and
task). S2's verdict is task success on the robot — there is no simulation-free proxy for it; the offline
number is the trainer's held-out flow-matching loss alone. A "policy + task module, no steering" anchor needs
its own `[modes.<name>]` table with `mode = "none"` and a command to run it; that composition is deferred to
the S2 build with the block protocol and the success entry, which neither study has yet.

**Config additions.**
```toml
[task]   demos = "assets/demos/<name>"     # a downloaded `teleop --record` dataset
         out = "assets/task/<name>"        # train-task writes <out>/task.pt and train_log.json
         checkpoint = "assets/task/<name>/task.pt"
         token_source = "vlm_image" ; render_size = 224 ; scene_rank = null
         lambda_id = 1e-3
[modes.mars-t] mode = "frs" ; adapter_task = "assets/task/<name>/task.pt"
[modes.mars]   mode = "frs" ; adapter_user = "assets/user/<name>/user.pt" ; adapter_task = "assets/task/<name>/task.pt"
```

**Slices.** C1 the demonstration loader (pure mapping + a lazy `LeRobotDataset` open, accepting both a single
8-wide `action` feature and namespace-separated action keys, since r2d2's schema is unverified); C2 the scene
step and the bundle's task wiring (`scene.py`); C3 the task trainer (`train_task.py`, sharing `training.py`'s
loop with the user trainer); C3b a default-preserving steering fix (a module narrower than the base's action
width: the loss slices the field to the module's dims, `forward` pads the normalized chunk to the base's
`max_action_dim`, and `AdaptedField` prefers a module's own `n_dims`); C4 `mars-t`/`mars`, the S2 plan in the
runbook, and the final gate. Hardware-only throughout: the real dataset schema, the real `pi05_base` tokens, a
real training run, and every S2 number.

---

# Phase D: running a study (S1 and S2)

Status: interface freeze. Adds `study.py`, `analysis.py`, the `study` command and a `[study]` section; gives the
loop a per-tick hook and the CLI a generic mode dispatch. No control behaviour changes.

**What a study is.** A block of trials: each trial is one **arm** (a command name: `autonomous`, `fc`, `frs`,
`mars-f`, `mars-u`, `mars-t`, `mars`, or any `[modes.<name>]` table, e.g. a `policy+task` anchor) on one scene
setup. Rounds organise them: round `r` runs every arm once in a seeded random order, so `pair_id = r` is the
pairing key. Between trials the operator resets the scene and ends the trial; after each trial the operator
enters the outcome (`y`/`n` on the terminal), which is the only human label the study needs.

**Pairing.** A trial records a digest of its reset observation — the seven joint angles and a downsampled
exterior frame — so the analysis pairs arms only where the two trials started from the same state, and reports
the unpaired remainder. This is the LIBERO analysis's rule and it is the honest one: a real station's `reset()`
may not restore the scene.

**Per-tick record (the loop's hook).** `Loop.run(..., on_tick=callback)` calls
`callback(tick, action8, plan8 | None, served7 | None, q7)` once per control step, before `station.step`. `plan8`
is the base policy's own chunk step for that tick, unnormalized (`Bundle.plan8`), or None under teleop; `served7`
is the command in force (None under autonomous). Nothing else in the loop changes. The study writes those rows to
`<out>/<run>/trials/<arm>-<pair>.npz` (`executed` (T,8), `plan` (T,8), `served` (T,7), `q` (T,7)).

**Authority.** Per step, with `a` the executed action, `p` the policy's plan and `r` the served command, all in
action units:
`authority = clip(<a - p, r - p> / ||r - p||^2, 0, 1)` on the steps where the command is above the deadband
(0 where it is idle). With the shipped `deadband = 0.0` nothing is idle: the noise makes the command nonzero
at rest, so the engaged fraction is near 1 and the metric includes that contribution. Phase A's command is
the same 7 numbers the operator's stick produced, so this needs no Cartesian mapping. A trial reports the
mean over its engaged steps: the measured authority the depth knobs are supposed to buy.

**Records.** `<out>/<run>/trials.jsonl`, one line per trial: `run, arm, pair, prompt, success, steps,
duration_s, authority, engaged_fraction, mean_r` (the mean command L2 norm), `q0, scene_hash, config,
config_sha256, timestamp`; `<out>/<run>/config.toml` (a byte copy), `run.json` (config path + digest, the
**effective** interface's SHA-256, the `readout` it describes (`corrupted`, `corruption`, `noise`), git
HEAD and dirty flag, timestamp, arms/trials/order, completed/aborted), and `<out>/<run>/trials/` with the
per-tick npz. The condition is the block's, not an arm's: `study` without `--corrupted` composes every
arm clean and `run.json` says so, and `study --corrupted` runs the config's `[readout]` throughout.
`study` resets the station **once** per trial, digests that observation, and hands it to `Loop.run` as
`initial_obs`, so the pairing key provably describes the first observation the trial's first action used.

**Analysis.** `analysis.py` reads one or more run directories (`mars-franka analyse --run DIR …`, optional
`--out DIR` for the two CSVs `per_arm.csv` and `paired.csv`) and prints (and writes as CSV):
the per-arm table — `n`, the success rate with a Wilson 95% interval, mean authority; and the paired tests on
matched `(pair, scene_hash)` trials — McNemar's exact test for success, the Wilcoxon signed-rank test for
authority — between every pair of arms. It is a library plus a `mars-franka analyse` command? No: it is a
`python -m …`-free command, `mars-franka analyse --run <dir> [--run <dir>...]`, printing the tables.

**Commands.** `mars-franka study --config … --prompt "…" [--corrupted]` runs the block the `[study]` section
describes and writes the records; `--corrupted` is the block's readout condition (without it every trial
is clean). `mars-franka analyse --run <dir> [--run <dir> …]` prints the tables. Any name that is not a
fixed command but names a `[modes.<name>]` table runs that mode, which is how a `policy+task` anchor
(`mode = "none"`, `adapter_task = …`) is run without new code.

**Config.**
```toml
[study] arms = ["frs", "mars-t"]          # command names; each must resolve
        trials = 10                        # per arm (the number of rounds)
        order = "shuffled"                 # "shuffled" (seeded) or "blocked" (arm by arm)
        max_steps = 600                    # a trial's cap, then the outcome question
        out = "outputs/mars_franka/study"  # run directory parent
        seed = 0
```
`--prompt` is required, as for every session command.
