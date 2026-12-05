# Running MARS on the Franka

This folder runs π0.5-DROID on a neodroid Franka station: `threepio` on `chopper` (the GPU machine, a
5090) drives `artoo` on `bb8` at `10.42.0.1:9090`, with a 3Dconnexion SpaceMouse. The arm, the two ZED
cameras and the Robotiq gripper are on `bb8`; the station is a native process from a `uv` venv, not
the old `r2d2-droid` container. Phase A can do six things: `teleop` (the operator alone), `autonomous`
(the policy alone), `fc`, `frs`, `mars-f` (the three methods whose numbers already exist), plus
`probe` (the read-only bring-up report). Phase B adds the learned user module: `--record-states`
collects the states a session visits, `train-user` calibrates the module on them, `validate-user`
compares it offline against the fixed methods, and `mars-u` runs it. Phase C adds the learned task
module: `train-task` trains it on a demonstrations dataset, and `mars-t` (FRS with the task module)
and the composed `mars` (FRS with both learned modules) run it; S2's verdict is task success on the
robot, and the design of that block is in the Phase C section. Phase D runs that verdict: `study` is
a block of trials over the config's arms, with a scene reset and one y/n outcome per trial, and
`analyse` reads the block's records and prints the per-arm table and the paired tests. There is no
recording on neodroid yet: `--record` fails with one line, and the datasets the trainers read are the
old stack's. `DESIGN.md` is the interface contract; [`RUNBOOK.md`](RUNBOOK.md) is the copy-paste
hardware sequence (station, install, probe, jog, teleop, block, analyse, failure table), and this file
is the reference behind it.

Everything below runs from the lerobot checkout on `chopper`.

## Install

```bash
uv sync --extra pi
# the client: build threepio's wheels from the neodroid checkout, then install them here
git clone https://github.com/andywang0321/neodroid.git ~/neodroid-src
(cd ~/neodroid-src && uv build --all-packages --out-dir dist)
uv pip install --find-links ~/neodroid-src/dist neodroid-threepio
# or, when a neodroid checkout already exists (no wheel build):
# uv pip install -e ~/neodroid/packages/neodroid-threepio
uv run --extra pi python -c "import threepio; print(threepio.__version__)"
```

`neodroid-threepio` is not on PyPI: `uv build` builds every workspace package, and the install brings
`threepio` plus `numpy` and `websocket-client` -- no station packages, no `torch`. Do not install
`neodroid` from PyPI: that name is an unrelated project, and `neodroid-artoo` belongs on `bb8` only.
`uv sync` prunes the manually installed client, so repeat the `neodroid-threepio` install after any
sync; a plain `uv run` afterwards does not prune it.
The shorthand `uv run mars-franka <command>` works after that `uv sync --extra pi`; every command in
this folder passes `--extra pi` explicitly, the form that does not depend on which extras the
environment was last synced with.

The checkpoint needs openpi's DROID statistics, which it does not ship. Download them once, exactly as
[`assets/README.md`](assets/README.md) records:

```bash
curl -sS --create-dirs -o examples/pi05/mars/franka/assets/droid/norm_stats.json \
  https://storage.googleapis.com/openpi-assets/checkpoints/pi05_droid/assets/droid/norm_stats.json
```

The SpaceMouse is read straight from `/dev/hidraw`, so the node must be readable by your user. Drop
this rule in `/etc/udev/rules.d/99-spacemouse.rules`:

```
KERNEL=="hidraw*", ATTRS{idVendor}=="256f", MODE="0666"
KERNEL=="hidraw*", ATTRS{idVendor}=="046d", ATTRS{idProduct}=="c6*", MODE="0666"
```

and reload it: `sudo udevadm control --reload-rules && sudo udevadm trigger`, then replug the device.
The group form and the Bluetooth alternative are in
[`../README.md#spacemouse`](../README.md#spacemouse).

The PaliGemma tokenizer is gated. Accept the license on the Hub for `google/paligemma-3b-pt-224` and
run `hf auth login` once, or put a token in `HF_TOKEN`. With every file already cached,
`HF_HUB_OFFLINE=1` skips the check. A 401 at start-up is that token, not the arm.

Sanity check the install without hardware: a dry run builds a fake station, a fake source and a fake
bundle, prints every action and never imports threepio, torch or a checkpoint.

```bash
uv run --extra pi mars-franka teleop --dry-run --steps 4
```

Four trace lines and an exit status of 0 mean the composition is wired. If this fails, the problem is
the install; the arm is not involved.

## The station on bb8

The arm, the two ZED cameras and the Robotiq gripper are on `bb8`, which runs `artoo` -- neodroid's
station, a native process from a `uv` venv, not the old `r2d2-droid` Docker container. The two stacks
must never own the arm at once, so stop the container before starting the station:

```bash
docker rm -f r2d2-droid 2>/dev/null || true
```

Install and serve from the neodroid checkout; the full install is `neodroid/docs/hardware-deploy.md`:

```bash
cd ~/neodroid
uv sync --group dev
uv pip install "franky-control==2.1.0+libfranka.0.9.2" \
  --extra-index-url "https://timschneider42.github.io/franky/whl/by-robot-server-version/5/"
uv pip install --python .venv/bin/python pyrobotiqgripper
.venv/bin/artoo --config artoo.toml
```

Use `.venv/bin/artoo`, never `uv run artoo`: `uv run` re-syncs the venv from the lockfile and removes
the franky wheel installed above.

`artoo.toml` is `~/neodroid/artoo.toml`. Its `[server]` keeps port **9090** and `rate_hz = 15.0`;
`[robot]` sets `reset_on_start = true`; `[gripper]` names the Robotiq by its stable path,
`/dev/serial/by-id/usb-FTDI_USB_TO_RS-485_DAAL8UB3-if00-port0`; `[cameras]` names the two ZED serials
by the policy keys -- `observation/wrist_image_left` (14452055) and
`observation/exterior_image_1_left` (23474280), each 320x180 RGB. Set `[server]`'s `action_timeout_s`
to `3600.0`, not the 10 s a cold policy needs: the session preloads the policy before its first
`reset()`, and both the session prompt and the study's outcome prompt block on the operator, so a
short timeout would close the station while a human reads the screen.

Before the policy, with the e-stop in reach:

1. Desk: joints unlocked, FCI active, end-effector load 1.1 kg / CoM `[0, 0, 0.057]`.
2. `id -nG | grep dialout` -- the gripper's serial needs the group; log out and in if it is missing.
3. `.venv/bin/python scripts/hardware_check.py --ip 172.16.0.2 --wrist-serial 14452055 \
   --exterior-serial 23474280 --yes` is green.
4. `.venv/bin/python scripts/station_smoke.py --config artoo.toml --yes` starts and stops the real
   station through the client: reset, ten steps, a second reset, both streams, and a clean exit.

The station connects all hardware at startup and exits if the arm, a camera or the gripper cannot
open; it has no idle grace yet. Protocol data never goes to stdout, so watch its stderr log.

## Probe first: read the hardware before it moves

The probe loads the checkpoint on the GPU and reads the station and the SpaceMouse. It builds no
action, so nothing in this folder can move the arm. Keep the e-stop in reach anyway: `reset()` is the
station's own episode signal, and whatever artoo does on reset is artoo's doing.

```bash
mkdir -p examples/pi05/mars/franka/outputs/mars_franka
uv run --extra pi mars-franka probe --config examples/pi05/mars/franka/configs/franka.toml \
  2>&1 | tee examples/pi05/mars/franka/outputs/mars_franka/probe-session.txt
```

The report has four sections, each ending with a `status:` line. A section that cannot run prints
`[UNAVAILABLE]` or `[FAIL]` with the reason and the next section still runs. The exit status is 0
only when all four passed; `tee` hides that status, so read the four `status:` lines and the
`probe: n/4 sections passed` line instead of `$?`.

The SpaceMouse section needs you. It prints its instruction before the five-second read window: push
each translation axis to its stop in turn (+x right, +y toward you, +z down), twist each rotation
axis to its stop in turn (rx, ry, rz), then release the stick and hold it still for the half-second
rest read. Leave the stick at rest until the window starts: the device sends nothing while it rests,
and the first push selects the node. Push every axis fully: a peak short of the stop is a lower bound
on the scale.

One 3Dconnexion device can expose several hidraw nodes and only one carries the reports: 2026-11-25
saw five nodes for one mouse and translation reports on `/dev/hidraw8` only, and on 2026-11-30 the
motion node was `/dev/hidraw7`. So the source opens every node and uses the first that reports instead
of pinning one (the numbering moves across boots). The section prints, per 3Dconnexion
node, its `HID_NAME` and report-descriptor size, then tallies every `(report id, byte length)` pair
and the max `|int16|` of the translation triple at offset 1 and — for a payload of 12 bytes or more —
the rotation triple at offset 7. The verdict accepts both device layouts: rotation is present when
id 2 reports arrive (a SpaceMouse Pro and similar) or when the id 1 six-axis report's second triple
moved above a few counts (a SpaceMouse Wireless through its Universal Receiver sends all six axes in
one 13-byte report and no id 2 at all, which is what the station measured). The section prints the
translation and rotation peaks to copy as the two full scales. Finally it prints which node the real
source picks (or `none yet` when nothing had reported), the rest six-vector it actually subtracted (or
the zero vector with `rest assumed zero`, since a device already at rest sends no report) and whether
it tared. A pinned `[spacemouse] path` is checked too: a pin that is not a 3Dconnexion device, or that
was silent while another node reported, is a `[FAIL]` naming the reporting node.

The configuration section also prints a **command calibration at `q0`** after the noise sigma: one row
per full-deflection push (`±x, ±y, ±z` at `translation_gain`, `±rx, ±ry, ±rz` at `rotation_gain`), with
the command's magnitude in action units (`intent`), the command the readout serves after the corruption
lift and gain (`served`), and the ratio to the noise floor (`SNR`):

```
command calibration at q0 (full deflection, action units; noise floor 0.623 = 0.35 x action std):
  axis  intent  served  SNR
  +x    0.858   0.599   0.96
  ...
```

A `[WARN]` line prints when the best full-deflection SNR is below 1.5 and names the fix: lower
`[readout] noise` or raise the gains. It is a warning, not a failed check. On the shipped interface
(`||F7||2 = 1.3846`, `gain = 0.7222`, noise floor `0.623`) a full push serves `+x 0.599 / 0.96`,
`+y 0.430 / 0.69`, `+z 0.510 / 0.82`, `+rx 0.238 / 0.38`, `+ry 0.303 / 0.49`, `+rz 0.229 / 0.37`
(served / SNR). A full push is statistically indistinguishable from the jitter. Choose the noise level
deliberately: a `[readout] noise` near `0.1` puts the full-push SNR near 3.4 and a half push near 1.7.
The de-corruption comparison is only meaningful when the intent is above the jitter.

The first probe run downloads and loads the checkpoint, so the policy section can take minutes. Its
`chunk time` (the autonomous chunk) and the `steered chunk time fc`/`frs` lines after it (the same
prepare plus each mode's chunk-boundary act) are the numbers that decide whether the chunk pause fits
the control loop, so record them.

Copy the report's hardware facts into the config while the report is fresh:

| fact | what the probe prints | where it goes |
| --- | --- | --- |
| station native rate | `control rate: the loop asks for X Hz; the station's native rate is Y Hz` | `[station] rate`, if the rate check failed |
| arms and action keys | `arms:`, `action keys:` | nothing, unless the action-contract checks fail: that is a plumbing bug |
| camera feeds | `cameras:` | `[cameras] exterior`, `wrist`, and `third` when a third feed is wired |
| SpaceMouse node and HID id | `hidraw /dev/hidrawN: HID_ID ... (3Dconnexion), HID_NAME ..., report descriptor N bytes` and `source would pick: /dev/hidrawN` | `[spacemouse] path` and `hid_id`; the shipped config leaves `path = ""`, so the source uses the first node that reports. Pin a node only for debugging: the probe fails a pin that is not 3Dconnexion or that was silent while another node reported |
| translation full scale | `copy the measured translation peak into [spacemouse] full_scale = N` | `[spacemouse] full_scale` |
| rotation full scale | `copy the measured rotation peak into [spacemouse] rotation_full_scale = N` | `[spacemouse] rotation_full_scale` |
| source, sign and gain | `configured source [...] and sign [...]` | `[spacemouse] source`/`sign`/`gain`: the permutation, the strictly +1/-1 signs, then the per-channel sensitivity; a jog confirms a direction |
| rest six-vector | `rest six-vector [x y z rx ry rz]` and `at rest after tare`, or `rest assumed zero: the node has not reported` | the session record; the device reports only when the stick changes, so a stick already at rest reads as a zero offset after the bounded wait, and a captured offset is a device property (the session measured `x = +0.154`); `[spacemouse] tare = true` subtracts it |
| command calibration | `command calibration at q0 ... axis intent served SNR` and the `[WARN]` line below SNR 1.5 | check the full-push SNR against `[readout] noise`; the warning names the fix |
| reset pose | `reset pose q (...)` | `[command] q0` is pinned to the measured session pose; `[]` would take the station's reset pose each session |
| the lift and the gain | `q0:`, `F7 (7x7, ...)`, `gain:` | the session record: this is the file's `[readout]`, which a run applies only when it passes `--corrupted` |
| noise sigma | `noise sigma (8 dims: 7 command dims + gripper; the loop's noise is the first 7)` | check it against `[readout] noise`; the loop's command is 7 wide, the gripper is not noised |
| gripper ends | by hand at the first teleop: which `gripper_position` value closes the jaws | the session record; the station clips the dim to [0, 1] (0 open, 1 closed) and does not binarize it |
| third image | `third camera: omitted ...` or `present` | `[cameras] third` |
| checkpoint facts | `type:`, `chunk_size:`, `n_action_steps:`, `num_inference_steps:`, `dims`, `dtype`, `use_relative_actions`, `image keys` | the session record; the config overrides `n_action_steps` and `dtype` |

After writing the SpaceMouse scales and, if you confirmed a direction, the sign map, run the probe
once more. The second report is the session's; copy it to the last table.

## Bring-up order

Do these in order, with the e-stop in reach. **Every command here runs the clean readout** (no
corruption, no noise) unless it says `--corrupted`: clean is the faithfulness baseline, the condition
in which each method should behave as its algorithm claims. The first command that moves the arm has
the most runbook risk, so its gain is low.

### 1. Teleop at a low gain

Copy the shipped config rather than editing it, so the committed study config stays the record:

```bash
cp examples/pi05/mars/franka/configs/franka.toml /tmp/mars-franka-bringup.toml
```

Set `[command] translation_gain = 0.02` and `rotation_gain = 0.05` in the copy, then run plain teleop,
which uses the **clean** readout: no corruption and no noise.

```bash
uv run --extra pi mars-franka teleop --config /tmp/mars-franka-bringup.toml
```

The arm should follow the stick gently and stop when you let go. The gripper is a continuous dim on
the wire, 0 open and 1 closed, and the button commands the two ends; the station clips whatever the
policy sends to [0, 1]. Set `[station] gripper = "binary"` to binarize the policy's value at 0.5
for the M3 comparison; the default is continuous. The header's `source:` line names the hidraw node the source picked and its
tare; leave the stick at rest at start-up (the device reports only when the stick changes), and the
first push selects the node, so the header may say `no translation report yet, the first to report is
used` until then.
If the arm does not move while you push, no node delivered a report: each device exposes several
nodes and only one carries the motion, so a node silent while you push is a wrong node, not a dead
device. If an axis moves the wrong way, fix `[spacemouse] source` or `sign` and run it again;
if the arm jerks, saturates or runs away, stop: that is plumbing (the station rate, the action keys or
the action units), not the policy, and no later step can fix it. Ctrl-C ends the run and closes the
devices.

This copy is for the first teleop only: the low gain is a first-motion safety setting, not the study's
interface. It scales the intent but not `[readout] noise`, so do not run it with `--corrupted`; the
corrupted passes below use a copy with the shipped gains.

### 2. Autonomous

```bash
uv run --extra pi mars-franka autonomous --prompt "put the red block in the bowl" --trace
```

The policy alone, no operator, and nothing to serve a command against: the readout is not involved.
It should move toward the object continuously; the receding executor (below) computes the next chunk
while the current 8-action chunk executes, so the probe's `chunk time` is compute that overlaps the
motion, not a pause. An arm that barely moves, or moves somewhere unrelated, has a prompt, a camera or a
state-vector problem, not a steering one: check the camera frames and the probe's brightness numbers
before changing anything.

### 3. Teleop with the corrupted readout (explicit)

This is the one step that asks for the study's readout, and it does so with `--corrupted`. Make a
second copy of the shipped config for the corrupted passes, and set `[readout] noise = 0.0` in it,
keeping the corruption:

```bash
cp examples/pi05/mars/franka/configs/franka.toml /tmp/mars-franka-shared.toml
```

```bash
uv run --extra pi mars-franka teleop --config /tmp/mars-franka-shared.toml --corrupted
```

`--corrupted` applies `[readout]` unchanged: the 20° command rotation, with the noise as the copy sets
it. The first pass runs the corruption without the noise because the noise is the study's condition
and, at the shipped interface, the probe's calibration puts a full push at the noise floor (SNR 0.96):
a first look with it would be mostly jitter. The low-gain copy would not help, because a low
gain scales the intent but not the noise, so the arm would jitter at the full amplitude while the
command stayed small. The run header prints `readout: the config's [readout] (--corrupted)`, the
resolved corruption and the gain. This is the bring-up interface, not the study's; the study keeps
`[readout] noise = 0.35`.

### 4. Flow control

```bash
uv run --extra pi mars-franka fc --prompt "put the red block in the bowl" --trace
```

The first `fc`/`frs`/`mars-f` pass runs the same **clean** readout as teleop, because that is every
command's default: the method's pull is what you are checking. The study's corrupted condition is what
you compare methods under once the plumbing is right; add `--corrupted` (with the shipped config) for
it, or `--corrupted --config /tmp/mars-franka-shared.toml` for the corruption without the noise.
While you push, the command is written into the chunk's initial condition; release and the policy acts
alone. The trace's `cmd[...]` column is the served command in action units and
`act[...]` the action. The pull follows the direction you push: `ic_gain = "action"` writes
`(command - mean) / std`, the checkpoint's action space, into the chunk's initial condition. Step 5
makes the same push through FRS, which is where the two are compared.

### 5. Flow reversal steering

```bash
uv run --extra pi mars-franka frs --prompt "put the red block in the bowl" --trace
```

Stronger authority than FC: the executed prefix is pinned to the reversal of your command for the
chunk's 15 actions, then the policy resumes. Release the stick and the arm continues on the policy.

### 6. The fixed-adapter arm

```bash
uv run --extra pi mars-franka mars-f --prompt "put the red block in the bowl" --trace
```

FRS with the session's corruption lifted into the 7×7 `F` and inverted as the adapter. Under the clean
readout `F` is the identity, so this arm is FRS -- the intended equivalence between `mars-f` and `frs`
in the clean condition, not a bug. To see what it buys, add `--corrupted` to this command (the shared
copy, or the shipped config for the study's noise) and make the same push as in step 5: the corrupted
command should be pulled back toward what you intended. This is the Phase A method arm; the learned
user module (`mars-u`) is Phase B, below, and the task module (`mars-t` and the composed `mars`) is
Phase C.

### 7. A session: one load, many trials

Loading `lerobot/pi05_droid` costs about a minute. When you are comparing methods by running one
trial, watching it, and killing it if it is wrong, open a session instead: the station, the source and
the model are loaded once and every line runs one trial.

```bash
uv run --extra pi mars-franka session --prompt "put the red block in the bowl" --steps 300
```

This runs the study's config; every line is clean by default, so this is the compare-the-methods
baseline. Add `--corrupted` to the session to make the config's `[readout]` the default for every line,
or to a line (`frs --corrupted`) to run that one trial under it.
At the `session>` prompt type `teleop`, `autonomous`, `fc`, `frs`, `mars-f`, `mars-u`, `mars-t`, `mars`
(or a `[modes.<name>]` table of the config), one per trial; `reset` homes the arm at the prompt and
prints the pose the station returned -- a failed or interrupted one costs a line, not the model. `help`
lists them and `quit` (or Ctrl-D) exits, and the prompt has arrow-key line editing and history. A
line's flag is or-ed with the session's, so `frs` and `frs --corrupted` are two arms with two readouts,
each composed once and cached; there is no per-line way to force clean in a corrupted session. The
header names the session's default. `prompt <text>` changes the task text for the next trial without
reloading the model -- the trial that is running keeps the text it started with -- and a bare `prompt`
prints the text in force. Ctrl-C stops the trial at the next tick, keeps the station connected and
returns to the prompt without reloading the model; the line it prints says how many steps the trial
ran, and a second Ctrl-C aborts the station call and reopens the station. Ctrl-C at the prompt does
nothing. `--steps N` caps every trial, and a line may carry its own `--steps N` for that trial only
(`frs --steps 60 --corrupted`); with neither, a trial runs until Ctrl-C. The base policy is loaded
before the prompt -- `load_bundle: loading <checkpoint> on <device> (the phase times follow)`, then `session: base
policy ready` -- so the first policy command is instant; a teleop-only session pays that one load. An
arm that names a task checkpoint (`mars-t`, `mars`, a `[modes.*]` table with `adapter_task`) still loads
its own bundle on first use; `session: <arm>: ready` is printed once the trial's reset has homed the
arm (every trial, cached or new). The arms are composed lazily, so a bad line -- an unknown command, a bad flag, a missing checkpoint, a checkpoint
config that does not decode -- prints one line and leaves the session up, with the model it already
has.

**The receding horizon (default).** Every control tick the station gets exactly one action. A chunk of
15 actions is computed from the tick-`t0` observation, and the loop executes it from index 0,
sequentially, for `n_action_steps = 8` ticks: the M3/DROID receding horizon -- run the first 8 of the
checkpoint's 15-step plan, then re-infer. The next compute starts `d_est = ceil(compute / period) + 1`
ticks before those 8 are exhausted (the previous chunk's measured compute, refreshed per chunk), and
its chunk replaces this one at exhaustion, again at index 0. If it is not ready the tick waits for it
(a pause) and the episode warns once. The first chunk is computed synchronously at tick 0. Everything
the plan predicts after index 7 is discarded on purpose: the observation is at least one tick old, so
the later steps are the ones the next compute re-plans anyway. `configs/franka.toml` ships
`execution = "receding"`, `n_action_steps = 8` and `[steering] pinned_steps = 8`.

**The ensemble (opt-in variant).** `configs/franka-ensemble.toml` sets `execution = "ensemble"`,
`n_action_steps = 15` and `pinned_steps = 15`; everything else is the shipped config. Every tick then
executes the weighted mean `sum(w a) / sum(w)`, `w = exp(-ensemble_decay * age)`, of every chunk that
still covers it (a 2-5 tick compute means several do), instead of one chunk's own step. A plan's later
steps are only reached through an older chunk's weight -- a fresh chunk's index 0 is never executed,
because its observation is at least a tick old by the time it is ready -- so the ensemble smears
exactly the plan tail the receding default discards. The A/B is one config flag. If a step is late
anyway, artoo applies it at arrival and sends the observation at once, so the loop catches up in a
burst instead of drifting.

## Phase B: train and validate the user module

`mars-u` steers with a *learned* user module instead of the fixed lift: it corrects the velocity field
of FRS's reversal, so the readout's corruption is undone for the operator's own commands. The module is
calibrated from cues -- random Cartesian pushes at recorded states, through the same bridge the operator
uses -- never from human labels. It is also calibrated in the study's prompt-conditioned field:
`train-user` and `validate-user` take the same `--prompt` a session command does, so a checkpoint
trained under one prompt is refused under another. Do these in order, and do not run `mars-u` in a study
until `validate-user` shows the module moving the executed heading toward the faithful command.

### 1. Collect the states

`--record-states NAME` writes one row per chunk boundary -- the observation the policy's chunk starts
from, the joints, the operator's deflection and the served command -- to
`assets/states/NAME/states.npz`. It is the only recording the example does, and it changes no
behaviour.

Collect from the study scene, under the study's prompt, with the methods whose field the module will
correct: a few `frs`/`fc` sessions with the operator pushing, plus an `autonomous` session or two for
states the policy visits on its own (an operator cannot push into a state the policy never reaches).
A few hundred states are enough; each one is about 0.3 MB in the file (two 224x224 uint8 images plus
small arrays), so 300 states are about 90 MB.

```bash
uv run --extra pi mars-franka frs --prompt "put the red block in the bowl" --corrupted --record-states pilot
uv run --extra pi mars-franka autonomous --prompt "put the red block in the bowl" --corrupted --record-states pilot
du -sh examples/pi05/mars/franka/assets/states
```

`--corrupted` is required here: the module corrects the study's readout, the trainer replays the
config's `[readout]`, and it refuses a states file the meta says was collected under another condition.
Without the flag these commands would collect clean states.

The config that collected the states must have the same **interface** as the config that trains on
them. The states file's meta records `interface` and `interface_sha256` (the `[spacemouse]` mapping and
scales, the `[command]` gains, `twist_length`, `deadband` and `q0`, and `[readout]`); `train-user` and
`validate-user` refuse a file collected under a different one, and a file without the field warns once
and proceeds. The mapping is part of the condition: the cue speeds are the recorded deflections
× `translation_gain` (`cues.magnitudes`), and the trainer replays the config's readout at each row's
pose and episode, so a different permutation, sign, per-channel gain, command gain or noise level is a
different experiment. Collect with the study config, not the low-gain bring-up copy.

### 2. Train

`train-user` needs what a session needs -- the checkpoint, openpi's statistics, CUDA, the gated
tokenizer -- plus the states file. It loads pi0.5 once and runs the study's own velocity field.

```bash
uv run --extra pi mars-franka train-user --config examples/pi05/mars/franka/configs/franka.toml \
  --prompt "put the red block in the bowl"
```

It writes `assets/user/rotz20/user.pt` (the module `[modes.mars-u]` and `[user] checkpoint` name) and
`train_log.json` (the split, every logged train/held-out loss, and the provenance the checkpoint is
reproduced against: states, readout, prompt, module shape, seed). The asset is gitignored. Budget tens
of minutes on the 5090: the first pass encodes every state and reverses `[user] cues` cues through its
field (a few thousand velocity evaluations), then `[training] steps` batches run. Time the first run
and record it in the hardware facts table; `steps` is a config key, not a flag.

### 3. Validate, offline

```bash
uv run --extra pi mars-franka validate-user --config examples/pi05/mars/franka/configs/franka.toml \
  --prompt "put the red block in the bowl"
```

No arm, no station, no env: it reads `[user] states` and `[user] checkpoint`, evaluates the trainer's
own held-out split (the same seed and `val_frac`, so the module never saw those states) with one fresh
cue per held-out state, at each reversal depth in `[training] val_depths`, and writes
`assets/user/rotz20/validation.json`. Six arms are compared, all from the same flow noise:

| arm | what it steers |
| --- | --- |
| `plan` | the policy's own chunk: no command, the same noise |
| `none` | FRS on the corrupted command the readout serves |
| `clean` | FRS on a faithful readout's command, same noise draw (the corruption is the only difference) |
| `ideal` | FRS on the cue itself: no readout noise |
| `f` | FRS with the fixed lift `F`: the `mars-f` arm |
| `user` | FRS with the trained module |

The number is the mean cosine between the executed translation and the cue's intent twist: the
executed chunk is unnormalized, mapped through `J(q)` to a Cartesian twist and averaged over the
executed steps, and the cosine is against the intent twist's linear part. `+1` means the executed
motion heads where the operator meant, `0` perpendicular, `-1` away. The table prints one row per arm
and one column per depth:

```
arm           d10        d4
plan      +0.02     +0.02
none      +0.45     +0.44
clean     +0.71     +0.70
ideal     +0.93     +0.92
f         +0.55     +0.54
user      +0.68     +0.66
```

(the numbers above are illustrative of the shape, not a measurement: run it on chopper and keep the
JSON). The go/no-go is the reader's and `validate-user` always exits 0 once it has evaluated the
module: it is a measurement, not a pass/fail. `user` must sit between `none` and `clean` and closer to
`clean`, i.e. `|user - clean| < |none - clean|` at every depth; the footer prints exactly that
comparison. A module that does not correct the heading sits at `none` or falls back toward `plan`; one
that corrects the whole readout lands near `clean`, and `ideal` is the ceiling (`user` above `clean` at
a depth means the module is not the only difference between the arms -- check the checkpoint and the
states). If `user` is not closer to `clean` than `none` is, fix the data or the calibration and retrain
-- do not tune the module on the held-out states.

### 4. Then `mars-u` in a study

```bash
uv run --extra pi mars-franka mars-u --prompt "put the red block in the bowl" --trace --corrupted
```

`[modes.mars-u] adapter_user` is the checkpoint `[user] checkpoint` names, and the command builds the
same MARS-U arm the LIBERO sessions do: FRS with the learned module in the reversal. `--corrupted`
puts it in the condition it was trained to correct. Push the same directions as in `frs` and compare:
the corrupted command should be pulled back toward what you meant.
The module is a correction of the readout, not a task policy -- if a push still heads wrong, validate
first rather than adjusting the module by feel.

## Phase C: the task module

`mars-t` adds the *task* module: a learned adaptation of the policy's velocity field, conditioned on
the task and the scene and fit to demonstrations of the task. The task module is not a correction of
the operator's readout; it reshapes every chunk the frozen policy produces, in both flow directions,
so it is a policy-level adaptation and it is always attached to a base policy, never a method of its
own. `[task]` names the demonstrations, the output and the module's shape; `[modes.mars-t]` and
`[modes.mars]` name the checkpoint the trainer writes. This section makes that checkpoint and runs it.

### 1. Point `[task]` at the dataset, and train

The task module trains on demonstrations, and neodroid cannot record them yet: recording is M4, and
`--record` fails with one line. `[task] demos` names an existing dataset -- the old n-droids station's
LeRobot v3 recording (the archived `mars-franka` branch has that path) -- and the loader still reads
one: it discovers the schema and accepts a single 8-wide `action` feature or the
`<arm>/joint_velocity` + `<arm>/gripper_position` keys, and each configured camera role
(`[cameras] exterior`/`wrist`) must match an image or video feature. The action must carry the
gripper: the task module learns the grasp timing. Point `[task] demos` at wherever the dataset sits;
the shipped value is under the example's gitignored assets:

```bash
mkdir -p examples/pi05/mars/franka/assets/demos
mv <dataset> examples/pi05/mars/franka/assets/demos/pilot
```

Then train, with the study's prompt:

```bash
uv run --extra pi mars-franka train-task --config examples/pi05/mars/franka/configs/franka.toml \
  --prompt "put the red block in the bowl"
```

`train-task` reads `[task] demos`, the `[training]` loop and `[task]`'s module shape. It writes
`assets/task/pilot/task.pt` -- the checkpoint `[modes.mars-t]`, `[modes.mars]` and `[task] checkpoint`
name -- and `train_log.json` beside it: the dataset's provenance and digest, its held-out split, the
module's recorded scene (`token_source`, `render_size`, `scene_rank`), the checkpoint facts the module
was built for, and every logged loss. The prompt is part of the field: the checkpoint records it, and
`train-task` refuses to replace a module trained under a different prompt.

The cost is the scene. The task module reads the frozen VLM's image tokens of the scene camera, so
`train-task` needs `lerobot/pi05_base` (about 14 GB) for its `SceneEncoder`: a **second VLM resident in
the process**, beside `lerobot/pi05_droid` on the same GPU. Each training step encodes its minibatch's
scene pictures, one VLM encode per sample per step (only the last pictures are cached), then runs the
field; the same second VLM is resident at inference whenever `mars-t` or `mars` runs, so both the
training time and the card's memory carry it. If the weights are not cached, the first call refuses to
encode rather than use a randomly initialised VLM.

Read the held-out loss in `train_log.json`: `log` holds one entry every `[training] log_every` steps
and at the last, with `step`, `train_loss`, `val_loss` and `skipped`. `val_loss` is the flow-matching
loss on the demonstrations the module never saw (whole episodes when the dataset has several, else a
seeded row split, per `[training] val_frac` and `seed`), with the noise and flow times redrawn from
the seed so the curve is the module's. It is a fit diagnostic, not the study's answer: see the S2
design below.

Budget tens of minutes to an hour on the 5090 for the first run, and put the wall time and the final
held-out loss in the hardware facts table. `[training] steps` is a config key, not a flag.

### 2. Then `mars-t`

```bash
uv run --extra pi mars-franka mars-t --prompt "put the red block in the bowl" --trace
```

`[modes.mars-t] adapter_task` is the checkpoint just trained. The command hands it to
`policy.load_bundle(config, task=...)`, so the bundle carries the checkpoint's recorded scene: the
loop adds the ZED2 frame (letterboxed to `[task] render_size`) to every chunk's batch, the policy's
scene step encodes it into tokens, and the task module reads them. FRS + the task module: the executed
prefix is pinned to the reversed command, and every chunk the field produces is reshaped by the
module. The composed method is `mars`, FRS with the user module in the reversal *and* the task module
in the field (MARS is `user ∘ task`):

```bash
uv run --extra pi mars-franka mars --prompt "put the red block in the bowl" --trace
```

`[modes.mars]` names both checkpoints; a run names the first one that is missing.

### The S2 design

The task module is a policy-level adaptation, so the study block that measures it holds the module
constant across its arms and compares each arm with the same arm without it:

| arm with the task module | the same arm without it |
| --- | --- |
| `autonomous+task` | `autonomous` |
| `frs+task`, i.e. `mars-t` | `frs` |
| `mars` (FRS + user + task) | `mars-u` (FRS + user) |

The point of the pairing is that the only difference inside a row is the task module: the base policy,
the operator's readout and the prompt stay fixed. `mars-t` and `mars` are shipped commands.
`autonomous+task` is the task module on the base-policy anchor, and `frs+task` is the `mars-t`
composition under the block's name. Phase D, below, runs the whole block: `[study]` names its arms,
`study` runs the trials and the success entry, and `analyse` prints the tables.

**S2's verdict is task success on the robot.** There is no simulation-free proxy for it: the question
is whether the arm performs the task more often with the task module than without it. The offline
number is the held-out flow-matching loss in `train_log.json` and nothing else -- it says the module
fit the held-out demonstrations, not that the policy solves the task, so it gates a run (a module that
did not fit is not worth a block) but it is not the verdict.

## Phase D: running a study

A **study** is a block of trials. A trial is one **arm** (a command name: `autonomous`, `teleop`,
`fc`, `frs`, `mars-f`, `mars-u`, `mars-t`, `mars`, or any `[modes.<name>]` table) on one scene setup.
Rounds organise the block: round `r` runs every arm once, so the round number is the pairing key. The
operator resets the scene between trials and ends the trial; after each trial the operator answers one
question on the terminal -- did the task succeed? That y/n entry is the only human label the study
needs, and it is also the data: there is no recording API, so a block's evidence is the outcome
entered at the prompt plus the run's `run.json`, `trials.jsonl` and per-tick npz. The numbers are the
apparatus check first and a study second: see "How to read the tables".

### The two blocks

`[study]` in the shipped config names S2's first row (`arms = ["frs", "mars-t"]`). S1 and the other S2
rows are variant configs -- copy the shipped file and edit `[study] arms`:

| block | arms | what a row compares |
| --- | --- | --- |
| S1: de-corruption | `frs`, `mars-f`, `mars-u` and the anchors (`autonomous`, `teleop`) | the same corrupted readout handled three ways: plain FRS, the fixed lift `F`, the learned user module. Run this block with `study --corrupted` |
| S2: task module, row 1 | `frs`, `mars-t` | FRS with and without the task module; the shipped block |
| S2: task module, row 2 | `mars-u`, `mars` | FRS+user with and without the task module |
| S2: the policy anchor | `autonomous`, and a `[modes.<name>]` table with `mode = "none"` and `adapter_task` | the base policy's own chunk with and without the task module; the table is how "policy + task module, no steering" runs without new code |

A `[modes.<name>]` arm is composed exactly as the command of that name would be: the block's readout
condition, the same mode's adapter strings, and the `mars-f` table's `adapter_matrix` resolved by
the loop. Nothing about an arm is study-specific; the block only decides who runs when, and the
condition is the block's flag, not an arm's.

### Running one

The command takes the config, the task text and (optionally) the readout condition; everything else is
the `[study]` table's:

```bash
uv run --extra pi mars-franka study --config examples/pi05/mars/franka/configs/franka.toml \
  --prompt "put the red block in the bowl" [--corrupted]
```

Without `--corrupted` every trial is clean (no corruption, no noise), the faithfulness baseline;
`--corrupted` runs the whole block under the config's `[readout]`. S1 needs the flag: without it the
three "de-corruption" arms are all clean and `mars-f` is FRS.

Before the first trial it loads one base bundle per distinct task checkpoint (so a two-arm block holds
two modules resident) and opens the station and the SpaceMouse once. Then, for each trial in the round
order:

1. it prints `trial k/n: arm <arm>, pair <r>`;
2. it resets the station and digests the reset observation;
3. the arm runs for `[study] max_steps` control steps under the prompt;
4. it asks `success? [y = yes, n/blank = no, q = stop]`.

`y`/`yes` records a success, anything else -- a blank line included -- a failure. `q`, Ctrl-C or
Ctrl-D stops the block: the trials whose outcome was entered stay recorded, the trial that was running
or unanswered is not, and the command exits 130. There is no `--steps`, `--record-states`, `--trace`
or `--dry-run`: the block comes from `[study]` and a study runs the configured sessions. The readout
condition is the one flag a study takes, because it is a run condition and not a block parameter.

`round` is 0-based (`pair = 0` is the first round). `order = "shuffled"` draws each round's arm order
from `[study] seed`; `order = "blocked"` runs every trial of one arm before the next arm -- useful
for the apparatus check, where the operator wants to change one thing at a time.

**The scene resets between trials, not between arms.** The station's `reset()` is the episode signal,
and whether it physically restores the objects is a probe fact, not a promise: on a station whose
reset leaves the scene where the last trial put it, two trials that should pair do not. That is why
every trial records a scene digest and the analysis pairs only equal digests.

### What the records are

The block writes one run directory, `<[study] out>/<timestamp>_<config stem>/`:

```
outputs/mars_franka/study/20261125T101500Z_franka/
  trials.jsonl            one line per completed trial
  trials/frs-0.npz        one npz per trial: executed (T,8), plan (T,8), served (T,7), q (T,7)
  config.toml             the block's config file, byte for byte
  run.json                git HEAD and dirty flag, timestamp, arms, rounds, order, seed,
                          the config path and SHA-256, the effective interface's SHA-256,
                          the readout condition (corrupted/corruption/noise), and at the end
                          the recorded/aborted counts
```

Each `trials.jsonl` line has `run` (the run directory's name), `arm`, `pair`, `prompt`, `success`,
`steps`, `duration_s`, `authority`, `engaged_fraction`, `mean_r`, `q0` (the reset pose), `scene_hash`,
`config`, `config_sha256` and `timestamp`. A number the mode cannot measure is JSON `null`: a teleop
trial has no policy plan, so its authority is null; an autonomous trial has no command, so its
`mean_r` and authority are null, and its `engaged_fraction` is 0. In the npz, `plan` and `served` are
the executing chunk's own plan/command (the newest covering chunk in the ensemble variant), while
`executed` is the chunk's own step (or the ensemble mean in the variant); a value the mode does not
have is NaN in its array -- the shapes stay `(T, 8)/(T, 7)`, so a re-analysis
can tell "not measured" from a measured zero.

**Authority** is the study's one continuous metric: with `a` the action the station received (the
executing chunk's own step by default, the ensemble mean in the variant), `p` that chunk's policy step
for the executed index (the newest covering chunk's in the variant) and `r` its served command, all in action units,
`clip(<a-p, r-p> / ||r-p||^2, 0, 1)` on dims 0-6, over the steps where the command is above
`[command] deadband`. It is the fraction of the distance from the policy's plan to the operator's
command that the executed action actually travelled; 1 means the method delivered the operator's
command, 0 means it stayed with the policy. `engaged_fraction` is the share of steps above the
deadband, and `mean_r` the mean command magnitude over those steps. With the shipped `deadband = 0.0`
the operator is never idle: the noise makes the command nonzero at rest, so `engaged_fraction` is near
1 and the authority includes the noise's contribution. That is the experiment's premise, not a bug.

**Pairing** uses `(pair, scene_hash)`: two trials of different arms pair only if they ran the same
round and their reset observations digested the same. The digest is a SHA-256 of the rounded reset
joint angles and a 32x32 uint8 downsample of the exterior camera's frame, so a scene the station did
not restore is a different digest. The analysis reports the trials it could not match instead of
pairing them by round alone; that unmatched count is the honesty of the test, not a nuisance to hide.

### How to read the tables

```bash
uv run --extra pi mars-franka analyse --run examples/pi05/mars/franka/outputs/mars_franka/study/<run>
```

`--run` is repeatable and also takes a directory of runs (`--run .../study` reads every run under it);
the CSVs (`per_arm.csv`, `paired.csv`) land beside the runs unless `--out DIR` says otherwise.

The per-arm table is one row per (run, arm):

| column | meaning |
| --- | --- |
| `n`, `successes`, `success_rate` | the trials of that arm, how many succeeded, and the rate |
| `wilson_low`, `wilson_high` | the **Wilson score 95% interval** for that rate. Not the textbook normal interval: Wilson stays inside [0, 1] and does not collapse when an arm wins (or loses) every trial, which small blocks do |
| `n_authority`, `mean_authority`, `authority_se` | the mean authority over the trials with an engaged step and its standard error; `n_authority` says how many trials that mean is over |

The paired table compares every pair of arms **within a run**, on the matched `(pair, scene_hash)`
trials only, and says its `n_matched` and `unmatched`:

| column | meaning |
| --- | --- |
| `n_matched`, `unmatched` | how many trials paired (both arms started from the same round and scene) and how many did not; every other number in the row is over the matched trials |
| `success_a`, `success_b` | the two arms' success rates over the matched trials |
| `a_only`, `b_only`, `discordant` | the 2x2 table's discordant cells: trials where `a` succeeded and `b` did not, and the reverse. Only these carry information about a difference |
| `mcnemar_p` | **McNemar's exact two-sided test** (the binomial on the discordant pairs; no normal approximation, no scipy). `p = 2 * P(X <= min(a_only, b_only))` under the fair coin, conditioned on the discordant count; capped at 1, and no discordant pair is `p = 1` |
| `authority_diff` | mean paired difference (`b - a`) over the matched trials where both arms have an authority |
| `wilcoxon_p` | the **Wilcoxon signed-rank test** on those paired authorities: exact for at most 20 nonzero differences, otherwise the normal approximation with a continuity and a tie correction |

Neither test is a verdict. A Wilson interval at `n = 10` spans most of [0, 1], and McNemar only sees
the pairs where the arms disagreed, so a block's table tells you whether a difference is worth a
bigger block, not whether MARS works. Every number is **one operator's** -- the operator drives the
study arms and enters the outcomes -- and a handful of trials: read the block as an **apparatus check
first** (does the arm move at all, is the scene reproducible, are the digests pairing) and a study
second. A block where the anchors behave as expected and the digests pair is worth pooling into a
larger one; a block with a broken reset or a failed arm is a bring-up fact, not a result.

## Commands

```bash
uv run --extra pi mars-franka <command> [--config PATH] [--prompt TEXT] [--record-states NAME]
                                      [--steps N] [--trace] [--dry-run] [--corrupted]
uv run --extra pi mars-franka analyse --run DIR [--run DIR ...] [--out DIR]
```

| command | what it runs |
| --- | --- |
| `teleop` | the operator alone: stick and gripper button, no policy. Clean readout by default; `--corrupted` applies `[readout]` |
| `autonomous` | the policy alone: no operator device, the prompt is the task; clean readout by default |
| `fc` | flow control (Kao et al.): the command sets the chunk's initial condition; clean readout by default, `--corrupted` for `[readout]` |
| `frs` | flow reversal steering (Tang et al.): the executed prefix is pinned to the reversed command; clean readout by default |
| `mars-f` | FRS with the fixed corruption adapter (`[modes.mars-f] adapter_matrix = "corruption"`); with a clean readout the adapter is the identity, so this arm is FRS |
| `mars-u` | FRS with the learned user module (`[modes.mars-u] adapter_user`, written by `train-user`); a run names the file while it does not exist |
| `mars-t` | FRS with the learned task module (`[modes.mars-t] adapter_task`, written by `train-task`); a run names the file while it does not exist |
| `mars` | the composed method, MARS = `user ∘ task`: FRS with both learned modules (`[modes.mars] adapter_user` and `adapter_task`) |
| `session` | one long-lived process: opens the station and the source once, loads one base bundle per task checkpoint, and runs one trial per typed arm command (`teleop`, `autonomous`, the steered commands, or a `[modes.<name>]` table); Ctrl-C stops the running trial, `quit`/Ctrl-D exits |
| `train-user` | Phase B's user-module trainer: reads `[user] states`, writes `[user] out/user.pt` and `train_log.json`; not a session |
| `validate-user` | Phase B's offline validator: evaluates `[user] checkpoint` on the held-out states and writes `[user] out/validation.json`; no arm, no station |
| `train-task` | Phase C's task-module trainer: reads `[task] demos`, writes `[task] out/task.pt` and `train_log.json`; not a session |
| `study` | Phase D's block runner: the `[study]` arms x rounds, the scene resets, the y/n outcome, and the run's records |
| `analyse` | Phase D's analysis: reads the runs' `trials.jsonl` and prints and writes the per-arm and paired tables; no config, no station |
| `probe` | the bring-up report; moves nothing and records nothing |

| flag | meaning |
| --- | --- |
| `--config PATH` | the config file; default `examples/pi05/mars/franka/configs/franka.toml` |
| `--prompt TEXT` | the task text; required by every command that runs a policy or a session, optional for `teleop`, `probe` and `analyse` |
| `--record-states NAME` | keep the chunk-boundary states in `<config.states.dir>/NAME/states.npz`; every session command but `session` takes it, and `probe` refuses it |
| `--steps N` | stop after N control steps; session commands only, and a session caps each of its trials |
| `--trace` | print one line per tick: tick, mode, served command, action, the joints before it, gripper |
| `--dry-run` | fake station, source and bundle: no threepio, no torch, no checkpoint, no device |
| `--corrupted` | run with the config's `[readout]` instead of the clean readout; every session command, and `study` for the whole block. `probe` refuses it (it resolves `[readout]` as the interface calibration) |
| `--run DIR` | `analyse` only, repeatable: a run directory, or a directory holding run directories |
| `--out DIR` | `analyse` only: where `per_arm.csv` and `paired.csv` go (default: beside the runs) |

Ctrl-C ends a run and closes the station and the source; the exit status is 130 (`study` also returns
130 when the operator stops a block, with the finished trials recorded). The one exception is a
`session`: Ctrl-C inside a trial stops that trial and returns to the `session>` prompt (the model stays
loaded), and Ctrl-C at the prompt does nothing. A user error (config, missing
device, missing asset, missing threepio) prints one line to stderr and exits 2. `study`, `analyse` and
the trainers are not sessions: `study` refuses `--steps`, `--record-states`, `--trace` and
`--dry-run` (it takes the block's `--corrupted`), the trainers and `analyse` refuse every session flag
including `--corrupted`, and `analyse` also refuses `--config` and `--prompt` because it reads only the
records.

Every run that loads a checkpoint prints its cost once: `load_bundle: <total> s (config ..., model ...,
weights ..., processors ..., stats ...)`, and π0.5's own `pi05 load: <total> s (build ..., read ...,
copy ...)` before it. The load is once per process, not once per trial: a `session` preloads the
no-checkpoint bundle before its prompt (a teleop-only session pays that one load) and pays one more
load per distinct task checkpoint, and a `study` pays once per distinct task checkpoint.

`[policy] fast_load = true` is the shipped study setting. It builds π0.5's 3 B parameters on the meta
device (shapes only, no random initialization), reads `model.safetensors` straight into GPU memory and
assigns those tensors as the parameters, then restores the standard precision mix and checks a sample
against the checkpoint. The expected split is a few seconds of build instead of the probe's ~47 s, and
the probe's `pi05 load:` line will show it. It needs a CUDA target and falls back to the standard load
on any failure (one line, `pi05 fast load failed (<Type>: <message>); falling back to the standard
load`), so the result is the same either way; `fast_load = false` is the A/B, and the built-in default
for callers other than this config.

## Configuration

One config file per session: unknown keys are rejected, an absent key keeps the built-in default,
and the explicit offs are the strings `corruption = "none"` and `mode = "none"` (TOML has no null).
A variant file overrides individual keys, so a study condition is a file the repository keeps.

| section | knobs that matter, and where the number comes from |
| --- | --- |
| `[station]` | `host`/`port` (`10.42.0.1:9090`), `arm` (must be the single arm the probe prints), `rate = 15.0`, `gripper = "continuous"` (`"binary"` binarizes the policy's gripper at 0.5, the M3/n-droids DROID postprocessing, for the apples-to-apples comparison) |
| `[cameras]` | `exterior`/`wrist`/`third`: the station's camera keys (`observation/exterior_image_1_left`, `observation/wrist_image_left`). Absent `third` omits the image key, and the model fills it with a zero mask |
| `[policy]` | `path = "lerobot/pi05_droid"`, `stats = "assets/droid/norm_stats.json"`, `device = "cuda"`, `n_action_steps = 8`, `execution = "receding"`, `state_tokens = "all"` (`"meaningful"` is the openpi-parity prompt for a converted checkpoint: it tokenizes the 8 meaningful state dims, not the 32-wide padded tensor), `ensemble_decay = 0.1` (ensemble variant only), `dtype = "bfloat16"`, `fast_load = true` |
| `[command]` | `translation_gain = 0.6`, `rotation_gain = 1.0`, `twist_length = 0.2`, `deadband = 0.0`, `gain = "auto"`, `q0 = [0.010, -0.629, -0.002, -2.511, -0.010, 1.906, 0.007]` |
| `[readout]` | the corrupted condition: `corruption = {rotation_z_deg = 20}`, `noise = 0.35`, `seed = 0`. No session applies it unless it says `--corrupted`; the built-in defaults are the neutral off state (corruption off, noise 0.0) |
| `[steering]` | `n_reversal_steps = 10`, `pinned_steps = 8` |
| `[modes.fc]` | `mode = "flow_control"`, `tau = 15`, `lam = 2`, `ic_gain = "action"` (the 2026-12-04 bigger steering; the paper baseline is `tau = 8`, `lam = 1`) |
| `[modes.frs]` | `mode = "frs"` |
| `[modes.mars-f]` | `mode = "frs"`, `adapter_matrix = "corruption"` (or `"corruption_inverse"`, or 7×7 rows) |
| `[modes.mars-u]` | `mode = "frs"`, `adapter_user`: the user module `train-user` writes; absent until then |
| `[modes.mars-t]` | `mode = "frs"`, `adapter_task`: the task module `train-task` writes; absent until then |
| `[modes.mars]` | `mode = "frs"`, `adapter_user` and `adapter_task`: the composed method, both modules; each absent until its trainer has run |
| `[states]` | `dir = "assets/states"`: a session's `--record-states NAME` lands at `<dir>/NAME/states.npz` |
| `[user]` | `states` (the file or the session directory), `out` (`user.pt`, `train_log.json`, `validation.json`), `checkpoint` (`validate-user` and the study read it), `cues`, `sigma`, and the module's shape (`horizon`, `d`, `tdim`, `time_embedding`, `step_rank`, `cross_step_rank`, `additive`, `correct_by`) |
| `[task]` | `demos` (an existing demonstrations dataset; the old stack made it), `out` (`task.pt`, `train_log.json`), `checkpoint` (`[modes.mars-t]`/`[modes.mars]` read it), `token_source = "vlm_image"`, `render_size = 224`, `scene_rank`, `d`, `tdim`, `lambda_id` |
| `[training]` | `steps`, `batch`, `lr`, `val_frac`, `seed`, `log_every`, `val_depths`, `device`: the trainer's loop, its held-out split and the depths the validator runs |
| `[study]` | Phase D's block: `arms` (command names and `[modes.<name>]` tables, each must resolve), `trials` (the rounds: every arm once per round), `order = "shuffled"` or `"blocked"`, `max_steps` (a trial's cap, then the outcome question), `out` (the run-directory parent), `seed` (the shuffled order's) |
| `[spacemouse]` | `path` (empty by default: the search), `hid_id`, `full_scale`, `rotation_full_scale`, `source`, `sign` (strictly +1/-1), `gain` (per-channel sensitivity), `tare` |

The provenance of the numbers, because the runbook is also the record:

- `[station] rate = 15.0` is the checkpoint's action rate [R]: π0.5-DROID was trained at 15 Hz, and
  one served action per control step is one trained step. The probe compares it with the station's
  native rate, and a native rate below 15 Hz is a failure of the loop's assumption, not a knob.
- `[command] translation_gain = 0.6` and `rotation_gain = 1.0` are the 2026-11-30 natural-feel
  calibration [R]. They are the experiment's interface, not comfort settings: they set the command's
  magnitude in action units and hence its SNR against `[readout] noise`. Freeze them per study; a states
  file records the interface they belong to and `train-user`/`validate-user` refuse another.
  `twist_length = 0.2` is the mixed-unit scale of the bridge's 6-row solve (metres and radians weighted
  alike), not the plant's gain. The action unit's target delta is separate: `q_d = q + 0.2·v`, and
  artoo is DROID-exact (no n-droids damping, per-joint gains or pace clamp), so the realised fraction
  of that delta is the DROID plant's and is measured on this station with `jog`
  (`DESIGN.md`, "The station's action contract"). The n-droids station's 0.2-0.28 band was its own
  damping and gains; do not carry it over. On this 7-DoF arm
  `twist_length` is inert: the damped solve's weighting cancels, `F7` is the same to float precision, and
  the command moves <0.1% between 0.2 and 1.0 (`test_bridge` pins it), so it is a unit, not a feel knob.
- `[command] deadband = 0.0` action units means the operator is never idle: the interface's noise is
  present at rest too. That is the experiment's premise, not a bug, and it makes every training row
  active.
- `[command] gain = "auto"` is `1 / ||F||_2` when the corruption is on, so the corrupted command
  cannot clip; clipping would break the lift that makes MARS's learning problem well-posed.
- `[readout] corruption = {rotation_z_deg = 20}` is the study's known corruption, written in LIBERO's
  command-corruption grammar. It is the condition `mars-f` inverts; it is not a perturbation measured
  on this arm. The section is the **corrupted condition**, not a default: every session command runs
  the clean readout unless it asks for this with `--corrupted`, and so does a study block.
- `[readout] noise = 0.35` is per joint in action-standard-deviation units (the statistics file
  supplies the std). The study sets it; no paper does, and it applies only under `--corrupted`.
- `[steering] n_reversal_steps = 10` is the full reversal and `pinned_steps = 8` the executed prefix,
  the whole receding chunk, so all 8 executed predictions of every chunk are steered by the command
  (the ensemble variant sets it to 15, its whole chunk); 8/10 was the old 8-action synchronous path's
  Tang et al. ratio [R].
- `[modes.fc] tau = 15` and `lam = 2` are the 2026-12-04 manual-session values (whole-checkpoint-chunk
  tau, the initial condition re-written after the first Euler step); Kao et al.'s paper baseline is
  `tau = 8`, `lam = 1`, and the TOML comment says so [R]. `ic_gain = "action"` writes
  `(command - mean) / std`, the arm the recorded human study ran. A numeric `ic_gain` multiplies the
  command in the noise prior's sigma, but this command is already in action units, so a numeric gain of
  `15` wrote ~15 sigma and the post-processed action saturated at the station's `[-1, 1]` clip: the 2026-11-30
  `fc` log shows `|action|/|command|` ~ 6 with 100% of steps above 1 (max 5.29).
- `[policy] execution = "receding"` and `n_action_steps = 8` are the M3/DROID receding horizon: run
  the first 8 actions of the checkpoint's 15-step plan, then re-infer. The opt-in ensemble variant
  (`configs/franka-ensemble.toml`) sets `execution = "ensemble"`, `n_action_steps = 15` and
  `ensemble_decay = 0.1` (the weight `exp(-0.1 * age)` for each chunk that still covers the tick; with
  a 2-5 tick compute about three chunks contribute). Nothing in the papers sets the decay; it is a
  study choice.
- `[spacemouse] full_scale` and `rotation_full_scale` are **measured 350** on this station (2026-11-25):
  a stop-to-stop push and a stop-to-stop twist each reached ~350 raw counts on all three axes. A device
  that reports rotation as its own id 2 works too, with the same scales.
- `[spacemouse] source = [1, 0, 2, 4, 3, 5]`, `sign = [1, 1, -1, 1, 1, -1]` and
  `gain = [1, 1, 1, 1, 1, 1.5]` are the 2026-11-30 mapping [R]. `sign` is strictly `+1`/`-1` (sensor
  semantics); `gain` is the per-channel sensitivity, applied after the permutation and the sign, and
  the rz axis needed 1.5. `path = ""` lets the source search: the receiver's node numbering moves
  across boots, so it opens every 3Dconnexion node and uses the first that reports; pin a node only for
  debugging. A jog still confirms a direction after any change.
- `[spacemouse] tare = true` subtracts the device's rest six-vector. The device sends a report only
  when the stick changes, so a stick already at rest never reports: after the bounded wait a silent
  node is read as a zero offset, and the run header says `rest assumed zero: the node has not
  reported`. When the node does report, the captured offset is a device property (one session measured
  `x = +0.154` at rest; a later session read exactly zero), so without the tare a released stick could
  command a slow drift. The probe prints the offset every session.
- `[user] cues = 3` and `sigma = [0.2, 0.5]` are the calibration's: three cue draws per state, their
  readout noise uniform in that action-std range. `validate-user` fixes the noise at the midpoint and
  draws one fresh cue per held-out state; these are study choices, nothing measures them.
- `[task] token_source = "vlm_image"` is the one scene source this phase implements: the frozen VLM's
  image tokens of the scene camera (the ZED2). `render_size = 224` is what the camera frame is
  letterboxed to before the encoder; the VLM resizes it to its own resolution, so the number is the
  batch's side, not the model's. `lambda_id = 1e-3` is main's pull of the module's `A, b` toward the
  identity (a fresh, zero-head module is plain FRS). `d`/`tdim` are the module's width and time
  embedding; `[task] checkpoint` is what the study's task arms load.
- `[training] val_frac = 0.1`, `seed = 0` and `val_depths = [10, 4]` are the split and the two reversal
  depths the validator reports: the full reversal (`n_reversal_steps`) and a partial one. The
  validator reuses the trainer's split, so the module never saw the evaluated states; `train-task`
  holds out the demonstrations with the same rule (whole episodes when there are several).
- `[training] steps = 3000` is a study choice; nothing in the papers sets it. The first training run's
  wall time belongs in the hardware facts table below.
- `[study] trials = 10`, `max_steps = 600` and the S1/S2 arm lists are study choices; nothing measures
  them. `order = "shuffled"` with `seed = 0` fixes the block's run order (each round is the seed's
  permutation of the arms), so a variant config re-running a block has the same order; `"blocked"`
  runs arm by arm for the apparatus check. The authority metric is DESIGN.md's formula, computed by
  the study from the executed actions, the policy's plans and the served commands it records -- it is
  a measurement of the delivered command, not a label.
- **Every study number is one operator's and a small block's.** The operator drives every arm and
  enters every outcome, so the per-arm rates are that person's; the Wilson intervals, McNemar and
  Wilcoxon are there to keep a small n honest, not to make it large. Read a block as an apparatus
  check first (is the scene reproducible, do the digests pair, do the anchors move) and a study
  second.

`[command] q0` is the session's measured reset pose, pinned so the corruption lift `F7`, the
`mars-f` adapter and the trainer's replay are the same 7×7 across sessions; `[]` would capture the
station's reset pose at connect, and a station whose reset pose drifts would move `F7` between
sessions. The probe prints both the pose and the 7×7 `F` it produces.

## Troubleshooting

- **`ModuleNotFoundError: threepio`** — the client is not installed. Build and install it from the
  neodroid checkout as in Install (`uv build --all-packages --out-dir dist`, then
  `uv pip install --find-links dist neodroid-threepio`). It is not on PyPI.
- **`Disconnected`** — the client cannot reach `artoo` at `10.42.0.1:9090`: the station is not
  running, `r2d2-droid` still owns the arm, or the port is wrong. Stop the container
  (`docker rm -f r2d2-droid`), check the cable to `bb8`, start `.venv/bin/artoo --config artoo.toml`
  and read its stderr log, then `ping 10.42.0.1`. Connection refused with artoo started usually
  means artoo exited at startup because one device failed to open; read its stderr. The probe's
  station section is safe to run until it passes.
- **`SessionBusy`** — another client owns the station. Close it, or wait for its socket to time out;
  one session owns the station at a time.
- **`ActionTimeout`** — no request reached the station within `action_timeout_s`. Raise it in
  `artoo.toml` (this example runs `3600.0`): the session preloads the policy before the first
  `reset()`, and both the session prompt and the study's outcome prompt block on the operator.
- **franky `IncompatibleVersionException`** — the franky wheel does not match the robot server.
  Install the `by-robot-server-version/5/` wheel from Install and restart with `.venv/bin/artoo`.
- **The gripper's serial reports `Permission denied`** — the user is not in `dialout`, or a stale
  session hides the group. `id -nG | grep dialout`, then add the group and log out and in (or
  `newgrp dialout`), and run `hardware_check.py` again.
- **`uv run artoo` loses franky** — `uv run` re-syncs the venv from the lockfile and removes the
  manually installed franky wheel. Use `.venv/bin/artoo`.
- **Ctrl-C mid-step desyncs the connection** — an interrupted step leaves threepio's strict request
  sequence out of step. The session closes and reopens the station after the aborted trial (one
  printed line); if the next command still fails, start a new session.
- **`--record` exits with one line** — neodroid has no recording API yet (M4). The archived
  `mars-franka` branch records; today the evidence is the trial outcome entered at the study prompt
  plus the run's `run.json`, `trials.jsonl` and per-tick npz.
- **A 401 from the tokenizer** — the PaliGemma tokenizer is gated: accept the license for
  `google/paligemma-3b-pt-224` on the Hub and run `hf auth login` (or set `HF_TOKEN`). Everything
  cached? Set `HF_HUB_OFFLINE=1` to skip the check.
- **`--dry-run` passes but the real run fails** — the dry run builds fakes: no threepio, no SpaceMouse,
  no checkpoint, no station. A real run needs all of them, plus the statistics file when the readout
  has noise. The dry run also runs `mars-t`/`mars` without their task checkpoints (they are
  gitignored), so it checks the composition, not the hardware or the assets.
- **`lerobot/pi05_base` is missing (the scene tokens)** — the task module's scene reads the frozen
  VLM's image tokens, and its `SceneEncoder` loads `lerobot/pi05_base` (about 14 GB) on first use, at
  `train-task` and at `mars-t`/`mars`. Without the weights it refuses to encode rather than run a
  randomly initialised VLM (`no model.safetensors for ...`). The repo needs the same Hub auth as
  `pi05_droid`; a cache already populated on `chopper` works offline. It is a second VLM in the
  process, so a CUDA out-of-memory on a run that used to fit is this, not the policy.
- **`train-task` refuses the demonstrations dataset** — the loader discovers the dataset's feature
  names and refuses what it cannot map, naming the feature or role: it needs one `<arm>/joint_position`
  observation, that arm's `gripper_position`, and an action that is either one 8-wide float `action`
  or `<prefix>/joint_velocity` plus its `gripper_position` sibling; each configured camera role
  (`[cameras] exterior`/`wrist`) must match an image or video feature. The schema is the old n-droids
  recorder's; a refusal naming the action schema means a dataset from another station build or one
  recorded with a 7-wide action (the task module learns the grasp timing, so the gripper dim is
  required). There is no recording path on neodroid yet, so use a dataset the old stack wrote.
- **`mars-t`/`mars` names a missing task checkpoint** — the tables name `[task] checkpoint`
  (`assets/task/pilot/task.pt`), which is gitignored and absent until `train-task --prompt "<task>"`
  has run (with `[task] demos` pointed at the demonstrations dataset). The error names the file and
  the command that writes it; a dry run does not need it.
- **`train-task` refuses a checkpoint trained under another prompt** — a task module shapes one
  prompt-conditioned field, so the checkpoint records the prompt it was trained with and `train-task`
  refuses to overwrite a module recorded under another one. Point `[task] out`/`checkpoint` elsewhere
  for a different task, or move the module.
- **`study` refuses a session flag** — `study` takes `--config`, `--prompt` and `--corrupted` only:
  the block's arms, rounds, order, cap and output parent come from `[study]`. If the flag you want is
  a trial count, set `[study] trials`; if it is a step cap, `[study] max_steps`. The readout condition
  is the block's `--corrupted`, not a per-arm flag: `[study] arms` stays plain command names.
- **`analyse` refuses a record field** — the analysis reads the Phase D record and refuses a legacy
  or foreign one by name rather than dropping the column. A `trials.jsonl` written by an older
  protocol (the LIBERO study's fields, or a draft's `mean_|r|`) is not this block's; point `--run` at
  the run directory `study` wrote.
- **The analysis reports unmatched trials** — the two trials of a pair did not start from the same
  scene: `pair` matches (the round) but `scene_hash` does not, which is `reset()` not restoring the
  objects, a moved camera, or a scene the operator changed between trials. Fix the scene reset or
  read the matched tables only; do not pair by round alone.
- **`study` shows the GPU out of memory at the second arm** — the block loads one base bundle per
  distinct task checkpoint and holds it, so a two-arm block with the task module resident (S2) holds
  two models. A 5090 fits the shipped blocks; if one does not, run the arms as two one-arm blocks and
  analyse the two run directories together (`--run` is repeatable), accepting that they no longer
  pair.
- **A `--corrupted` run refuses to start with a missing statistics file** — the readout's noise is in
  action-standard-deviation units and the std comes from `assets/droid/norm_stats.json`. A clean run
  (every session's default) needs no statistics at all; `--corrupted` does whenever `[readout] noise`
  is nonzero. Download the file as above.
- **The SpaceMouse is not found, or its axes are wrong** — the probe's SpaceMouse section lists every
  hidraw node with its `HID_ID` and marks the 3Dconnexion ones: no node means the device or the udev
  rule; a node that stays silent while you push is the wrong interface, and a node silent at rest is
  the device's normal state (it reports only when the stick changes), so the source reads it as a zero
  offset after the bounded wait and the run header says `rest assumed zero: the node has not
  reported`. The shipped config leaves `path = ""`: the source opens every 3Dconnexion node and uses
  the first that reports, and the header names it. A pinned `[spacemouse] path` is checked by the
  probe, which FAILs a pin that is not a 3Dconnexion device (`[FAIL] pinned node ...: not a
  3Dconnexion node`) or that was silent while another node reported, naming the reporting node and
  the fix (`path = ""` to search, or that path to pin). A pin rots across boots, so retire it.
  Rotation is one check over both device layouts, so a `[FAIL] id 2 (rotation) reports` on the
  combined layout means neither the id 2 path nor the id 1 six-axis report's second triple
  (offset 7) moved. The probe names the node the source picks (`source would pick:`, or `none yet`
  when nothing had reported) and tallies `(id, byte length)` pairs: a six-axis single report is 13
  bytes, and its second triple is the rotation. Fix a direction with `[spacemouse] source`/`sign`
  after a low-gain jog; put a per-axis sensitivity in `[spacemouse] gain`, not in the sign, which is
  strictly +1/-1. The probe cannot see a sign because that needs motion.
- **The arm moves less than the command convention says** — expected, and the ratio is this stack's.
  A `joint_velocity` action is a target delta (`q_d = q + 0.2·v`), and the impedance loop realises only
  part of it per cycle; artoo is DROID-exact (no n-droids damping, per-joint gains or pace clamp), so
  measure the realised fraction on this station before trusting a number. The old stack's 0.2-0.28
  band is not artoo's: its data and these are not comparable. `jog` holds one constant command and
  reports the realised speed, and it prints the reset hold separately: `reset()` homes the arm with a
  blocking slew, so a trial's first ~0.5 s is the tail of that motion, not a response to the command.
- **The wrist hovers and does not move** — the DROID plant's wrist deadband, back on this stack. The
  old station deviated from DROID to hide it: K7 30 instead of 10, KQD 1.7, and elbow/wrist action
  trims of 0.7 and 0.6, against a ~0.045 rad deadband on joint 7. artoo uses DROID's exact gains
  (`artoo/droid.py`, no trims), so expect the deadband and a stronger elbow/wrist response per action.
  Measure joint 7 with `python jog.py --config configs/franka.toml --joint 6 --amplitudes 0.05 0.1 0.2
  0.35 --seconds 0.8 --settle 0.4 --out /tmp/jog.npz` before changing a number, and do not re-create
  the old trims. The jog is a throwaway script, not a runbook command, and the station now paces it.

- **`train-user`/`validate-user` refuse a states file collected under a different interface** — the
  states meta records the interface's SHA-256 (the `[spacemouse]` mapping and scales, the `[command]`
  gains, `twist_length`, `deadband` and `q0`, and `[readout]`); a file from another mapping is a
  different condition, so the trainer refuses it. A file without the field warns once and proceeds.
  Recollect with the study config, or point `[user] states` at the file the study config collected.

## Hardware facts this session ran under

Fill this in after the probe and the first teleop, and keep it with the run outputs. These are the
facts the code cannot know.

The measured rows are the 2026-11-25 session on the **old n-droids station** (probe only; the first
teleop did not run), with the 2026-11-30 SpaceMouse mapping and command-calibration rows marked. The
SpaceMouse and checkpoint rows carry over to artoo; the station, camera, plant and chunk rows do not:
re-derive them (probe, first teleop, `jog`) and record the date and the stack with them. Data from the
two stacks is not comparable.

| fact | this session |
| --- | --- |
| date, host, station | 2026-11-25; `chopper` (RTX 5090) ↔ `bb8` (n-droids station); arm `follower` |
| station native control rate (Hz) | **15**, and the loop's requested 15 matches it (probe `[PASS] rate`) |
| arms, action keys | one arm, `follower`; actions `follower/joint_velocity` (7,) + `follower/gripper_position` (1,) |
| station holds with no command | yes: max \|dq\| 0.0000 rad over 1.07 s (a compute overrun does not drift the arm) |
| camera feeds (exterior / wrist / third) | old station: exterior `scene_zed` 480x853x3 uint8 (mean 111/255), wrist `wrist_zed` 480x853x3 uint8 (mean 124/255); `wrist_zed_depth` 480x853 uint16 is present and unused; no third feed. artoo streams `observation/exterior_image_1_left` and `observation/wrist_image_left` at 320x180x3 (re-measure the means) |
| SpaceMouse node and HID id | 3Dconnexion **SpaceMouse Wireless** via its Universal Receiver, HID `0003:0000256F:0000C652`; the 3D-mouse interface is a **combined 13-byte report id 1** (translations at offset 1, rotations at offset 7). The 2026-11-30 session found the motion node at **`/dev/hidraw7`**, with `/dev/hidraw8` belonging to another device (`0003:000030FA:00002031`), so the pin was retired: `path = ""` and the source takes the first 3Dconnexion node that reports |
| translation full scale (`[spacemouse] full_scale`) | **350** measured (a stop-to-stop push reached 350 on x, y and z across the two runs) |
| rotation full scale (`[spacemouse] rotation_full_scale`) | **350** measured (a stop-to-stop twist reached 350 on rx, ry and rz) |
| `source` / `sign` / `gain` | 2026-11-30 mapping: `[1, 0, 2, 4, 3, 5]` / `[+1, +1, -1, +1, +1, -1]` / `[1, 1, 1, 1, 1, 1.5]`; the signs are strictly +1/-1 and the rz axis's 1.5 is a feel choice (the per-channel gain), so a jog still confirms a direction |
| rest-state six-vector | **assumed zero this session**: the device reports only when the stick changes, so a stick already at rest is silent and the source reads that as a zero offset after the bounded wait (the run header says `rest assumed zero: the node has not reported`); an earlier session saw x = +0.154, which is why `tare = true` |
| gripper ends: the `gripper_position` value that closes the jaws | **not yet verified** on artoo; the station clips the continuous value to [0, 1] (0 open, 1 closed) by default (`[station] gripper = "binary"` binarizes at 0.5) -- confirm at the first teleop |
| reset pose `q0` | `[+0.010, -0.629, -0.002, -2.511, -0.010, +1.906, +0.007]` rad (old station, reproducible to ~0.001 rad across the two probes; pinned in `[command] q0` -- re-check artoo's `reset_on_start` pose and re-pin if it differs) |
| `||F7||2`, auto gain, noise sigma | 1.3846; auto gain 0.7222 (= 1/||F7||2); noise 0.35 sigma -> action units `[+0.158, +0.275, +0.157, +0.301, +0.226, +0.229, +0.262]` for the 7 command dims (the 8th, +0.175, is the gripper dim the operator does not command) |
| command calibration at `q0` (2026-11-30) | noise floor **0.623** (0.35 x action std); full-push served / SNR: `+x 0.599 / 0.96`, `+y 0.430 / 0.69`, `+z 0.510 / 0.82`, `+rx 0.238 / 0.38`, `+ry 0.303 / 0.49`, `+rz 0.229 / 0.37`; the best is below 1.5, so the probe prints `[WARN]` |
| chunk time (ms) at `n_action_steps`: autonomous / `fc` / `frs` | old 8-action synchronous path: prepare 21; autonomous **670** (the first, cold chunk; the later warm chunks are inferred ~250-300) / `fc` 299 / `frs` 368; the 8-action window is 533 ms, so the warm chunks fit and only the session's first chunk overruns. the receding default computes the next chunk while the 8-action chunk executes (`n_action_steps = 8`), so the warm compute overlaps the motion -- re-measure the first chunk and the steady state |
| checkpoint / statistics | `lerobot/pi05_droid`, chunk 15, 10 denoising steps, 8-d action; cold `load_bundle` 57 s (the load prints `load_bundle: <total> s (config, model, weights, processors, stats)`, and π0.5 prints `pi05 load: <total> s (build, read, copy)` first); statistics installed from the 8 meaningful dims of openpi's 32-wide file; both image keys present |
| third camera convention | `right_wrist_0_rgb` omitted -> the model fills it with a -1 image and a zero mask (verified on the real pipeline: only `base_0_rgb` and `left_wrist_0_rgb` in the prepared batch) |
| user module: states file, scene, collecting runs | pending -- Phase B (unlocked by `--record-states` on the pilot runs) |
| `train-user` wall time, final held-out loss | pending -- Phase B |
| `validate-user`: per-arm cosines at each depth (paste the table) | pending -- Phase B |
| `mars-u` session check (date, what the push did) | pending -- Phase B, after `validate-user` passes the gate |
| demonstrations: `[task] demos` dataset, episode count, action schema it recorded | pending -- Phase C (needs a dataset the old stack recorded; recording is M4); the loader accepts a single 8-wide `action` column or namespace-separated action keys |
| `lerobot/pi05_base` cache location and size (the scene encoder) | pending -- Phase C (about 14 GB, a second VLM in the process) |
| `train-task` wall time, final held-out flow-matching loss (`train_log.json`) | pending -- Phase C |
| `mars-t` / `mars` session check (date, what the task module changed) | pending -- Phase C |
| study block: date, arms, rounds, order, the run directory (`run.json`'s `run`, `git_head`, `git_dirty`) | pending -- Phase D |
| study block: operator (who drove every arm and entered every outcome; the numbers are per-operator) | pending -- Phase D |
| study block: scene reset -- does `reset()` restore the objects? (matched vs unmatched counts per pair) | pending -- Phase D |
| study block: what the per-arm and paired tables said (paste the two tables or the CSVs' paths) | pending -- Phase D |
| probe output | `examples/pi05/mars/franka/outputs/mars_franka/probe-session.txt` (4/4 sections pass, 2026-11-25) |
