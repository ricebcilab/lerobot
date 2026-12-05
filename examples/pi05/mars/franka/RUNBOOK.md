# Runbook: one π0.5/MARS session on the neodroid Franka station

Copy-paste order for a hardware day. Every command is run from
`~/lerobot/examples/pi05/mars/franka` on **chopper** (`10.42.0.2`) unless it says **bb8**
(`10.42.0.1`). The branch is `mars-franka-v2`; the client is `threepio`, the station is `artoo`.

Read [`README.md`](README.md) for why each step exists; this file is only the sequence, the
expected output and the decision points.

---

## 0. Before you start

- E-stop in hand and tested. The arm is free of the table/person, FCI enabled, joints unlocked.
- Desk: end-effector load **1.1 kg**, CoM **[0, 0, 0.057] m** (artoo cannot set it).
- One terminal on bb8, one on chopper. Nothing else may own the arm: **r2d2 and artoo never run
  together**.
- Time: probe ~3 min (plus a 5 s SpaceMouse window), jog ~2 min, teleop bring-up 5 min, a
  10-trial block ~15 min including prompts.

---

## 1. Station on bb8

**One process owns the arm's FCI and each ZED.** `hardware_check.py`, `station_smoke.py` and `artoo`
all take them, so they run **one at a time, in this order** — the checks first with artoo stopped,
then artoo. Running a check while artoo is up is the usual cause of `CAMERA NOT DETECTED` (the ZED
is already owned) and of `recover failed: ... TCP connection got interrupted` (the FCI is).

```bash
# 1.1 nothing may own the hardware yet
docker rm -f r2d2-droid 2>/dev/null || true
pgrep -af "artoo|r2d2" || true          # expect no output; if an artoo from an earlier attempt is there, stop it
```

```bash
# 1.2 direct hardware check - artoo stopped
cd ~/neodroid
.venv/bin/python scripts/hardware_check.py --ip 172.16.0.2 \
  --wrist-serial 14452055 --exterior-serial 23474280 --yes
```

Expected: a JSON object ending `"ok": true`, with `cameras` true. The arm is exercised first
(connect, recover, reset, a 5 s hold, a 0.02 rad step), then each ZED opens and streams.

- `FAIL wrist open: ... CAMERA NOT DETECTED` — the ZED SDK cannot see that camera. With artoo
  stopped this is **not** a client conflict: check that both ZEDs appear in `lsusb` (they are
  USB 3 devices; one per controller, not a shared hub), reseat the cable, power-cycle the camera,
  and make sure no other process (a ZED sample, the old runner) has it open. Two commands pin it
  down — one camera at a time, then what the SDK itself enumerates:

  ```bash
  .venv/bin/python scripts/hardware_check.py --ip 172.16.0.2 --wrist-serial 0 --exterior-serial 23474280 --yes
  .venv/bin/python scripts/hardware_check.py --ip 172.16.0.2 --wrist-serial 14452055 --exterior-serial 0 --yes
  .venv/bin/python -c "import pyzed.sl as sl; print([(d.serial_number, d.camera_model) for d in sl.Camera.get_device_list()])"
  ```

  An empty list is USB/driver; one serial missing is that camera or its cable; both present means
  something else had them open. If artoo itself starts and streams both cameras, the cameras are
  fine and the check raced a process that had them.
- `connect ... NetworkException` on the arm — something else owns the FCI; find it with
  `pgrep -af artoo`, or the arm still has an error from a previous run: unlock/reset it in Desk.

```bash
# 1.3 station smoke - it starts and stops its own artoo, so nothing else may run
.venv/bin/python scripts/station_smoke.py --config artoo.toml --yes
```

Expected: `artoo smoke: starting the station from artoo.toml`, `station listening on <port>`, then a
JSON object with `"ok": true` and `checks` for `reset`, `second_reset`, `cameras`, `fresh_frames`,
`rate`, `clean_exit`. It uses the port in `artoo.toml` — the one the client must use too.

- `"error": "internal: connection: recover failed: NetworkException: libfranka: TCP connection got
  interrupted."` — another process still holds the FCI (a leftover artoo, or the check above has not
  released it). Stop it, wait ~10 s, retry.
- `"ok": false` with only `rate: false` (and `late_actions: 0`, both cameras fresh, and
  `clean_exit: true`) is a measurement artifact, not a fault. `achieved_rate_hz` is
  `n_ticks / (now - t0)` with `now` taken when the `spec` request is handled, so over the smoke's ten
  ticks the client's decoding of the last observation lands in the denominator; the station's camera
  grabs also run on its event loop, which is why `tick_jitter_ms` is a few ms. A genuine 15 Hz can
  read ~14.4 here. The real cadence is what the longer `probe` hold reports; note both numbers in the
  log and move on.

```bash
# 1.4 the config artoo will serve
cd ~/neodroid
$EDITOR artoo.toml
```

Your `artoo.toml` already exists from the M3 pilot. It must match the client (`configs/franka.toml`,
`10.42.0.1:9090`), so check these lines:

```toml
[server]
host = "0.0.0.0"            # not 127.0.0.1: the chopper must reach it
port = 9090                 # the client's port; an M3 config may still say 50051 - change it here
rate_hz = 15.0
action_timeout_s = 3600.0   # NOT 2 or 10: the session preloads the policy and both prompts block on you
```

and the camera keys must be the policy keys:

```toml
[cameras]
"observation/wrist_image_left"      = { backend = "zed", serial = 14452055, width = 320, height = 180 }
"observation/exterior_image_1_left" = { backend = "zed", serial = 23474280, width = 320, height = 180 }
```

Anything else (franky IP `172.16.0.2`, gripper by-id path, `reset_on_start`) is the M3 config;
leave it.

```bash
# 1.5 start the station (never `uv run artoo`: it re-syncs and drops the franky wheel)
.venv/bin/artoo --config artoo.toml
```

Expected on its stderr: the arm, both ZEDs and the gripper opening, then `listening on
ws://0.0.0.0:9090`. artoo exits immediately if any device fails to open — the last stderr line
names it. It has no idle grace; it holds the arm wherever it is while it runs. Leave it running for
the rest of the session.

```bash
# 1.6 from chopper: the port is open and reachable
nc -vz 10.42.0.1 9090
```

`Connection refused` from here means artoo is not running (or died); `timed out` means the network
or the IP.

---

## 2. Client on chopper

```bash
cd ~/lerobot
git branch --show-current                 # mars-franka-v2
uv sync --extra pi                        # PRUNES manually installed packages - always install the client AFTER this
uv pip install -e ~/neodroid/packages/neodroid-threepio
.venv/bin/python -c "import threepio; print(threepio.__version__)"   # 0.1.0
```

- Repeat the `uv pip install` after **any** `uv sync`. A plain `uv run` afterwards does not prune.
- Do not `pip install neodroid` from PyPI (unrelated project).

---

## 3. Probe: read the station before it moves

```bash
cd ~/lerobot/examples/pi05/mars/franka
uv run --extra pi mars-franka probe --config configs/franka.toml 2>&1 | tee outputs/mars_franka/probe.txt
```

Four sections — `configuration`, `station`, `spacemouse`, `policy` — each ends in `status: PASS`,
`status: FAIL (n checks failed)` or `status: UNAVAILABLE: <reason>`, then `probe: n/4 sections
passed`. The probe loads the checkpoint and sends one `reset()` plus `step(None)` holds; it never
sends an action.

The SpaceMouse section waits for you: push each translation axis to its stop (+x right, +y toward
you, +z down), twist each rotation axis to its stop, release, hold still for the half-second rest
read.

What to read in the station section:

```
manifest: arms ['follower'], cameras ['observation/wrist_image_left', 'observation/exterior_image_1_left'], ...
[PASS] reset pose q: ...
[PASS] camera exterior: ...
[PASS] holds without a command: max |dq| 0.0000 rad over 1.00 s, 15 steps
[PASS] action shape: (8,) ...
spec: achieved 14.9x Hz, tick jitter 0.xx ms, late actions 0, action normalizations 0, build ...
```

`late actions 0` and `achieved` within a few % of 15 Hz is the station behaving. A FAIL here is
worth fixing before any policy run.

---

## 4. Plant check: the wrist first

The plant is DROID-exact (no per-joint trims, K7 = 10), so the wrist has a deadband the old stack
hid. Measure it once per station session:

```bash
uv run --extra pi python jog.py --config configs/franka.toml --joint 6 \
  --amplitudes 0.05 0.1 0.2 0.35 --seconds 0.8 --settle 0.4 --out /tmp/jog-wrist.npz --yes
```

Then one translation joint:

```bash
uv run --extra pi python jog.py --config configs/franka.toml --joint 0 \
  --amplitudes 0.05 0.1 0.2 0.35 --seconds 0.8 --settle 0.4 --out /tmp/jog-j0.npz --yes
```

Expected: a table of `asked / speed / ratio`, a `reset:` line, `verdict: <text>`, and
`jog: wrote /tmp/jog-*.npz (N sends)`.

- `verdict: constant scale ...` — the plant is proportional over these amplitudes. Record the ratio
  band; it replaces the old `0.2–0.28` note (those numbers are n-droids and not comparable).
- `verdict: deadzone below X units` on joint 6 — the DROID wrist deadband. It is expected; it is
  not a fault, and it is not fixed client-side. Note the threshold; it bounds how fine a wrist
  correction the operator and the policy can make.
- `verdict: capped ...` or `no motion` — stop and investigate (payload, gripper, fault).
- The watchdog aborts a hold that moves more than `--max-travel` (0.5 rad); an abort exits 1.

---

## 5. Teleop: the interface

```bash
uv run --extra pi mars-franka teleop --config configs/franka.toml --prompt "pick up the tomato"
```

- `--steps N` caps the run; without it, Ctrl-C ends it. `--trace` prints every tick.
- Move every axis slowly, then quickly; check translation is continuous (no start-stop), the
  wrist responds (or hits the deadband you measured), and the gripper button opens/closes.
- Ctrl-C during the run stops the loop; the arm holds its last target. `reset` homes it.
- If a direction is inverted, fix `[spacemouse] sign` (strictly ±1), not `gain`.

---

## 6. Autonomous smoke: the policy alone

```bash
uv run --extra pi mars-franka autonomous --config configs/franka.toml \
  --prompt "pick up the tomato" --steps 50 --trace
```

50 ticks ≈ 3.3 s. Expect one action per tick, `n_action_steps 8` in the header, the next chunk computed
during the current 8-action chunk (no boundary pause), and the arm moving smoothly. Watch for the one
warning `loop: the next chunk was not ready at tick ...` — it means a compute overran its estimate and a
tick waited; report it, do not ignore it.

Ctrl-C at any point; the station is closed on the way out.

---

## 7. The block

Edit `configs/franka.toml`, `[study]`:

```toml
arms = ["teleop", "fc", "frs", "mars-f", "mars-u"]   # the conditions you want in this block
trials = 10            # rounds; each arm once per round
order = "shuffled"     # seeded; "blocked" runs one arm at a time
max_steps = 600        # ~40 s per trial at 15 Hz, then the outcome question
out = "outputs/mars_franka/study"
```

`mars-f` uses the corruption's fixed lift and `mars-u` needs `assets/user/rotz20/user.pt`; a missing
checkpoint is one line naming the file, before anything moves. `autonomous` and `mars-t`/`mars` can
be added to `arms` the same way.

Run the block **once per condition of the readout** — `--corrupted` is a block flag, not an arm
flag:

```bash
# corrupted condition (the config's [readout]: rotation_z 20 deg, noise 0.35)
uv run --extra pi mars-franka study --config configs/franka.toml \
  --prompt "pick up the tomato" --corrupted

# clean condition (the same arms, the faithfulness baseline)
uv run --extra pi mars-franka study --config configs/franka.toml \
  --prompt "pick up the tomato"
```

Per trial: `reset()` (1–2 s, the arm homes), the run, then the prompt

```
study: <arm> pair <n>: success? [y = yes, n/blank = no, q = stop]
```

`y`/`yes` = success, anything else (Enter included) = failure, `q` stops the block cleanly (the
finished trials stay). The prompt blocks, which is why the station's `action_timeout_s` is 3600.

At the end it prints `study: <run_dir>` and exits 0, or 130 if you stopped early. The run directory
is `<out>/<UTC timestamp>_franka/` and contains:

| file | contents |
|---|---|
| `run.json` | the config copy, its SHA-256, the interface digest, the readout condition (corrupted/clean, corruption, noise), git state |
| `trials.jsonl` | one line per trial: `arm`, `pair`, `success`, `steps`, `duration_s`, `authority`, `engaged_fraction`, `mean_r`, `q0`, `scene_hash`, `timestamp` |
| `trials/<arm>-<pair>.npz` | the per-tick rows: `executed` (T,8), `plan` (T,8, newest covering chunk), `served` (T,7, newest covering chunk), `q` (T,7) |
| `config.toml` | the exact config that produced the block |

---

## 8. Analyse

```bash
uv run --extra pi mars-franka analyse --run outputs/mars_franka/study/<corrupted dir> \
  --run outputs/mars_franka/study/<clean dir>
```

Prints a **per-arm table** with one row per `(run, arm)` — so a corrupted run and a clean run passed
together show the same arms side by side — plus a **paired table per run** between its arms, matched
on `(pair, scene_hash)` (the round and the reset scene's digest) and tested with McNemar's exact test
for success and the Wilcoxon signed-rank test for authority. CSVs are written beside the run
directories. One `--run` gives the per-arm table and that run's paired table.

The corrupted-vs-clean contrast is therefore two rows (one per run), not an automatic paired test:
each block is one readout condition, and the pairing that `analyse` performs is between arms inside a
block.

---

## 9. Interactive alternative (several conditions without reloading)

```bash
uv run --extra pi mars-franka session --config configs/franka.toml \
  --prompt "pick up the tomato" --steps 600
```

```
session: prompt 'pick up the tomato'; readout: clean unless a line adds --corrupted; type help ...
session> teleop                 # one trial; Ctrl-C stops it at the next tick (connection kept)
session> frs
session> frs --steps 60 --corrupted   # one corrupted line in a clean session, capped at 60
session> prompt "put the block in the bowl"
session> reset                  # home the arm and print its pose
session> help
session> quit
```

- `--steps N` is a **session** flag (every trial); a line may carry its own `--steps N` for that
  trial only (`frs --steps 60 --corrupted`).
- The bundle is loaded once and reused; `mars-*` lines load their checkpoints on first use.
- Ctrl-C inside a trial stops it at the next tick and keeps the connection; a second Ctrl-C aborts
  the call and reopens the station (an interrupted `step` or `reset` leaves the client desynced).
  Ctrl-C at the prompt is a blank line.
- `--record-states NAME` collects one row per compute start into `assets/states/NAME/states.npz`;
  this is the only kind of recording neodroid supports today (no LeRobot dataset, no `--record`).

---

## 10. Failure playbook

Every failure below prints **one line** to stderr and exits 2 (a traceback means a bug, not a user
error).

| message | cause | fix |
|---|---|---|
| `cannot connect to ws://10.42.0.1:9090: Connection refused` | artoo not running on bb8 | start `.venv/bin/artoo`; if it exits, read its stderr (a device failed to open) |
| `... timed out` | wrong IP, cable/network, or artoo hung | `nc -vz 10.42.0.1 9090`; restart artoo |
| `SessionBusy` | another client still owns the session | close the old client / wait a few seconds; one station, one client |
| `ActionTimeout` | no request within `action_timeout_s` | keep 3600; something blocked longer than that |
| `CAMERA NOT DETECTED` in `hardware_check` | another process holds that ZED, or it is not enumerated | stop artoo, `pgrep -af artoo`, `lsusb \| grep 2b03`, then the one-camera checks above |
| `internal: connection: recover failed: NetworkException: TCP connection got interrupted` in `station_smoke` | the smoke starts its own artoo, so the FCI is already owned (artoo is running) | stop artoo, wait ~10 s, rerun the smoke |
| `ModuleNotFoundError: threepio` | client removed by a sync | `uv pip install -e ~/neodroid/packages/neodroid-threepio` again |
| `... does not answer request N` / `protocol` | Ctrl-C left an unread observation | the session reopens itself; otherwise start a new session |
| franky `IncompatibleVersionException` | wrong franky wheel for the control box | the `by-robot-server-version/5/` wheel from `neodroid/docs/hardware-deploy.md` |
| gripper `Permission denied` | the user is not in `dialout` | `id -nG \| grep dialout`, log out/in or reboot |
| `--record: recording is not in neodroid yet (M4)` | no dataset recording on this stack | use the archived `mars-franka` branch, or `--record-states` |

---

## 11. What this stack changes vs the old n-droids days

- **Continuous gripper**: the 8th action is a 0–1 position, not open/closed at 0.5. Every old trial
  is not comparable on that dim.
- **DROID-exact plant**: the old station's K7 = 30 and per-joint trims (elbow 0.7, wrist 0.6) are
  gone. Expect the wrist deadband back and a stronger elbow/wrist response; re-measure with `jog`
  before trusting numbers.
- **Receding horizon (default)**: each chunk executes its first 8 actions from index 0, and the next
  compute starts `ceil(compute / period) + 1` ticks before exhaustion. The plan's tail (indices 8–14)
  is discarded by design, because the next compute re-plans it from a fresher observation. The earlier
  failure -- the arm stalling at ≈(0.55, 0, 0.25) m with the gripper never closing -- came from the
  ensemble only ever executing a plan's middle indices; this is the M3/DROID execution.
- **Temporal ensemble (opt-in)**: `--config configs/franka-ensemble.toml` executes the weighted mean
  of every chunk that still covers the tick (`w = exp(-0.1·age)`, `L = 15`); a plan's later steps are
  only reached through an older chunk's weight. It averages the per-chunk readout draw, so the
  per-step noise is ≈0.39σ (2-tick compute, `autonomous`), ≈0.49σ (`fc`), ≈0.58σ (`frs`); state the
  effective dose with any rate. `readout.seed` no longer fixes the draw sequence.
- **FRS's reversal** starts at each chunk's own tick; in the ensemble variant the blends of reversal
  phases can dilute it (raise `[policy] ensemble_decay`, 0.3 makes the newest chunk dominate). The
  receding default has no such blend.
- **Study `authority`** measures the executed action against the executing chunk's `(plan, served)`
  pair (the newest covering chunk's in the ensemble variant); it is a secondary number and not
  strictly comparable across arms with different compute times.
- **No recording**: no dataset, no `--record`, no `diagnose`. Success/failure is the data, entered
  at the prompt; `run.json` + `trials.jsonl` + `npz` are the record.

---

## 12. Day checklist

- [ ] E-stop tested; Desk load 1.1 kg / CoM [0,0,0.057]; FCI on.
- [ ] `docker rm -f r2d2-droid`; `artoo.toml` has `action_timeout_s = 3600.0`, port 9090, the two
      policy camera keys.
- [ ] `.venv/bin/artoo` up; `hardware_check.py` and `station_smoke.py` green; `nc -vz` from chopper.
- [ ] `uv sync --extra pi`, then reinstall `neodroid-threepio`, then `import threepio` prints 0.1.0.
- [ ] `probe`: 4/4 PASS; `spec` achieved ≈15 Hz, late actions 0.
- [ ] `jog --joint 6` and `jog --joint 0`: record the ratios and the wrist deadband in the log.
- [ ] `teleop` 2 min: continuous motion both ways, wrist, gripper.
- [ ] `autonomous --steps 50`: smooth, no `next chunk was not ready` warning.
- [ ] `[study]` arms/trials/max_steps set; corrupted block run, then clean block.
- [ ] `analyse --run <corrupted> --run <clean>`; save the run directories and the CSVs.
