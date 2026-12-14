# The cursor study redone without goal hints

Status: design, agreed in conversation on 2026-12-08, awaiting the user's approval of this document. Nothing is built.
Items marked _(my call)_ were proposed by me and not explicitly decided by the user; everything else was.

## 1. Why

In the cursor study (paper Fig. 2b, the grid; Fig. 2c, the demo-time curve; the people study) the scene tells the
models which target is the goal:

- Every obstacle is placed relative to the line from the start to the goal (`lerobot.envs.cursor.place_obstacles`):
  T2's disc sits halfway along it, T3's wall crosses it, T4's ring surrounds the goal, T5's ring round the start
  opens away from the goal.
- The start is drawn so that only the goal is 0.35–0.5 away (`_layout`); the other targets can be anywhere. In 44% of
  layouts the goal is the only target at that distance, and picking among the targets at that distance finds it 69%
  of the time against 25% by chance. This holds in T1 too.
- The 11-09 decoy pilot (U1×T2, seed 0) measured what the obstacle cue was worth: trained on obstacles placed about a
  random target, MARS-UT fell from 84.8% to 52.2% on the grid's layouts and fine-tuned + FC from 41.2% to 13.0%
  (`results/cursor_sim/reports/decoy_any/pilot.md`).

The study is meant to show how well each arm gets the goal from a corrupted operator. With the goal readable off the
scene it partly shows how well each arm reads the scene. The redo removes every goal cue from what the models see,
so the only source of the goal is the operator.

## 2. Goals, non-goals, anti-goals

Goals

- Nothing a model sees (picture, prompt, cursor state) predicts the goal better than chance, by construction.
- Every trial of an obstacle task tests avoidance as far as the task allows (T2, T4, T5 always; T3 in about 40% of
  reaches, reported separately).
- The base policy reads the scene as the task module and the fine-tuned policies do, from pi0.5's image tokens, with
  no privileged target geometry.
- The whole cursor pipeline is rebuilt from scratch on one consistent recipe: base policy, user modules, task modules,
  fine-tunes, refits, the grid, the curve, the study's tuning.

Non-goals

- LIBERO is untouched.
- No new arms, users or tuning rules: the grid's and the curve's arms, users U1–U4, noise 1.0 at every read, the tuned
  knobs and the seeds stay as in `configs/grid.yaml` and `configs/grid_demo_time.yaml`.
  _(Changed by the user on 2026-12-13, to ease the study for people: the noise is 0.8 and U4's curl is milder; 3.3.)_
- No people sessions in this round; the study protocols are retuned once the grid exists.

Anti-goals (it fails even if it runs)

- A cue left anywhere: in the layout rule, the validity check, the rendering, the prompt, the copies or the trial
  records a model reads.
- Impossible trials, or a target no route reaches (an unreachable target would itself say it is not the goal).
- Overwriting the old results or checkpoints before the new pipeline is ready.

## 3. Layouts

### 3.1 The principle

The whole layout (the 4 targets, the start, the obstacles) is drawn without knowing the goal, and the goal is then
drawn uniformly among the 4 targets. Every rule a layout must meet applies to all 4 targets alike. A test pins it:
for a given seed the layout is identical whichever target becomes the goal (the generator does not take the goal at
all, and the goal comes from a draw made after the layout).

### 3.2 Geometry

- 4 targets in every layout, the base policy's training included (the deployment task). Target radius 0.05 as today.
- Targets at least 0.25 apart (today 0.12).
- Every target 0.3–0.55 from the start (today only the goal, at 0.35–0.5). The start keeps the env's own clearance
  from every target.
- Redraw until valid. A layout is valid when every obstacle disc is clear of every target (disc radius + target radius
  - 0.01) and of the start (disc radius + 0.03, except T5's ring, which encloses the start), and the expert's planner
    (`plan_route`, clearance 0.05, then 0.03 and 0.015, the other targets avoided) finds a route from the start to every
    target. The rejection order (targets, then the start, then obstacles, redrawing targets after too many refusals) is
    left to the builder, as long as no step looks at the goal.
- Decided by the user 2026-12-10 (after the first check): a layout is valid only when, in addition, the demonstrator
  completes a reach to every one of its four targets. The planner's route alone left valid layouts holding a target
  the demonstrator fails (T3 9.0%, T4 22.9%, T5 1.0% of layouts; every T4 failure on a route found only at clearance
  0.015), and dropping those failed demonstrations would drop them by goal, a goal cue in the training sets.

### 3.3 The tasks

Every target gets the same obstacle, or the obstacles are drawn about the start, never about a target in particular.

| Task | Obstacles                                                                                                                                                                                                               | Valid (band 0.3–0.55)                                            |
| ---- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| T1   | none                                                                                                                                                                                                                    | 100%                                                             |
| T2   | one disc on every start-to-target line, radius 0.05, halfway, offset 0.008–0.015 to a side drawn per disc                                                                                                               | 94%                                                              |
| T3   | clutter: 12 discs of radius 0.035 scattered uniformly within 0.45 of the start, kept clear of targets, start and each other                                                                                             | 100%; the straight path to a target is blocked in 39% of reaches |
| T4   | a ring round every target: ring radius 0.10, disc radius 0.015, gap 0.12, the gap facing away from the start turned 15–30° to a side drawn per ring                                                                     | 58%                                                              |
| T5   | one ring round the start as today (ring radius 0.14, disc radius 0.02, gap 0.16), its gap at a random angle, the angle alone redrawn while any target's straight line from the start leaves through the gap _(my call)_ | 99%                                                              |

A gap at a plain uniform angle leaves the straight line to the goal open in 20% of reaches (today's T5 avoided this by
turning the gap away from the goal, which the redo cannot do). Redrawing the angle while it opens onto any of the four
targets' lines treats every target alike, always finds an angle, and takes about 2 draws (scratchpad
`symmetric/t5_blocked.py`, 3,000 layouts), so T5 stays blocked on every trial.

The validity rates were counted with the env's own placement and planner (scratchpad
`symmetric/feasibility.py`, `t3_and_band.py`, `clutter_near.py`, 400 target sets each); with redrawing they only cost
sampling time. The planner must run with 12 angles, as the expert's does: with 8 it misses ring gaps and reports rings
as impassable.

**Eased for people (2026-12-13, the user's choices).** A person at the first settings would collide on most trials,
so the obstacles, U4's curl and the noise were scanned with teleop alone (the scripted user through each of the four
users' distortions, 200 to 500 trials a cell; `results/cursor_goal_free/probes/`) and set so that unassisted control
succeeds on about a third of the obstacle trials and no user succeeds every time without obstacles:

| Task | Obstacles now                                                                                                                                                                       | Teleop alone, U1 / U2 / U3 / U4 (mean) |
| ---- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------- |
| T1   | none                                                                                                                                                                                | 67 / 64 / 91 / 75 (74%)                |
| T2   | the disc on every start-to-target line, radius 0.04 (was 0.05)                                                                                                                      | 25 / 24 / 35 / 31 (29%)                |
| T3   | the 12 scattered discs of radius 0.035, none within 0.12 of the start (`start_clearance`; was 0.03)                                                                                 | 42 / 36 / 14 / 28 (30%)                |
| T4   | a ring round every target: ring radius 0.12, disc radius 0.015, gap 0.2, the gap turned 90–120° away from the start (`gap_away_from_start`); T4's targets stand at least 0.35 apart | 28 / 30 / 24 / 29 (28%)                |
| T5   | a half circle round the start (ring radius 0.14, `arc: 180`), its gap turned 150–180° away from the targets' mean direction (`gap_away_from_targets`): it stands in front of them   | 31 / 31 / 49 / 45 (39%)                |

A ring's gap direction is given as the degrees it is turned away from the reach's other end (0 faces it, 180 faces
directly away), to a side drawn per ring. T4's wider spacing is the task's own (`min_target_sep` on the grid's T4), the
other tasks keep 0.25.

The noise at every read is 0.8 (was 1.0): at 0.5 U3 reached every T1 target, at 1.0 the obstacle tasks fell to 22–34%.

U4's curl is 5 with tau 0.2 (was curl 20 with tau 0.1). Only the product of the two matters to how hard the user is:
a held push ends up turned by atan(tau x curl) and the cursor closes on its target at 1 / (1 + (tau x curl)^2) of full
speed. At the old product of 2 that is a fifth of full speed, and U4 ran out of time on nearly two thirds of trials
without any obstacle; at 1 it is half speed, and U4 is level with U1 to U3.

Every trial records whether the straight line from the start to the goal meets an obstacle (`blocked`). Results are
reported on all trials, and on T3 also on the blocked ones; splitting after the fact leaks nothing.

## 4. The base policy

### 4.1 What it reads

- The picture only: no target tokens, no goal flag. The cursor's position and recent motion enter as today's cursor
  token.
- The picture is rendered as today (high contrast, obstacles drawn, the goal never marked) except that the targets
  are coloured. A palette of distinct colours, 4 drawn per trial without replacement, independent of the goal
  _(my call: about 6 colours SigLIP separates well, none close to the obstacles' or the background's colour)_.
- Image tokens: pi0.5's SigLIP and projector tokens of the picture (256 patches × 2048), at full width (no PCA),
  each patch placed by its offset from the cursor, its half width and the offset's length in units of 0.2 screen, as
  the task modules (`token_geometry: relative`) and the fine-tunes (`scene_geometry: relative`) already do.

### 4.2 How the goal is shown

- A language prompt, in the 75% of training samples where the goal is shown (goal dropout 0.25 per sample, as the
  old base): "go to the <colour> target". In the other 25%, and in every arm at test, a generic prompt: "go to a
  target" _(my call: the wording)_.
- "Pre" fusion: the prompt enters as pi0.5's word embeddings (its tokenizer and input embedding table, as
  `embed_prefix` hands them to the language model), next to the image tokens; the cursor policy's own transformer
  fuses them. No language model runs. The handful of distinct prompts are embedded once and stored with the policy.
- Approaches considered: a goal token with the goal's position (rejected by the user as "largely cheating"); a goal
  mark drawn into the picture (two encodings per layout, the instruction inside the observation); never showing the
  goal (kept as a control, 4.4); a frozen PaliGemma in front fusing picture and prompt ("post", closer to pi0.5 but a
  2B forward per layout and prompt, and the task module would read different tokens).

### 4.3 Training

- Layouts without obstacles (T1's rule). Obstacles stay new to it, so avoidance is what a task module or a fine-tune
  adds _(my call, not objected to)_.
- Otherwise today's recipe as far as it applies: 20,000 demonstrations, flow matching, 40,000 steps, EMA, one picture
  per layout, no rigid copies (20,000 real layouts) _(my call)_. Width and depth as today for the first check; changed
  only if the check falls short.

### 4.4 The first check, before anything else is built on it

Train the picture-only base (goal dropout 0.25) and a control with the goal never shown (dropout 1.0), and compare
them with today's base (`flow_goaldrop`, target tokens) on new T1 layouts:

- goal shown, policy alone: hits (the new base with the colour prompt, today's with its flag);
- goal hidden, the arms' way: FRS with the expert operator through each of U1–U4 at noise 1.0.

The numbers go to the user before anything else runs. The control says whether showing the goal in training helps the
hidden mode the arms play. _(My call: "clearly short" = more than 5 points below today's base on either measure; the
user decides.)_ If the picture-only base falls clearly short, first a wider or deeper policy is tried (one more
training); if that is still short, the user picks the fallback with those numbers in hand. The candidate fallback is
target tokens plus the picture, each target token carrying its position and colour and no goal flag, the goal shown by
the colour prompt only: today's flag sits on the goal's own token and would hand over its position, which the user
rejected. _(My call: the order and the candidate.)_

## 5. Speed

One speed. The demonstrator records at the speed the cursor plays, so `control.speed_gain` and `control.gain_mode`
go, with their two modes of slowing (smaller steps; each planned step over more control steps). _(My call: that
speed is the study's current speed, half the old demonstrations', which the participants played.)_ The time limits are
re-chosen per task at that speed from the expert's completion times; the proposed values go to the user before the
runs. Full deflection becomes the new demonstrations' peak speed (`MAX_SPEED` 1.2 to 0.6 screens/s), so a push, the
FRS reference and noise 1.0 keep the scale they have in the study today. Flow Control's `ic_gain` stays: it is the
method's own parameter and is written in units of the policy's noise, not of speed.

Decided by the user 2026-12-10: 4.0 s for T1, T2 and T3, 6.0 s for T4 and T5 (proposed 3.5 / 4.0 / 4.0 / 6.0 / 5.5 s,
1.5 x the larger 99th percentile of the expert's and the demonstrator's completion times; old 5 / 8 / 8 / 8 / 8 s).

## 6. Everything built on the base

- Scene tokens at full width everywhere (no PCA): the base, the task modules, the fine-tunes, the refits.
- 32 rigid copies of every demonstration for the task modules and the fine-tunes, at every budget, as today; the
  base has none (4.3).
- Grid (Fig. 2b): as `configs/grid.yaml`, with 300 demonstrations per task module and fine-tune, each task module
  trained with the grid's user in the loop (T2 with U1, T3 with U2, T4 with U3, T5 with U4), fine-tunes matched to the
  modules (same tokens, same copies, relative geometry), refits of the user modules on each fine-tune, 5 seeds (seed 0
  tuned, 1–4 at its settings).
- Curve (Fig. 2c): budgets 1, 2, 4, 8, 15 and 30 minutes of demonstrating (was 0.5 to 180), 3 seeds. At the old
  demonstrations' speed 30 minutes was about 1,870 demonstrations, about 60,000 pictures and 57 GB of full-width
  tokens per run; at half speed a demonstration takes about twice as long, so about half that. The full scope stands
  (the user, 2026-12-13): six budgets, the grid's four obstacle tasks, three seeds; `configs/grid_goal_free_demo_time.yaml`,
  built and played by `experiments/fig2c_demo_time.sh SEED`.
- Scene stores are cleared as soon as nothing reads them (the user, 2026-12-13). A task's store is used only by its
  module, which writes it, and its fine-tune, which reads it, so `experiments/fig2b_grid.sh` removes it once both are
  trained (a seed's four are about 85 GB; `KEEP_STORES=1` keeps them), and the curve's script will do the same per
  task and seed. The users' store and the sweep's store stay, since every seed reads them. In the study a visit's
  scene arrays leave `checkpoints/scene/<protocol>/` once its last trial is played (`run_experiment.clear_scenes`; a
  visit stopped midway keeps them for `--resume`).
- Fine-tunes start from the new base, as today's start from `flow_goaldrop`.
- User modules (U1–U4) trained on the new base, open loop, as today's recipe: the frozen policy runs with the goal
  hidden (the generic prompt) throughout, as `hide_goal` does today, since every arm plays it that way.
- The task modules keep today's split: their flow-matching term samples the goal shown or hidden (dropout 0.25, the
  colour prompt or the generic one), their field term (the user's commands through the user module) runs hidden.
- The other goal-given uses keep working with the colour prompt: the fine-tunes' checkpoint choice (hits with the goal
  shown) and the oracle checks (`expert_chunk`).
- The study window shows cursor, coloured targets and obstacles, and marks the goal for the participant. The mark
  cannot be a colour any more _(my call: an outline ring round the goal target)_. The study protocols are retuned on
  the new grid.

## 7. Where the pipeline stops for the user _(my call)_

1. After the first check (4.4), with the proposed time limits: nothing is built on the base before the user's go.
2. After seed 0 of the grid (user modules, task modules, fine-tunes, refits, tuning): its numbers, including the task
   modules' and fine-tunes' goal-given and oracle checks, go to the user before seeds 1–4 and the curve.
3. Seeds 1–4 and the curve then run unattended; the study's retuning follows them.

The 11-09 pilot saw large drops once the goal cue went away, so stop 2 is where a surprise would show first.

## 8. Constraints

- Robot transfer (user, 2026-11-05): the design should carry over to a robot. The colour prompt and the image tokens
  do; the patches' offsets from the cursor need a calibrated camera and the gripper's position in the image on a
  robot, as every cursor model already assumes. pi0.5 itself has no such geometry.
- `lerobot.envs` is mypy-strict: the layout code in `src/lerobot/envs/cursor.py` gets full annotations.
- Lean tests: one behaviour test per feature (the goal-free test of 3.1 among them), no training in tests.
- Old results, checkpoints and people sessions (p1–p12) stay where they are until the new pipeline is ready, then are
  archived; the new pipeline writes to names that cannot collide with them.
- Runs go to GPU 1; GPU 0 is used only on the user's word. Disk is estimated before every long run and kept above
  about 100 GB free (854 GB free on 2026-12-08).
- Baselines as their papers define them: FC tuned on tau, FRS on the pinned prefix, as in the grid.
- Work on `main`, uncommitted until the user asks.

## 9. Left to the builder

- Any selection of demonstrations or rigid copies (margins, validity) applies the same tests to all four targets.
- Where the colour palette, the prompts' embeddings and the clutter placement live, and their names.
- The policy's handling of the prompt tokens (order embedding, padding).
- How the generator interleaves its redraws, within 3.1.
- The new names for checkpoints and results, within section 8.
- Whether the old reach-relative obstacle kinds stay in `cursor.py` until the archive step _(my call: they stay; removing
  them is a later decision)_.
