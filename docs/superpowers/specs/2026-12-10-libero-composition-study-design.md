# MARS on LIBERO: the user module and the task module together

2026-12-10. Status: draft for the author's review, revised the same day after the author's questions. An
independent reader checked the first draft against the code; what still applies from that is marked "from the
check". Nothing is built and nothing has been run.

One part of this design is simulator knowledge and it is not part of the method: the demonstrator reads the
scene's state (where the obstacles stand, whether the bowl is held). It stands in for a skilled person
demonstrating. Everything the modules are trained on is what a real session gives (section 3).

## Intent

A LIBERO experiment in which the user module and the task module work together under a corrupted, noisy command,
and the pair beats each module alone and the baselines.

Why: the paper shows the two modules separately on LIBERO and together only on the cursor.

|                   | Scene                                                          | Command                              | Result                                                          |
| ----------------- | -------------------------------------------------------------- | ------------------------------------ | --------------------------------------------------------------- |
| User module alone | LIBERO-Goal tasks 1, 4, 5, 6, 7, 8, policy told "do something" | rotation, lowdof, lag at noise 0.063 | MARS 80 / 67 / 48% against FC and FRS at 18-38%                 |
| Task module alone | two-obstacle scene, 32 demonstrations                          | no corruption, noise 0               | MARS-T 37% against the fine-tuned expert at 29% (FRS), 20% (FC) |
| Both              | cursor only                                                    | four users, Gaussian noise           | MARS 78% against MARS-T 16%, teleoperation 19%                  |

A colleague ran the user module with the task module on the obstacle task on another machine and saw no gain over
the baselines (told by the author, 2026-12-10; the numbers are not here). The author's direction: build without
that prior, and settle two things, how to train the task module given what the user-module study found, and
which task to train and test on.

## What the code and the results say

Verified in the repository on 2026-12-10.

1. **Where LIBERO's user modules work.** `experiments/user_study.sh` calibrates each module for the reversal depth
   it runs at (`--depth 1` and `--depth 2`, of the policy's N = 10 steps) at noise 0.063, and the tuning picked
   depth 1 with prefix 50 (rotation), depth 2 with prefix 50 (lowdof), depth 1 with prefix 10 (lag). Rotation's
   tuning gave 22/30 at depth 1 and 16/30 at depth 2 (prefix 50). Depths beyond 2 were not run.
2. **The bowl tasks are the user half's strongest.** On tasks 1 (stove) and 8 (plate) the test gave, of 20 trials
   per user: MARS 18, 18, 17 (rotation, lowdof, lag), FC 6, 8, 8, FRS 4, 15, 7.
3. **The obstacle study calibrates its user modules differently.** `obstacle_study.sh modules` passes no `--depth`
   (so the module is fitted to the full reversal), calibrates at noise 0.2, and the arms then run at depth 4 with
   prefix 10. The flags are the same on the branch tip `97233b46` and on main.
4. **LIBERO's task module is trained with half of the paper's task loss.** `train/train_task_module.py` has the
   flow-matching term only (the paper's beta = 0) and no user. The cursor's task modules are trained with both
   terms: flow matching from random noise, and the reversal term through one user's frozen module
   (`cursor/train/train_adapter.py`, `--lambda-field`, default 0.03).
5. **On the cursor that recipe composes at middle and deep reversals.** The MARS depths its tuning picked on the
   obstacle tasks, in the study files read, are 5, 5, 5, 9, 8, 8, 6 and 10 of 10. No task module has been run at
   depth 1 or 2, where LIBERO's user modules were picked, and no LIBERO user module at depth 4 or deeper has been
   run with the right calibration.
6. **Cost.** A user-study test arm ran 60 trials in 12 minutes on one GPU worker (mean 147 steps). The cached
   checkpoint is the revision the obstacle study pins (`7152f13e`). The six user modules (three users, depths 1
   and 2) and their calibration states are on disk under `checkpoints/adapters/libero_sim/`.

So LIBERO never ran the pair the way the cursor does: its task module lacked the reversal term and a user, and
its obstacle-study user modules were calibrated for another depth and noise than they ran at. The two halves'
known working depths also differ (1-2 for the user module on LIBERO, 5-10 for the pair on the cursor), and where
they meet on LIBERO is not known.

## Goals

1. Train LIBERO's task module the way the paper and the cursor do, with a user in the loop.
2. Find the depth at which the pair works. Depth is searched, not assumed (the author, 2026-12-10: "We can try
   different depth. not necessarily partial"). Both modules are trained per depth and the pick is made on tuning
   trials.
3. A study cell in which each half is first shown to work alone, then the two are crossed.
4. The paper's third hypothesis on LIBERO: the modules compose without co-training.

## Non-goals

- A new loss for the task module. The paper's is used as it is (a variant is kept as a fallback, section 3).
- Changing the user study, its modules or its results.
- Rerunning or changing the paper's obstacle study (depth 4, no corruption, noise 0). Its files stay as they are.
- A demonstration-budget curve, a noise sweep, or more users.
- The paper's text and figures. They follow once there is a result.
- Merging the LIBERO task trainer with the cursor's (they stay separate, as decided 2026-11-14).

## Anti-goals

- A method that needs something only a simulator has: a noise-free command, the corruption's parameters, the
  obstacles' positions.
- A pick made on the test trials, or a search for MARS wider than the baselines' that is not labelled post hoc.
- A cell at the floor, where no arm separates from another.
- A baseline run in a form its paper does not define. FC and FRS stay as the user study runs them.

## Constraints

- The policy is `lerobot/pi05_libero_finetuned` at revision `7152f13e`, frozen.
- Nothing is launched without the author's go. Every gate below ends in a report and waits.
- Jobs run on GPU 1, headless. GPU 0 only on the author's word.
- Work happens on main, uncommitted, unless the author says otherwise.
- Tests stay lean: one behaviour test per feature, tiny trainings only for paths the study uses.
- The cursor example's pinned equivalence tests keep passing bit for bit. They pin the user loss this design
  repairs (section 7).
- Disk: under 10 GB expected (trial records and videos, demonstrations, modules; the calibration states are
  reused, not copied). 852 GB are free.

## Approaches considered

**A. The paper's task loss in full, a user in the loop, depth searched (chosen).** LIBERO's trainer gains the
reversal term the cursor's has, with one user's frozen module. The user modules are calibrated per depth as the
user study does, and depth and prefix are tuned for the pair. No method change.

**B. Today's task trainer at a deeper reversal.** Recalibrate the user modules for depth 4 or the full reversal
and leave the task module as it is (beta = 0). It is approach A with the reversal term's weight at 0, so it runs
inside this design as the reference arm.

**C. The task module in the forward pass only.** Independent of the user by construction, but it departs from the
paper's equations, where the module acts in both passes. Not chosen.

**D. A changed flow-matching term** (the first draft of this design): start each demonstration's line from the
latent of the chunk the user means in place of random noise, so the module is fitted on the starts a shallow
reversal hands it. It rests on a reading that nothing has measured, and the cursor composes without it (fact 5).
Kept as a fallback, not built first.

## Design

Notation follows the trainers' docstrings: pi0.5's convention, t = 0 the action and t = 1 noise, N = 10 Euler
steps, a reversal of depth d ends at t_d = d / N, and d = N is the full reversal.

### 1. The cell

- **Scene.** The paper's two-obstacle scene: LIBERO-Goal's bowl goes on the stove (task 1) or the plate (task 8),
  both on task 1's environment, a utensil holder on one straight route and a pepper mill on the other, the two
  swapping places between a scene's two layouts. Shapes, places and contact bodies are those of
  `configs/study_obstacles.yaml`.
- **Layouts avoid fixtures** (`scene.fixtures: avoid`, the code's default). The paper's file says `ignore` to keep
  its 64 trials bit-identical, and in 34 of them the obstacle on the stove's route stands inside the stove's base
  plate. This study draws its own layouts. _My call; it means the test trials are not the paper's 64._
- **Prompt.** The executing policy is told "do something" in every run, and the user modules' calibration, the
  task module's training and the expert's fine-tune use the same prompt. _My call. The obstacle study trains under
  the destination's instruction and runs under "put the bowl somewhere, avoiding any obstacles"; here training and
  running share the prompt the user modules were calibrated under._
- **Operator.** The user study's: the policy told the task, its plan read at every chunk, always pushing
  (`let_go_cosine: null`), except that it goes around the obstacle. From the moment the bowl is held and lifted
  with an obstacle on its route, it pushes along the demonstrator's route (section 2) toward the first waypoint the
  bowl has not passed, at the carry's pace, rotation still and the gripper closed; past the hand-back point it
  follows the plan again. The route is read from the simulator, as the demonstrator's is: a stand-in for the
  person's eyes, never an input of the method. _Decided by the author 2026-12-10, as on the cursor, whose expert
  routes around the obstacles in training and at the test. The first build's operator pushed at the destination
  and knew nothing about obstacles, and the task module's training user (section 3) was that operator too._
- **Users.** rotation, lowdof, lag (`configs/users/`), each at translation noise 0.063 at every read.
- **Outcome.** A trial counts when the bowl is placed where it was asked and neither the robot nor the bowl
  touched an obstacle (`joint` in the records). Placed and touched are also reported separately.
- **Trials.** Three trial lists over disjoint initial states of task 1's environment, each state with both
  layouts and both destinations, generated once by a seeded script and kept under `configs/trials/`:

  | List                     | States | Trials | Used for                |
  | ------------------------ | ------ | ------ | ----------------------- |
  | `composition_demos.json` | 24     | 96     | the demonstrator's runs |
  | `composition_tune.json`  | 10     | 40     | every pick              |
  | `composition_test.json`  | 16     | 64     | the reported result     |

  The test states are the 16 of `trials/obstacles.json`, so the scenes stay comparable to the paper's. The count
  of 50 initial states is LIBERO's; the builder confirms it with `Session.initial_state_count`. No run may start a
  demonstration or a tuning trial from a test state, and this is checked by a test.

### 2. The demonstrator

Demonstrations come from a scripted controller built for a high share of successful, touch-free trials, in place
of keeping steered trials that happened not to touch. Control passes between pi0.5 and a script by phase (the
author, 2026-12-10), each doing the part it is reliable at:

1. **Reach and grasp: pi0.5 alone**, told the task, unsteered.
2. **Carry: the script alone.** From the moment the bowl is held and lifted, the script commands the translation
   directly: up to a carry height, along waypoints that pass the obstacle on the route with a clearance (the
   obstacle's radius, the bowl's and a margin) on the side away from the other obstacle and the fixtures, to a
   hand-back point past the obstacle from which the destination lies in a free straight line. Rotation is held
   and the gripper stays closed.
3. **Place: pi0.5 alone**, told the task, from the hand-back point to the release.

- The phase changes and the waypoints are read from the simulator's state (`LiberoScene`). The test's operator
  follows the same route (section 1).
- `experiment.py --record-demos` keeps the trials that placed the bowl without a touch, as today. A kept trial is
  stored under the prompt "do something"; its row's `goal` is the destination.
- The rule's numbers (clearance, carry height, hand-back point, speed) are the builder's, tuned on a pilot of 16
  of the 96 demonstration trials before the rest are run. The known risk is the hand-back: pi0.5 takes over from
  a state off its usual path, and the hand-back point is the knob for it.
- Target: three quarters of the trials kept. Floor before any training: 24 kept per destination (gate 2).

### 3. Training the task module

The paper's task loss as the cursor trains it. LIBERO's trainer has its first term and gains its second:

    L = L_FM + beta L_FR + lambda_id (||A - I||^2 + ||b||^2)

**L_FM, unchanged.** Today's call of `LearnedTaskModule.field_loss`: flow matching on the line from a random
noise sample to the demonstrated chunk, at pi0.5's own flow times, on the translation of the steps the
demonstration executed. It is what teaches the forward pass to produce what the demonstrations show; the
demonstrated chunk is its target.

**L_FR, new on LIBERO.** The user trainer's regression with the task module inserted and the user module frozen:

    U(x_t, t) (A v + b) = (z - a_bci) / t_d    on    x_t = a_bci + (t / t_d)(z - a_bci),   t ~ U(0, t_d)

- a_bci is the reference chunk of the command the training user's readout serves at the demonstration's state:
  the training user's push there, through that user's corruption and noise 0.063 drawn afresh. In training the
  user is a person who goes around the obstacles: the push is what the demonstration does next (`operator_command`
  on the actions it executed from that replan). The test's user goes around the obstacles too (section 1,
  Operator, where the decision is noted).
- z is the demonstrated chunk reversed d steps through the task flow, computed with the module as it is at that
  update and held constant. This is the paper's and the cursor's procedure, kept as it is.
- For d < N the term covers the first 10 steps' translation, the steps `depth_loss` calibrates the user module
  on. For d = N it is `LearnedUserModule.field_loss` with its `task` argument (t_d = 1).
- The task module adapts its 3 dims and they are put back among the user module's 7 before U acts, as
  `AdaptedField.adapt` does.

It teaches the task module how to behave on the user's path during the reversal, which the demonstrations do not
cover. LIBERO's user trainer already writes its loss at a depth this way (`--depth`); the term follows it.

**beta is the one training value searched**: 0.03 (the cursor's) and 1, picked once at gate 2 on the tuning list
and then fixed for every user. beta = 0 is today's module and runs as the reference arm.

**One task module per depth**, because L_FR is written at the user module's depth.

**The training user is rotation.** Its module passes the open-loop check at both measured depths and its
corruption has no memory. lowdof and lag never meet the task module in training. _My call._

**What it needs from a session.** The demonstrations and one calibrated user's commands as served. No noise-free command, no corruption parameters, no obstacle positions.

**Everything else as today**: the module (one 64-wide attention layer over the policy's camera tokens after the
language model, a 3x3 matrix and a bias per chunk step on the translation, 227,212 parameters), learning rate,
`LAMBDA_ID` 0.01, 62.5 updates per demonstration, the balanced schedule (one example per destination per update).
Without the new flags the trainer is today's, so the obstacle study's recipe does not change.

**Fallback, not built first (approach D).** If the pair fails at the depths where the user module works, the
flow-matching term's start is the first thing to change: the latent of the chunk the user means, in place of
random noise. The check of the first draft found what that variant needs (a prefix drawn per example, each term
sampled on its pass's Euler steps, the module switched off above t_d); those notes are in this file's history
and in the session's record, and the variant would be labelled post hoc.

### 4. Modules per depth

Depths 1, 2, 4 and 10 (the full reversal). _The set is my call._

- User modules: depths 1 and 2 exist. Depths 4 and 10 are trained for the three users with the user study's
  recipe (`--depth 4`; no `--depth` for the full reversal), noise 0.063, from the calibration states on disk
  (`--states`).
- A fourth user module per depth for the uncorrupted readout at noise 0.063, from the same states. It is used
  only in gate 2, to check the task module where the command needs little repair.
- Task modules on 32 demonstrations: for each depth that passes gate 1, one at beta 0.03 and one at beta 1; and
  one at beta 0 (today's recipe, the same at every depth).
- The fine-tuned action expert on the same 32 demonstrations and the same examples (`finetune_expert.py`), under
  "do something".

### 5. Arms

Every arm reads the same served command per user and meets the same trials.

| Arm               | What it is                                             | What is tuned on the tuning list          |
| ----------------- | ------------------------------------------------------ | ----------------------------------------- |
| `mars`            | user module and task module of one depth               | depth (1, 2, 4, 10) x prefix (10, 25, 50) |
| `mars_u`          | the user module alone                                  | depth x prefix, the same grid             |
| `mars_t`          | the task module alone                                  | none: `mars`'s depth and prefix           |
| `mars_ref`        | user module with today's task module (beta = 0)        | depth x prefix, the same grid             |
| `fc`              | flow control, frozen policy, gain 1.5, rotation zeroed | tau (5, 10, 20, 30, 40, 50)               |
| `frs`             | FRS at the full reversal, frozen policy                | prefix (5, 10, 25, 50)                    |
| `ft_fc`, `ft_frs` | the same two on the fine-tuned expert                  | the same knobs                            |
| `ft_mars_u`       | the user module on the fine-tuned expert               | depth x prefix, the same grid             |

The picking rules are the user study's (`user_study_pick.py`): most successes on the tuning list, a baseline's
knob the larger value on a tie, MARS the shallower depth and then the shorter prefix. The success counted is
`joint`. beta is not tuned per user (section 3).

### 6. Gates

Each gate is a stage of a new launcher, `experiments/composition_study.sh`, which follows `user_study.sh` for
tuning, picks, test and report and `obstacle_study.sh` for demonstrations and training. Each ends with a report
and waits for the author.

**Gate 1. The user half on this scene (no task module).** Train the user modules of depths 4 and 10. On the
tuning list, with the obstacles in place, run FRS on the uncorrupted readout at noise 0.063 and `mars_u` for each
user over the depth x prefix grid. Report per cell placed, touched and `joint`.

- It answers how much of the user study's placement survives on this scene at each depth, and how often the
  robot still touches an obstacle though the operator goes around it, which is the gap the task module has to
  close.
- Stop rule: if at no depth `mars_u` places the bowl (touch or not) in 60% of the tuning trials for at least two
  users, stop. The cell is then too hard for the user half and the fallbacks below apply.
- A depth stays in the study if at least two users reach that 60% at some prefix.

**Gate 2. The task half.** Tune the demonstrator on its pilot, then run it on the 96 trials. Train the task
modules of the kept depths at both values of beta, the beta = 0 module, the uncorrupted-readout user modules and
the expert. On the tuning list run `mars` with rotation's module (the pair trained together) and with the
uncorrupted-readout module, at both values of beta, and `mars_ref`.

- Demonstrations: at least 24 kept per destination (half of its 48 trials), or the demonstrator's rule is
  revised before any training. A budget takes 16 per destination, so fewer than 24 would leave the draws of gate 3
  nearly the same demonstrations. _From the check._
- Bar: `joint` of 70% or more for `mars` with rotation at some depth, prefix and beta. Below it, report and stop.
- The value of beta with the higher best cell is kept for gate 3.

**Gate 3. The cross.** Tune every arm per user on the tuning list, then run the picks on the 64 test trials for
the three users. The arms that hold a trained task module or expert are repeated over three draws; draw k takes
its own 32 demonstrations and its own training seed (`--draw k --seed k`). Stated before any run:

- MARS leads the best of `fc`, `frs`, `ft_fc`, `ft_frs` by 15 points or more for each user, and the paired
  difference's 95% interval lies above 0.
- MARS leads `mars_u` and `mars_t` for each user, the paired difference's 95% interval above 0.
- Composition without co-training: both of the above hold for lowdof and lag, which the task module never met.
- `ft_mars_u` and `mars_ref` are reported beside them and carry no bar. `ft_mars_u` says whether the task module
  or a fine-tune is the better partner for a user module, `mars_ref` what the reversal term adds.

A paired difference is taken trial by trial and its interval comes from resampling the 16 initial states, as
the obstacle study's report does (`paired_difference`). An arm with three draws enters with each trial's mean
over its draws; two such arms are paired draw by draw. The report needs that added, since it refuses arms that
do not hold the same trials. _From the check._

**Fallbacks, each labelled post hoc if taken.** The changed flow-matching start (approach D). One obstacle, on
the meant route only. A low barrier cleared by lifting. Several users pooled in the task module's training, if
it works with rotation and not with the others.

### 7. What gets built

- `src/lerobot/policies/steering/`: a repair of `LearnedUserModule.field_loss`. With a task module narrower than
  the velocity (3 dims against pi0.5's 32) its `task` argument raises today, because the module's matrices are
  applied to the whole velocity. It should adapt the module's own dims and put them back. The cursor, where both
  widths are 2, must come out bit for bit as before. _From the check._
- `examples/pi05/mars/libero/train/train_task_module.py`: the reversal term (`--depth`, the training user's
  module and readout, beta). Today's recipe stays the default.
- `examples/pi05/mars/libero/train/train_user_module.py`: nothing, unless the depth loss's task argument is
  shared from there.
- The demonstrator: the phase controller of section 2, chosen from the study file.
- `configs/study_composition.yaml` and one file per user, the three trial lists and the script that draws them.
- `experiments/composition_study.sh` with the stages of section 6, and its report.
- A README section.
- Tests, one per behaviour: the user loss takes a task module narrower than the velocity; a tiny training with
  the reversal term saves a module that steering loads; the demonstrator hands over at the grasp and past the
  obstacle and its carry keeps the clearance; the three trial lists share no initial state.

Left to the builder: names of flags and config keys, the demonstrator's geometry and how it switches control
inside one rollout, the launcher's worker scheduling, where the partial-depth loss lives.

## Cost

A trial takes 12 to 25 seconds. Gate 1 is about 100 runs of 40 trials and two trainings per user. Gate 3's tuning
is about 150 runs of 40 trials and its test about 60 runs of 64. With four workers on GPU 1 each gate is a matter
of hours. The trainings' times are measured in gate 1 and gate 2 and reported with them.

## Found on the way

`obstacle_study.sh modules` trains its user modules for the full reversal and the study runs them at depth 4
(fact 3). Adding `--depth 4` there is a one-line change to a study this design does not touch. It is the author's
call.

## Decisions

The author's (2026-12-10): build without the colleague's result as a prior; the two-obstacle bowl scene at the
user study's noise and prompt; a demonstrator engineered for a high share of successful trials, pi0.5 and a
script each taking control by rule; each half shown alone before the cross; depth searched, the full reversal
included.

Mine, for the author to check: the paper's task loss unchanged, with a changed start only as a fallback; layouts
that avoid fixtures, so new test trials; "do something" for every training; rotation as the training user; beta
over 0.03 and 1; depths 1, 2, 4, 10 and prefixes 10, 25, 50; 32 demonstrations and three draws at the test; the
24 / 10 / 16 split of initial states; the gates' thresholds (60% placed, 24 demonstrations per destination, 70%
`joint`, 15 points with an interval above 0); a draw varies the training seed as well as the demonstrations; how
three draws enter a paired difference.
