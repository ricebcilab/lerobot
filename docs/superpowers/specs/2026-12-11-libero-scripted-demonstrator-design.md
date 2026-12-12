# MARS on LIBERO: a scripted demonstrator that does the whole pick and place

2026-12-11. Status: draft for the author's review. It revises two parts of
`2026-12-10-libero-composition-study-design.md` (section 1's operator and section 2's demonstrator) and adds a stage
before its gate 1. Everything else in that design stands. Nothing is built.

As before, the script reads the simulator's state (where the bowl, the obstacles and the destination are, whether
the bowl is held). It stands in for a skilled person. It is never part of the method: no module is trained on
the simulator's state, only on the demonstrations it produces and on the commands the operator serves.

## Intent

Demonstrations and a test operator that go around the obstacles in every phase, as a person would. Today the
demonstrator and the test operator both leave the reach, the grasp and the place to pi0.5 and go around the
obstacle only while the bowl is carried.

Why: gate 1 stopped (12-11). 77% of its 1,920 trials touched an obstacle, the uncorrupted readout included
(383 of 480), and 82% of first touches came before the grasp. The cause is the scene and pi0.5's habit.

- pi0.5 grasps the bowl at the same spot every time, the hand 4.2 cm from the bowl's centre toward world +y (the
  camera's left rim), its yaw within ±7° in 80% of 1,386 lifts.
- The plate stands only 12-17 cm from the bowl, so the obstacle on the plate's route stands 8-11 cm from the bowl,
  often where pi0.5 grasps. It took 1,039 of the 1,215 first touches before the grasp. The obstacle on the stove's
  route (15-25 cm from the bowl) took 176, and none once it stood past 20 cm.
- Nothing in gate 1 avoided obstacles before the grasp. The operator meant pi0.5's plan until the bowl was held and
  lifted.

## The author's decisions (12-11)

- The plate keeps an obstacle on its route. An obstacle-free plate route would leave the plate trials nothing to
  test.
- No pilot of the current demonstrator.
- A scripted demonstrator does the whole thing (reach, grasp, carry, place, release), with no pi0.5 in it.
- It goes around an obstacle on the side whose route is shorter, as a person would.
- No hand rotation. The bowl is round and both destinations are flat, so a hand pointing straight down completes
  the tasks. pi0.5 turns the hand a little out of habit (largest turn: median 14°, under 29° in 90% of the 775
  trials that placed the bowl). The method steers translation only, and in a test the hand's rotation is always
  pi0.5's own.

## Goals, non-goals, anti-goals

- Goals: demonstrations in which neither the robot nor the bowl touches an obstacle in any phase, kept at a high
  share; a test operator who means, in every phase, what those demonstrations do; routes like a person's.
- Non-goals: no change to the modules' training recipes, the users, the noise, the prompt, the trial lists or the
  gates' thresholds. No rotation commands from the operator. No general motion planner.
- Anti-goals: the script becoming an input of the method; a layout that no route clears being counted against
  the methods without the author seeing it first.

## Approaches considered

- **A phase script on waypoints, hand held straight down (chosen).** It is the carry script grown to the whole
  trial. Everything it does is a translation and a gripper command, so the operator can mean exactly what it does.
- **A sampling planner over the arm's joints with the simulator's collision checks.** It would clear the whole arm
  by construction, but its paths look like no person's, and an operator meaning them would push in jerks. Kept as
  the fallback if the forearm keeps touching (risk 2).
- **pi0.5 grasps and the script only steers the reach to a clear rim.** Rejected by the author: the demonstrator
  does the whole thing.

## The design

### 1. The script

One trial, the hand pointing straight down at its starting orientation throughout (rotation commands hold it, no
turn is ever asked):

1. **Reach.** From its start (26-29 cm above the bowl, 11-13 cm from it seen from above, about 10 cm above the
   obstacles' tops) to a point above the chosen grasp spot, then straight down to it.
2. **Grasp.** Close the gripper; once closed, lift the bowl to the carry height.
3. **Carry.** To a point above the destination, by the route of section 2.
4. **Place.** Straight down until the bowl rests on the destination, open the gripper, rise.

The grasp spot is pi0.5's (4.2 cm from the bowl's centre toward +y) or its mirror (toward -y), the one whose
surroundings are clear of obstacles: with the hand straight, these are the two spots where the fingers close
across the rim's wall. Where both are clear, pi0.5's spot is taken. The success check is LIBERO's goal, as now.

### 2. Routes: the shorter clear side

Every leg below the obstacles' tops (plus a margin) is checked against them. Where a straight leg would pass an
obstacle closer than the clearance, the route goes around it on the left or on the right, whichever route is
shorter, unless that side comes closer than the clearance to the other obstacle or a fixture (the table and the
destination excepted). Going over the obstacle is the third candidate and is taken when it is the shortest. The
clearance is the obstacle's footprint plus the carried bowl's (`clearance.carried`) and a margin while the bowl is
held, and plus the hand's half-width and a margin when it is not.

This replaces today's carry rule, which takes the side with more room from the other obstacle and the fixtures
whatever its length.

### 3. The layout check

Before a trial, the script works out its grasp spot and routes from the layout alone (no rollout). A layout with
no clear grasp spot, or no clear route to the destination, is flagged in the trial's record. Flagged trials are
counted per list and destination and reported before anything else is run. Whether they are redrawn, dropped or
kept is the author's call then.

### 4. The test operator

At each of its updates the operator means the script's next translation from the robot's state at that moment:
the phase is read from the scene (the bowl held or not, lifted or not, over the destination or not), as the carry's
operator reads it today, and the push is held over the chunk. It replaces "pi0.5's plan, except during the carry",
so the operator no longer asks pi0.5 for a plan. Its gripper intent is the script's and, as now, only teleop
executes it; under the steering arms pi0.5 still decides when to close and open. Users, noise and readout stay as
they are.

### 5. Gates

- **New stage before gate 1: the script.** Run the script as the robot on the 96 demonstration trials and the 40
  tuning trials, and the layout check alone on the 64 test trials (test states stay unrun until the test).
  Report placed, touched and flagged per destination. Its numbers (heights, margins, gain, pace) are tuned on 16
  of the 96 first, as the 12-10 design set for its demonstrator. Bar: three quarters of the unflagged trials kept
  and at least 24 kept per destination on the demonstration list (the 12-10 floor). The demonstration list's kept
  trials are gate 2's demonstrations; no separate demonstrator run is needed.
- **Gate 1 reruns** with this operator, its grid and stop rule unchanged. The user modules need no retraining
  (trained on LIBERO-Goal tasks 0, 2, 3, 9).
- Gates 2 and 3 as designed, on these demonstrations.

## What changes in the code

- `examples/pi05/mars/libero/demonstrator.py`: the whole-trial script (phases, grasp spot, routes, layout check)
  in place of pi0.5-plus-carry, and the operator's intent from the same script in every phase in place of
  `CarryIntent`.
- `session.py`: `refresh_operator` takes the script's intent in every phase and skips the operator's pi0.5 call.
- `experiment.py`, `config.py`: the demonstrator needs no policy; the study files' `carry:` block becomes the
  script's settings; flagged trials recorded.
- `configs/study_composition.yaml`, `configs/study_composition_demos.yaml`, the launcher's new stage, the README
  and the 12-10 design's sections 1 and 2 (pointing here).
- Tests, one per behaviour: the route takes the shorter side and the other when the shorter is blocked; the grasp
  spot is mirrored when pi0.5's is blocked; an impossible layout is flagged; one rollout of the script places the
  bowl without a touch in a scene with a clear layout.

## Cost

The script runs no policy, so its stage costs little GPU time (rendering only) and keeps clear of the cursor job.
Gate 1's rerun is the cost: about 10 hours last time, more under GPU 0's 60% cap.

## Risks

1. In the test, pi0.5 decides when to close the gripper and has only ever grasped at its own spot. Where the
   script takes the mirrored spot, a steered pi0.5 may not close there.
2. The forearm took 163 first touches in gate 1. A hand route that clears an obstacle may still bring the arm
   against it. The rollouts of the new stage show it; the joint planner above is the fallback.
3. With the obstacle 8-11 cm from the bowl's centre, some layouts may have no clear grasp spot at all; the layout
   check counts them before any decision.

## Left to the builder

Heights, margins, gain, pace and tolerances; the grasp's depth and the gripper's timing; how the hand is held
straight; how phases switch inside a rollout; names of flags and config keys; the launcher's scheduling.

## My calls, for the author to check

- The hand held at its starting orientation, and the grasp spot pi0.5's or its mirror, pi0.5's when both are clear.
- Going over an obstacle counted as a third route, taken only when shortest.
- The layout check computed without a rollout, so test states stay unrun until the test.
- The new stage's bar is the 12-10 demonstrator's (three quarters kept, 24 per destination).
- The demonstration list's kept trials from the new stage serve as gate 2's demonstrations.
