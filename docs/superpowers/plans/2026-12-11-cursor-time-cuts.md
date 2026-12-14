# Cursor goal-free grid: where the time goes and how to cut it (2026-12-11, 21:30)

Everything below was measured tonight on this machine (scripts in the session scratchpad, named per row), or read from
the run's logs. "Exact" means the cut leaves every layout, demonstration, trial and number as it would have been.

## 0. Decisions (12-11, 22:20)

Approved: the exact cuts (E1, E2 as changed below, E4, E5, and the two larger exact cuts of section 5: the sweep split
by setting, which takes in E3, and tokens kept on the GPU), GPU 0 uncapped at night (hours to be set), and bf16 in the
task-module trainer for the curve only; at 22:35, rigid copies drawn per demonstration for the curve only (section
6). Nothing starts before the go. Every script that runs these experiments is
kept tracked under examples/pi05/mars/cursor (experiments/), not in a scratchpad.

Changed on review: E2 keeps the disk cache and the parallel draw, both exact by construction, and drops the early
stop of lost demonstrator traces (the 1,000-step cap and skipping their replays). That stop cannot be shown exact (a
lost trace's replay could in principle still select the goal), and the parallel draw already brings T4's draws to
minutes.

Projected with the approved set: seed 0 ends about 06:00 to 07:00 on 12-12 if the sweep split and the draw cache are
built tonight (the driver still sweeps T3 itself, about 2.5 h, since T3's refits end just as its sweep stage starts);
seeds 1-4 about 1 day; the curve about 4 to 4.5 days.

Open: D1, D3. Decided 12-13: the curve at its full scope (six budgets, four tasks, three seeds), and the stores cleared by the scripts
(section 6).

## 1. Where the time goes

### Seed 0, still to run (now 21:30)

| Stage            | What runs                              | Measured cost                                                              | Wall time as the driver runs it                      |
| ---------------- | -------------------------------------- | -------------------------------------------------------------------------- | ---------------------------------------------------- |
| T3 task module   | GPU 0, capped                          | 866 s per 1000 steps                                                       | ends about 22:40                                     |
| T3 fine-tune     | GPU 0 (the free slot), capped          | 290 s per 1000 steps capped, 195 uncapped                                  | 22:40 to about 02:05                                 |
| T5 fine-tune     | GPU 1                                  | about 270 s per 1000 steps (shares GPU 1)                                  | ends about 23:15                                     |
| Refits on T3, T5 | 8 jobs                                 | about 4 min each                                                           | about 02:05 to 02:40                                 |
| Checks           | 12 (3 T4 ones in the early runner now) | T4 check about 1 h, nearly all drawing its 500 layouts; others about 5 min | off the critical path except T3, T5 (to about 03:10) |
| **Sweep**        | 5 parts one after another (JOBS=1)     | see below                                                                  | **about 21 to 42 h**                                 |

The sweep is the problem. Every trial's simulated user is the expert agent, which re-plans its route with the
visibility-graph planner whenever it loses sight of it. A cell runs 133 tuning settings x 200 trials plus 6 x 500 test
trials, all on the same layouts. Measured per batch of 200 trials (teleop, the cell's user, noise 1.0, one core,
`agent_bench.py`):

| Task | Planner time per plan | Agent time per 200 trials | One part (4 cells x 148 batch-equivalents)               |
| ---- | --------------------- | ------------------------- | -------------------------------------------------------- |
| T1   | none                  | under 1 s                 | about 0.3 h                                              |
| T2   | 1.4 ms                | about 4 s                 | about 1 h                                                |
| T3   | 6.6 ms                | about 13 s                | about 2.5 h                                              |
| T5   | 6.8 ms                | about 27 s                | about 3.5 to 5 h                                         |
| T4   | 34 ms (68 discs)      | about 118 s               | **about 12 to 33 h**, plus 1.3 h drawing its 700 layouts |

97% of the agent's time on T4 is the planner. The T4 range runs from the old grid's T4 part scaled by the planner's
cost (lower end) to tonight's teleop cost per step over steered trials that last longer (upper end). The policy's own
GPU work is small: a fine-tune's 200-trial closed-loop check takes about 2 s.

With the sweep as it runs now, seed 0 ends somewhere between the evening of 12-12 and the afternoon of 12-13.

### Seeds 1-4 (grid, fixed settings) and the curve, as built now

| Item                                                                                                                     | Per run now                                                                                                      | Count                                                                                 |
| ------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| Task module setup                                                                                                        | T4 draws 2,300 layouts at 6.5 s each (4.2 h, one core); encoding 13,700 to 19,000 passes (26 to 36 min uncapped) | 4 per seed                                                                            |
| Task module training                                                                                                     | 375 s per 1000 steps uncapped (2.1 h), 750 to 870 capped                                                         | 4 per seed                                                                            |
| Fine-tune                                                                                                                | 195 s per 1000 steps uncapped (2.2 h); a T4 fine-tune also draws its 200 eval layouts (23 min)                   | 4 per seed                                                                            |
| Refits                                                                                                                   | about 4 min                                                                                                      | 16 per seed                                                                           |
| Sweep at fixed settings                                                                                                  | test trials only, about a tenth of seed 0's                                                                      | 1 per seed                                                                            |
| **Seeds 1-4 in all**                                                                                                     |                                                                                                                  | **about 2.5 to 3 days**                                                               |
| **Curve** (6 budgets x 4 tasks x 3 seeds = 72 modules + 72 fine-tunes, plus a tuned sweep 3.7 times the grid's per cell) |                                                                                                                  | **about 10 days of GPU time plus a T4 sweep that is not feasible one cell at a time** |

Training is held back by copying scene tokens, not by the model. Each task-module step copies 2 x 512 rows of
[256, 2048] float16 tokens from the store on one thread (52 ms per 512 rows, `gather_bench.py`), then sends them to
the GPU (about 25 ms each), the second copy waiting for the first. Each fine-tune step copies 1,024 rows. That is
about 130 to 160 ms of a module's 375 ms step and about 150 ms of a fine-tune's 195 ms step. The model itself has
1.2M parameters.

Drawing cost by task (`draw_all.py`, the trainers' own task, 40 to 60 layouts):

| Task | Per layout | Notes                                                                                                                                                                                                                                                                                                                 |
| ---- | ---------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| T1   | 0.006 s    |                                                                                                                                                                                                                                                                                                                       |
| T2   | 0.03 s     |                                                                                                                                                                                                                                                                                                                       |
| T3   | 0.3 s      | lost demonstrator traces happen on wide routes too (another cause)                                                                                                                                                                                                                                                    |
| T5   | 0.14 s     | 8 lost traces, every one on a target reachable only at the narrowest clearance 0.015                                                                                                                                                                                                                                  |
| T4   | 6.5 to 8 s | 91% of the validity check's time is spent on refused candidates. Over 60 layouts, all 180 lost targets were reachable only at clearance 0.015; of the 187 targets reachable only at 0.015, the demonstrator reached 7 (4%); the 648 reached targets took at most 291 trace steps, lost ones run to the 4,000-step cap |

## 2. Cuts that change nothing (exact)

| #   | Cut                                                                                                                                                                                                                                                                                                                                                                                                                                 | What it saves                                                                                                                                                                       | Work                                    | How exactness is checked                                                                                            |
| --- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| E1  | Start the sweep early and wide. Fill each task's scene cache once (`run_sweep.py --precompute-scene`, one encoder), then run every cell as its own process (`--cells`, as the script already supports and documents), several per GPU, then merge into the parts the driver expects (`grid_s0_parts/T<n>`, which it then keeps). T1, T2 and T4 have every checkpoint now and can start tonight; T3 and T5 start after their refits. | Sweep from 21-42 h to about 5-10 h (T4 cells run side by side)                                                                                                                      | driver-side only, no trial code         | run_sweep documents that a cell's results do not depend on which cells run with it; a merge test on the smoke sweep |
| E2  | Draw layouts once. A disk cache keyed by seed, count, targets and task for `draw_layouts`, and the draw itself spread over processes (each trial already has its own random stream). (The early stop of lost traces first planned here is dropped, section 0.)                                                                                                                                                                      | T4 checks from 1 h to minutes; T4 sweep draws from 76 min per process to zero after the first; seeds 1-4's T4 module draws from 4.2 h to minutes; T4 fine-tune eval draws once ever | small: demos.py, cursor.py              | a test drawing several hundred layouts per task with and without the change and comparing them byte for byte        |
| E3  | Split a sweep cell by method (`--methods`), merge the method parts. The three MARS arms hold 120 of a cell's 133 tuning settings.                                                                                                                                                                                                                                                                                                   | T4 wall from about 3-8 h per cell to about 1-2.4 h; makes the curve's T4 sweep feasible                                                                                             | moderate: run_sweep.py                  | the smoke sweep run whole and split, test.json and ranking.csv identical                                            |
| E4  | Copy tokens on eight threads and overlap the GPU transfer with compute; where memory allows (one job per GPU, about 19 GB), keep the split's tokens on the GPU.                                                                                                                                                                                                                                                                     | Task modules about 1.3 to 1.7 times faster, fine-tunes about 2 to 4 times                                                                                                           | moderate: dataset.py, demos.py samplers | 200 training steps old and new, losses equal                                                                        |
| E5  | Placement. Give GPU 1 a third slot now so the T3 fine-tune runs there from 22:40 (about 2.4 h, not 3.4 h on capped GPU 0); afterwards fill GPU 0 with sweep processes, which use little GPU. Sweep processes on GPU 0 join the cap's groups.                                                                                                                                                                                        | about 1 h on seed 0's critical path                                                                                                                                                 | none                                    | none needed                                                                                                         |

## 3. Cuts that change results (your decision)

| #   | Cut                                                                                                                                                                                                                    | Saves                                                                                                                                                                                                                                      | Cost                                                                                                                         |
| --- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------- |
| D1  | Make the demonstrator follow narrow routes, or have the planner check require a route at 0.03 or wider (the demonstrator reaches only 4% of targets whose one route is at 0.015, so this would also refuse those few). | About two-thirds of T4 candidates stop being refused (the narrow-route version), or every T4 and T5 lost trace is caught by the cheap check before the demonstrator runs (the 0.03 version; T3's lost traces have wide routes and are not) | Changes which T4 and T5 layouts are valid and the demonstrations on them; T4 and T5 of seed 0 would need retraining to match |
| D2  | Lift GPU 0's 60% cap at night.                                                                                                                                                                                         | GPU 0 jobs about 1.8 times faster                                                                                                                                                                                                          | Your desktop is slow while it runs                                                                                           |
| D3  | Validation split of task modules and fine-tunes from 2,000 to 500 layouts.                                                                                                                                             | About 10 min of encoding per module                                                                                                                                                                                                        | Validation numbers move (training data is untouched)                                                                         |
| D4  | Curve scope: fewer budgets, tasks or seeds, or rigid copies drawn per demonstration so budgets share encodings.                                                                                                        | Up to half the curve's encoding (about 24 h)                                                                                                                                                                                               | Changes the curve's recipe or reach                                                                                          |

## 4. Order and projected timeline

1. Tonight, no code (E5, E1 for T1 and T2): third GPU 1 slot; precompute and start the T1 and T2 cells.
2. Then build E2 and E3 with their tests (about 2-3 h of my work, with the pre-commit on the throwaway clone), and
   start the T4 cells on cached layouts, split by method. T3 and T5 cells follow their refits the same way.
3. Before seeds 1-4: E4 with its test.

|             | As it runs now                     | With E1-E5                             |
| ----------- | ---------------------------------- | -------------------------------------- |
| Seed 0 done | 12-12 evening to 12-13 afternoon   | about 03:00 to 05:00 on 12-12          |
| Seeds 1-4   | about 2.5 to 3 days                | about 1.3 to 1.5 days                  |
| Curve       | about 10 days, T4 sweep infeasible | about 5 to 6 days; D4 decides the rest |

## 5. Larger cuts (asked 21:40)

| Cut                                                                                                                               | Kind                            | Effect                                                                                                                                                 |
| --------------------------------------------------------------------------------------------------------------------------------- | ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Split sweep cells by setting, not only by method; tuning processes, then test processes, then the merge                           | exact, more run_sweep code      | T4 sweep under an hour on the free cores; seed 0's floor is then T3's training chain (about 02:00 to 03:00)                                            |
| Tokens kept on the GPU in every trainer (E4's upper end): the users' store is 2.1 GB, a task's about 19 GB (one such job per GPU) | exact                           | refits (420 ms a step now, nearly all training) about 2 to 3 times, task modules about 1.7, fine-tunes about 4                                         |
| GPU 0 uncapped at night                                                                                                           | your call                       | about 30% more GPU throughput overall                                                                                                                  |
| bf16 in the task-module trainer (the fine-tunes already use it)                                                                   | your call, small numeric change | module training about 1.5 times; for the curve only, or seeds 1-4 would differ in precision from seed 0                                                |
| Curve on 2 tasks, or 4 budgets                                                                                                    | your call, scope                | the curve's cost halved, or down a third                                                                                                               |
| Rigid copies drawn per demonstration, so budgets share encodings                                                                  | your call, recipe of the copies | about 24 of the curve's 48 encoding GPU-hours                                                                                                          |
| Fewer training steps                                                                                                              | not recommended                 | the T2 fine-tune still improves at 40k steps (0.355 at 20k, 0.435 at 40k) and the T2 and T4 modules at 20k (collisions 0.019 to 0.004, 0.036 to 0.015) |

|           | Planned exact cuts | Plus the larger exact cuts | Plus GPU 0 uncapped at night, curve on 2 tasks with bf16 and shared encodings |
| --------- | ------------------ | -------------------------- | ----------------------------------------------------------------------------- |
| Seed 0    | 03:00 to 05:00     | 02:00 to 03:00             | same                                                                          |
| Seeds 1-4 | about 1.5 days     | about 1.1 days             | about 1 day                                                                   |
| Curve     | about 5 to 6 days  | about 5 days               | about 1.5 to 2 days                                                           |

Nothing here has been started. The sweep's per-process GPU memory without the encoder is an estimate (a few GB); the
first process measures it before more start.

## 6. Rigid copies drawn per demonstration, and the curve's disk (12-11, 22:20)

A rigid copy moves a whole demonstration (start, targets, discs and path) as one piece: turned by a random angle,
shifted by up to 0.25 per axis, mirrored half the time; it is kept when it stays on screen and its actions still
select the goal. Up to 32 per demonstration; seed 0 kept 22 to 31 on average (6,574 on T4, 9,231 on T2, per 300).

The motions now come from one stream per seed (`default_rng([seed, 11])`), drawn in rounds, one motion per
demonstration still short of 32. A demonstration's copies therefore depend on how many demonstrations the set holds.
A seed's budgets already share their demonstrations (`budget_demos` draws 500 at a time in one order and cuts where
the time runs out, so each budget's set starts the next one's), but not their copies, so every budget encodes its
copies afresh: per task and seed, 1 + 2 + 4 + 8 + 15 + 30 = 60 budget-minutes of copies, each scene behind both
prompts.

Drawn per demonstration (a stream from the seed and the demonstration's place in the order), a demonstration's
copies depend on it alone; the 30-minute budget's copies hold every smaller budget's, and the store (rows keyed by
the scene and the prompt) finds them encoded: 30 budget-minutes instead of 60. Estimated from seed 0's demonstrations
(1.6 to 2.2 s each): encoding from about 47 to about 26 GPU-hours, stores from about 525 to about 290 GB per seed. It
changes only which motions the copies get (same kind, count and test), so for the curve only; the grid keeps seed 0's
recipe.

Disk: 752 GB free on 12-11. The curve's stores do not fit for three seeds either way (about 1.5 TB as built, about
870 GB per demonstration), so the curve clears a task's or a seed's stores once its modules and fine-tunes are
trained. That is a deletion, asked for when the curve is set up.

Decided 12-13: the scripts remove a task's store by themselves once its module and its fine-tune are trained, per
task and seed (seeds share no demonstrations), in the grid's script (built, `fig2b_grid.sh`, `KEEP_STORES=1` keeps
them) and in the curve's (`fig2c_demo_time.sh`). Peak about 90 GB per task chain running, instead of about 265 GB.

Measured 12-13, tokens on the GPU: a task module gains a fifth, not 1.7 times (T4: 302 against 375 s per 1000
steps), and T2's ran out of memory, because pi0.5 (near 29 GiB while it encodes) is on the card beside the tokens. So
the modules gather from disk, and a fine-tune loads its tokens onto the card after pi0.5 has left it, when they fit
with 14 GiB left for its training (the trainer decides and says which; its training peaks at 11.7 GiB).

Approved 12-11 22:35, once confirmed that it never needs more disk: per-demonstration copies only remove rows (a
smaller budget's copies are rows the 30-minute budget already put in the store), with every budget and seed of a task
on that task's one store, as the grid already has. Run one task at a time, a task's three seeds then take at most
about 265 GB (T2) instead of about 480 GB as built.

## 7. Built and running (12-11, 23:30)

Go given at 22:45. Built and tested, uncommitted (cursor suite 50 passed, pre-commit clean on the cursor files):

- `run_sweep.py --stage tune|test|assemble --shard I/N`, writing the same files as one run; `--draw-cache` keeps each
  task's drawn layouts (keyed by the seed, the count, the task and the bytes of the drawing code); checkpoints loaded
  for the cells run only.
- The layout draw spread over processes (`MARS_DRAW_WORKERS`, a stream per trial, the same layouts).
- Token copies: a threaded gather, two staging buffers in turn, and `--scene-on-device` (`--scene_on_device` in the
  fine-tune) holding a split's tokens on the GPU.
- For the curve only: `train_adapter.py --bf16` (the task module's losses under bfloat16 autocast) and
  `--copies-per-demo` (each demonstration's copies from its own stream; the fine-tune draws its copies as its module
  did, read from the module's arguments).
- Tracked under `examples/pi05/mars/cursor/experiments/`: `sweep_wide.sh` (a task's sweep part, wide; the precompute
  repeated before every stage, finished shards skipped on a second launch), `gpu0_duty.py` (GPU 0 uncapped
  23:00-07:00), `watch_runs.sh`.

A bug found on the first launch and fixed: shards that all missed the draw cache (the drawing code had been edited
after the precompute) raced on one temporary file name; each writer now has its own.

Seed 0, wide on the night of 12-11: T1 (8 shards, GPU 0), T4 (16 shards, GPU 0), T2 (4 shards, GPU 1, beside the T3
fine-tune), T5 once its refits exist and T4 is done. T3 stays with the driver. Shards on one GPU take turns on it, so
T1 and T2 (cheap users) are bound by the GPU and T4 and T5 (planner-heavy users) by the CPU; the user's other job
holds about 31 of the 64 cores. A one-cell check (U1xT1 run whole) is compared byte for byte with the sharded T1 part.

## 8. Seed 0's sweep, as it ran (12-12, 05:48)

| Part | How                            | Layouts and scenes | Tune                                                         | Test             | Done  |
| ---- | ------------------------------ | ------------------ | ------------------------------------------------------------ | ---------------- | ----- |
| T1   | wide, GPU 0                    | 23:00              | 23:07, 8 shards (one rerun by hand after the temp-file race) | 00:18, 12 shards | 00:31 |
| T2   | wide, GPU 1                    | 23:27              | 23:36, 4 shards                                              | 00:57, 4 shards  | 01:05 |
| T4   | wide, GPU 0                    | 23:21              | 00:00, 16 shards                                             | 02:36, 12 shards | 03:24 |
| T5   | wide, GPU 0 (after T4)         | 03:24              | 03:31, 16 shards                                             | 05:01, 12 shards | 05:13 |
| T3   | the driver, one process, GPU 1 | 02:10              | (one run)                                                    | (one run)        | 05:48 |

The merge followed at 05:48: 20 cells, 500 test trials each, no cell skipped. The sharded T1 equals the U1xT1 cell run
whole (test entry with all 3000 trial outcomes, tuning, settings, ranking row, run arguments). The driver would have
replayed T5 itself had it reached T5 first (it checks a part's output before it waits for a GPU slot), so
`experiments/seed0_night.sh hold` kept one of its slots until the wide T5 was in place; T5 landed before T3 ended and the
hold never made the driver wait. Seed 0 as a whole: 12-11 06:36 to 12-12 05:48.
