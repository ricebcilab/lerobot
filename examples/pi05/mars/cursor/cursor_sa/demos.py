"""Synthetic human-like reaching demonstrations.

Each reach is a minimum-jerk movement (Flash & Hogan 1985) whose duration
follows Fitts' law, bowed sideways by a random amount. On some reaches the
primary movement misses, and an overlapping corrective submovement brings the
cursor onto the goal (Meyer et al. 1988). The cursor then holds still until the
dwell selects the goal. Reaches between the same start and goal therefore vary,
which gives the flow head a real distribution to learn.

Around obstacles a demonstration follows the expert's own path (the pure-pursuit
`agents.ExpertAgent` along its planned route), timed as one minimum-jerk
movement whose Fitts duration grows with every radian the path turns.

`augment_demos` adds rigidly moved copies of the demos (rotation, shift, mirror).
`DemoSampler` draws (observation, action chunk) training pairs from the demos,
optionally with the cursor jittered off the path and a chunk that returns to it, and
with a disk token store gathers each batch's scene tokens from it.
"""

import multiprocessing
import os
import uuid
from dataclasses import dataclass, fields, replace
from functools import partial

import numpy as np
import torch

from lerobot.policies.steering import LearnedTaskModule

from lerobot.envs.cursor import (CursorEnv, Layouts, TaskConfig, layouts_on_screen, move_actions, move_layouts,
                                 sample_layouts)

CURVE_SLOWDOWN = 0.15  # a demonstration around obstacles takes this fraction longer per radian its path turns
HOLD_CHUNK = 1024  # rows loaded at a time onto the device (DemoSampler's store_device)
DEMONSTRABLE_SEED = 2026_12_10  # the validity rule's demonstrator stream (every_target_demonstrable)


@dataclass
class DemoConfig:
    fitts_a: float = 0.6            # s; every duration is twice the old demonstrations': the study's speed, the one
    fitts_b: float = 0.4            # s per bit  the cursor plays at (MAX_SPEED)
    speed_sd: float = 0.2           # log-normal jitter on movement duration
    max_bow: float = 0.25           # peak sideways deviation, as a fraction of reach distance
    p_correct: float = 0.4          # chance the primary movement misses and is corrected
    err_along: float = 0.08         # sd of the miss along the reach, fraction of distance
    err_across: float = 0.05        # sd of the miss across the reach, fraction of distance
    corr_onset: tuple = (0.6, 0.9)  # correction start, fraction of primary duration
    corr_a: float = 0.3             # Fitts' constants for the correction (s, s per bit)
    corr_b: float = 0.2


def min_jerk(x):
    x = np.clip(x, 0, 1)
    return x**3 * (10 - 15 * x + 6 * x**2)


def plan_reach(rng, start, goal, task=TaskConfig(), demo=DemoConfig()):
    """Cursor positions [n + 1, 2] for one reach, ending at rest on the goal."""
    diff = goal - start
    dist = np.linalg.norm(diff)
    along = diff / dist
    across = np.array([-along[1], along[0]])
    width = 2 * task.target_radius

    T1 = (demo.fitts_a + demo.fitts_b * np.log2(dist / width + 1)) * rng.lognormal(0, demo.speed_sd)
    T, err = T1, np.zeros(2)
    if rng.random() < demo.p_correct:
        err = dist * (rng.normal(0, demo.err_along) * along + rng.normal(0, demo.err_across) * across)
        t_corr = rng.uniform(*demo.corr_onset) * T1
        T2 = demo.corr_a + demo.corr_b * np.log2(np.linalg.norm(err) / width + 1)
        T = max(T1, t_corr + T2)

    t = np.arange(int(np.ceil(T / task.dt)) + 1) * task.dt
    s = min_jerk(t / T1)
    bow = rng.uniform(-demo.max_bow, demo.max_bow) * dist * np.sin(np.pi * s)
    pos = start + s[:, None] * (diff + err) + bow[:, None] * across
    if err.any():
        pos -= min_jerk((t - t_corr) / T2)[:, None] * err
    return pos


def trace_routes(layouts, step=0.005, max_steps=4000):
    """The expert's path from each layout's start to its goal (`agents.ExpertAgent`: pure pursuit along
    its planned route), traced at a constant `step`: a list of [n, 2] arrays, each ending exactly on its goal."""
    from .agents import ExpertAgent  # the agents use the planner; the demos follow the agent's own route
    agent = ExpertAgent()
    agent.reset(len(layouts))
    goal, pos = layouts.goal_pos, layouts.start.copy()
    paths, done = [[p.copy()] for p in pos], np.zeros(len(layouts), dtype=bool)
    for _ in range(max_steps):
        push = agent.command(pos, layouts)
        to_goal = np.linalg.norm(goal - pos, axis=1)
        arrive = ~done & (to_goal <= step)
        move = push / np.maximum(np.linalg.norm(push, axis=1, keepdims=True), 1e-12) * step
        pos = np.where((done | arrive)[:, None], np.where(arrive[:, None], goal, pos), pos + move)
        for b in np.flatnonzero(~done):
            paths[b].append(pos[b].copy())
        done |= arrive
        if done.all():
            break
    return [np.array(p) for p in paths]


def plan_along(rng, path, task=TaskConfig(), demo=DemoConfig(), slowdown=CURVE_SLOWDOWN):
    """Cursor positions [n + 1, 2] along `path` [m, 2] (start to goal, densely sampled), ending at rest on
    the goal: one minimum-jerk movement over the path's length, with the Fitts duration of that length
    (and its log-normal jitter) stretched by `slowdown` per radian the path turns."""
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    coarse = np.stack([np.interp(np.arange(0, arc[-1], 0.02), arc, path[:, i]) for i in range(2)], 1)
    heading = np.arctan2(*np.diff(np.vstack([coarse, path[-1:]]), axis=0).T[::-1])
    turn = np.abs(np.angle(np.exp(1j * np.diff(heading)))).sum() if len(heading) > 1 else 0.0
    T = ((demo.fitts_a + demo.fitts_b * np.log2(arc[-1] / (2 * task.target_radius) + 1))
         * rng.lognormal(0, demo.speed_sd) * (1 + slowdown * turn))
    s = arc[-1] * min_jerk(np.arange(int(np.ceil(T / task.dt)) + 1) * task.dt / T)
    return np.stack([np.interp(s, arc, path[:, 0]), np.interp(s, arc, path[:, 1])], 1)


def make_demos(rng, layouts, task=TaskConfig(), demo=DemoConfig(), max_tries=50, allow_failed=False):
    """One successful reach per layout, around the layout's obstacles if any (along the expert's path,
    `trace_routes` and `plan_along`).

    Returns actions [B, L, 2] (per-step cursor displacement, zero once the
    cursor is holding on the goal) and lengths [B], the step at which the dwell
    selected the goal. Plans that leave the screen, touch an obstacle, dwell on
    a distractor, or time out are redrawn. A layout with no successful plan
    after max_tries raises, or with `allow_failed` gets zero actions and length
    0 (the sampler never draws it): for training data, where a rare boxed-in
    layout is not worth a crash.
    """
    task = replace(task, cursor_noise=0.0)
    rows = np.flatnonzero(layouts.obstacle_mask.any(1))
    paths = {}
    for chunk in np.array_split(rows, max(1, int(np.ceil(len(rows) / 500)))):
        if len(chunk):
            paths.update(zip(chunk.tolist(), trace_routes(layouts[chunk])))
    B = len(layouts)
    plans = [None] * B
    todo = np.arange(B)
    for _ in range(max_tries):
        for b in todo:
            plans[b] = (plan_along(rng, paths[b], task, demo) if b in paths
                        else plan_reach(rng, layouts.start[b], layouts.goal_pos[b], task, demo))
        on_screen = np.array([((plans[b] >= 0) & (plans[b] <= 1)).all() for b in todo])
        env = replay(pad_steps([np.diff(plans[b], axis=0) for b in todo]), layouts[todo], task)
        todo = todo[~(env.success & on_screen)]
        if not len(todo):
            break
    else:
        if not allow_failed:
            raise RuntimeError(f"{len(todo)} layouts had no successful demo after {max_tries} tries")
        print(f"make_demos: dropping {len(todo)} of {B} layouts with no successful demo after {max_tries} tries", flush=True)
        for b in todo:
            plans[b] = layouts.start[b][None]

    actions = pad_steps([np.diff(p, axis=0) for p in plans])
    lengths = replay(actions, layouts, task).steps
    lengths[todo] = 0
    # The dwell can finish after the last planned step; cover the whole trial.
    extra = max(0, lengths.max() - actions.shape[1])
    return np.concatenate([actions, np.zeros((B, extra, 2))], 1), lengths


def every_target_demonstrable(task):
    """The goal-free redo's validity rule (the user's, 2026-12-10), as `sample_layouts`'s `accept` hook: a layout is
    kept only when the demonstrator (`make_demos`, on its own fixed stream DEMONSTRABLE_SEED, so the generator's
    streams stay untouched) completes a reach to every one of its targets within the task's time limit. A partial of a
    module function, so worker processes can take it (`process_map`)."""
    return partial(_every_target_demonstrable, task)


def _every_target_demonstrable(task, start, targets, discs):
    try:
        make_demos(np.random.default_rng(DEMONSTRABLE_SEED), each_target(start, targets, discs), task)
    except RuntimeError:  # a target the demonstrator cannot reach in max_tries plans
        return False
    return True


def each_target(start, targets, discs):
    """A layout (its start [2], real targets [n, 2] and real discs [k, 3]) once per target, that target its goal."""
    n, k = len(targets), len(discs)
    return Layouts(np.repeat(start[None], n, 0), np.repeat(targets[None], n, 0), np.ones((n, n), dtype=bool),
                   np.arange(n), np.repeat(discs[None], n, 0), np.ones((n, k), dtype=bool))


def every_target_demos(layouts, task):
    """Every layout's demonstrations to each of its real targets, as the validity rule makes them (`make_demos` on the
    fixed stream DEMONSTRABLE_SEED, one layout at a time, so they depend on that layout alone): actions [B, N, L, 2]
    (zero past a demonstration's end and for a padded target) and lengths [B, N] (0 for a padded target, and for
    every target of a layout with one the demonstrator cannot reach)."""
    found = []
    for b in range(len(layouts)):
        slots = np.flatnonzero(layouts.mask[b])
        discs = np.zeros((0, 3)) if layouts.obstacles is None else layouts.obstacles[b][layouts.obstacle_mask[b]]
        try:
            acts, lens = make_demos(np.random.default_rng(DEMONSTRABLE_SEED),
                                    each_target(layouts.start[b], layouts.targets[b][slots], discs), task)
        except RuntimeError:
            acts, lens = np.zeros((len(slots), 0, 2)), np.zeros(len(slots), dtype=np.int64)
        found.append((slots, acts, lens))
    actions = np.zeros((*layouts.mask.shape, max((a.shape[1] for _, a, _ in found), default=0), 2))
    lengths = np.zeros(layouts.mask.shape, dtype=np.int64)
    for b, (slots, acts, lens) in enumerate(found):
        actions[b, slots, :acts.shape[1]] = acts
        lengths[b, slots] = lens
    return actions, lengths


def save_draws(path, layouts, actions, lengths):
    """A split's drawn layouts and their demonstrations (before any copies), which `load_draws` reads back: what a
    goal-free task module drew, its fine-tune's (`train_policy.py --copies_from`) training data."""
    arrays = {f.name: getattr(layouts, f.name) for f in fields(Layouts) if isinstance(getattr(layouts, f.name), np.ndarray)}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")  # its own: sweep shards may write one file at once
    with open(tmp, "wb") as f:
        np.savez(f, actions=actions, lengths=lengths, **{f"layouts_{k}": v for k, v in arrays.items()})
    os.replace(tmp, path)


def load_draws(path):
    """(layouts, actions, lengths) as `save_draws` wrote them."""
    with np.load(path) as d:
        layouts = Layouts(**{k.removeprefix("layouts_"): d[k] for k in d.files if k.startswith("layouts_")})
        return layouts, d["actions"], d["lengths"]


def draw_layouts(rng, n_trials, n_targets, task, workers=None):
    """`sample_layouts` with the validity rule (`every_target_demonstrable`) on for a goal-free task; a task drawn
    with the goal is drawn as before. A goal-free task's trials are drawn in `workers` processes (`process_map`;
    default: the environment's MARS_DRAW_WORKERS, else 1), the same layouts however many: each trial has its own
    stream."""
    workers = int(os.environ.get("MARS_DRAW_WORKERS", 1)) if workers is None else workers
    return sample_layouts(rng, n_trials, n_targets, task,
                          accept=every_target_demonstrable(task) if task.goal_free else None,
                          trial_map=partial(process_map, workers=workers) if workers > 1 else None)


def process_map(fn, *iterables, workers):
    """`list(map(fn, *iterables))` over `workers` fresh (spawned) processes, in order: fn and its arguments are pickled,
    and the caller may hold threads or the GPU. The workers inherit the caller's environment, its thread settings
    included."""
    calls = list(zip(*iterables))
    with multiprocessing.get_context("spawn").Pool(max(1, min(workers, len(calls)))) as pool:
        return pool.starmap(fn, calls, chunksize=1)


def augment_demos(rng, layouts, actions, lengths, k, task, push=None, shift=0.25, tries=20, mirror=True):
    """Up to `k` rigidly moved copies of every demonstration (`env.move_layouts`, `env.move_actions`).

    Returns (layouts, actions, lengths, kept, push): rows 0..B-1 are the originals unchanged, then the
    copies grouped by original in original order; kept [B] counts each original's copies and push is
    `push` [B, L, 2] with the copies' rows moved by their motions (None stays None). Every round draws
    one motion for each original still short of `k`: an angle in [0, 2 pi), a shift in [-shift, shift]^2
    and a mirror with chance 1/2, in that order, from `rng`, or with a stream per original (`copy_rng`) from the
    original's own, so its copies depend on it alone; with `mirror` False (a curl corruption, whose handedness does not
    mirror) the mirror draw is still made but every copy stays unmirrored, so the other motions do not change. A
    copy is kept when its layout is on screen, its whole
    path lies in [0, 1]^2 and its actions replay to success; its length is what the replay took. A goal-free task's
    copies also pass the same test for every target (design 9): the demonstrator's path to each of them
    (`every_target_demos`) lies in [0, 1]^2, so which copies a layout gets does not depend on its goal (a layout with a
    target the demonstrator cannot reach gets none); how often the goal's own demonstration still refuses a motion
    that passed every target's test is printed, and should be about 0. Rounds
    stop after `tries * k`, so a reach too wide to move gets fewer copies, and a demonstration of length
    0 gets none. Layouts carrying a `scene` are refused (by `Layouts.concat`) once a copy is kept.
    """
    if push is not None and len(push) != len(actions):
        raise ValueError(f"push has {len(push)} rows for {len(actions)} demonstrations")
    task = replace(task, cursor_noise=0.0)
    kept = np.zeros(len(layouts), dtype=np.int64)
    found = []
    every, able, passed, refused = None, np.ones(len(layouts), dtype=bool), 0, 0
    if task.goal_free:
        every, every_lengths = every_target_demos(layouts, task)
        able = ((every_lengths > 0) | ~layouts.mask).all(1)
    for _ in range(tries * k):
        rows = np.flatnonzero((lengths > 0) & (kept < k) & able)
        if not len(rows):
            break
        angle, offset, flip = _motions(rng, rows, shift)
        if not mirror:
            flip[:] = False
        moved_layouts = move_layouts(layouts[rows], angle, offset, flip)
        moved = move_actions(actions[rows], angle, flip)
        path = demo_positions(moved_layouts, moved)
        tested = layouts_on_screen(moved_layouts, margin=task.margin)
        for t in range(0 if every is None else every.shape[1]):  # every target's path, whichever is the goal
            route = demo_positions(moved_layouts, move_actions(every[rows, t], angle, flip))
            tested &= ((route >= 0) & (route <= 1)).all((1, 2))
        fits = np.flatnonzero(tested & ((path >= 0) & (path <= 1)).all((1, 2)))
        steps = np.zeros(len(rows), dtype=np.int64)  # 0: not kept
        for at in range(0, len(fits), 500):
            chunk = fits[at:at + 500]
            env = replay(moved[chunk], moved_layouts[chunk], task)
            steps[chunk] = env.steps * env.success
        good = np.flatnonzero(steps)
        passed, refused = passed + int(tested.sum()), refused + int(tested.sum()) - len(good)
        if len(good):
            origin = rows[good]
            kept[origin] += 1
            found.append((origin, moved_layouts[good], moved[good], steps[good],
                          None if push is None else move_actions(push[origin], angle[good], flip[good])))
    if every is not None:
        print(f"rigid copies: {passed} motions passed every target's test, the goal's own demonstration refused "
              f"{refused} of them; {int(((lengths > 0) & ~able).sum())} demonstrations got none (a target the "
              "demonstrator cannot reach)", flush=True)
    if not found:
        return layouts, actions, lengths, kept, push
    origin, moved_layouts, moved, steps, pushes = zip(*found)
    order = np.argsort(np.concatenate(origin), kind="stable")  # by original, each in the order accepted
    out = Layouts.concat([layouts, Layouts.concat(moved_layouts)[order]])
    actions_out = np.concatenate([actions, np.concatenate(moved)[order]])
    lengths_out = np.concatenate([lengths, np.concatenate(steps)[order]])
    push_out = None if push is None else np.concatenate([push, np.concatenate(pushes)[order]])
    return out, actions_out, lengths_out, kept, push_out


def copy_rng(seed, n, per_demo=False):
    """The randomness of a seed's rigid copies of n demonstrations (`augment_demos`): one stream, drawn in rounds over
    the demonstrations, or with `per_demo` a stream per demonstration from the seed and its place in the order, so its
    copies depend on it alone (a time budget's copies then begin with every smaller budget's of that seed)."""
    if per_demo:
        return [np.random.default_rng([seed, 11, b]) for b in range(n)]
    return np.random.default_rng([seed, 11])


def _motions(rng, rows, shift):
    """One round's motions (angles, shifts, mirrors) for the originals `rows`, as `augment_demos` draws them."""
    if isinstance(rng, np.random.Generator):
        return rng.uniform(0, 2 * np.pi, len(rows)), rng.uniform(-shift, shift, (len(rows), 2)), rng.random(len(rows)) < 0.5
    angle, offset, flip = np.empty(len(rows)), np.empty((len(rows), 2)), np.empty(len(rows), dtype=bool)
    for j, r in enumerate(rows):  # each from its original's own stream, in the same order
        angle[j], offset[j], flip[j] = rng[r].uniform(0, 2 * np.pi), rng[r].uniform(-shift, shift, 2), rng[r].random() < 0.5
    return angle, offset, flip


def replay(actions, layouts, task=TaskConfig(), rng=None):
    """Step action sequences [B, L, 2] open loop; the cursor holds after they end."""
    env = CursorEnv(layouts, task, rng)
    hold = np.zeros_like(actions[:, 0])
    for t in range(task.max_steps):
        if env.step(actions[:, t] if t < actions.shape[1] else hold).all():
            break
    return env


def pad_steps(seqs):
    """Sequences of 2-d steps [n_i, 2] as one zero-padded array [len(seqs), max n_i, 2]."""
    out = np.zeros((len(seqs), max(len(s) for s in seqs), 2))
    for i, s in enumerate(seqs):
        out[i, :len(s)] = s
    return out


def demo_positions(layouts, actions):
    """The cursor's position at every step of each demonstration, [B, L + 1, 2]: the start, then the running sum of
    its actions [B, L, 2]."""
    return layouts.start[:, None] + np.concatenate([np.zeros((len(actions), 1, 2)), np.cumsum(actions, 1)], 1)


def frame_steps(lengths, stride):
    """The frames of every demonstration: step 0, stride, ... < length. Returns (demo [F], step [F], start [B]) as int64,
    where demonstration i's frames are the rows start[i], start[i] + 1, ... (an empty demonstration has none)."""
    lengths = np.asarray(lengths, dtype=np.int64)
    count = -(-lengths // stride)
    start = np.concatenate([[0], np.cumsum(count)[:-1]]).astype(np.int64)
    demo = np.repeat(np.arange(len(lengths), dtype=np.int64), count)
    step = (np.arange(len(demo), dtype=np.int64) - start[demo]) * stride
    return demo, step, start


class DemoSampler:
    """Draws (observation, action chunk) pairs uniformly over all demo time steps.
    Steps before a demo starts count as rest; steps after it ends are holds. With `frames` = {source: (tokens, start, stride)}
    (one token row per frame, demo i's frames from row start[i], a frame every `stride` steps) every step is floored to its
    frame and obs["scene"][source] holds that frame's tokens. With `jitter` > 0 every sample's position moves off the path by
    delta ~ N(0, jitter^2 I) and the first `jitter_steps` steps of its chunk (all of a shorter chunk) take delta back out.
    The history, like everything else in the sample, stays the demonstration step's.

    With `store` = (SceneDataset, rows [B], source) the scene tokens stay on disk: every batch gathers its demos' rows
    (`SceneDataset.gather`) into a host buffer and puts them in obs["scene"][source], the same values the layouts'
    `scene` would give; `layouts.scene` is not read. With rows [B, 2] (a post-fusion picture policy's scenes behind the
    goal's colour prompt, column 0, and behind the generic prompt, column 1: `train_adapter.prompt_rows`) each sample
    shows its goal or hides it as `sample`'s goal dropout draws, flag and tokens alike, and `hide` hides it whole. With `reduction` = (mean, basis) the gathered batch is reduced on
    the device (`LearnedTaskModule.reduce`). A frame table held in RAM while `device` is CUDA is gathered the same way,
    and so are the layouts' scene arrays with `scene_device` "cpu" (float16 tokens too large for the device).
    On CUDA the host buffers are pinned (two per source, used in turn, allocated for the largest batch seen) and copied
    to the device without blocking (`_staged`). With `store_device` the split's rows are loaded onto that device once
    and every batch is picked there: the same tokens, for a split that fits (`hold` does it later, `store_bytes` is
    its size there).

    With `shown` [B] bool (a post-fusion policy's demonstrations, each encoded behind one prompt) the goal flag sits on
    the demonstrations encoded behind their goal's colour and nowhere else; it was fixed at encoding, so `sample`
    takes no goal dropout."""

    def __init__(self, layouts, actions, lengths, horizon, hist, device, frames=None, jitter=0.0, jitter_steps=4,
                 store=None, reduction=None, scene_device=None, shown=None, store_device=None):
        if jitter < 0 or jitter_steps < 1:
            raise ValueError(f"need jitter >= 0 and jitter_steps >= 1, got {jitter} and {jitter_steps}")
        if reduction is not None and store is None:
            raise ValueError("a reduction applies to the tokens gathered from a store")
        B = len(actions)
        zeros = lambda n: np.zeros((B, n, 2))
        pos = demo_positions(layouts, actions)
        padded = np.concatenate([zeros(hist), actions, zeros(horizon)], 1)
        f32 = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
        self.pos, self.actions, self.targets = f32(pos), f32(padded), f32(layouts.targets)
        self.mask = torch.as_tensor(layouts.mask, device=device)
        self.goal = torch.as_tensor(layouts.goal_mask(), device=device)
        self.fixed = shown is not None
        if self.fixed:
            self.goal &= torch.as_tensor(np.asarray(shown, bool), device=device)[:, None]
        self.obstacles = f32(layouts.obstacles)
        self.obstacle_mask = torch.as_tensor(layouts.obstacle_mask, device=device)
        self.colors = None if layouts.colors is None else torch.as_tensor(layouts.colors, device=device)
        self.store, self.held = None, None
        if store is not None:
            token_store, rows, source = store
            rows = np.asarray(rows, dtype=np.int64)
            if rows.shape not in ((B,), (B, 2)):
                raise ValueError(f"the store's rows must be one or two (shown, hidden) per demonstration, [{B}] or "
                                 f"[{B}, 2], got {rows.shape}")
            if rows.ndim == 2 and shown is not None:
                raise ValueError("two prompt rows show the goal per sample; `shown` fixes it per demonstration")
            self.store = (token_store, rows, source)
            if store_device is not None:
                self.hold(store_device)
        self.device = torch.device(device)
        self.reduction = None if reduction is None else tuple(torch.as_tensor(t, device=device) for t in reduction)
        self._staging = {}   # per source: two pinned gather buffers, each with the event of its last copy to the device
        self.scene = (None if layouts.scene is None or store is not None
                      else {k: torch.as_tensor(v, device=scene_device or device) for k, v in layouts.scene.items()})
        if frames and len({stride for _, _, stride in frames.values()}) > 1:
            raise ValueError(f"frame sources need one stride, got {({n: f[2] for n, f in frames.items()})}")
        self.stride = next(iter(frames.values()))[2] if frames else None
        self.frames = {n: (t, torch.as_tensor(st, device=t.device)) for n, (t, st, _) in (frames or {}).items()}
        self.lengths = torch.as_tensor(lengths, device=device)
        self.valid = torch.nonzero(self.lengths > 0).squeeze(1)   # demos that exist (length 0: none was found)
        self.window = torch.arange(hist + horizon, device=device)
        self.hist = hist
        self.jitter, self.jitter_steps = jitter, jitter_steps

    def store_bytes(self) -> int:
        """The bytes `hold` puts on its device: the split's own rows of the store, float16."""
        token_store, rows, _ = self.store
        return len(np.unique(rows)) * token_store.tokens * token_store.width * 2

    def hold(self, device) -> None:
        """Loads the split's rows of the store onto `device`, once; every batch is then picked there."""
        assert self.held is None, "the split's rows are held already"
        token_store, rows, source = self.store
        used, local = np.unique(rows, return_inverse=True)
        held = torch.empty((len(used), token_store.tokens, token_store.width), dtype=torch.float16, device=device)
        for at in range(0, len(used), HOLD_CHUNK):
            held[at:at + HOLD_CHUNK] = token_store.gather(used[at:at + HOLD_CHUNK]).to(device)
        self.held, self.store = held, (token_store, local.reshape(rows.shape), source)  # `rows` now index `held`

    def sample(self, n, goal_dropout=0.0, indexed=False):
        """goal_dropout: fraction of samples whose goal flag is hidden (all targets 0). With `indexed`
        also the demo i and its step k of every sample (to look up what the expert pushed there)."""
        if self.fixed and goal_dropout > 0:
            raise ValueError("the goal was fixed per demonstration at encoding (shown): no goal dropout")
        i = self.valid[torch.randint(len(self.valid), (n,), device=self.lengths.device)]
        k = (torch.rand(n, device=i.device) * self.lengths[i]).long()
        if self.stride:
            k = k // self.stride * self.stride
        seq = self.actions[i[:, None], k[:, None] + self.window]
        keep = torch.rand(n, 1, device=i.device) >= goal_dropout
        goal = self.goal[i] & keep
        obs = dict(pos=self.pos[i, k], hist=seq[:, :self.hist], targets=self.targets[i],
                   mask=self.mask[i], goal=goal, obstacles=self.obstacles[i], obstacle_mask=self.obstacle_mask[i])
        if self.colors is not None:  # the targets' colours, which a picture-only policy's prompt names
            obs["colors"] = self.colors[i]
        if self.scene is not None:
            obs["scene"] = {name: self._staged(name, n, v.shape[1:], lambda out, v=v: torch.index_select(v, 0, i.cpu(), out=out))
                            if v.device.type == "cpu" and self.device.type == "cuda" else v[i].to(i.device)
                            for name, v in self.scene.items()}
        if self.store is not None:
            obs.setdefault("scene", {})[self.store[2]] = self._gathered(i, keep[:, 0])
        for name, (tokens, start) in self.frames.items():
            row = start[i.to(start.device)] + (k // self.stride).to(start.device)
            if tokens.device.type == "cpu" and self.device.type == "cuda":   # a table too large for the device
                frame = self._staged(name, len(row), tokens.shape[1:], lambda out: torch.index_select(tokens, 0, row, out=out))
            else:
                frame = tokens[row].to(i.device)
            obs.setdefault("scene", {})[name] = frame
        chunk = seq[:, self.hist:]
        if self.jitter > 0:
            delta = self.jitter * torch.randn(n, 2, device=i.device)
            m = min(self.jitter_steps, chunk.shape[1])
            obs["pos"] = obs["pos"] + delta
            chunk = chunk.clone()
            chunk[:, :m] -= delta[:, None] / m
        return (obs, chunk, i, k) if indexed else (obs, chunk)

    def _staged(self, key, n, shape, fill):
        """`fill(out)` writing n float16 rows into `out` (a pinned host buffer [n, *shape], one of `key`'s two, used in
        turn and allocated for the largest batch seen), copied to the device without blocking; a buffer is refilled
        only once its last copy has finished (an event), so a batch is filled while the one before it is copied."""
        turn, buffers = self._staging.setdefault(key, [0, [(None, None), (None, None)]])
        host, copied = buffers[turn]
        if copied is not None:
            copied.synchronize()   # the buffer's last copy to the device has finished: it may be refilled
        if host is None or len(host) < n:
            host = torch.empty((n, *shape), dtype=torch.float16, pin_memory=True)
        out = fill(host[:n]).to(self.device, non_blocking=True)
        copied = torch.cuda.Event()
        copied.record()
        buffers[turn] = (host, copied)
        self._staging[key][0] = 1 - turn
        return out

    def hide(self, obs, i):
        """The samples `obs` (of demos `i`) with the goal hidden: every goal flag cleared and, with two prompt rows per
        demonstration, the scene tokens behind the generic prompt in place of the colour prompt's (a new dict)."""
        out = {**obs, "goal": torch.zeros_like(obs["goal"])}
        if self.store is not None and self.store[1].ndim == 2:
            out["scene"] = {**obs["scene"], self.store[2]: self._gathered(i, None)}
        return out

    def _gathered(self, i, shown=None):
        """The store's tokens of demos i [n] on the device (reduced when the sampler has a reduction); with two
        prompt rows per demonstration, column 0's where `shown` [n] and column 1's elsewhere (everywhere when None)."""
        token_store, rows, source = self.store
        if rows.ndim == 2:
            hidden = np.ones(len(i), bool) if shown is None else ~shown.cpu().numpy()
            rows = rows[i.cpu().numpy(), hidden.astype(np.int64)]
        else:
            rows = rows[i.cpu().numpy()]
        if self.held is not None:  # the split's rows on the device: picked there
            tokens = self.held.index_select(0, torch.as_tensor(rows, device=self.held.device)).to(self.device)
        elif self.device.type == "cuda":
            tokens = self._staged(source, len(rows), (token_store.tokens, token_store.width),
                                  lambda out: token_store.gather(rows, out))
        else:
            tokens = token_store.gather(rows)   # a fresh tensor: on the CPU no copy would separate it from a buffer
        return tokens if self.reduction is None else LearnedTaskModule.reduce(tokens, *self.reduction)
