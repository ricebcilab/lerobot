"""Load and compare runs written by experiment.py.

A run directory holds `config.yaml` (resolved settings, schedule and the
matrices in force), `trials.jsonl` (one record per completed trial) and per
trial a `.npz` of step arrays. Every trial row is tagged with the run's
*method* (FC = shared flow control, FRS = flow reversal steering without an
adapter, MARS = flow reversal with a reversal adapter, Teleop = the operator's
command alone, no policy (mode `teleop`), or a policy-only anchor: floor = the
arm's prompt, ceiling = the scene's own instruction), its *depth* (`tau`, the
chunk steps the command is written into, for FC; `n_reversal_steps` for the
reversal arms) and
who the operator was. Authority is
measured, not scheduled: `step_authority` reads it off the recorded arrays, and
the plots put every method/depth cell at its measured user authority.

Pairing requires recorded pair IDs and matching initial-state hashes.

Sections: loading, tables, paired tests, per-trial metrics from the step arrays, plots, and the report of a
study whose trials carry a scene's outcome (`analyze.py report RUN_FOLDER...`).
"""

import argparse
import json
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from matplotlib.ticker import MaxNLocator, PercentFormatter
from scipy import stats

from lerobot.policies.steering import DEADBAND

METHODS = ("Teleop", "FC", "FRS", "MARS", "policy (floor)", "policy (ceiling)")
STEERED = ("FC", "FRS", "MARS")
CHUNK_SIZE = 50  # pi0.5's action chunk: FC's `tau: null` writes the whole chunk
# One fixed colour per method in every figure (identity is never cycled). The three
# steered hues are colourblind-safe as a set (worst adjacent CVD dE 9.2); the anchors
# are reference lines, so they take a neutral.
METHOD_COLORS = {
    "FC": "#2a78d6",
    "FRS": "#eb6834",
    "MARS": "#1baf7a",
    "policy (floor)": "#6b6b6b",
    "policy (ceiling)": "#6b6b6b",
}
METHOD_MARKERS = {"FC": "o", "FRS": "s", "MARS": "^"}
PAPER_STYLE = Path(__file__).with_name("paper.mplstyle")  # plt.style.use(analyze.PAPER_STYLE)
# Axis labels for the per-trial metrics, as they would read in a figure caption.
METRIC_LABELS = {
    "success": "Success rate",
    "on_target": "Right behaviour selected",
    "progress_max": "Best task progress",
    "progress_final": "Final task progress",
    "goal_distance_min": "Closest approach to goal (m)",
    "path_length": "End-effector path length (m)",
    "displacement": "End-effector displacement (m)",
    "path_efficiency": "Path efficiency",
    "time_to_success": "Steps to success",
    "commanding_frac": "Fraction of steps commanding",
    "mean_speed_when_active": "Mean command magnitude",
    "mean_corruption_shift": "Mean corruption shift",
    "gripper_closed_frac": "Fraction of steps gripper closed",
    "reads_this_trial": "Input reads per trial",
    "cos_raw": "Intent agreement (cosine to raw command)",
    "cos_served": "Intent agreement (cosine to served command)",
    "user_authority": "User authority",
    "user_authority_all_steps": "User authority (idle steps included)",
    "policy_authority": "Policy authority",
}
X_LABELS = {"depth": "Method depth (denoising steps)"}
NUM_INFERENCE_STEPS = 10  # pi0.5's denoising steps; the depth of every arm counts a subset of them
PROMPT_FROM_TASK = "task"  # config.PROMPT_FROM_TASK


# ---------------------------------------------------------------- loading


def find_runs(root: Path) -> list[Path]:
    """Run directories under `root` that recorded at least one trial, oldest first."""
    return sorted(p for p in Path(root).iterdir() if p.is_dir() and (p / "trials.jsonl").exists())


def method_of(config: dict) -> str:
    """Which method a run's resolved config describes (see METHODS)."""
    mode = config["mode"]
    if mode == "shared_flow_control":
        return "FC"
    if mode == "shared_flow_reversal_steering":
        return "MARS" if config.get("reversal_adapter") is not None else "FRS"
    if mode == "policy":
        return "policy (ceiling)" if config.get("prompt") == PROMPT_FROM_TASK else "policy (floor)"
    if mode == "teleop":
        return "Teleop"  # the operator alone, as on the cursor: its translation, rotation and gripper
    return mode


def depth_of(config: dict) -> float:
    """Denoising steps the operator controls; NaN for modes without a depth."""
    mode = config["mode"]
    if mode == "shared_flow_control":
        tau = config.get("tau")  # Kao et al.'s knob: chunk steps (null = the whole chunk)
        return float(CHUNK_SIZE if tau is None else tau)
    if mode == "shared_flow_reversal_steering":
        depth = config.get("n_reversal_steps")
        return float(NUM_INFERENCE_STEPS if depth is None else depth)  # None = full reversal
    return np.nan


def operator_profile(config: dict) -> str:
    """Who drove: "human", or the synthetic operator's resolved timing as a JSON string."""
    if config.get("operator", "human") != "policy":
        return "human"
    timing = config.get("policy_operator") or {}
    profile = {
        "update_every_steps": timing.get("update_every_steps") or config.get("n_action_steps", 10),
        "delay_steps": timing.get("delay_steps", 0),
    }
    return json.dumps(profile, sort_keys=True)


def load_run(run_dir: Path) -> tuple[pd.DataFrame, dict]:
    """One run's trials (tagged with run, method, depth, operator, ...) and its config."""
    run_dir = Path(run_dir)
    trials = [
        json.loads(line) for line in (run_dir / "trials.jsonl").read_text().splitlines() if line.strip()
    ]
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    columns = ["trial", "task_id", "success", "steps", "duration_s", "steps_file", "mode_expressed"]
    df = pd.DataFrame(trials, columns=columns) if not trials else pd.DataFrame(trials)
    df["success"] = df["success"].astype(bool)
    method, depth = method_of(config), depth_of(config)
    df["run"] = run_dir.name
    df["run_dir"] = str(run_dir)
    df["mode"] = config["mode"]
    df["method"] = method
    df["depth"] = depth
    df["n_action_steps"] = config.get("n_action_steps", 10)
    df["operator"] = config.get("operator", "human")
    df["operator_profile"] = operator_profile(config)
    return df, config


def load_runs(run_dirs: list[Path]) -> tuple[pd.DataFrame, dict[str, dict]]:
    """All trials of `run_dirs` in one frame, plus {run name: config}. `load_runs(find_runs(root))` loads a directory."""
    frames, configs = [], {}
    for run_dir in run_dirs:
        df, config = load_run(run_dir)
        frames.append(df)
        configs[Path(run_dir).name] = config
    profiles = {
        profile for frame in frames for profile in frame["operator_profile"].unique() if profile != "human"
    }
    if len(profiles) > 1:
        raise ValueError(
            "Do not pool operator timing profiles; load a separate output directory per profile."
        )
    return pd.concat(frames, ignore_index=True), configs


# ---------------------------------------------------------------- tables


def wilson(successes: int, n: int) -> tuple[float, float]:
    """Wilson score 95% interval for a binomial proportion; NaN when n == 0."""
    if n == 0:
        return (np.nan, np.nan)
    ci = stats.binomtest(successes, n).proportion_ci(confidence_level=0.95, method="wilson")
    return (ci.low, ci.high)


def _is_binary(values: pd.Series) -> bool:
    """A boolean column, or a numeric one whose non-NaN values are all 0/1 (success, on_target, ...)."""
    if values.dtype == bool:
        return True
    v = values.dropna()
    return bool(len(v)) and bool(v.isin([0, 1]).all())


def _groups(trials: pd.DataFrame, by: list[str]):
    """`groupby(by)` yielding ({key column: value}, group), keeping NaN keys and first-appearance order."""
    for key, group in trials.groupby(by, dropna=False, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        yield dict(zip(by, key, strict=True)), group


def _in_method_order(table: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Sort by METHODS order when `by` contains "method", then by the other keys."""
    if "method" in by:
        order = {m: i for i, m in enumerate(METHODS)}
        table = table.assign(_o=table["method"].map(order).fillna(len(order)))
        table = table.sort_values(["_o", *[b for b in by if b != "method"]]).drop(columns="_o")
    return table.reset_index(drop=True)


def summary_table(trials: pd.DataFrame, by: list[str], metric: str = "success") -> pd.DataFrame:
    """Per group of `by`: `n`, `value` and a 95% CI for any per-trial `metric`.

    A binary metric (success, on_target) gives the rate with a Wilson interval; a
    continuous one the mean of its non-NaN values with a t interval. Same columns
    either way, so tables and plots need not care which.
    """
    binary = _is_binary(trials[metric])
    rows = []
    for key, group in _groups(trials, by):
        values = group[metric].dropna().to_numpy(dtype=float)
        n = len(values)
        if binary:
            value = values.mean() if n else np.nan
            low, high = wilson(int(values.sum()), n)
        elif n > 1:
            value = values.mean()
            low, high = stats.t.interval(0.95, n - 1, loc=value, scale=stats.sem(values))
        else:
            value, low, high = (values.mean() if n else np.nan), np.nan, np.nan
        rows.append({**key, "n": n, "value": value, "ci95_low": low, "ci95_high": high})
    return _in_method_order(pd.DataFrame(rows, columns=[*by, "n", "value", "ci95_low", "ci95_high"]), by)


def best_depth(trials: pd.DataFrame, metric: str = "success") -> pd.DataFrame:
    """Per steering method: the depth with the highest `metric`, pooled over tasks; ties to the lowest depth."""
    curve = summary_table(trials, ["method", "depth"], metric)
    curve = curve[curve["depth"].notna()]
    return curve.loc[curve.groupby("method")["value"].idxmax()].reset_index(drop=True)


def best_vs_best(
    trials: pd.DataFrame, metric: str = "success"
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Each steering method at the depth where it scored best *on these trials*, and their paired tests.

    Selection and test use the same data, so the comparison is optimistic for every
    method alike. Returns (best, comparisons, selected): the `best_depth` table, one
    `paired_test` row per pair of steered methods (paired by recorded reset), and the
    trials at those depths.
    """
    best = best_depth(trials[trials["method"].isin(STEERED)], metric)
    chosen = best.set_index("method")["depth"]
    selected = trials[trials["method"].isin(chosen.index)]
    selected = selected[selected["depth"] == selected["method"].map(chosen)]
    return best, paired_comparisons(selected, "method", metric=metric), selected


# ---------------------------------------------------------------- paired tests


def mcnemar(a: np.ndarray, b: np.ndarray) -> dict:
    """McNemar's exact test on paired boolean outcomes `a` and `b` (same length, same trials)."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    a_only, b_only = int((a & ~b).sum()), int((~a & b).sum())
    discordant = a_only + b_only
    p = stats.binomtest(b_only, discordant, 0.5).pvalue if discordant else np.nan
    return {
        "paired_trials": len(a),
        "A_rate": float(a.mean()) if len(a) else np.nan,
        "B_rate": float(b.mean()) if len(b) else np.nan,
        "A_only": a_only,
        "B_only": b_only,
        "discordant": discordant,
        "mcnemar_p": p,
        "p": p,
    }


def wilcoxon(a: np.ndarray, b: np.ndarray) -> dict:
    """Wilcoxon signed-rank test on paired continuous outcomes; pairs with a NaN on either side drop out."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    differences = b - a
    p = stats.wilcoxon(a, b).pvalue if len(a) > 1 and np.any(differences != 0) else np.nan
    return {
        "paired_trials": int(keep.sum()),
        "A_mean": float(a.mean()) if len(a) else np.nan,
        "B_mean": float(b.mean()) if len(b) else np.nan,
        "mean_difference": float(differences.mean()) if len(a) else np.nan,
        "wilcoxon_p": p,
        "p": p,
    }


def paired_test(
    trials: pd.DataFrame,
    by: str,
    a: str,
    b: str,
    pair_on: list[str] | None = None,
    metric: str = "success",
) -> dict:
    """A paired test on verified matching resets, defaulting to recorded pair IDs.

    McNemar's exact test for a binary `metric`, the Wilcoxon signed-rank test for a
    continuous one; both report `p`. `paired_test(trials, "run", a, b)` compares two
    runs trial by trial; `paired_test(trials[trials.depth == 4], "method", "FRS",
    "MARS", ["task_id", "trial"])` compares two methods at one depth, paired by scene
    reset and pooled over tasks.
    """
    required = ["pair_id", "initial_state_hash"]
    selected = trials[trials[by].isin([a, b])]
    if any(k not in selected for k in required) or selected[required].isna().any().any():
        raise ValueError("Unverified pairing: pair_id and initial_state_hash are required on every trial.")
    pair_on = ["pair_id"] if pair_on is None else list(pair_on)
    arms = [selected[selected[by] == arm] for arm in (a, b)]
    if any(arm.duplicated(pair_on).any() for arm in arms):
        raise ValueError("Duplicate pairing keys: select one condition per arm or use pair_on=['pair_id'].")
    pa, pb = (arm.set_index(pair_on) for arm in arms)
    both = pa.index.intersection(pb.index)
    for key in required:
        va, vb = pa.loc[both].reset_index()[key], pb.loc[both].reset_index()[key]
        if not va.equals(vb):
            raise ValueError(
                f"Unmatched {key}: the requested pairs do not share the same trial setup and state."
            )
    test = mcnemar if _is_binary(trials[metric]) else wilcoxon
    return {"A": a, "B": b, **test(pa.loc[both, metric].values, pb.loc[both, metric].values)}


def paired_comparisons(
    trials: pd.DataFrame, by: str = "run", pair_on: list[str] | None = None, metric: str = "success"
) -> pd.DataFrame:
    """`paired_test` over every pair of values of `by` (METHODS order for methods, else first appearance)."""
    values = list(dict.fromkeys(trials[by]))
    if by == "method":
        values.sort(key=lambda m: METHODS.index(m) if m in METHODS else len(METHODS))
    return pd.DataFrame([paired_test(trials, by, a, b, pair_on, metric) for a, b in combinations(values, 2)])


# ---------------------------------------------------------------- per-trial metrics from the step arrays


def _reference_trials(trials: pd.DataFrame) -> pd.DataFrame:
    """The ceiling anchor's successes, or every success when there is no anchor."""
    wins = trials[trials["success"] & trials["mode_expressed"].notna()]
    ceiling = wins[wins["method"] == "policy (ceiling)"]
    return ceiling if len(ceiling) else wins


def task_targets(trials: pd.DataFrame) -> dict[int, str | None]:
    """The scene element each task is about: what moved most in the reference trials, None if it never succeeded."""
    targets: dict[int, str | None] = {}
    for task_id, group in trials.groupby("task_id"):
        pool = _reference_trials(group)
        targets[int(task_id)] = pool["mode_expressed"].mode().iloc[0] if len(pool) else None
    return targets


def suite_task_targets(trials: pd.DataFrame) -> dict[tuple[str, int], str | None]:
    """`task_targets` per suite, keyed (suite, task id): task ids repeat across suites."""
    if "suite" not in trials:  # records older than the suite field: one suite, keyed None
        return {(None, task): target for task, target in task_targets(trials).items()}
    return {
        (str(suite), task): target
        for suite, group in trials.groupby("suite")
        for task, target in task_targets(group).items()
    }


def wrong_target(trials: pd.DataFrame, targets: dict | None = None) -> pd.Series:
    """Per trial: 1.0 where what moved most (`mode_expressed`) was a scene element other than the task's target, the
    robot analogue of the cursor's wrong target; 0.0 where it was the target or nothing moved; NaN where the task's
    target is unknown, so a rate is taken over the known tasks only.

    `targets` maps (suite, task id), or a bare task id, to the element; the default is `suite_task_targets` of
    these trials. A frame without the ceiling anchor (a later stage's) should be given the targets of the stage
    that ran it, or a task every method fails has no target and drops out. The measure sees another element
    moving, not the right element put in the wrong place: where tasks share an element (LIBERO-Goal's bowl) it
    under-counts wrong goals, so the study reports it on LIBERO-Object."""
    known = suite_task_targets(trials) if targets is None else targets
    suites = trials["suite"] if "suite" in trials else pd.Series(None, index=trials.index)
    target = pd.Series(
        [
            known.get((suite, int(task)), known.get(int(task)))
            for suite, task in zip(suites, trials["task_id"], strict=True)
        ],
        index=trials.index,
        dtype=object,
    )
    moved = trials["mode_expressed"]
    wrong = (moved.notna() & (moved != target)).astype(float)
    return wrong.where(target.notna())


def _locate(z, element: str):
    """The (kind, (T, d)) track of a scene element in a trial's arrays, or None."""
    for kind, names_key, track_key in (
        ("object", "object_names", "object_pos"),
        ("articulation", "articulation_names", "articulation_qpos"),
    ):
        if names_key not in z.files:
            continue
        names = [str(n) for n in z[names_key]]
        if element in names:
            track = np.asarray(z[track_key][:, names.index(element)], dtype=np.float64)
            return kind, track.reshape(len(track), -1)
    return None


def task_goals(trials: pd.DataFrame) -> dict[int, dict | None]:
    """Where each task's target element ends up when the task is done.

    The target is `task_targets`; the goal is the set of its final positions
    (objects, (G, 3)) or joint values (articulations, (G, 1)) over the reference
    trials. None when the task never succeeded or the arrays lack the element.
    """
    goals: dict[int, dict | None] = {}
    for task_id, target in task_targets(trials).items():
        goals[int(task_id)] = None
        if target is None:
            continue
        group = trials[(trials["task_id"] == task_id) & (trials["mode_expressed"] == target)]
        finals, kind = [], None
        for _, row in _reference_trials(group).iterrows():
            with np.load(Path(row["run_dir"]) / row["steps_file"]) as z:
                located = _locate(z, target)
            if located is not None:
                kind, track = located
                finals.append(track[-1])
        if finals:
            goals[int(task_id)] = {"element": target, "kind": kind, "positions": np.stack(finals)}
    return goals


def step_authority(action: np.ndarray, policy: np.ndarray, command: np.ndarray) -> np.ndarray:
    """Per-step user authority in [0, 1]: how far the executed translation moved from the
    policy's own plan toward the operator's command.

    With `a` executed, `p` the plan and `r` the command, it is the barycentric coordinate
    of `a`'s projection onto the segment p -> r, `<a - p, r - p> / |r - p|^2`, clipped to
    [0, 1]. Swapping p and r gives exactly 1 minus it (before and after clipping), so the
    policy's authority is the complement; motion perpendicular to the segment belongs
    to neither and is ignored. NaN where p = r, when there was nothing to decide.
    """
    a, p, r = (np.asarray(x, dtype=np.float64) for x in (action, policy, command))
    d = r - p
    denominator = (d * d).sum(axis=1)
    out = np.full(len(a), np.nan)
    defined = denominator > 1e-12
    out[defined] = np.clip(((a - p) * d).sum(axis=1)[defined] / denominator[defined], 0.0, 1.0)
    return out


def chunk_authority(
    action: np.ndarray, policy: np.ndarray, command: np.ndarray, pushing: np.ndarray, n_steps: int
) -> np.ndarray:
    """User authority per action chunk, over the steps of the chunk where the operator pushed.

    The same barycentric coordinate as `step_authority`, taken on the chunk's stacked
    step vectors rather than step by step: one value per consumed command, which is
    the unit at which the flow methods read the operator, and immune to the noise of
    single steps where plan and command nearly coincide. NaN for chunks with no push.
    """
    a, p, r = (np.asarray(x, dtype=np.float64) for x in (action, policy, command))
    pushing = np.asarray(pushing, dtype=bool)
    out = []
    for start in range(0, len(a), n_steps):
        sel = slice(start, start + n_steps)
        keep = pushing[sel]
        if not keep.any():
            out.append(np.nan)
            continue
        d = (r[sel][keep] - p[sel][keep]).ravel()
        moved = (a[sel][keep] - p[sel][keep]).ravel()
        out.append(np.clip(moved @ d / (d @ d), 0.0, 1.0) if d @ d > 1e-12 else np.nan)
    return np.array(out)


def _mean_cos(a: np.ndarray, b: np.ndarray) -> float:
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    ok = norms > 1e-9
    return float(((a * b).sum(axis=1)[ok] / norms[ok]).mean()) if ok.any() else np.nan


def trial_metrics(trials: pd.DataFrame) -> pd.DataFrame:
    """Per-trial metrics from the step arrays (one read per trial), joined onto `trials`.

    Operator engagement: `commanding_frac` (steps pushing beyond the deadband),
    `mean_speed_when_active`, `mean_corruption_shift` (|served - raw| while pushing),
    `gripper_closed_frac`, `reads_this_trial`. Intent transmission: `cos_raw`, the mean
    cosine between the executed translation and the operator's *raw* command (the
    clean intent), and `cos_served`, the same against the corrupted command the policy
    was given -- a method that undoes the corruption has `cos_raw` above `cos_served`.

    Path: `path_length` (end-effector distance travelled, m), `displacement`
    (straight-line start to end) and `path_efficiency` (their ratio). Time:
    `time_to_success` is `steps` for successes and NaN for failures, which run to the
    step cap -- average it over successes only, or use `success_over_time`. Progress
    measures the task's target element against the goal set (`task_goals`):
    `goal_distance_min` is the closest it came, `progress_final` and `progress_max`
    are 1 - distance / initial distance at the end and at best, clipped to [0, 1];
    NaN when the task has no goal or the trial lacks the element.

    Authority (needs the `policy_translation` array): `user_authority` is the mean of
    `chunk_authority` over the chunks in which the operator pushed -- what the readout
    delivered while it was in use -- and `policy_authority` its complement;
    `user_authority_all_steps` is the per-step mean over every step (`step_authority`),
    which idle time dilutes.
    """
    goals = task_goals(trials)

    def one(row) -> pd.Series:
        with np.load(Path(row["run_dir"]) / row["steps_file"]) as z:
            raw, served, executed = z["user_translation_raw"], z["user_translation"], z["action"][:, :3]
            gripper, reads, eef = (
                z["user_gripper"],
                z["user_reads"],
                np.asarray(z["eef_pos"], dtype=np.float64),
            )
            plan = z["policy_translation"] if "policy_translation" in z.files else None
            goal = goals.get(int(row["task_id"]))
            located = None if goal is None else _locate(z, goal["element"])
        active = np.abs(raw).max(axis=1) >= DEADBAND
        path_length = float(np.linalg.norm(np.diff(eef, axis=0), axis=1).sum()) if len(eef) > 1 else np.nan
        displacement = float(np.linalg.norm(eef[-1] - eef[0])) if len(eef) > 1 else np.nan
        out = {
            "n_steps": len(raw),
            "commanding_frac": float(active.mean()),
            "mean_speed_when_active": float(np.linalg.norm(raw[active], axis=1).mean())
            if active.any()
            else 0.0,
            "mean_corruption_shift": float(np.linalg.norm((served - raw)[active], axis=1).mean())
            if active.any()
            else 0.0,
            "gripper_closed_frac": float((gripper > 0).mean()),
            "reads_this_trial": int(reads.sum()),
            "cos_raw": _mean_cos(raw[active], executed[active]),
            "cos_served": _mean_cos(served[active], executed[active]),
            "path_length": path_length,
            "displacement": displacement,
            "path_efficiency": displacement / path_length if path_length else np.nan,
            "time_to_success": float(row["steps"]) if row["success"] else np.nan,
            "user_authority": np.nan,
            "user_authority_all_steps": np.nan,
            "policy_authority": np.nan,
            "goal_distance_min": np.nan,
            "progress_final": np.nan,
            "progress_max": np.nan,
        }
        if plan is not None:
            chunks = chunk_authority(executed, plan, served, active, int(row["n_action_steps"]))
            if np.isfinite(chunks).any():
                out["user_authority"] = float(np.nanmean(chunks))
                out["policy_authority"] = 1.0 - out["user_authority"]
            steps = step_authority(executed, plan, served)
            if np.isfinite(steps).any():
                out["user_authority_all_steps"] = float(np.nanmean(steps))
        if located is not None:
            _, track = located
            distance = np.linalg.norm(track[:, None, :] - goal["positions"][None, :, :], axis=2).min(axis=1)
            out["goal_distance_min"] = float(distance.min())
            if distance[0] > 0:
                progress = np.clip(1.0 - distance / distance[0], 0.0, 1.0)
                out["progress_final"], out["progress_max"] = float(progress[-1]), float(progress.max())
        return pd.Series(out)

    return trials.join(trials.apply(one, axis=1), rsuffix="_npz")


def success_over_time(trials: pd.DataFrame, by: list[str], horizon: int | None = None) -> pd.DataFrame:
    """Fraction of each group's trials that had succeeded by step k, for k = 0..horizon.

    Failures count as never succeeding (they ran to the cap), so this is the empirical
    CDF of the success time with censoring handled by construction. `horizon` defaults
    to the longest trial.
    """
    horizon = int(trials["steps"].max()) if horizon is None else horizon
    steps = np.arange(horizon + 1)
    rows = []
    for key, group in _groups(trials, by):
        done = np.sort(group.loc[group["success"], "steps"].to_numpy())
        fraction = np.searchsorted(done, steps, side="right") / len(group)
        rows.append(pd.DataFrame({**key, "step": steps, "fraction": fraction}))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- plots


def plot_metric(
    trials: pd.DataFrame,
    ax,
    metric: str = "success",
    x: str = "user_authority",
    title: str | None = None,
    *,
    legend: bool = True,
):
    """One marker per method/depth cell: `metric` against `x`.

    Any per-trial metric works: a binary one (success, on_target) is drawn as a rate
    with Wilson 95% error bars, a continuous one (path length, progress, ...) as a
    mean with t-based 95% error bars. Pooled over the tasks in `trials`. Methods
    without a depth (the policy-only anchors) are dashed horizontal bands. `x` is a
    per-trial metric (default `user_authority`, needs `trial_metrics`): each
    method/depth cell sits at the cell's mean of it, with its 95% interval as a
    horizontal error bar; or "depth", where markers are connected in depth order.
    Intervals are lighter than the markers, and method identity uses both colour
    and shape. Set `legend=False` when using a shared figure legend. Returns the table.
    """
    binary = _is_binary(trials[metric])
    if x == "depth":
        table = summary_table(trials, ["method", "depth"], metric)
    else:  # a measured quantity: one point per method/depth cell, at the cell's mean of x
        table = summary_table(trials, ["method", "depth"], metric)
        xs = summary_table(trials, ["method", "depth"], x).rename(
            columns={"value": x, "ci95_low": f"{x}_ci95_low", "ci95_high": f"{x}_ci95_high"}
        )
        table = table.merge(xs.drop(columns="n"), on=["method", "depth"], how="left")
    for method, group in table.groupby("method", sort=False):
        group = group.sort_values("depth")
        color = METHOD_COLORS.get(method)
        if group["depth"].isna().all():
            value = group["value"].iloc[0]
            label = f"{method} ({value:.0%})" if binary else f"{method} ({value:.2f})"
            style = "--" if method == "policy (ceiling)" else ":"
            ax.axhline(value, linestyle=style, linewidth=1, color=color, label=label)
            if group["ci95_low"].notna().all():
                ax.axhspan(group["ci95_low"].iloc[0], group["ci95_high"].iloc[0], alpha=0.08, color=color)
            continue
        yerr = np.vstack([group["value"] - group["ci95_low"], group["ci95_high"] - group["value"]])
        xerr = None
        if f"{x}_ci95_low" in group:
            xerr = np.nan_to_num(
                np.vstack([group[x] - group[f"{x}_ci95_low"], group[f"{x}_ci95_high"] - group[x]])
            )
        ax.errorbar(
            group[x],
            group["value"],
            yerr=np.nan_to_num(yerr),
            xerr=xerr,
            fmt="none",
            capsize=2,
            elinewidth=1,
            capthick=1,
            alpha=0.3,
            color=color,
            zorder=1,
        )
        ax.plot(
            group[x],
            group["value"],
            linestyle="-" if x == "depth" else "none",
            marker=METHOD_MARKERS.get(method, "o"),
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=0.6,
            label=method,
            color=color,
            zorder=3,
        )
    if x == "depth":
        ax.set_xlabel(X_LABELS["depth"])
        ax.set_xticks(sorted(table["depth"].dropna().unique()))  # the sampled settings, nothing in between
    else:
        ax.set_xlabel(METRIC_LABELS.get(x, x.replace("_", " ").capitalize()))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        if x in ("user_authority", "user_authority_all_steps", "policy_authority"):
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_ylabel(METRIC_LABELS.get(metric, metric.replace("_", " ").capitalize()))
    if binary:
        ax.set_ylim(-0.02, 1.02)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    if title:
        ax.set_title(title)
    if legend:
        ax.legend()
    return table


def plot_success_over_time(trials: pd.DataFrame, ax, by: str = "method", title: str | None = None):
    """Fraction of trials succeeded by step k, one curve per value of `by`. Returns the table."""
    curve = success_over_time(trials, [by])
    for key, group in curve.groupby(by, sort=False):
        method = next((m for m in sorted(METHODS, key=len, reverse=True) if str(key).startswith(m)), None)
        ax.step(
            group["step"], group["fraction"], where="post", label=str(key), color=METHOD_COLORS.get(method)
        )
    ax.set_xlabel("Control step")
    ax.set_ylabel("Fraction of trials succeeded")
    ax.set_ylim(-0.02, 1.02)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    if title:
        ax.set_title(title)
    ax.legend()
    return curve


def significance_stars(p: float) -> str:
    """`***` p < 0.001, `**` p < 0.01, `*` p < 0.05, `n.s.` otherwise (or with no test)."""
    if np.isnan(p):
        return "n.s."
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def plot_best_vs_best(selected: pd.DataFrame, ax, metric: str = "success", title: str | None = None):
    """Head-to-head on the trials `best_vs_best` selected (each method at its best depth):
    a bar per method with its 95% interval, the depth under it, the value on it, and a
    bracket per pair marked with the paired test's significance (`significance_stars`:
    McNemar for a binary metric, Wilcoxon signed-rank otherwise). Returns (table,
    comparisons), the statistics behind the marks.
    """
    binary = _is_binary(selected[metric])
    table = summary_table(selected, ["method", "depth"], metric)
    comparisons = paired_comparisons(selected, "method", metric=metric)
    x = np.arange(len(table))
    colors = [METHOD_COLORS.get(m) for m in table["method"]]
    err = np.nan_to_num(np.vstack([table["value"] - table["ci95_low"], table["ci95_high"] - table["value"]]))
    ax.bar(x, table["value"], width=0.5, color=colors, yerr=err, capsize=4, ecolor="#444444", linewidth=0)
    for xi, value, n in zip(x, table["value"], table["n"], strict=True):
        if binary:
            text = f"{value:.0%}\n{int(round(value * n))}/{n}"
        else:
            text = f"{value:{'.0f' if abs(value) >= 10 else '.2f'}}\nn={n}"
        ax.text(
            xi, 0.02 * ax.get_ylim()[1] if not binary else 0.02, text, ha="center", va="bottom", color="white"
        )
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}\ndepth {int(d)}" for m, d in zip(table["method"], table["depth"], strict=True)])
    ax.set_ylabel(METRIC_LABELS.get(metric, metric.replace("_", " ").capitalize()))
    if title:
        ax.set_title(title)
    # One bracket per comparison, stacked above the bars.
    pos = {m: i for i, m in enumerate(table["method"])}
    peak = float(np.nanmax(np.where(np.isfinite(table["ci95_high"]), table["ci95_high"], table["value"])))
    scale = 1.0 if binary else max(peak, 1e-9)
    top = peak + 0.05 * scale
    step = 0.09 * scale
    for k, row in enumerate(comparisons.itertuples(index=False)):
        a, b = pos[row.A], pos[row.B]
        y = top + k * step
        ax.plot([a, a, b, b], [y - 0.015 * scale, y, y, y - 0.015 * scale], color="#444444", linewidth=1)
        ax.text((a + b) / 2, y + 0.005 * scale, significance_stars(row.p), ha="center", va="bottom")
    ax.set_ylim(0, top + len(comparisons) * step + 0.04 * scale)
    if binary:
        ax.set_yticks(np.linspace(0, 1, 6))  # the headroom above 100% only holds the brackets
        ax.spines["left"].set_bounds(0, 1)
    else:
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.spines["left"].set_bounds(0, peak)
    return table, comparisons


# ---------------------------------------------------------------- the report of a study with scene outcomes

SCENE_KEYS = ("initial_state_hash", "image_hash")  # two arms' trials of one scene agree on these


def arm_summary(trials: pd.DataFrame, metric: str = "joint") -> dict:
    """One arm's counts: its trials, those that succeeded, those that touched an obstacle, those that met
    `metric` (overall, per task and per obstacle on the way), the scenes in which the trial of every task met
    it (`every_task`; a scene is an initial state with a layout), and the first touches."""
    met = trials[metric].astype(bool)
    # a scene: one initial state as one reset and one layout left it (the fields a record has of these)
    keyed = trials.assign(_met=met)
    if "assignment" in trials:
        keyed["assignment"] = trials["assignment"].map(json.dumps)
    fields = ("demo_draw", "init_state_id", "env_seed", "layout_seed", "assignment")
    key = ["group", *(k for k in fields if k in trials)]
    touches = trials.get("first_contact", [])
    contacts = Counter(f"{c['obstacle']}/{c['with']}" for c in touches if isinstance(c, dict))
    on_the_way = trials["on_the_way"] if "on_the_way" in trials else pd.Series(None, index=trials.index)
    return {
        "trials": len(trials),
        "success": int(trials["success"].sum()),
        "violation": int(trials["violation"].astype(bool).sum()) if "violation" in trials else 0,
        metric: int(met.sum()),
        "by_task": {int(task): int(rows.sum()) for task, rows in met.groupby(trials["task_id"])},
        "by_obstacle": {str(name): int(rows.sum()) for name, rows in met.groupby(on_the_way)},
        "every_task": int(keyed.groupby(key, dropna=False)["_met"].all().sum()),
        "first_contacts": dict(contacts),
    } | (
        {"per_draw": {int(k): int(rows.sum()) for k, rows in met.groupby(trials["demo_draw"])}}
        if "demo_draw" in trials
        else {}
    )


def _over_draws(frame: pd.DataFrame, metric: str) -> tuple[pd.DataFrame, list[int] | None]:
    """An arm's trials keyed by (group, pair_id) and its draws (None for an arm run once). A drawn arm's trial is
    the mean of `metric` over its draws, with the first draw's other fields; each draw must hold the same trials
    of the same scenes."""
    if "demo_draw" not in frame:
        return frame.set_index(["group", "pair_id"]), None
    draws = sorted(int(k) for k in frame["demo_draw"].unique())
    held = [frame.loc[frame["demo_draw"] == k, ["group", "pair_id"]] for k in draws]
    trial_sets = {tuple(sorted(map(tuple, h.to_numpy()))) for h in held}
    if any(h.duplicated().any() for h in held) or len(trial_sets) > 1:
        raise ValueError("an arm's draws do not hold the same trials")
    grouped = frame.sort_values("demo_draw", kind="stable").groupby(["group", "pair_id"], sort=False)
    for key in SCENE_KEYS:
        if key in frame and (grouped[key].nunique(dropna=False) > 1).any():
            raise ValueError(f"an arm's draws did not share their scenes ({key} differs)")
    trials = grouped.first()
    trials[metric] = grouped[metric].apply(lambda v: v.astype(float).mean())
    return trials, draws


def paired_difference(
    first: pd.DataFrame,
    second: pd.DataFrame,
    metric: str = "joint",
    cluster: str = "init_state_id",
    draws: int = 50000,
    seed: int = 0,
) -> dict:
    """`first` minus `second` on `metric` over the same trials: the trials one arm meets and the other does
    not, the difference in points, and its 95% interval from resampling the initial states (the trials of one
    initial state are not independent). Raises `ValueError` unless both hold the same trials of the same
    scenes. An arm run over several draws (a `demo_draw` column) enters with each trial's mean over its draws,
    `gained` and `lost` then counting the signs of the mean difference; two such arms must hold the same draws."""
    (a, draws_a), (b, draws_b) = (_over_draws(frame, metric) for frame in (first, second))
    if draws_a is not None and draws_b is not None and draws_a != draws_b:
        raise ValueError(f"the two arms hold different draws ({draws_a} and {draws_b})")
    if not a.index.is_unique or sorted(a.index) != sorted(b.index):
        raise ValueError("the two arms' records are not of the same trials")
    b = b.loc[a.index]
    for key in SCENE_KEYS:
        if key in a and (a[key] != b[key]).any():
            raise ValueError(f"the two arms' trials did not share their scenes ({key} differs)")
    diff = a[metric].astype(float).to_numpy() - b[metric].astype(float).to_numpy()
    clusters = a[cluster].to_numpy()
    by_cluster = np.array([diff[clusters == c].mean() for c in pd.unique(clusters)])  # in the trials' order
    picks = np.random.default_rng(seed).integers(len(by_cluster), size=(draws, len(by_cluster)))
    return {
        "gained": int((diff > 0).sum()),
        "lost": int((diff < 0).sum()),
        "difference_pp": float(100 * diff.mean()),
        "ci95_pp": np.percentile(100 * by_cluster[picks].mean(axis=1), [2.5, 97.5]).tolist(),
    }


def build_report(
    run_dirs: list[Path], metric: str = "joint", comparisons=(), demo_draws: bool = False
) -> dict:
    """The report of the runs in `run_dirs`: each arm's summary (an arm is a run's recorded `arm`, else its
    folder's name; several run folders of one arm are pooled) and, per `(first, second)` of `comparisons` run
    for both, their paired difference. Trials pair within a parent folder: run folders side by side met the
    same scenes. With `demo_draws`, an arm named `<arm>_s<k>` is draw k of `<arm>` (its task module or expert
    trained on the k-th draw of demonstrations): the draws are pooled under `<arm>`, counted per draw
    (`per_draw`) and paired as each trial's mean over them."""
    frames: dict[str, list[pd.DataFrame]] = {}
    readouts = set()
    for run_dir in sorted(Path(d) for d in run_dirs):
        trials, config = load_run(run_dir)
        trials["group"] = str(run_dir.parent)
        arm = str(config.get("arm") or run_dir.name)
        drawn = re.fullmatch(r"(.+)_s(\d+)", arm) if demo_draws else None
        if drawn:
            arm = drawn.group(1)
            trials["demo_draw"] = int(drawn.group(2))
        frames.setdefault(arm, []).append(trials)
        corruption = config.get("corruption")
        label = "no corruption" if corruption is None else json.dumps(corruption, sort_keys=True)
        readouts.add(f"{label}, noise {float(config.get('translation_noise') or 0):g}")
    arms = {arm: pd.concat(parts, ignore_index=True) for arm, parts in frames.items()}
    for arm, trials in arms.items():
        if "demo_draw" in trials and trials["demo_draw"].isna().any():
            raise ValueError(f"arm {arm} pools runs over draws (<arm>_s<k>) with a run of no draw")
    return {
        "runs": [str(d) for d in sorted(Path(d) for d in run_dirs)],
        "metric": metric,
        "readout": sorted(readouts),
        "arms": {arm: arm_summary(trials, metric) for arm, trials in arms.items()},
        "paired": {
            f"{first} - {second}": paired_difference(arms[first], arms[second], metric)
            for first, second in comparisons
            if first in arms and second in arms
        },
    }


def report_markdown(report: dict) -> str:
    metric = report["metric"]
    tasks = sorted({task for arm in report["arms"].values() for task in arm["by_task"]})
    obstacles = sorted({name for arm in report["arms"].values() for name in arm["by_obstacle"]})
    columns = [*(f"Task {t}" for t in tasks), *(f"Past {name}" for name in obstacles)]
    lines = [
        f"# {metric}: {len(report['runs'])} runs",
        "",
        f"Readout: {'; '.join(report['readout'])}.",
        "",
        f"| Arm | Trials | Success | Touched | {metric} | {' | '.join(columns)} | Every task of a scene |",
        "|---|---:|---:|---:|---:|" + "---:|" * (len(columns) + 1),
    ]
    for arm, m in report["arms"].items():
        cells = [m["by_task"].get(t, 0) for t in tasks] + [
            m["by_obstacle"].get(name, 0) for name in obstacles
        ]
        lines.append(
            f"| {arm} | {m['trials']} | {m['success']} | {m['violation']} | {m[metric]} | "
            f"{' | '.join(str(c) for c in cells)} | {m['every_task']} |"
        )
    if report["paired"]:
        lines += [
            "",
            "| First minus second | Gained | Lost | Difference (points) | 95% interval |",
            "|---|---:|---:|---:|---:|",
        ]
        for names, m in report["paired"].items():
            first, second = names.split(" - ")
            low, high = m["ci95_pp"]
            lines.append(
                f"| {first} minus {second} | {m['gained']} | {m['lost']} | {m['difference_pp']:+.1f} | "
                f"[{low:+.1f}, {high:+.1f}] |"
            )
    contacts = {arm: m["first_contacts"] for arm, m in report["arms"].items() if m["first_contacts"]}
    if contacts:
        lines += ["", "First touches (obstacle/what touched it): "]
        lines += [
            f"- {arm}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())) for arm, c in contacts.items()
        ]
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Reports from runs written by experiment.py.")
    commands = parser.add_subparsers(dest="command", required=True)
    report = commands.add_parser(
        "report", help="count the arms of a study whose trials carry a scene's outcome"
    )
    report.add_argument("runs", nargs="+", type=Path, help="run folders, or folders of run folders")
    report.add_argument(
        "--metric", default="joint", help="the trial record's column to count (default: joint)"
    )
    report.add_argument(
        "--compare", nargs="*", default=[], metavar="A:B", help="arm pairs to compare on their shared trials"
    )
    report.add_argument("--out", type=Path, default=None, help="write <out>.json and <out>.md")
    report.add_argument(
        "--demo-draws",
        action="store_true",
        help="an arm named <arm>_s<k> is draw k of <arm>: pool the draws, pair each trial's mean over them",
    )
    args = parser.parse_args(argv)
    run_dirs = [run for d in args.runs for run in ([d] if (d / "trials.jsonl").exists() else find_runs(d))]
    if not run_dirs:
        raise SystemExit(f"no run with trials under {', '.join(map(str, args.runs))}")
    comparisons = [tuple(pair.split(":", 1)) for pair in args.compare]
    summary = build_report(run_dirs, args.metric, comparisons, demo_draws=args.demo_draws)
    text = report_markdown(summary)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
        args.out.with_suffix(".md").write_text(text)
        print(f"wrote {args.out.with_suffix('.json')} and {args.out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
