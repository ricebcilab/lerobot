"""The composition study's reports (CPU only), one subcommand per stage of composition_study.sh. Each prints
markdown and ends with one `KEY=value` line (or `STOP`) the launcher reads.

  composition_report.py gate1                          per readout, each tuning run's placed / touched / joint
                                                       counts; DEPTHS=<the depths kept> or STOP
  composition_report.py demos FOLDER [--floor N]       the demonstration runs' trials and kept demonstrations per
                                                       destination; exits 1 below N kept for one (default 24)
  composition_report.py gate2 --depths D...            rotation's MARS cells per beta, the demonstrations' floor
                                                       and the 70% bar; BETA=<beta> or STOP
  composition_report.py picks USER --depths D... --beta B
                                                       the user's tuning runs; KEY=value words for the test
  composition_report.py gate3 --depths D... --beta B   the test report per user (draws paired) and the bars

A tuning run counts once it holds all of its trials (TUNE_TRIALS); a run stopped short is not counted, and two
complete runs of one name are an error. ROOT is --root, else the environment's (the launcher exports it), else the
study's results folder.
"""

import argparse
import math
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
import analyze  # noqa: E402

DEFAULT_ROOT = "examples/pi05/mars/results/libero_sim/composition"
TUNE_TRIALS = 40
TEST_TRIALS = 64
PLACED_SHARE = 0.6  # gate 1: a user places the bowl, touch or not, in this share of the tuning trials
JOINT_SHARE = 0.7  # gate 2: MARS with the training user places it without a touch in this share
DEMO_FLOOR = 24  # gate 2: kept demonstrations per destination before any training
LEAD_POINTS = 15  # gate 3: MARS's lead over the best baseline, in points
USERS = ("rotation", "lowdof", "lag")
DESTINATIONS = (1, 8)  # the stove and the plate (task ids)
BASELINES = ("fc", "frs", "ft_fc", "ft_frs")
TEST_COMPARISONS = (*BASELINES, "mars_u", "mars_t", "mars_ref", "ft_mars_u")  # MARS minus each
DRAWS = (0, 1, 2)  # gate 3's draws of demonstrations (an arm's <arm>_s<k> runs)
NOISE = "noise 0.063"
TIMESTAMP = re.compile(r"\d{8}_\d{6}_")


def tuning_counts(folder: Path, trials: int = TUNE_TRIALS) -> dict[str, dict[str, int]]:
    """Each complete run under `folder` by name: its trials and how many placed the bowl, touched an obstacle, and
    placed it without a touch (`joint`). Raises `ValueError` for two complete runs of one name."""
    counts: dict[str, dict[str, int]] = {}
    for run_dir in complete_runs(folder, trials):
        df, config = analyze.load_run(run_dir)
        name = config.get("arm") or TIMESTAMP.sub("", run_dir.name, count=1)
        if name in counts:
            raise ValueError(f"{folder}: run {name} is complete twice; move one aside before counting")
        touched = df["violation"].astype(bool).sum() if "violation" in df else 0
        counts[name] = {
            "trials": len(df),
            "placed": int(df["success"].sum()),
            "touched": int(touched),
            "joint": int(df["joint"].astype(bool).sum()),
        }
    return counts


def gate1(counts: dict[str, dict[str, dict[str, int]]], trials: int = TUNE_TRIALS) -> dict:
    """Gate 1 over the users' `mars_u_d<D>_p<P>` runs: a depth is kept when at least two users place the bowl in
    PLACED_SHARE of the trials at some prefix; with none kept the study stops."""
    need = math.ceil(PLACED_SHARE * trials)
    best: dict[str, dict[int, int]] = {}
    for user, runs in counts.items():
        for name, row in runs.items():
            match = re.fullmatch(r"mars_u_d(\d+)_p(\d+)", name)
            if match:
                depth = int(match.group(1))
                best.setdefault(user, {})[depth] = max(best.get(user, {}).get(depth, 0), row["placed"])
    depths = sorted({depth for cells in best.values() for depth in cells})
    kept = [d for d in depths if sum(cells.get(d, 0) >= need for cells in best.values()) >= 2]
    return {"kept_depths": kept, "stop": not kept, "best_placed": best}


def demo_counts(folder: Path) -> dict[int, dict[str, int]]:
    """Per destination, the demonstration runs' trials under `folder` and those kept (`joint`: placed without a
    touch, the rule of experiment.py --record-demos)."""
    counts: dict[int, dict[str, int]] = {}
    for run_dir in analyze.find_runs(folder) if Path(folder).is_dir() else []:
        df, _ = analyze.load_run(run_dir)
        for task, rows in df.groupby("task_id"):
            row = counts.setdefault(int(task), {"trials": 0, "kept": 0})
            row["trials"] += len(rows)
            row["kept"] += int(rows["joint"].astype(bool).sum()) if "joint" in rows else 0
    return dict(sorted(counts.items()))


def _best(counts: dict[str, dict[str, int]], pattern: str, depths: list[int] | None = None):
    """The run matching `pattern` with the most `joint`, and its numbers. With `depths` (a MARS family: depth and
    prefix) only those depths count and a tie goes to the shallower depth, then the shorter prefix; otherwise (a
    baseline's one knob) to the larger value."""
    cells = []
    for name, row in counts.items():
        match = re.fullmatch(pattern, name)
        if match is None:
            continue
        numbers = tuple(int(g) for g in match.groups())
        if depths is not None and numbers[0] not in depths:
            continue
        order = tuple(-n for n in numbers) if depths is not None else numbers
        cells.append(((row["joint"], *order), name, numbers))
    return max(cells)[1:] if cells else None


def picks(counts: dict[str, dict[str, int]], depths: list[int], beta: str | None) -> dict[str, int]:
    """A user's tuned settings for the test, picked on `joint` by the user study's rules (user_study_pick.py):
    a baseline's knob the larger value on a tie, a MARS arm the shallower depth and then the shorter prefix. Only
    the kept `depths` count, and for `mars` only the runs of `beta`; a key with no run is left out."""
    knobs = {"FC_TAU": r"fc_tau(\d+)", "FRS_PREFIX": r"frs_p(\d+)", "FT_FC_TAU": r"ft_fc_tau(\d+)"}
    knobs["FT_FRS_PREFIX"] = r"ft_frs_p(\d+)"
    family = {"MARS_U": r"mars_u_d(\d+)_p(\d+)", "MARS_REF": r"mars_ref_d(\d+)_p(\d+)"}
    family["FT_MARS_U"] = r"ft_mars_u_d(\d+)_p(\d+)"
    if beta is not None:
        family = {"MARS": rf"mars_d(\d+)_p(\d+)_b{re.escape(beta)}", **family}
    out: dict[str, int] = {}
    for key, pattern in knobs.items():
        best = _best(counts, pattern)
        if best is not None:
            out[key] = best[1][0]
    for key, pattern in family.items():
        best = _best(counts, pattern, depths)
        if best is not None:
            out[f"{key}_DEPTH"], out[f"{key}_PREFIX"] = best[1]
    return {key: out[key] for key in sorted(out, key=_PICK_ORDER.index)}


_PICK_ORDER = [
    "FC_TAU",
    "FRS_PREFIX",
    "FT_FC_TAU",
    "FT_FRS_PREFIX",
    *(f"{arm}_{knob}" for arm in ("MARS", "MARS_U", "MARS_REF", "FT_MARS_U") for knob in ("DEPTH", "PREFIX")),
]


def gate2(counts: dict[str, dict[str, int]], kept: dict[int, int], trials: int = TUNE_TRIALS) -> dict:
    """Gate 2 over rotation's tuning runs (`counts`) and the kept demonstrations per destination (`kept`): the
    floor of DEMO_FLOOR per destination, the best `mars` cell per beta, and the bar (JOINT_SHARE of the trials
    without a touch at some depth, prefix and beta; `mars_ref` carries no bar). The beta kept is the one with the
    higher best cell, 0.03 (the cursor's) on a tie."""
    best: dict[str, tuple[str, int]] = {}
    for name, row in counts.items():
        match = re.fullmatch(r"mars_d\d+_p\d+_b(.+)", name)
        if match and row["joint"] > best.get(match.group(1), ("", -1))[1]:
            best[match.group(1)] = (name, row["joint"])
    top = max((joint for _, joint in best.values()), default=None)
    leaders = sorted(b for b, (_, joint) in best.items() if joint == top)
    return {
        "floor_met": all(kept.get(d, 0) >= DEMO_FLOOR for d in DESTINATIONS),
        "best": best,
        "bar_met": top is not None and top >= math.ceil(JOINT_SHARE * trials),
        "beta": None if not leaders else "0.03" if "0.03" in leaders else leaders[0],
    }


def gate3(reports: dict[str, dict]) -> dict:
    """Gate 3 over one test report per user (analyze.build_report, draws paired): MARS's lead over the best of the
    four baselines (LEAD_POINTS or more, its interval above 0; on a tie of rates the baseline MARS leads by
    less), its lead over `mars_u` and `mars_t` (interval above 0), and composition: the three hold for lowdof and
    lag, which the task module never met."""
    out: dict = {}
    for user, report in reports.items():
        arms, paired = report["arms"], report["paired"]
        lead = {b: paired.get(f"mars - {b}", {}).get("difference_pp", -math.inf) for b in BASELINES}
        above = {b: _interval_above_zero(paired, b) for b in (*BASELINES, "mars_u", "mars_t")}
        present = [b for b in BASELINES if b in arms]
        best = max(present, key=lambda b: (arms[b]["joint"] / arms[b]["trials"], -lead[b]), default=None)
        out[user] = {
            "best_baseline": best,
            "lead_pp": None if best is None else lead[best],
            "lead_bar": best is not None and lead[best] >= LEAD_POINTS and above[best],
            "over_mars_u": above["mars_u"],
            "over_mars_t": above["mars_t"],
        }
    bars = ("lead_bar", "over_mars_u", "over_mars_t")
    out["composition"] = all(user in out and all(out[user][b] for b in bars) for user in ("lowdof", "lag"))
    return out


def _interval_above_zero(paired: dict, other: str) -> bool:
    pair = paired.get(f"mars - {other}")
    return pair is not None and pair["ci95_pp"][0] > 0


def complete_runs(folder: Path, trials: int) -> list[Path]:
    """The run folders under `folder` holding at least `trials` trials (none if the folder is missing)."""
    if not Path(folder).is_dir():
        return []
    return [run for run in analyze.find_runs(folder) if len(analyze.load_run(run)[0]) >= trials]


def user_report(folder: Path, trials: int = TEST_TRIALS) -> tuple[dict | None, list[str]]:
    """One user's test report (analyze.build_report, draws paired) over the complete runs under `folder`, and what
    keeps it from standing as gate 3's: a drawn arm short of DRAWS, or a comparison refused (its message). A refused
    comparison is left out of the report; an arm short of a draw stays in, counted over the draws it holds."""
    runs = complete_runs(folder, trials)
    if not runs:
        return None, ["no complete test run"]
    try:
        report = analyze.build_report(runs, "joint", demo_draws=True)
    except ValueError as exc:
        return None, [str(exc)]
    problems = [
        f"{arm} holds draws {sorted(row['per_draw'])} of {', '.join(map(str, DRAWS))}"
        for arm, row in report["arms"].items()
        if "per_draw" in row and sorted(row["per_draw"]) != list(DRAWS)
    ]
    for other in TEST_COMPARISONS:
        if other not in report["arms"] or "mars" not in report["arms"]:
            continue
        try:
            paired = analyze.build_report(runs, "joint", [("mars", other)], demo_draws=True)["paired"]
        except ValueError as exc:
            problems.append(f"mars - {other}: {exc}")
            continue
        report["paired"].update(paired)
    return report, problems


def table(counts: dict[str, dict[str, int]]) -> str:
    """A markdown table of the runs: placed, touched and joint, each of the run's trials."""
    lines = ["| Run | Placed | Touched | Joint |", "|---|---|---|---|"]
    for name, row in sorted(counts.items()):
        n = row["trials"]
        lines.append(f"| {name} | {row['placed']}/{n} | {row['touched']}/{n} | {row['joint']}/{n} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, default=None)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("gate1", help="the user half on this scene: the depths kept, or STOP")
    demos = stages.add_parser("demos", help="the demonstrations kept per destination; exit 1 below the floor")
    demos.add_argument("folder", type=Path, help="a folder of demonstration runs")
    demos.add_argument("--floor", type=int, default=DEMO_FLOOR)
    gate = stages.add_parser("gate2", help="the task half: the beta kept, or STOP")
    gate.add_argument("--depths", type=int, nargs="+", required=True)
    pick = stages.add_parser("picks", help="a user's tuned settings for the test")
    pick.add_argument("user", choices=USERS)
    cross = stages.add_parser("gate3", help="the cross: the test report per user and the bars")
    for stage in (pick, cross):
        stage.add_argument("--depths", type=int, nargs="+", required=True)
        stage.add_argument("--beta", required=True)
    args = parser.parse_args(argv)
    root = REPO / (args.root or Path(os.environ.get("ROOT", DEFAULT_ROOT)))

    if args.stage == "gate1":
        counts = {user: tuning_counts(root / user / "tune") for user in USERS}
        print("# Gate 1: the user half on this scene (no task module)\n")
        for user in USERS:
            print(f"## {user}, {NOISE}: MARS-U\n\n{table(counts[user])}\n")
        print(f"## no corruption, {NOISE}: FRS\n\n{table(tuning_counts(root / 'uncorrupted' / 'tune'))}\n")
        gate = gate1(counts)
        need = math.ceil(PLACED_SHARE * TUNE_TRIALS)
        print(f"Best placed per depth (at least {need} of {TUNE_TRIALS} for two users keeps a depth):\n")
        for user, cells in gate["best_placed"].items():
            print(f"- {user}: " + ", ".join(f"d{d} {k}" for d, k in sorted(cells.items())))
        print()
        print("STOP" if gate["stop"] else "DEPTHS=" + " ".join(str(d) for d in gate["kept_depths"]))
    elif args.stage == "demos":
        counts = demo_counts(REPO / args.folder)
        print(f"# Demonstrations in {args.folder}\n\n| Destination | Trials | Kept |\n|---|---|---|")
        for task, row in counts.items():
            print(f"| task {task} | {row['trials']} | {row['kept']} |")
        short = [d for d in DESTINATIONS if counts.get(d, {}).get("kept", 0) < args.floor]
        verdict = f"below it: task {short}" if short else "met"
        print(f"\nFloor: {args.floor} kept per destination; {verdict}")
        if short:
            raise SystemExit(1)
    elif args.stage == "gate2":
        counts = tuning_counts(root / "rotation" / "tune")
        # gate 2's runs at the kept depths (gate 1's mars_u runs share the folder)
        counts = {n: r for n, r in counts.items() if _depth(n) in args.depths and not n.startswith("mars_u")}
        kept = {task: row["kept"] for task, row in demo_counts(root / "demo_runs").items()}
        print("# Gate 2: the task half\n")
        print(f"## rotation, {NOISE}: MARS, its task module trained with this user\n\n{table(counts)}\n")
        uncorrupted = tuning_counts(root / "uncorrupted" / "tune")
        uncorrupted = {name: row for name, row in uncorrupted.items() if name.startswith("mars")}
        print(f"## no corruption, {NOISE}: MARS, no bar\n\n{table(uncorrupted)}\n")
        result = gate2(counts, kept)
        need = math.ceil(JOINT_SHARE * TUNE_TRIALS)
        print(f"Demonstrations kept per destination: {kept} (floor {DEMO_FLOOR}: {result['floor_met']})")
        for beta, (run, joint) in sorted(result["best"].items()):
            print(f"Best MARS cell at beta {beta}: {run}, joint {joint}/{TUNE_TRIALS}")
        print(f"Bar (joint {need}/{TUNE_TRIALS} for some MARS cell with rotation): {result['bar_met']}\n")
        ok = result["floor_met"] and result["bar_met"]
        print(f"BETA={result['beta']}" if ok else "STOP")
    elif args.stage == "picks":
        counts = tuning_counts(root / args.user / "tune")
        print(f"## {args.user}, {NOISE}: tuning runs\n\n{table(counts)}\n")
        print(" ".join(f"{key}={value}" for key, value in picks(counts, args.depths, args.beta).items()))
    elif args.stage == "gate3":
        reports, short = {}, False
        print(f"# Gate 3: the cross (depths {args.depths}, beta {args.beta})\n")
        for user in USERS:
            report, problems = user_report(root / user / "test")
            short = short or bool(problems)
            if report is not None:
                reports[user] = report
                print(f"## {user}\n\n{analyze.report_markdown(report)}")
            for problem in problems:
                print(f"**{user}, not as gate 3 states it**: {problem}\n")
        result = gate3(reports)
        for user in reports:
            row = result[user]
            lead = (
                "no baseline ran"
                if row["lead_pp"] is None
                else f"MARS leads it by {row['lead_pp']:+.1f} points"
            )
            print(
                f"- {user}: best baseline {row['best_baseline']}, {lead} (bar {LEAD_POINTS} with the interval "
                f"above 0: {row['lead_bar']}); over MARS-U {row['over_mars_u']}, over MARS-T {row['over_mars_t']}"
            )
        print(f"\nComposition without co-training (lowdof and lag): {result['composition']}")
        verdict = "incomplete" if short else "held" if result["composition"] else "not_held"
        print(f"COMPOSITION={verdict}")


def _depth(name: str) -> int | None:
    match = re.match(r"mars(?:_ref|_u)?_d(\d+)_", name)
    return int(match.group(1)) if match else None


if __name__ == "__main__":
    main()
