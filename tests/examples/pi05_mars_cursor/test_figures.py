"""The statistics of the paper figures' builder (paper/figures/build_figures.py)."""


import numpy as np
import pytest

from paper.figures import build_figures as bf


def _trial(arm, outcome, task="T1", duration=1.0):
    return dict(arm=arm, outcome=outcome, task=task, duration_s=duration)


def _seed_runs(per_seed, cell="U1xT2"):
    """A grid's data (grid_data's shape) for one cell from each seed's {method: trial outcomes}."""
    runs = [{"test": {f"{cell}|1.0": {"metrics": {m: {"success": float(np.mean([o == "hit" for o in v]))} for m, v in seed.items()},
                                      "trials": {"outcome": seed}}}} for seed in per_seed]
    return dict(runs=runs, users=[cell.split("x")[0]], tasks=["T1", cell.split("x")[1]], methods=list(per_seed[0]), leads={},
                test_n=len(next(iter(per_seed[0].values()))), cell=lambda u, t, k=0: runs[k]["test"][f"{u}x{t}|1.0"])


def test_the_statistics_count_sessions_and_pair_trials_within_a_seed():
    sessions = {("cursor_study", "p2", "study_short_U1", 1): [_trial("teleop", "hit"), _trial("teleop", "timeout"), _trial("mars", "hit")],
                ("cursor_study", "p2", "study_short_U2", 1): [_trial("teleop", "hit"), _trial("mars", "wrong_target")],
                ("cursor_study", "p2", "study_T2_U1", 1): [_trial("teleop", "hit", "T2")]}
    rates = bf.group_rates(sessions, ("T1",))   # one entry per session, a participant's profiles apart
    assert rates == {("cursor_study", "p2", "study_short_U1", 1): {"teleop": 50.0, "mars": 100.0},
                     ("cursor_study", "p2", "study_short_U2", 1): {"teleop": 100.0, "mars": 0.0}}
    assert bf.group_rates(sessions, ("T2",)) == {("cursor_study", "p2", "study_T2_U1", 1): {"teleop": 100.0}}
    m, lo, hi = bf.t_ci([0.75, 0.5])
    assert m == 0.625 and lo < m < hi
    assert bf.wilson(48, 60)[0] == pytest.approx(80) and bf.wilson(48, 60)[1] < 80 < bf.wilson(48, 60)[2] < 100
    D = _seed_runs([{"mars": ["hit"] * 6 + ["timeout"] * 4, "teleop": ["hit"] * 3 + ["collision"] * 7},
                    {"mars": ["hit"] * 8 + ["collision"] * 2, "teleop": ["hit"] * 4 + ["timeout"] * 6}])
    assert bf.seed_values(D, "U1", "T2", "mars") == pytest.approx([60, 80]) and bf.seed_mean(D, "U1", "T2", "teleop") == pytest.approx(35)
    mean, lo, hi = bf.lead_ci(D, "U1", "T2", "mars", "teleop", n_boot=400)
    assert mean == pytest.approx(35) and lo <= mean <= hi
    assert bf.lead_ci(D, "U1", "T2", "mars", "mars", n_boot=100) == [0, 0, 0]
