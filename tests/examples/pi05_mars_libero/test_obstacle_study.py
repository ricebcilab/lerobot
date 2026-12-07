"""The obstacle study (obstacle_scene, obstacle_demos, obstacle_study): its parts, without a simulator or a
policy. The rollout, the trainers and the session's fine-tuned executor were checked against the scripts they
replace on the real policy (the same actions, step for step, and the same weights after a few updates)."""

import json
from dataclasses import asdict
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
import obstacle_demos
import obstacle_study
import pytest
import torch
from config import CONFIG_DIR, load_experiment_settings
from obstacle_scene import HOLDER, MILL, ObstacleScene, obstacle_xml, route_obstacle
from session import Session


def test_the_scene_gains_two_solid_obstacles_and_a_contact_counts_from_either_side():
    root = ElementTree.fromstring(obstacle_xml("<mujoco><worldbody/></mujoco>"))
    for body in (HOLDER, MILL):
        geoms = root.findall(f"worldbody/body[@name='{body}']/geom")
        assert geoms and all(g.get("contype") == "1" and g.get("conaffinity") == "1" for g in geoms)
    # the holder on the stove's route (goal 1): it is in the way of the stove, the mill in the way of the plate
    assert (route_obstacle(1, 1), route_obstacle(8, 1)) == ("utensil_holder", "pepper_mill")

    scene = ObstacleScene.__new__(ObstacleScene)
    scene.obstacle_geoms = {4: "utensil_holder", 7: "pepper_mill"}
    contacts = [
        SimpleNamespace(geom1=a, geom2=b, dist=d)
        for a, b, d in [(4, 11, 0.0), (12, 7, -0.001), (4, 12, 0.01), (11, 12, -0.001)]
    ]  # touching, penetrating from the other side, apart, and two geoms that are no obstacle
    scene.domain = SimpleNamespace(sim=SimpleNamespace(data=SimpleNamespace(contact=contacts, ncon=4)))
    assert list(scene.obstacle_contacts()) == [(4, 11), (7, 12)]


def test_the_evaluation_is_the_recorded_64_trials_in_pairs_that_share_a_scene():
    cases = obstacle_study.cases(50)
    assert len(cases) == 64 and len({c.key for c in cases}) == 64
    # the first and last trial of the runs the paper reports (replicate_shared_control.py before the refactor)
    first, last = cases[0], cases[-1]
    assert (first.key, first.holder_route, first.layout_seed) == ("0-1-1", 1, 1056748585)
    assert asdict(first.spec) == {
        "suite": "libero_goal",
        "task_id": 1,
        "init_state_id": 32,
        "env_seed": 3617613824,
        "policy_seed": 2923884472,
        "operator_seed": 3294102845,
        "input_noise_seed": 3546970015,
    }
    assert (last.key, last.holder_route, last.layout_seed) == ("15-2-8", 1, 1526217765)
    assert (last.spec.init_state_id, last.spec.policy_seed) == (24, 2527158355)
    for stove, plate in zip(cases[::2], cases[1::2], strict=True):  # one scene, both destinations
        assert (stove.spec.task_id, plate.spec.task_id) == (1, 8)
        assert asdict(stove.spec) | {"task_id": 8} == asdict(plate.spec)
        assert (stove.layout_seed, stove.holder_route) == (plate.layout_seed, plate.holder_route)
    for one, two in zip(
        cases[::4], cases[2::4], strict=True
    ):  # the obstacles swap routes between the layouts
        assert one.spec.init_state_id == two.spec.init_state_id and {one.holder_route, two.holder_route} == {
            1,
            8,
        }


def _demos(tmp_path, steps=(12, 25, 12, 12, 30)):
    rows = []
    for i, n in enumerate(steps):
        replans = -(-n // 10)
        np.savez(
            tmp_path / f"d{i}.npz",
            action=np.arange(n * 7, dtype=np.float32).reshape(n, 7),
            state=np.full((replans, 8), i, np.float32),
            stride=10,
            **{f"frame_{k}": np.full((2, 4, 4, 3), k, np.uint8) for k in range(replans)},
        )
        rows.append(
            {"trial": f"d{i}", "goal": (1, 8)[i % 2], "rescue": i >= 2, "prompt": f"p{i}", "accepted": True}
        )
    rows.append({"trial": "refused", "goal": 1, "rescue": True, "prompt": "p", "accepted": False})
    (tmp_path / "dataset.json").write_text(json.dumps(rows))
    return obstacle_demos.read_rows(tmp_path / "dataset.json")


def test_a_demonstration_window_repeats_and_masks_the_steps_past_the_trials_end(tmp_path):
    rows = _demos(tmp_path)
    assert [row["trial"] for row in rows] == ["d0", "d1", "d2", "d3", "d4"]  # the refused one is left out
    demos = obstacle_demos.Demonstrations(tmp_path, rows, horizon=6)
    batch, mask = demos.window("d0", 1)  # the replan at step 10 of a 12-step trial
    assert batch["action"].shape == (1, 6, 7) and mask.tolist() == [[True, True, False, False, False, False]]
    assert demos.valid_steps("d0", 1) == 2 and demos.valid_steps("d1", 0) == 6
    torch.testing.assert_close(batch["action"][0, :, 0], torch.tensor([70.0, 77, 77, 77, 77, 77]))
    assert batch["observation.images.image"].shape == (1, 3, 4, 4) and batch["task"] == ["p0"]
    assert batch["observation.images.image2"].max().item() == pytest.approx(
        1 / 255
    )  # replan 1's views, in [0, 1]


def test_an_update_takes_one_example_per_group_and_a_budget_a_quarter_from_each(tmp_path):
    rows = _demos(tmp_path, steps=[12] * 12)
    for i, row in enumerate(rows):  # three demonstrations in each (goal, rescue) group
        row.update(goal=(1, 8)[i % 2], rescue=i % 4 >= 2)
    demos = obstacle_demos.Demonstrations(tmp_path, rows, horizon=6)
    schedule = demos.balanced_schedule(5, seed=0)
    assert schedule == demos.balanced_schedule(5, seed=0) != demos.balanced_schedule(5, seed=1)
    groups = {row["trial"]: (row["goal"], row["rescue"]) for row in rows}
    for update in schedule:
        assert [groups[trial] for trial, _ in update] == [(1, False), (1, True), (8, False), (8, True)]
        assert all(replan in (0, 1) for _, replan in update)
    subset = obstacle_demos.draw_subset(rows, 8, seed=0)
    assert sorted(groups[row["trial"]] for row in subset) == sorted(
        [(1, False), (1, True), (8, False), (8, True)] * 2
    )
    assert (
        subset == obstacle_demos.draw_subset(rows, 8, seed=0) != obstacle_demos.draw_subset(rows, 8, seed=1)
    )
    with pytest.raises(ValueError, match="multiple"):
        obstacle_demos.draw_subset(rows, 6, seed=0)
    with pytest.raises(ValueError, match="per group"):
        obstacle_demos.draw_subset(rows, 16, seed=0)


@pytest.mark.parametrize("user", obstacle_study.USERS)
def test_every_arm_is_the_users_study_file_plus_its_settings(user):
    base = load_experiment_settings(CONFIG_DIR / obstacle_study.study_file(user), {})
    assert base.task_ids == [1, 8] and "somewhere" in base.prompt
    assert base.session.policy_revision and (base.session.control.corruption is None) == (user == "clean")
    assert base.session.control.translation_noise == (0.0 if user == "clean" else 0.2)
    for name, arm in obstacle_study.arms("n32_s0", user).items():
        session = load_experiment_settings(
            CONFIG_DIR / obstacle_study.study_file(user), {}, list(arm.sets)
        ).session
        control = session.control
        assert (control.n_reversal_steps, control.pinned_steps) == (4, 10)
        fine_tuned, fc = name.startswith("ft_"), name == "ft_fc"
        assert (session.action_expert is not None) == fine_tuned
        assert control.mode == ("shared_flow_control" if fc else "shared_flow_reversal_steering")
        assert (control.reversal_adapter_task_path is not None) == (name in ("mars_t", "mars", "mars_t_told"))
        assert (control.reversal_adapter_user_path is not None) == (name in ("mars_u", "mars"))
        if fc:
            assert (control.ic_gain, control.tau, control.zeroed_dims) == (3.0, 10, ["rotation"])
    assert session.action_expert.endswith("policies/libero_obstacles/n32_s0/expert.pt")


class _FakeSession:
    """What run_trial asks of a session, recording what reached the steering policy."""

    def __init__(self):
        self.batches, self.refreshes = [], []
        self.settings = SimpleNamespace(n_action_steps=2)
        self.policy = torch.nn.Linear(1, 1)
        self.autocast_ctx = torch.inference_mode()
        self.chain = SimpleNamespace(reset=lambda: None, advance=lambda step: None, readout=SimpleNamespace())
        self.operator = SimpleNamespace(reset=lambda: None, observe=lambda action: None)
        self.env_postprocessor = self.postprocessor = lambda value: value

    def steering_policy(self):
        def select_action(batch):
            self.batches.append(dict(batch))
            return torch.zeros(1, 7)

        return SimpleNamespace(reset=lambda: None, select_action=select_action)

    def initial_state_hash(self):
        return "state"

    def policy_batch(self, obs, prompt):
        return {"task": prompt}

    def refresh_operator(self, obs, step):
        self.refreshes.append(step)

    def chunk_command(self):
        return torch.ones(1, 3)

    def metrics(self):
        return {}


class _FakeScene:
    env = SimpleNamespace(_max_episode_steps=5)
    center, image_hash, violation, first_contact = np.zeros(2), "image", False, None

    def reset(self, spec, layout_seed, holder_route):
        return "obs"

    def step(self, action):
        return "obs", False, False

    def outcome(self):
        return {"picked": [], "max_lift_m": {}, "bowl_final_on": []}


@pytest.mark.parametrize("commanded", [True, False])
def test_a_trial_reads_the_operator_once_per_chunk_and_a_told_one_never(commanded):
    session, case = _FakeSession(), obstacle_study.cases(50)[0]
    row = obstacle_study.run_trial(session, _FakeScene(), case, "the prompt", commanded=commanded)
    assert (row["steps"], row["joint"], row["prompt"], row["route"]) == (5, False, "the prompt", 1)
    assert row["pair_id"] == case.spec.metadata()["pair_id"]
    assert session.refreshes == ([0, 2, 4] if commanded else [])
    assert len(session.batches) == 5 and all(("command" in batch) == commanded for batch in session.batches)


def _records(root, run, user, arm, joint):
    folder = root / run / user / arm
    folder.mkdir(parents=True)
    for case, won in zip(obstacle_study.cases(50), joint, strict=True):
        row = {
            "task_id": case.spec.task_id,
            "route": case.holder_route,
            "success": bool(won),
            "violation": False,
            "joint": bool(won),
            "first_contact": None,
            "initial_state_hash": case.key,
            "image_hash": case.key,
        }
        (folder / f"{case.key}.json").write_text(json.dumps(row))


def test_the_report_pairs_arms_trial_by_trial_and_pools_runs(tmp_path):
    cases = obstacle_study.cases(50)
    module = np.array([c.reset < 8 for c in cases])  # every trial of the first eight initial states
    fine_tuned = np.array([c.reset < 4 or c.reset == 15 for c in cases])
    for run in ("n8_s0", "n8_s1"):
        _records(tmp_path, run, "clean", "mars_t", module)
        _records(tmp_path, run, "clean", "ft_frs", fine_tuned)
    _records(tmp_path, "n8_s0", "rotation", "mars", module)
    one = obstacle_study.build_report(tmp_path, ["n8_s0"], cases)
    clean = one["users"]["clean"]
    assert clean["arms"]["mars_t"] | {"first_contacts": {}} == clean["arms"]["mars_t"]
    assert (clean["arms"]["mars_t"]["joint"], clean["arms"]["ft_frs"]["joint"]) == (32, 20)
    assert clean["arms"]["mars_t"]["joint_by_goal"] == {"stove": 16, "plate": 16}
    assert (
        clean["arms"]["mars_t"]["both_goals"] == 16
        and sum(clean["arms"]["mars_t"]["joint_by_obstacle"].values()) == 32
    )
    difference = clean["paired"]["mars_t - ft_frs"]
    assert (difference["gained"], difference["lost"], difference["difference_pp"]) == (16, 4, 18.75)
    assert difference["ci95_pp"][0] < 18.75 < difference["ci95_pp"][1]
    assert list(one["users"]["rotation"]["arms"]) == ["mars"] and one["users"]["rotation"]["paired"] == {}
    pooled = obstacle_study.build_report(tmp_path, ["n8_s0", "n8_s1"], cases)["users"]
    assert "rotation" not in pooled  # the second run has no trial under that user
    assert (
        pooled["clean"]["arms"]["mars_t"]["trials"] == 128
        and pooled["clean"]["paired"]["mars_t - ft_frs"]["gained"] == 32
    )
    assert pooled["clean"]["joint_by_run"] == {
        run: {"mars_t": 32, "ft_frs": 20} for run in ("n8_s0", "n8_s1")
    }
    assert "MARS-T minus Fine-tuned, FRS | 16 | 4 | +18.8" in obstacle_study.markdown(one)


class _TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.action_in_proj = torch.nn.Linear(2, 2)  # of the action expert
        self.model.backbone = torch.nn.Linear(2, 2)  # not of it


def test_a_fine_tuned_expert_executes_while_the_operator_keeps_the_checkpoint(tmp_path):
    import session as session_module

    session = Session.__new__(Session)
    session.policy = session.operator_policy = checkpoint = _TinyPolicy()
    session.policy_path, session.action_expert, session._steering = "tiny", None, object()
    expert = {
        name: torch.full_like(p, 7.0)
        for name, p in session_module.action_expert_parameters(checkpoint).items()
    }
    assert set(expert) == {"model.action_in_proj.weight", "model.action_in_proj.bias"}
    torch.save(expert, tmp_path / "expert.pt")
    before = checkpoint.model.action_in_proj.weight.clone()
    session.set_action_expert(tmp_path / "expert.pt")
    assert (
        session.operator_policy is checkpoint
        and session.policy is not checkpoint
        and session._steering is None
    )
    assert (session.policy.model.action_in_proj.weight == 7).all()
    torch.testing.assert_close(checkpoint.model.action_in_proj.weight, before)  # the operator's is untouched
    assert session.policy.model.backbone.weight is checkpoint.model.backbone.weight  # shared, not copied
    session.set_action_expert(None)
    assert session.policy is checkpoint and session.action_expert is None
    torch.save({"model.backbone.weight": before}, tmp_path / "other.pt")
    with pytest.raises(ValueError, match="action expert"):
        session.set_action_expert(tmp_path / "other.pt")
