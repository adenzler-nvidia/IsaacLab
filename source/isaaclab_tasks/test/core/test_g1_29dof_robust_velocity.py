# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Domain randomization of the robust 29-DOF G1 flat velocity task."""

import gymnasium as gym
import pytest
import torch

import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationContext

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import resolve_presets
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

TASK = "Isaac-Velocity-Flat-G1-29DoF-Robust"
NUM_ENVS = 4


@pytest.fixture(scope="module")
def env():
    cfg = resolve_presets(load_cfg_from_registry(TASK, "env_cfg_entry_point"), selected=("newton_mjwarp",))
    cfg.sim.device = "cuda:0"
    cfg.scene.num_envs = NUM_ENVS
    sim_utils.create_new_stage()
    env = gym.make(TASK, cfg=cfg).unwrapped
    env.reset()
    yield env
    env.close()
    SimulationContext.clear_instance()


@pytest.mark.integration
def test_actuation_delay(env):
    """The first ``d`` physics steps of a control step apply the previous target."""
    term = env.action_manager.get_term("joint_pos")
    robot = env.scene["robot"]
    term.delay[:] = torch.tensor([0, 1, 2, 4], dtype=torch.int32, device=env.device)
    first = torch.full((NUM_ENVS, term.action_dim), 0.4, device=env.device)
    second = -first
    env.action_manager.process_action(first)
    targets = []
    set_target = robot.set_joint_position_target_index
    robot.set_joint_position_target_index = lambda target, joint_ids: targets.append(target.clone())
    try:
        env.action_manager.process_action(second)
        for _ in range(env.cfg.decimation):
            env.action_manager.apply_action()
    finally:
        robot.set_joint_position_target_index = set_target
    offset = term._offset
    for substep, target in enumerate(targets):
        delayed = (substep < term.delay)[:, None]
        expected = torch.where(delayed, offset + 0.25 * first, offset + 0.25 * second)
        torch.testing.assert_close(target, expected)


@pytest.mark.integration
def test_physical_randomization(env):
    """Gains, effort limits, masses and the contact friction differ between worlds within their ranges."""
    robot = env.scene["robot"]
    term = env.event_manager.get_term_cfg("joint_drives").func
    for current, default, (lo, hi) in (
        (robot.data.joint_stiffness.torch, term.default_stiffness, (0.9 * 0.75, 1.1 * 1.2)),
        (robot.data.joint_damping.torch, term.default_damping, (0.9 * 0.8, 1.1 * 1.2)),
        (robot.data.joint_effort_limits.torch, term.default_effort_limit, (0.925 * 0.85, 1.0)),
    ):
        ratio = current / default
        assert ratio.min() >= lo - 1e-5 and ratio.max() <= hi + 1e-5
        assert ratio.std(0).min() > 0

    inertials = env.event_manager.get_term_cfg("body_inertials").func
    assert not torch.allclose(robot.data.body_mass.torch, inertials.default_mass)

    # MuJoCo takes the larger friction of a pair: the ground must not exceed any robot shape's friction
    model = env.sim.backend_manager.backend.model
    mu = model.shape_material_mu.numpy()
    ground = model.shape_body.numpy() == -1
    assert mu[ground].max() <= 0.3 + 1e-6
    assert mu[~ground].min() >= 0.3 - 1e-6 and mu[~ground].max() > 1.0


@pytest.mark.integration
def test_rollout_stays_finite(env):
    """Random actions with every disturbance active keep the state finite."""
    for _ in range(100):
        env.step(torch.rand(NUM_ENVS, env.action_manager.total_action_dim, device=env.device) * 2 - 1)
    assert torch.isfinite(env.scene["robot"].data.joint_pos.torch).all()
    assert torch.isfinite(env.observation_manager.compute_group("policy")).all()
