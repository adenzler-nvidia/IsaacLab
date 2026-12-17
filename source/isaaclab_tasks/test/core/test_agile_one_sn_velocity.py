# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Robot and policy interface of the Agile One SN flat velocity task."""

import os

import gymnasium as gym
import pytest
import torch

import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationContext

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import resolve_presets
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

TASK = "Isaac-Velocity-Flat-AgileOneSN-Robust"

pytestmark = pytest.mark.skipif(
    "AGILE_ONE_SN_MENAGERIE_PATH" not in os.environ, reason="AGILE_ONE_SN_MENAGERIE_PATH is not set"
)


@pytest.mark.integration
def test_agile_one_sn_policy_interface():
    """The actor sees no privileged terms and drives every joint but the head with the MJCF drives."""
    from isaaclab_tasks.core.velocity.config.agile_one.flat_robust_env_cfg import AGILE_ONE_SN_POLICY_JOINT_NAMES

    cfg = resolve_presets(load_cfg_from_registry(TASK, "env_cfg_entry_point"), selected=("newton_mjwarp",))
    cfg.sim.device = "cuda:0"
    cfg.scene.num_envs = 2
    cfg.events.joint_drives = None
    cfg.events.body_inertials = None
    sim_utils.create_new_stage()
    env = gym.make(TASK, cfg=cfg).unwrapped
    try:
        env.reset()
        robot = env.scene["robot"]
        assert robot.num_joints == 31
        assert robot.data.body_mass.torch[0].sum().item() == pytest.approx(42.4675, abs=1e-3)
        assert env.observation_manager.active_terms["policy"] == [
            "base_ang_vel",
            "projected_gravity",
            "velocity_commands",
            "joint_pos_rel",
            "joint_vel_rel",
            "last_action",
        ]
        assert env.action_manager.get_term("joint_pos")._joint_names == AGILE_ONE_SN_POLICY_JOINT_NAMES

        knee = robot.find_joints("left_knee_joint")[0][0]
        torch.testing.assert_close(robot.data.joint_stiffness.torch[:, knee].cpu(), torch.full((2,), 90.5073216))
        torch.testing.assert_close(robot.data.joint_damping.torch[:, knee].cpu(), torch.full((2,), 5.76187501))
        head = robot.find_joints("head_.*_joint")[0]
        env.step(torch.ones(2, env.action_manager.total_action_dim, device=env.device))
        torch.testing.assert_close(
            robot.data.joint_pos_target.torch[:, head], robot.data.default_joint_pos.torch[:, head]
        )
    finally:
        env.close()
        SimulationContext.clear_instance()
