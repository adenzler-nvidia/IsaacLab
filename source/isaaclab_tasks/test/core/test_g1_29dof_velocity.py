# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Deployment interface of the 29-DOF G1 flat velocity task on each physics backend."""

import importlib.util

import gymnasium as gym
import pytest
import torch

import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationContext

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import resolve_presets
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

TASK = "Isaac-Velocity-Flat-G1-29DoF"

POLICY_TERMS = [
    "base_ang_vel",
    "projected_gravity",
    "velocity_commands",
    "joint_pos_rel",
    "joint_vel_rel",
    "last_action",
]
"""Actor inputs, all measured on the robot."""

SDK_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]
"""Joint order of the Unitree SDK."""

HISTORY = 5


@pytest.mark.integration
@pytest.mark.parametrize(
    "preset",
    [
        "newton_mjwarp",
        pytest.param(
            "ovphysx",
            marks=[
                pytest.mark.ov,
                pytest.mark.skipif(importlib.util.find_spec("ovphysx") is None, reason="ovphysx not installed"),
            ],
        ),
    ],
)
def test_g1_29dof_policy_interface(preset):
    """The actor sees no privileged terms, and joint observations and actions follow the SDK joint order."""
    cfg = resolve_presets(load_cfg_from_registry(TASK, "env_cfg_entry_point"), selected=(preset,))
    cfg.sim.device = "cuda:0"
    cfg.scene.num_envs = 2
    cfg.observations.policy.enable_corruption = False
    sim_utils.create_new_stage()
    env = gym.make(TASK, cfg=cfg).unwrapped
    try:
        env.reset()
        assert env.observation_manager.active_terms["policy"] == POLICY_TERMS
        assert "base_lin_vel" in env.observation_manager.active_terms["critic"]

        robot = env.scene["robot"]
        joint_ids, _ = robot.find_joints(SDK_JOINT_NAMES, preserve_order=True)
        default = robot.data.default_joint_pos.torch[:, joint_ids]
        offset = 0.01 * torch.arange(1, 30, device=env.device).repeat(2, 1)
        robot.write_joint_position_to_sim_index(position=default + offset, joint_ids=joint_ids)
        policy_obs = env.observation_manager.compute_group("policy", update_history=True)
        start = HISTORY * 9
        latest_joint_pos = policy_obs[:, start : start + HISTORY * 29].reshape(2, HISTORY, 29)[:, -1]
        torch.testing.assert_close(latest_joint_pos, offset)

        targets = {}
        robot.set_joint_position_target_index = lambda target, joint_ids: targets.update(target=target, ids=joint_ids)
        action = 0.1 * torch.arange(1, 30, device=env.device).repeat(2, 1)
        env.action_manager.process_action(action)
        env.action_manager.apply_action()
        ids = targets["ids"]
        ids = list(range(robot.num_joints))[ids] if isinstance(ids, slice) else torch.as_tensor(ids).tolist()
        assert ids == list(joint_ids)
        torch.testing.assert_close(targets["target"], default + 0.25 * action)
    finally:
        env.close()
        SimulationContext.clear_instance()
