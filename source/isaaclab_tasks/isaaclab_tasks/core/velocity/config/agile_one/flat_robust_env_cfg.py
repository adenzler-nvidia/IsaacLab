# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Deployable Agile One SN velocity tracking on flat ground with the domain randomization of NVIDIA AGILE.

The MDP and the randomization are those of ``Isaac-Velocity-Flat-G1-29DoF-Robust``. The robot is the handless
Agile One SN of the internal Robot Menagerie: set ``AGILE_ONE_SN_MENAGERIE_PATH`` to a checkout of commit
``a58008d0`` with the Git LFS objects of ``agile_robotics/one_sn/generated/usd``.
"""

import os

from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_ov.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.sim import UsdFileCfg
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity.config.g1.flat_29dof_robust_env_cfg import G1Flat29DofRobustEnvCfg

MENAGERIE_PATH_ENV = "AGILE_ONE_SN_MENAGERIE_PATH"
"""Environment variable with the Robot Menagerie checkout that holds the robot."""

AGILE_ONE_SN_USD = os.path.join(
    os.environ.get(MENAGERIE_PATH_ENV, f"${MENAGERIE_PATH_ENV}"),
    "agile_robotics/one_sn/generated/usd/agile_one_sn.usda",
)


def _drive(joint_names: list[str], stiffness: float, damping: float, effort: float, velocity: float, armature):
    return ImplicitActuatorCfg(
        joint_names_expr=joint_names,
        stiffness=stiffness,
        damping=damping,
        joint_effort_limit=effort,
        joint_velocity_limit=velocity,
        armature=armature,
    )


AGILE_ONE_SN_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=UsdFileCfg(
        usd_path=AGILE_ONE_SN_USD,
        variants={"hands": "none"},
        activate_contact_sensors=True,
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=4
            ),
            NewtonArticulationCfg(self_collision_enabled=True),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.8),
        joint_pos={".*_hip_pitch_joint": -0.1, ".*_knee_joint": 0.3, ".*_ankle_pitch_joint": -0.2},
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    # The drives of the Menagerie MJCF (hands_none.xml), in SI units.
    actuators={
        "hips_knees": _drive(
            [".*_hip_pitch_joint", ".*_hip_roll_joint", ".*_knee_joint"],
            90.5073216,
            5.76187501,
            140.0,
            21.0,
            0.0229257718,
        ),
        "hip_yaw": _drive([".*_hip_yaw_joint"], 90.5073216, 5.76187501, 90.0, 31.4, 0.0229257718),
        "ankles": _drive(
            [".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            49.6302924,
            2.10637506,
            50.0,
            29.8,
            {".*_ankle_pitch_joint": 0.0239499472, ".*_ankle_roll_joint": 0.00733144721},
        ),
        "waist_yaw": _drive(["waist_yaw_joint"], 87.8227021, 5.5909666, 90.0, 31.4, 0.0222457498),
        "waist_roll_pitch": _drive(
            ["waist_roll_joint", "waist_pitch_joint"],
            25.8650043,
            1.64661731,
            50.0,
            21.0,
            {"waist_roll_joint": 0.00483732531, "waist_pitch_joint": 0.01151611},
        ),
        "arms": _drive(
            [".*_shoulder_.*_joint", ".*_elbow_joint", ".*_wrist_roll_joint"],
            17.2433351,
            1.09774491,
            50.0,
            21.0,
            0.00436778786,
        ),
        "wrists_head": _drive(
            [".*_wrist_pitch_joint", ".*_wrist_yaw_joint", "head_.*_joint"],
            11.5740458,
            0.736826614,
            15.0,
            32.0,
            0.0029317399,
        ),
    },
)
"""Handless Agile One SN with 31 joints: 12 leg, 3 waist, 2 head and 14 arm joints. 42.5 kg."""

AGILE_ONE_SN_POLICY_JOINT_NAMES = (
    [
        f"{side}_{joint}_joint"
        for side in ("left", "right")
        for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
    ]
    + [
        "waist_yaw_joint",
        "waist_roll_joint",
        "waist_pitch_joint",
    ]
    + [
        f"{side}_{joint}_joint"
        for side in ("left", "right")
        for joint in (
            "shoulder_pitch",
            "shoulder_roll",
            "shoulder_yaw",
            "elbow",
            "wrist_roll",
            "wrist_pitch",
            "wrist_yaw",
        )
    ]
)
"""The policy's joints in the MJCF actuator order. The head joints hold their default position."""

_JOINTS = SceneEntityCfg("robot", joint_names=AGILE_ONE_SN_POLICY_JOINT_NAMES, preserve_order=True)


@configclass
class AgileOneSNFlatRobustEnvCfg(G1Flat29DofRobustEnvCfg):
    """Agile One SN velocity tracking on flat ground with AGILE's domain randomization."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = AGILE_ONE_SN_CFG
        self.actions.joint_pos.joint_names = AGILE_ONE_SN_POLICY_JOINT_NAMES
        for group in (self.observations.policy, self.observations.critic):
            group.joint_pos_rel.params["asset_cfg"] = _JOINTS
            group.joint_vel_rel.params["asset_cfg"] = _JOINTS
        # AGILE's torso CoM ranges are forward, left and up; the torso link's x, y and z axes point down, back and left
        self.events.body_inertials.params["payload_com_offset"] = {
            "x": (-0.1, 0.1),
            "y": (-0.1, 0.1),
            "z": (-0.05, 0.05),
        }
        self.rewards.base_height.params["target_height"] = 0.79
