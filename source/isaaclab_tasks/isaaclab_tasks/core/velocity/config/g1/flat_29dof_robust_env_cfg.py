# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""29-DOF G1 flat velocity tracking with the domain randomization of NVIDIA AGILE's G1 recipe.

The ranges follow AGILE's ``g1_root_path_gait_robust`` recipe: actuation delay, joint calibration offsets, PD gain
and effort scales, body mass and CoM, torso payload, foot friction, IMU and encoder biases, torso wrenches, pushes and
randomized initial states. Where the unitree_rl_lab task is stricter (observation noise), its values stay.
"""

import math

from isaaclab.envs.mdp.curriculums import modify_term_cfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.noise import NoiseModelWithAdditiveBiasCfg
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from ... import mdp
from .flat_29dof_env_cfg import (
    _JOINTS,
    G1_29DOF_JOINT_NAMES,
    G1Flat29DofActionsCfg,
    G1Flat29DofCurriculumCfg,
    G1Flat29DofEnvCfg,
    G1Flat29DofEventsCfg,
    G1Flat29DofObservationsCfg,
    G1Flat29DofSceneCfg,
)

FRICTION_RANGE = (0.3, 3.0)
"""Foot-ground friction range."""

PUSH_SPEED = (0.5, 1.0)
"""Planar push bound [m/s] at the start and the end of its ramp."""

PUSH_RAMP_STEPS = (12_000, 60_000)
"""Global control steps over which the push bound grows (PPO iterations 500 to 2500 at 24 steps each)."""


@configclass
class G1Flat29DofRobustSceneCfg(G1Flat29DofSceneCfg):
    """The ground takes the lowest friction, so that each robot's own friction decides the contact.

    MuJoCo uses the larger friction of a contact pair, and PhysX's ``max`` combine mode does the same.
    """

    terrain = replace(
        G1Flat29DofSceneCfg().terrain,
        physics_material=replace(
            G1Flat29DofSceneCfg().terrain.physics_material,
            friction_combine_mode="max",
            static_friction=FRICTION_RANGE[0],
            dynamic_friction=FRICTION_RANGE[0],
        ),
    )


@configclass
class G1Flat29DofRobustActionsCfg(G1Flat29DofActionsCfg):
    """Joint position targets, delayed by 0 to 20 ms and offset by up to 0.01 rad per joint."""

    joint_pos = mdp.DelayedJointPositionActionCfg(
        asset_name="robot",
        joint_names=G1_29DOF_JOINT_NAMES,
        preserve_order=True,
        scale=0.25,
        use_default_offset=True,
        delay_range=(0, 4),
        offset_range=(-0.01, 0.01),
    )


@configclass
class G1Flat29DofRobustObservationsCfg(G1Flat29DofObservationsCfg):
    """The actor's gyro and joint encoders carry a per-episode bias besides their noise."""

    @configclass
    class PolicyCfg(G1Flat29DofObservationsCfg.PolicyCfg):
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            scale=0.2,
            noise=NoiseModelWithAdditiveBiasCfg(
                noise_cfg=Unoise(n_min=-0.2, n_max=0.2), bias_noise_cfg=Unoise(n_min=-0.02, n_max=0.02)
            ),
        )
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": _JOINTS},
            noise=NoiseModelWithAdditiveBiasCfg(
                noise_cfg=Unoise(n_min=-0.01, n_max=0.01), bias_noise_cfg=Unoise(n_min=-0.005, n_max=0.005)
            ),
        )

    policy: PolicyCfg = PolicyCfg()


@configclass
class G1Flat29DofRobustEventsCfg(G1Flat29DofEventsCfg):
    """AGILE's physical randomization, wrenches, pushes and initial states."""

    # startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": FRICTION_RANGE,
            "dynamic_friction_range": FRICTION_RANGE,
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    add_base_mass = None
    body_inertials = EventTerm(
        func=mdp.randomize_body_inertials,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "mass_scale": (0.9, 1.1),
            "com_offset": (-0.02, 0.02),
            "payload_body": "torso_link",
            "payload_mass": (0.0, 5.0),
            "payload_mass_floor": 0.5,
            "payload_com_offset": {"x": (-0.1, 0.1), "y": (-0.05, 0.05), "z": (-0.1, 0.1)},
        },
    )

    # reset
    joint_drives = EventTerm(
        func=mdp.randomize_joint_drive_scales,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "stiffness_scale": ((0.9, 1.1), (0.75, 1.2)),
            "damping_scale": ((0.9, 1.1), (0.8, 1.2)),
            "effort_scale": ((0.925, 1.0), (0.85, 1.0)),
        },
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "roll": (-math.radians(10), math.radians(10)),
                "pitch": (-math.radians(10), math.radians(10)),
                "yaw": (-math.pi, math.pi),
            },
            "velocity_range": {
                "x": (-0.25, 0.25),
                "y": (-0.25, 0.25),
                "roll": (-0.5, 0.5),
                "pitch": (-0.5, 0.5),
                "yaw": (-0.5, 0.5),
            },
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale_and_offset,
        mode="reset",
        params={"position_scale": (0.8, 1.2), "velocity_offset": (-1.0, 1.0)},
    )

    # interval
    torso_wrench = EventTerm(
        func=mdp.body_wrench_disturbance,
        mode="interval",
        interval_range_s=(0.02, 0.02),
        is_global_time=True,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "force": 10.0,
            "torque": 5.0,
            "wait_s": (2.0, 5.0),
            "ramp_s": (0.1, 0.4),
            "hold_s": (0.2, 1.5),
        },
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(2.0, 5.0),
        params={"velocity_range": {"x": (-PUSH_SPEED[0], PUSH_SPEED[0]), "y": (-PUSH_SPEED[0], PUSH_SPEED[0])}},
    )


@configclass
class G1Flat29DofRobustCurriculumCfg(G1Flat29DofCurriculumCfg):
    """Command-range curriculum and a growing push bound."""

    push_speed = CurrTerm(
        func=modify_term_cfg,
        params={
            "address": "events.push_robot.params.velocity_range",
            "modify_fn": mdp.planar_push_linearly,
            "modify_params": {
                "initial_speed": PUSH_SPEED[0],
                "final_speed": PUSH_SPEED[1],
                "start_step": PUSH_RAMP_STEPS[0],
                "end_step": PUSH_RAMP_STEPS[1],
            },
        },
    )


@configclass
class G1Flat29DofRobustEnvCfg(G1Flat29DofEnvCfg):
    """29-DOF G1 velocity tracking on flat ground with AGILE's domain randomization."""

    scene: G1Flat29DofRobustSceneCfg = G1Flat29DofRobustSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: G1Flat29DofRobustObservationsCfg = G1Flat29DofRobustObservationsCfg()
    actions: G1Flat29DofRobustActionsCfg = G1Flat29DofRobustActionsCfg()
    events: G1Flat29DofRobustEventsCfg = G1Flat29DofRobustEventsCfg()
    curriculum: G1Flat29DofRobustCurriculumCfg = G1Flat29DofRobustCurriculumCfg()

    def play_mode(self):
        """No disturbances."""
        super().play_mode()
        self.events.torso_wrench = None
        self.curriculum.push_speed = None
