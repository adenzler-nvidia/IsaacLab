# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Deployable 29-DOF Unitree G1 velocity tracking on flat ground.

The MDP follows ``Unitree-G1-29dof-Velocity`` of unitreerobotics/unitree_rl_lab. The actor observes only
quantities the robot measures (IMU and joint encoders); the base linear velocity is given to the critic only.
"""

import math

from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_ov.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim import SimulationCfg, UsdFileCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from ... import mdp
from ...velocity_env_cfg import VELOCITY_SIM_CFG, LocomotionVelocityRoughEnvCfg, MySceneCfg, RoughPhysicsCfg

G1_29DOF_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=UsdFileCfg(
        usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/Unitree/G1/g1_29dof.usd",
        variants={"Physics": "SimplifiedPhysX", "Colliders": "minimal", "left_hand": "None", "right_hand": "None"},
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
        joint_pos={
            ".*_hip_pitch_joint": -0.1,
            ".*_knee_joint": 0.3,
            ".*_ankle_pitch_joint": -0.2,
            ".*_shoulder_pitch_joint": 0.3,
            "left_shoulder_roll_joint": 0.25,
            "right_shoulder_roll_joint": -0.25,
            ".*_elbow_joint": 0.97,
            "left_wrist_roll_joint": 0.15,
            "right_wrist_roll_joint": -0.15,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    # Groups and gains of the robot's motor types, as in unitree_rl_lab.
    actuators={
        "N7520-14.3": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_pitch_joint", ".*_hip_yaw_joint", "waist_yaw_joint"],
            joint_effort_limit=88.0,
            joint_velocity_limit=32.0,
            stiffness={".*_hip_.*": 100.0, "waist_yaw_joint": 200.0},
            damping={".*_hip_.*": 2.0, "waist_yaw_joint": 5.0},
            armature=0.01,
        ),
        "N7520-22.5": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_roll_joint", ".*_knee_joint"],
            joint_effort_limit=139.0,
            joint_velocity_limit=20.0,
            stiffness={".*_hip_roll_joint": 100.0, ".*_knee_joint": 150.0},
            damping={".*_hip_roll_joint": 2.0, ".*_knee_joint": 4.0},
            armature=0.01,
        ),
        "N5020-16": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_.*_joint",
                ".*_elbow_joint",
                ".*_wrist_roll_joint",
                ".*_ankle_.*_joint",
                "waist_roll_joint",
                "waist_pitch_joint",
            ],
            joint_effort_limit=25.0,
            joint_velocity_limit=37.0,
            stiffness=40.0,
            damping={
                ".*_shoulder_.*_joint": 1.0,
                ".*_elbow_joint": 1.0,
                ".*_wrist_roll_joint": 1.0,
                ".*_ankle_.*_joint": 2.0,
                "waist_.*_joint": 5.0,
            },
            armature=0.01,
        ),
        "W4010-25": ImplicitActuatorCfg(
            joint_names_expr=[".*_wrist_pitch_joint", ".*_wrist_yaw_joint"],
            joint_effort_limit=5.0,
            joint_velocity_limit=22.0,
            stiffness=40.0,
            damping=1.0,
            armature=0.01,
        ),
    },
)
"""Unitree G1 with 29 joints, no hands, and the simplified colliders: boxes for the soles, convex hulls elsewhere."""

G1_29DOF_JOINT_NAMES = [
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
"""Joint order of the Unitree SDK, which the joint observations and actions follow on every physics backend."""

_JOINTS = SceneEntityCfg("robot", joint_names=G1_29DOF_JOINT_NAMES, preserve_order=True)
_FEET = ".*_ankle_roll_link"

COMMAND_LIMITS = mdp.UniformVelocityCommandCfg.Ranges(
    lin_vel_x=(-0.5, 1.0), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-0.2, 0.2)
)
"""Velocity command ranges [m/s, rad/s] that the curriculum widens to and play mode commands."""


@configclass
class G1Flat29DofSceneCfg(MySceneCfg):
    """G1 on a flat plane."""

    terrain = replace(MySceneCfg().terrain, terrain_type="plane", terrain_generator=None)
    robot = G1_29DOF_CFG
    height_scanner = None


@configclass
class G1Flat29DofCommandsCfg:
    """Velocity commands, widened from their initial ranges by the curriculum."""

    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.02,
        rel_heading_envs=1.0,
        heading_command=False,
        debug_vis=True,
        marker_pos_offset=(0.0, 0.0, 0.75),
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.1, 0.1), lin_vel_y=(-0.1, 0.1), ang_vel_z=(-0.1, 0.1)
        ),
    )


@configclass
class G1Flat29DofActionsCfg:
    """Joint position targets around the default pose."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=G1_29DOF_JOINT_NAMES, preserve_order=True, scale=0.25, use_default_offset=True
    )


@configclass
class G1Flat29DofObservationsCfg:
    """Actor observations measurable on the robot, and privileged critic observations."""

    @configclass
    class PolicyCfg(ObsGroup):
        """IMU, joint encoders, command and last action over the last five steps."""

        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel, params={"asset_cfg": _JOINTS}, noise=Unoise(n_min=-0.01, n_max=0.01)
        )
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel, params={"asset_cfg": _JOINTS}, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5)
        )
        last_action = ObsTerm(func=mdp.last_action)

        history_length = 5
        enable_corruption = True
        concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Noise-free actor observations plus the base linear velocity."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": _JOINTS})
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": _JOINTS}, scale=0.05)
        last_action = ObsTerm(func=mdp.last_action)

        history_length = 5
        concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class G1Flat29DofEventsCfg:
    """Friction and payload randomization, resets and pushes."""

    # startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.0),
            "dynamic_friction_range": (0.3, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "mass_distribution_params": (-1.0, 3.0),
            "operation": "add",
        },
    )

    # reset
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "force_range": (0.0, 0.0),
            "torque_range": (0.0, 0.0),
        },
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {},
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (1.0, 1.0), "velocity_range": (-1.0, 1.0)},
    )

    # interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 5.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


@configclass
class G1Flat29DofRewardsCfg:
    """Reward terms."""

    # -- task
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=0.5, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    alive = RewTerm(func=mdp.is_alive, weight=0.15)

    # -- base
    base_linear_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    base_angular_velocity = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-0.001)
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-5.0)
    energy = RewTerm(func=mdp.energy, weight=-2e-5)
    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=[".*_shoulder_.*_joint", ".*_elbow_joint", ".*_wrist_.*_joint"]
            )
        },
    )
    joint_deviation_waists = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["waist_.*_joint"])},
    )
    joint_deviation_legs = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_roll_joint", ".*_hip_yaw_joint"])},
    )

    # -- robot
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-5.0)
    base_height = RewTerm(func=mdp.base_height_l2, weight=-10.0, params={"target_height": 0.78})

    # -- feet
    gait = RewTerm(
        func=mdp.feet_gait,
        weight=0.5,
        params={
            "period": 0.8,
            "offset": [0.0, 0.5],
            "threshold": 0.55,
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=_FEET),
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=_FEET),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=_FEET),
        },
    )
    feet_clearance = RewTerm(
        func=mdp.foot_clearance_reward,
        weight=1.0,
        params={
            "std": 0.05,
            "tanh_mult": 2.0,
            "target_height": 0.1,
            "asset_cfg": SceneEntityCfg("robot", body_names=_FEET),
        },
    )

    # -- other
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={"threshold": 1.0, "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["(?!.*ankle.*).*"])},
    )


@configclass
class G1Flat29DofTerminationsCfg:
    """Timeout and fall terminations."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_height = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.2})
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})


@configclass
class G1Flat29DofCurriculumCfg:
    """Command-range curriculum."""

    lin_vel_cmd_levels = CurrTerm(
        func=mdp.lin_vel_cmd_levels,
        params={"lin_vel_x_limit": COMMAND_LIMITS.lin_vel_x, "lin_vel_y_limit": COMMAND_LIMITS.lin_vel_y},
    )


@configclass
class G1Flat29DofEnvCfg(LocomotionVelocityRoughEnvCfg):
    """29-DOF G1 velocity tracking on flat ground with a deployable actor."""

    sim: SimulationCfg = replace(VELOCITY_SIM_CFG, physics=RoughPhysicsCfg())
    scene: G1Flat29DofSceneCfg = G1Flat29DofSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: G1Flat29DofObservationsCfg = G1Flat29DofObservationsCfg()
    actions: G1Flat29DofActionsCfg = G1Flat29DofActionsCfg()
    commands: G1Flat29DofCommandsCfg = G1Flat29DofCommandsCfg()
    rewards: G1Flat29DofRewardsCfg = G1Flat29DofRewardsCfg()
    terminations: G1Flat29DofTerminationsCfg = G1Flat29DofTerminationsCfg()
    events: G1Flat29DofEventsCfg = G1Flat29DofEventsCfg()
    curriculum: G1Flat29DofCurriculumCfg = G1Flat29DofCurriculumCfg()

    def play_mode(self):
        """Command the full velocity ranges."""
        super().play_mode()
        self.commands.base_velocity.ranges = replace(COMMAND_LIMITS)
