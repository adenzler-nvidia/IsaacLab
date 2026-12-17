# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Event terms for the velocity-tracking locomotion environments."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.curriculums import modify_env_param
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv
    from isaaclab.managers import EventTermCfg


def _env_count(env: ManagerBasedEnv, env_ids: torch.Tensor | slice | None) -> tuple[torch.Tensor | slice, int]:
    if env_ids is None:
        env_ids = slice(None)
    return env_ids, len(range(env.num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)


def _uniform(bounds: tuple[float, float], shape: tuple[int, ...], device: str) -> torch.Tensor:
    return bounds[0] + (bounds[1] - bounds[0]) * torch.rand(shape, device=device)


class randomize_joint_drive_scales(ManagerTermBase):
    """Scale every joint's PD gains and effort limit by a per-joint factor times a robot-wide factor.

    The robot-wide factors model a weaker or stronger robot as a whole, the per-joint factors the spread between motors.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.asset: Articulation = env.scene[cfg.params["asset_cfg"].name]
        data = self.asset.data
        self.default_stiffness = data.joint_stiffness.torch.clone()
        self.default_damping = data.joint_damping.torch.clone()
        self.default_effort_limit = data.joint_effort_limits.torch.clone()

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | slice | None,
        asset_cfg: SceneEntityCfg,
        stiffness_scale: tuple[tuple[float, float], tuple[float, float]],
        damping_scale: tuple[tuple[float, float], tuple[float, float]],
        effort_scale: tuple[tuple[float, float], tuple[float, float]],
    ):
        """Each scale is ((per-joint lo, hi), (robot-wide lo, hi))."""
        env_ids, num = _env_count(env, env_ids)
        joints = self.default_stiffness.shape[1]

        def draw(scale):
            joint, robot = scale
            return _uniform(joint, (num, joints), env.device) * _uniform(robot, (num, 1), env.device)

        self.asset.write_joint_stiffness_to_sim_index(
            stiffness=self.default_stiffness[env_ids] * draw(stiffness_scale), env_ids=env_ids
        )
        self.asset.write_joint_damping_to_sim_index(
            damping=self.default_damping[env_ids] * draw(damping_scale), env_ids=env_ids
        )
        self.asset.write_joint_effort_limit_to_sim_index(
            limits=self.default_effort_limit[env_ids] * draw(effort_scale), env_ids=env_ids
        )


class randomize_body_inertials(ManagerTermBase):
    """Randomize every body's mass and CoM, then add a payload and a CoM shift to one body.

    Inertia tensors scale with the mass. The payload is clamped so that the body keeps at least
    ``payload_mass_floor`` of its mass.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.asset: Articulation = env.scene[cfg.params["asset_cfg"].name]
        data = self.asset.data
        self.default_mass = data.body_mass.torch.clone()
        self.default_inertia = data.body_inertia.torch.clone()
        self.default_com = data.body_com_pose_b.torch.clone()
        self.payload_body = self.asset.find_bodies(cfg.params["payload_body"])[0][0]

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | slice | None,
        asset_cfg: SceneEntityCfg,
        mass_scale: tuple[float, float],
        com_offset: tuple[float, float],
        payload_body: str,
        payload_mass: tuple[float, float],
        payload_mass_floor: float,
        payload_com_offset: dict[str, tuple[float, float]],
    ):
        env_ids, num = _env_count(env, env_ids)
        bodies = self.default_mass.shape[1]
        b = self.payload_body

        scale = _uniform(mass_scale, (num, bodies), env.device)
        mass = self.default_mass[env_ids] * scale
        inertia = self.default_inertia[env_ids] * scale[..., None]
        com = self.default_com[env_ids].clone()
        com[..., :3] += _uniform(com_offset, (num, bodies, 3), env.device)

        added = torch.maximum(mass[:, b] + _uniform(payload_mass, (num,), env.device), payload_mass_floor * mass[:, b])
        inertia[:, b] *= (added / mass[:, b])[:, None]
        mass[:, b] = added
        lo = torch.tensor([payload_com_offset[k][0] for k in "xyz"], device=env.device)
        hi = torch.tensor([payload_com_offset[k][1] for k in "xyz"], device=env.device)
        com[:, b, :3] += lo + (hi - lo) * torch.rand(num, 3, device=env.device)

        self.asset.set_masses_index(masses=mass, env_ids=env_ids)
        self.asset.set_inertias_index(inertias=inertia, env_ids=env_ids)
        self.asset.set_coms_index(coms=com, env_ids=env_ids)


class body_wrench_disturbance(ManagerTermBase):
    """Intermittent world-frame force and torque on one body: wait, cosine ramp up, hold, cosine ramp down.

    Run it as an interval event every environment step. Each event draws its peaks uniformly in the boxes
    ``[-force, force]`` and ``[-torque, torque]`` per axis.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.asset: Articulation = env.scene[cfg.params["asset_cfg"].name]
        n, device = env.num_envs, env.device
        self.elapsed = torch.zeros(n, device=device)
        self.ramp = torch.ones(n, device=device)
        self.hold = torch.zeros(n, device=device)
        self.peak = torch.zeros(n, 6, device=device)
        self.reset()

    def _draw(self, num: int) -> tuple[torch.Tensor, ...]:
        """Wait (as negative elapsed time), ramp and hold durations [s] and the peaks of ``num`` new events."""
        p = self.cfg.params
        device = self.elapsed.device
        bound = torch.tensor([p["force"]] * 3 + [p["torque"]] * 3, device=device)
        return (
            -_uniform(p["wait_s"], (num,), device),
            _uniform(p["ramp_s"], (num,), device),
            _uniform(p["hold_s"], (num,), device),
            bound * (2 * torch.rand(num, 6, device=device) - 1),
        )

    def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None):
        env_ids, num = _env_count(self._env, env_ids)
        for state, value in zip((self.elapsed, self.ramp, self.hold, self.peak), self._draw(num)):
            state[env_ids] = value

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor | slice | None,
        asset_cfg: SceneEntityCfg,
        force: float,
        torque: float,
        wait_s: tuple[float, float],
        ramp_s: tuple[float, float],
        hold_s: tuple[float, float],
    ):
        self.elapsed += env.step_dt
        done = self.elapsed > 2 * self.ramp + self.hold
        # draw for every env and keep the finished ones' draws: no host sync
        for state, value in zip((self.elapsed, self.ramp, self.hold, self.peak), self._draw(env.num_envs)):
            state.copy_(torch.where(done.view(-1, *[1] * (state.dim() - 1)), value, state))
        e, r, h = self.elapsed, self.ramp, self.hold
        up = 0.5 * (1 - torch.cos(math.pi * (e / r).clamp(0, 1)))
        down = 0.5 * (1 + torch.cos(math.pi * ((e - r - h) / r).clamp(0, 1)))
        envelope = torch.where(e < 0, 0.0, torch.where(e < r + h, up, down))
        wrench = (envelope[:, None] * self.peak)[:, None]
        self.asset.permanent_wrench_composer.set_forces_and_torques_index(
            forces=wrench[..., :3], torques=wrench[..., 3:], body_ids=asset_cfg.body_ids, is_global=True
        )


def reset_joints_by_scale_and_offset(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice | None,
    position_scale: tuple[float, float],
    velocity_offset: tuple[float, float],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Reset the joints to their default positions times a random factor, with random velocities, within limits."""
    asset: Articulation = env.scene[asset_cfg.name]
    data = asset.data
    env_ids, _ = _env_count(env, env_ids)
    position = data.default_joint_pos.torch[env_ids]
    position = position * _uniform(position_scale, position.shape, env.device)
    limits = data.soft_joint_pos_limits.torch[env_ids]
    position = position.clamp(limits[..., 0], limits[..., 1])
    velocity = _uniform(velocity_offset, position.shape, env.device)
    velocity_limit = data.soft_joint_vel_limits.torch[env_ids]
    velocity = velocity.clamp(-velocity_limit, velocity_limit)
    env_ids = None if isinstance(env_ids, slice) else env_ids
    asset.write_joint_position_to_sim_index(position=position, env_ids=env_ids)
    asset.write_joint_velocity_to_sim_index(velocity=velocity, env_ids=env_ids)


def planar_push_linearly(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    data: dict[str, tuple[float, float]],
    initial_speed: float,
    final_speed: float,
    start_step: int,
    end_step: int,
) -> dict[str, tuple[float, float]]:
    """Grow a push's x and y velocity bounds [m/s] linearly over global control steps; for ``modify_term_cfg``."""
    progress = min(max((env.common_step_counter - start_step) / (end_step - start_step), 0.0), 1.0)
    speed = initial_speed + progress * (final_speed - initial_speed)
    if data.get("x") == (-speed, speed) and data.get("y") == (-speed, speed):
        return modify_env_param.NO_CHANGE
    return {**data, "x": (-speed, speed), "y": (-speed, speed)}
