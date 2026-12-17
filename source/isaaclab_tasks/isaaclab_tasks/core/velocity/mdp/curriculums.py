# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Curriculum terms for the velocity-tracking locomotion environments."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.terrains import TerrainImporter


def terrain_levels_vel(
    env: ManagerBasedRLEnv, env_ids: Sequence[int], asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Curriculum based on the distance the robot walked when commanded to move at a desired velocity.

    This term is used to increase the difficulty of the terrain when the robot walks far enough and decrease the
    difficulty when the robot walks less than half of the distance required by the commanded velocity.

    .. note::
        It is only possible to use this term with the terrain type ``generator``. For further information
        on different terrain types, check the :class:`isaaclab.terrains.TerrainImporter` class.

    Returns:
        The mean terrain level for the given environment ids.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    terrain: TerrainImporter = env.scene.terrain
    command = env.command_manager.get_command("base_velocity")
    # compute the distance the robot walked
    distance = torch.linalg.norm(asset.data.root_pos_w.torch[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1)
    # robots that walked far enough progress to harder terrains
    move_up = distance > terrain.cfg.terrain_generator.size[0] / 2
    # robots that walked less than half of their required distance go to simpler terrains
    move_down = distance < torch.linalg.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5
    move_down *= ~move_up
    # update terrain levels
    terrain.update_env_origins(env_ids, move_up, move_down)
    # return the mean terrain level
    return torch.mean(terrain.terrain_levels.float())


def lin_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    lin_vel_x_limit: tuple[float, float],
    lin_vel_y_limit: tuple[float, float],
    reward_term_name: str = "track_lin_vel_xy",
    command_name: str = "base_velocity",
) -> float:
    """Widen the linear velocity command ranges while the robot tracks them well.

    Once per episode length, if the mean episodic reward per second of ``reward_term_name`` over the
    reset environments exceeds 80% of its weight, both bounds of the x and y command ranges move
    outward by 0.1 m/s, clamped to ``lin_vel_x_limit`` and ``lin_vel_y_limit`` [m/s].

    Returns:
        The upper bound of the x command range [m/s].
    """
    ranges = env.command_manager.get_term(command_name).cfg.ranges
    if env.common_step_counter % env.max_episode_length == 0:
        weight = env.reward_manager.get_term_cfg(reward_term_name).weight
        episode_sum = env.reward_manager._episode_sums[reward_term_name][env_ids]
        if torch.mean(episode_sum).item() / env.max_episode_length_s > 0.8 * weight:
            ranges.lin_vel_x = (
                max(ranges.lin_vel_x[0] - 0.1, lin_vel_x_limit[0]),
                min(ranges.lin_vel_x[1] + 0.1, lin_vel_x_limit[1]),
            )
            ranges.lin_vel_y = (
                max(ranges.lin_vel_y[0] - 0.1, lin_vel_y_limit[0]),
                min(ranges.lin_vel_y[1] + 0.1, lin_vel_y_limit[1]),
            )
    return ranges.lin_vel_x[1]
