# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity.config.g1.agents.rsl_rl_ppo_cfg import G1Flat29DofPPORunnerCfg


@configclass
class AgileOneSNFlatRobustPPORunnerCfg(G1Flat29DofPPORunnerCfg):
    """The PPO settings of the 29-DOF G1 flat task."""

    experiment_name = "agile_one_sn_flat_robust"
