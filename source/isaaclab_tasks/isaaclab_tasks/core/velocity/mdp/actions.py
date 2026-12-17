# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Action terms for the velocity-tracking locomotion environments."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
import warp as wp

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


@wp.kernel
def _select_delayed_target(
    previous: wp.array2d(dtype=wp.float32),
    current: wp.array2d(dtype=wp.float32),
    delay: wp.array(dtype=wp.int32),
    substep: wp.array(dtype=wp.int32),
    target: wp.array2d(dtype=wp.float32),
):
    env, joint = wp.tid()
    if substep[env] < delay[env]:
        target[env, joint] = previous[env, joint]
    else:
        target[env, joint] = current[env, joint]


@wp.kernel
def _advance_substep(substep: wp.array(dtype=wp.int32)):
    substep[wp.tid()] += 1


class DelayedJointPositionAction(JointPositionAction):
    """Joint position targets with a per-episode actuation delay and joint calibration offsets.

    The first ``d`` physics steps of each control step still apply the previous control step's target. ``d`` and the
    per-joint target offsets are drawn at every episode reset; the policy observes neither.
    """

    cfg: DelayedJointPositionActionCfg

    def __init__(self, cfg: DelayedJointPositionActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        if not 0 <= cfg.delay_range[0] <= cfg.delay_range[1] <= env.cfg.decimation:
            raise ValueError(f"delay_range must lie within [0, decimation], got {cfg.delay_range}.")
        n, dim = self.num_envs, self.action_dim
        self._nominal_offset = torch.as_tensor(self._offset, dtype=torch.float32, device=self.device).expand(n, dim)
        self._offset = self._nominal_offset.clone()
        self._calibration_offset = torch.zeros(n, dim, device=self.device)
        self._previous_target = torch.zeros(n, dim, device=self.device)
        self._delay = torch.zeros(n, dtype=torch.int32, device=self.device)
        self._substep = torch.zeros(n, dtype=torch.int32, device=self.device)
        self._target = torch.zeros(n, dim, device=self.device)
        # warp views of the same storage, so a captured apply_actions reads the current values
        self._wp_previous = wp.from_torch(self._previous_target)
        self._wp_current = wp.from_torch(self._processed_actions)
        self._wp_delay = wp.from_torch(self._delay)
        self._wp_substep = wp.from_torch(self._substep)
        self._wp_target = wp.from_torch(self._target)
        self.reset()

    @property
    def delay(self) -> torch.Tensor:
        """Physics steps per control step that still apply the previous target. Shape is (num_envs,)."""
        return self._delay

    def process_actions(self, actions: torch.Tensor):
        self._previous_target.copy_(self._processed_actions)
        super().process_actions(actions)
        self._substep.zero_()

    def apply_actions(self):
        n, dim = self._target.shape
        wp.launch(
            _select_delayed_target,
            dim=(n, dim),
            inputs=[self._wp_previous, self._wp_current, self._wp_delay, self._wp_substep],
            outputs=[self._wp_target],
            device=self.device,
        )
        wp.launch(_advance_substep, dim=n, inputs=[self._wp_substep], device=self.device)
        self._asset.set_joint_position_target_index(target=self._target, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if isinstance(env_ids, Sequence):
            env_ids = list(env_ids)
        env_ids = slice(None) if env_ids is None else env_ids
        num = len(range(self.num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)
        nominal = self._default_offset(env_ids)
        if nominal is None:
            nominal = self._nominal_offset[env_ids]
        lo, hi = self.cfg.offset_range
        self._calibration_offset[env_ids] = lo + (hi - lo) * torch.rand(num, self.action_dim, device=self.device)
        self._offset[env_ids] = nominal + self._calibration_offset[env_ids]
        lo, hi = self.cfg.delay_range
        self._delay[env_ids] = torch.randint(lo, hi + 1, (num,), dtype=torch.int32, device=self.device)
        # the first control step after a reset delays the zero action's target
        self._processed_actions[env_ids] = self._offset[env_ids]


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    """Configuration of :class:`DelayedJointPositionAction`."""

    class_type: type = DelayedJointPositionAction

    delay_range: tuple[int, int] = (0, 0)
    """Inclusive range of the delay [physics steps], drawn uniformly per episode. At most the decimation."""

    offset_range: tuple[float, float] = (0.0, 0.0)
    """Range of the per-joint target offsets [rad], drawn uniformly per episode."""
