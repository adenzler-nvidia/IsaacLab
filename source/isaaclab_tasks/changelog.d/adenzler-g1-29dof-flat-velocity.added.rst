* Added ``Isaac-Velocity-Flat-G1-29DoF``, flat-ground velocity tracking for the 29-DOF Unitree G1 without hands
  that follows the ``Unitree-G1-29dof-Velocity`` task of unitree_rl_lab. Its actor observes only IMU, joint
  encoder, command and action history, so the policy can be deployed; the base linear velocity goes to the
  critic only.
* Added the :func:`~isaaclab_tasks.core.velocity.mdp.energy`, :func:`~isaaclab_tasks.core.velocity.mdp.feet_gait`
  and :func:`~isaaclab_tasks.core.velocity.mdp.foot_clearance_reward` rewards and the
  :func:`~isaaclab_tasks.core.velocity.mdp.lin_vel_cmd_levels` command curriculum.
