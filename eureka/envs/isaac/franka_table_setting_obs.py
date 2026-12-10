"""Franka table-setting v2: 47-D observations and manipulation reward inputs.

Objects: plate (fixed), fork, cup. Policy observes 9 joint positions, 9 joint
velocities, finger-pad center (3), fork root state (13), cup root state (13).
Reward inputs: self.object_pos [N,3,3], self.object_quat [N,3,4],
self.object_lin_vel [N,3,3], self.object_ang_vel [N,3,3],
self.gripper_pos [N,3], self.gripper_quat [N,4], self.gripper_opening [N],
self.actions [N,9], self.object_lifted bool [N,2], self.table_top_z float.
All quaternions are xyzw; positions are relative to each environment origin.

Default table top z=0.60, XY target region [0.42,0.78] x [-0.30,0.30].
Cup root is bottom center; fork root is near handle (4 mm thick). Both objects
must first be lifted 3 cm clear of the table, then supported, settled, upright,
released and separated on the tabletop for 60 steps. No preferred left/right
layout is hard-coded. Reward should guide reaching/grasping as well as placement.
The gripper starts above the table facing down, with total opening 0.08 m.
"""

import torch
from isaacgym.torch_utils import quat_apply

class FrankaTableSetting:
    def compute_observations(self):
        """Construct the 47-dimensional policy observation.

        Observation layout:
            0:9   - Franka joint positions
            9:18  - Franka joint velocities
            18:21 - Franka hand position
            21:34 - Fork root state
            34:47 - Cup root state

        The plate is excluded from the policy observation because it is
        fixed. Its state remains available through the reward-state tensors.
        """

        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        # Keep all three objects in the reward-state interface.
        # Ordering: plate, fork, cup.
        object_states = self.root_state_tensor[
            self.object_actor_indices
        ]

        # Object positions relative to each environment's origin.
        object_positions = (
            object_states[..., 0:3]
            - self.env_origins.unsqueeze(1)
        )

        # These four tensors are passed to Eureka's generated reward.
        # Their shape and ordering remain unchanged.
        self.object_pos = object_positions
        self.object_quat = object_states[..., 3:7]
        self.object_lin_vel = object_states[..., 7:10]
        self.object_ang_vel = object_states[..., 10:13]

        # Center of the finger pads, rather than the wrist link origin.
        finger_midpoint = 0.5 * (self.rigid_body_states[:, self.lfinger_handle, :3]
                                  + self.rigid_body_states[:, self.rfinger_handle, :3])
        pad_offset = torch.zeros((self.num_envs, 3), device=self.device)
        pad_offset[:, 2] = 0.04
        # Finger links survive fixed-joint collapsing and share the gripper frame.
        self.gripper_quat = self.rigid_body_states[:, self.lfinger_handle, 3:7]
        self.gripper_pos = finger_midpoint + quat_apply(self.gripper_quat, pad_offset) - self.env_origins
        self.gripper_opening = self.franka_dof_pos[:, 7:9].sum(dim=-1)
        self.hand_pos = self.gripper_pos  # Retain the established 47-D observation layout.

        # Normalize joint positions to approximately [-1, 1].
        dof_pos_scaled = (
            2.0
            * (self.franka_dof_pos - self.franka_dof_lower_limits)
            / (
                self.franka_dof_upper_limits
                - self.franka_dof_lower_limits
            )
            - 1.0
        )

        dof_vel_scaled = (
            self.franka_dof_vel * self.dof_vel_scale
        )

        # Include only the movable objects in the policy observation.
        # Each object contributes 13 values:
        # position (3), quaternion (4), linear velocity (3),
        # angular velocity (3).
        fork_and_cup_features = torch.cat(
            (
                object_positions[:, 1:3, :],
                object_states[:, 1:3, 3:13],
            ),
            dim=-1,
        ).flatten(start_dim=1)

        self.obs_buf = torch.cat(
            (
                dof_pos_scaled,
                dof_vel_scaled,
                self.hand_pos,
                fork_and_cup_features,
            ),
            dim=-1,
        )

        return self.obs_buf
