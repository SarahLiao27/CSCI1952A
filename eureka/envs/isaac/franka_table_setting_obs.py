"""Observation implementation for the simplified Franka table-setting task.

The Franka manipulates a fork and a handleless cup around a fixed plate.

Policy observation: 47 dimensions.

Observation layout:
    0:9    - Franka joint positions, normalized to [-1, 1]
    9:18   - Franka joint velocities, scaled
    18:21  - Franka hand position relative to the environment origin
    21:34  - Fork root state
    34:47  - Handleless cup root state

Each object root state contains:
    position (x, y, z)
    orientation quaternion (x, y, z, w)
    linear velocity (x, y, z)
    angular velocity (x, y, z)

Reward-state interface:
    self.object_pos       : [num_envs, 3, 3]
    self.object_quat      : [num_envs, 3, 4]
    self.object_lin_vel   : [num_envs, 3, 3]
    self.object_ang_vel   : [num_envs, 3, 3]

Reward-state object ordering:
    index 0 - Fixed plate
    index 1 - Fork
    index 2 - Handleless cup

The plate is excluded from the policy observation because it is fixed.
Its state is retained in the reward interface as a spatial reference.

The generated reward function should evaluate:
    - Fork placement relative to the plate.
    - Cup placement relative to the plate.
    - Fork-cup separation.
    - Object stability and uprightness.

Human preference feedback determines the desired relative arrangement.
No universal left/right arrangement is prescribed.

Task geometry:
    Target region (local environment coordinates):
        x_min = 0.42
        x_max = 0.78
        y_min = -0.30
        y_max = 0.30

    Table center = (0.4, 0.0, 0.56)
    Table thickness = 0.08
    Tabletop height = 0.60

    Upright cosine threshold = 0.90
    Maximum linear speed = 0.10
    Maximum angular speed = 0.80

IMPORTANT:
    - Do not generate placement objectives for moving the plate.
    - Do not assume the target region is centered at (0, 0).
    - Do not use object root Z = 0.60 as a universal target.
    - Use the actual object-state tensors.
    - Evaluate quaternion uprightness using the local vertical axis,
      not quaternion w alone.
    - Use smooth reward functions where possible.
    - Generated reward functions must be TorchScript-compatible.
    - Do not define nested functions or lambdas.
    - Define every variable before using it.
"""

import torch


class FrankaTableSetting:
    def compute_observations(self):
        """Construct the 47-dimensional policy observation."""

        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        # Keep all three objects in the reward-state interface.
        # Ordering: plate, fork, cup.
        object_states = self.root_state_tensor[self.object_actor_indices]

        object_positions = (
            object_states[..., 0:3] - self.env_origins.unsqueeze(1)
        )

        self.object_pos = object_positions
        self.object_quat = object_states[..., 3:7]
        self.object_lin_vel = object_states[..., 7:10]
        self.object_ang_vel = object_states[..., 10:13]

        # The plate is fixed and excluded from policy observations.
        # Only fork and cup states are included.
        manipulated_object_features = torch.cat(
            (
                self.object_pos[:, 1:3, :],
                self.object_quat[:, 1:3, :],
                self.object_lin_vel[:, 1:3, :],
                self.object_ang_vel[:, 1:3, :],
            ),
            dim=-1,
        ).flatten(start_dim=1)

        hand_pos = self.rigid_body_states[:, self.hand_handle, 0:3]
        self.hand_pos = hand_pos - self.env_origins

        dof_pos_scaled = (
            2.0
            * (self.franka_dof_pos - self.franka_dof_lower_limits)
            / (self.franka_dof_upper_limits - self.franka_dof_lower_limits)
            - 1.0
        )

        dof_vel_scaled = self.franka_dof_vel * self.dof_vel_scale

        self.obs_buf = torch.cat(
            (
                dof_pos_scaled,
                dof_vel_scaled,
                self.hand_pos,
                manipulated_object_features,
            ),
            dim=-1,
        )

        return self.obs_buf
