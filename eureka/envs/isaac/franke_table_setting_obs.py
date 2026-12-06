
"""Observation implementation and state description for the Franka table-setting task.

The observation contains:
    0:9    - Franka joint positions, normalized to [-1, 1]
    9:18   - Franka joint velocities, scaled
    18:21  - Franka hand position relative to the environment origin
    21:34  - Plate root state
    34:47  - Fork root state
    47:60  - Cup root state

Each object root state contains:
    position (x, y, z)
    orientation quaternion (x, y, z, w)
    linear velocity (x, y, z)
    angular velocity (x, y, z)

Object positions are expressed in the local environment frame. Object
orientations and velocities are taken directly from the simulator state.

The observation intentionally exposes object poses rather than prescribing
a particular table-setting arrangement. Preference-dependent properties,
such as fork placement relative to the plate or cup-handle direction, can
therefore be evaluated by generated reward functions.
"""

import torch


class FrankaTableSetting:
    def compute_observations(self):
        """Construct the 60-dimensional observation vector."""

        # Refresh simulator tensors so observations use the latest state.
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        # -------------------------------------------------------------
        # Object states
        # -------------------------------------------------------------
        # Actor order:
        #   0: Franka
        #   1: Table
        #   2: Plate
        #   3: Fork
        #   4: Cup
        #
        # object_actor_indices contains the simulator-domain actor indices
        # for the plate, fork, and cup in each environment.
        object_states = self.root_state_tensor[self.object_actor_indices]

        # Convert object positions from world coordinates to local
        # environment coordinates. Keep orientation and velocities intact.
        object_positions = (
            object_states[..., 0:3] - self.env_origins.unsqueeze(1)
        )

        # Each object contributes 13 features:
        # position (3) + quaternion (4) + linear velocity (3)
        # + angular velocity (3).
        object_features = torch.cat(
            (
                object_positions,
                object_states[..., 3:13],
            ),
            dim=-1,
        ).flatten(start_dim=1)

        # -------------------------------------------------------------
        # Franka hand position
        # -------------------------------------------------------------
        hand_pos = self.rigid_body_states[:, self.hand_handle, 0:3]
        hand_pos = hand_pos - self.env_origins

        # -------------------------------------------------------------
        # Franka joint positions and velocities
        # -------------------------------------------------------------
        dof_pos_scaled = (
            2.0
            * (self.franka_dof_pos - self.franka_dof_lower_limits)
            / (self.franka_dof_upper_limits - self.franka_dof_lower_limits)
            - 1.0
        )

        dof_vel_scaled = self.franka_dof_vel * self.dof_vel_scale

        # -------------------------------------------------------------
        # Final observation
        # -------------------------------------------------------------
        self.obs_buf = torch.cat(
            (
                dof_pos_scaled,       # 9
                dof_vel_scaled,       # 9
                hand_pos,             # 3
                object_features,      # 39
            ),
            dim=-1,
        )

        return self.obs_buf
