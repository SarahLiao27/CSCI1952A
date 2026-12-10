
"""Franka table-setting task with fixed initial object poses.

The plate is fixed to the table. The Franka manipulates the fork and
handleless cup.

Ground-truth validity is preference-neutral: the fork and cup must be in
the target region, upright, settled, and separated from each other and
the fixed plate. No preferred left/right arrangement is prescribed.

The task follows the VecTask API and the position-controlled Franka setup
used by FrankaCabinet. It reports the basic validity signal through
extras['gt_reward'].
"""

import os
import numpy as np
import torch

from isaacgym import gymtorch, gymapi
from isaacgym.torch_utils import to_torch, tensor_clamp, quat_apply
from .base.vec_task import VecTask


class FrankaTableSetting(VecTask):
    NUM_OBJECTS = 3  # plate, fork, cup
    NUM_ACTORS_PER_ENV = 5  # Franka, table, plate, fork, cup
    NUM_OBS = 47
    NUM_ACTIONS = 9

    def __init__(
        self,
        cfg,
        rl_device,
        sim_device,
        graphics_device_id,
        headless,
        virtual_screen_capture,
        force_render,
    ):
        self.cfg = cfg
        env_cfg = self.cfg["env"]

        self.max_episode_length = int(env_cfg["episodeLength"])
        self.action_scale = float(env_cfg["actionScale"])
        self.dof_vel_scale = float(env_cfg["dofVelocityScale"])
        self.aggregate_mode = int(env_cfg.get("aggregateMode", 3))
        self.debug_viz = bool(env_cfg.get("enableDebugVis", False))
        self.dt = float(self.cfg.get("sim", {}).get("dt", 1.0 / 60.0))
        self.up_axis_idx = 2

        # Table geometry. Coordinates are local to each environment.
        self.table_length = float(env_cfg["table"]["length"])
        self.table_width = float(env_cfg["table"]["width"])
        self.table_thickness = float(env_cfg["table"]["thickness"])
        self.table_center = tuple(
            float(v) for v in env_cfg["table"]["center"]
        )
        self.table_top_z = (
            self.table_center[2] + self.table_thickness / 2.0
        )

        # Valid placement region.
        self.target_x_min = float(env_cfg["targetRegion"]["xMin"])
        self.target_x_max = float(env_cfg["targetRegion"]["xMax"])
        self.target_y_min = float(env_cfg["targetRegion"]["yMin"])
        self.target_y_max = float(env_cfg["targetRegion"]["yMax"])

        # Ground-truth validity thresholds.
        self.success_hold_steps = int(
            env_cfg.get("successHoldSteps", 10)
        )
        self.max_linear_speed = float(
            env_cfg.get("maxLinearSpeed", 0.10)
        )
        self.max_angular_speed = float(
            env_cfg.get("maxAngularSpeed", 0.80)
        )
        self.upright_cos_threshold = float(
            env_cfg.get("uprightCosThreshold", 0.90)
        )
        self.min_plate_fork_distance = float(
            env_cfg.get("minPlateForkDistance", 0.17)
        )
        self.min_plate_cup_distance = float(
            env_cfg.get("minPlateCupDistance", 0.16)
        )
        self.min_fork_cup_distance = float(
            env_cfg.get("minForkCupDistance", 0.12)
        )

        # Policy observation:
        #   0:9    Franka joint positions
        #   9:18   Franka joint velocities
        #   18:21  Franka hand position
        #   21:34  Fork root state (position, quaternion, velocities)
        #   34:47  Cup root state (position, quaternion, velocities)
        #
        # The fixed plate remains in the simulator state and validity
        # calculation, but is excluded from the policy observation.
        self.cfg["env"]["numObservations"] = self.NUM_OBS
        self.cfg["env"]["numActions"] = self.NUM_ACTIONS

        super().__init__(
            config=self.cfg,
            rl_device=rl_device,
            sim_device=sim_device,
            graphics_device_id=graphics_device_id,
            headless=headless,
            virtual_screen_capture=virtual_screen_capture,
            force_render=force_render,
        )

        # Acquire simulation tensors.
        actor_root_state_tensor = (
            self.gym.acquire_actor_root_state_tensor(self.sim)
        )
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        rigid_body_tensor = (
            self.gym.acquire_rigid_body_state_tensor(self.sim)
        )

        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        self.root_state_tensor = gymtorch.wrap_tensor(
            actor_root_state_tensor
        )
        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        self.rigid_body_states = gymtorch.wrap_tensor(
            rigid_body_tensor
        ).view(self.num_envs, -1, 13)

        self.num_dofs = (
            self.gym.get_sim_dof_count(self.sim) // self.num_envs
        )
        self.franka_dof_state = self.dof_state.view(
            self.num_envs, self.num_dofs, 2
        )
        self.franka_dof_pos = self.franka_dof_state[..., 0]
        self.franka_dof_vel = self.franka_dof_state[..., 1]

        self.franka_default_dof_pos = to_torch(
            [
                1.157, -1.066, -0.155, -2.239, -1.841,
                1.003, 0.469, 0.035, 0.035,
            ],
            device=self.device,
        )

        self.franka_dof_targets = torch.zeros(
            (self.num_envs, self.num_dofs),
            dtype=torch.float,
            device=self.device,
        )
        self.actions = torch.zeros(
            (self.num_envs, self.NUM_ACTIONS),
            dtype=torch.float,
            device=self.device,
        )

        # Simulator-domain actor indices.
        self.franka_actor_indices = torch.as_tensor(
            self._franka_actor_indices,
            dtype=torch.int32,
            device=self.device,
        )
        self.object_actor_indices = torch.as_tensor(
            self._object_actor_indices,
            dtype=torch.long,
            device=self.device,
        )

        # Save initial world-space root states for all three objects.
        # The plate is fixed, so only fork and cup are restored on reset.
        self.default_object_states = self.root_state_tensor[
            self.object_actor_indices
        ].clone()

        self.env_origins = to_torch(
            self._env_origins, device=self.device
        )

        self.success_hold_count = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.successes = torch.zeros(
            self.num_envs, dtype=torch.float, device=self.device
        )
        self.consecutive_successes = torch.zeros(
            1, dtype=torch.float, device=self.device
        )
        self.gt_rew_buf = torch.zeros(
            self.num_envs, dtype=torch.float, device=self.device
        )

        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        self.compute_observations()

    def create_sim(self):
        self.sim_params.up_axis = gymapi.UP_AXIS_Z
        self.sim_params.gravity.x = 0.0
        self.sim_params.gravity.y = 0.0
        self.sim_params.gravity.z = -9.81

        self.sim = super().create_sim(
            self.device_id,
            self.graphics_device_id,
            self.physics_engine,
            self.sim_params,
        )

        self._create_ground_plane()
        self._create_envs(
            self.num_envs,
            self.cfg["env"]["envSpacing"],
            int(np.sqrt(self.num_envs)),
        )
        return self.sim

    def _create_ground_plane(self):
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        self.gym.add_ground(self.sim, plane_params)

    def _create_envs(self, num_envs, spacing, num_per_row):
        lower = gymapi.Vec3(-spacing, -spacing, 0.0)
        upper = gymapi.Vec3(spacing, spacing, spacing)

        asset_cfg = self.cfg["env"]["asset"]
        task_dir = os.path.dirname(os.path.abspath(__file__))
        asset_root = os.path.normpath(
            os.path.join(task_dir, asset_cfg["assetRoot"])
        )

        franka_asset_file = asset_cfg["assetFileNameFranka"]
        plate_asset_file = asset_cfg["assetFileNamePlate"]
        fork_asset_file = asset_cfg["assetFileNameFork"]
        cup_asset_file = asset_cfg["assetFileNameCup"]

        # Franka: fixed-base, position-controlled robot.
        franka_options = gymapi.AssetOptions()
        franka_options.flip_visual_attachments = True
        franka_options.fix_base_link = True
        franka_options.collapse_fixed_joints = True
        franka_options.disable_gravity = True
        franka_options.thickness = 0.001
        franka_options.default_dof_drive_mode = gymapi.DOF_MODE_POS
        franka_options.use_mesh_materials = True

        franka_asset = self.gym.load_asset(
            self.sim,
            asset_root,
            franka_asset_file,
            franka_options,
        )

        # Fixed tabletop.
        table_options = gymapi.AssetOptions()
        table_options.fix_base_link = True
        table_options.disable_gravity = True
        table_options.density = 700.0

        table_asset = self.gym.create_box(
            self.sim,
            self.table_length,
            self.table_width,
            self.table_thickness,
            table_options,
        )

        # The plate is fixed in place and does not move during the task.
        plate_options = gymapi.AssetOptions()
        plate_options.fix_base_link = True
        plate_options.disable_gravity = True
        plate_options.collapse_fixed_joints = True

        plate_asset = self.gym.load_asset(
            self.sim,
            asset_root,
            plate_asset_file,
            plate_options,
        )

        # Fork and cup remain dynamic and can be manipulated by the robot.
        object_options = gymapi.AssetOptions()
        object_options.fix_base_link = False
        object_options.disable_gravity = False
        object_options.collapse_fixed_joints = True
        object_options.default_dof_drive_mode = gymapi.DOF_MODE_NONE
        object_options.density = 500.0
        object_options.armature = 0.001

        fork_asset = self.gym.load_asset(
            self.sim,
            asset_root,
            fork_asset_file,
            object_options,
        )
        cup_asset = self.gym.load_asset(
            self.sim,
            asset_root,
            cup_asset_file,
            object_options,
        )

        # Franka DOF setup.
        self.num_franka_bodies = (
            self.gym.get_asset_rigid_body_count(franka_asset)
        )
        self.num_franka_dofs = (
            self.gym.get_asset_dof_count(franka_asset)
        )

        if self.num_franka_dofs != 9:
            raise RuntimeError(
                "Expected the supplied Franka asset to expose 9 DOFs; "
                f"found {self.num_franka_dofs}."
            )

        franka_dof_stiffness = to_torch(
            [400, 400, 400, 400, 400, 400, 400, 1.0e6, 1.0e6],
            dtype=torch.float,
            device=self.device,
        )
        franka_dof_damping = to_torch(
            [80, 80, 80, 80, 80, 80, 80, 1.0e2, 1.0e2],
            dtype=torch.float,
            device=self.device,
        )

        franka_dof_props = self.gym.get_asset_dof_properties(
            franka_asset
        )

        lower_limits = []
        upper_limits = []

        for dof_index in range(self.num_franka_dofs):
            franka_dof_props["driveMode"][dof_index] = (
                gymapi.DOF_MODE_POS
            )

            if self.physics_engine == gymapi.SIM_PHYSX:
                franka_dof_props["stiffness"][dof_index] = (
                    franka_dof_stiffness[dof_index]
                )
                franka_dof_props["damping"][dof_index] = (
                    franka_dof_damping[dof_index]
                )
            else:
                franka_dof_props["stiffness"][dof_index] = 7000.0
                franka_dof_props["damping"][dof_index] = 50.0

            lower_limits.append(
                franka_dof_props["lower"][dof_index]
            )
            upper_limits.append(
                franka_dof_props["upper"][dof_index]
            )

        franka_dof_props["effort"][7] = 200.0
        franka_dof_props["effort"][8] = 200.0

        self.franka_dof_lower_limits = to_torch(
            lower_limits, device=self.device
        )
        self.franka_dof_upper_limits = to_torch(
            upper_limits, device=self.device
        )

        self.franka_dof_speed_scales = torch.ones_like(
            self.franka_dof_lower_limits
        )
        self.franka_dof_speed_scales[[7, 8]] = 0.1

        # Initial robot pose.
        franka_start_pose = gymapi.Transform()
        franka_start_pose.p = gymapi.Vec3(1.0, 0.0, 0.0)
        franka_start_pose.r = gymapi.Quat(0.0, 0.0, 1.0, 0.0)

        # Table pose.
        table_pose = gymapi.Transform()
        table_pose.p = gymapi.Vec3(*self.table_center)

        # Fixed initial object positions in each environment.
        start_x = float(self.cfg["env"]["initialObjectX"])
        start_ys = [
            float(v) for v in self.cfg["env"]["initialObjectY"]
        ]

        if len(start_ys) != self.NUM_OBJECTS:
            raise ValueError(
                "initialObjectY must contain [plate, fork, cup] y values."
            )

        plate_height = float(
            self.cfg["env"]["objects"]["plateHeight"]
        )

        plate_pose = gymapi.Transform()
        plate_pose.p = gymapi.Vec3(
            start_x,
            start_ys[0],
            self.table_top_z + plate_height / 2.0,
        )

        fork_pose = gymapi.Transform()
        fork_pose.p = gymapi.Vec3(
            start_x,
            start_ys[1],
            self.table_top_z + 0.003,
        )

        cup_pose = gymapi.Transform()
        cup_pose.p = gymapi.Vec3(
            start_x,
            start_ys[2],
            self.table_top_z,
        )

        # Aggregation bounds.
        assets = (
            franka_asset,
            table_asset,
            plate_asset,
            fork_asset,
            cup_asset,
        )

        body_counts = [
            self.gym.get_asset_rigid_body_count(asset)
            for asset in assets
        ]
        shape_counts = [
            self.gym.get_asset_rigid_shape_count(asset)
            for asset in assets
        ]

        max_agg_bodies = sum(body_counts)
        max_agg_shapes = sum(shape_counts)

        self.envs = []
        self.frankas = []
        self._franka_actor_indices = []
        self._object_actor_indices = []
        self._env_origins = []

        for env_index in range(num_envs):
            env_ptr = self.gym.create_env(
                self.sim, lower, upper, num_per_row
            )

            origin = self.gym.get_env_origin(env_ptr)
            self._env_origins.append(
                [origin.x, origin.y, origin.z]
            )

            if self.aggregate_mode >= 1:
                self.gym.begin_aggregate(
                    env_ptr,
                    max_agg_bodies,
                    max_agg_shapes,
                    True,
                )

            franka_actor = self.gym.create_actor(
                env_ptr,
                franka_asset,
                franka_start_pose,
                "franka",
                env_index,
                1,
                0,
            )
            self.gym.set_actor_dof_properties(
                env_ptr, franka_actor, franka_dof_props
            )

            self.gym.create_actor(
                env_ptr,
                table_asset,
                table_pose,
                "table",
                env_index,
                2,
                0,
            )

            plate_actor = self.gym.create_actor(
                env_ptr,
                plate_asset,
                plate_pose,
                "plate",
                env_index,
                0,
                0,
            )

            fork_actor = self.gym.create_actor(
                env_ptr,
                fork_asset,
                fork_pose,
                "fork",
                env_index,
                0,
                0,
            )

            cup_actor = self.gym.create_actor(
                env_ptr,
                cup_asset,
                cup_pose,
                "cup",
                env_index,
                0,
                0,
            )

            self._franka_actor_indices.append(
                self.gym.get_actor_index(
                    env_ptr, franka_actor, gymapi.DOMAIN_SIM
                )
            )

            # Object order must remain [plate, fork, cup].
            self._object_actor_indices.append(
                [
                    self.gym.get_actor_index(
                        env_ptr, plate_actor, gymapi.DOMAIN_SIM
                    ),
                    self.gym.get_actor_index(
                        env_ptr, fork_actor, gymapi.DOMAIN_SIM
                    ),
                    self.gym.get_actor_index(
                        env_ptr, cup_actor, gymapi.DOMAIN_SIM
                    ),
                ]
            )

            if self.aggregate_mode >= 1:
                self.gym.end_aggregate(env_ptr)

            self.envs.append(env_ptr)
            self.frankas.append(franka_actor)

        # Franka hand and finger rigid-body handles.
        self.hand_handle = self.gym.find_actor_rigid_body_handle(
            self.envs[0],
            self.frankas[0],
            "panda_link7",
        )
        self.lfinger_handle = self.gym.find_actor_rigid_body_handle(
            self.envs[0],
            self.frankas[0],
            "panda_leftfinger",
        )
        self.rfinger_handle = self.gym.find_actor_rigid_body_handle(
            self.envs[0],
            self.frankas[0],
            "panda_rightfinger",
        )

    def compute_observations(self):
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        # Object order: plate=0, fork=1, cup=2.
        object_states = self.root_state_tensor[
            self.object_actor_indices
        ]

        object_positions = (
            object_states[..., 0:3]
            - self.env_origins.unsqueeze(1)
        )

        # Only fork and cup are policy-observed.
        # Each contributes 13 values:
        # position (3), quaternion (4), linear velocity (3),
        # angular velocity (3).
        movable_object_states = torch.cat(
            (
                object_positions[:, 1:3],
                object_states[:, 1:3, 3:13],
            ),
            dim=-1,
        ).flatten(start_dim=1)

        hand_pos = self.rigid_body_states[
            :, self.hand_handle, 0:3
        ]
        hand_pos = hand_pos - self.env_origins

        dof_pos_scaled = (
            2.0
            * (self.franka_dof_pos - self.franka_dof_lower_limits)
            / (
                self.franka_dof_upper_limits
                - self.franka_dof_lower_limits
            )
            - 1.0
        )

        self.obs_buf = torch.cat(
            (
                dof_pos_scaled,
                self.franka_dof_vel * self.dof_vel_scale,
                hand_pos,
                movable_object_states,
            ),
            dim=-1,
        )

        return self.obs_buf

    def _basic_placement_validity(self):
        """Preference-neutral validity check for fork and cup."""

        states = self.root_state_tensor[
            self.object_actor_indices
        ]

        positions = (
            states[..., 0:3]
            - self.env_origins.unsqueeze(1)
        )
        quaternions = states[..., 3:7]

        linear_speeds = torch.linalg.vector_norm(
            states[..., 7:10], dim=-1
        )
        angular_speeds = torch.linalg.vector_norm(
            states[..., 10:13], dim=-1
        )

        # Only the movable objects must be inside the target region.
        inside = (
            (positions[..., 0] >= self.target_x_min)
            & (positions[..., 0] <= self.target_x_max)
            & (positions[..., 1] >= self.target_y_min)
            & (positions[..., 1] <= self.target_y_max)
        )

        # Check object uprightness.
        local_up = torch.zeros(
            (self.num_envs, self.NUM_OBJECTS, 3),
            device=self.device,
        )
        local_up[..., 2] = 1.0

        world_up = quat_apply(
            quaternions.reshape(-1, 4),
            local_up.reshape(-1, 3),
        )
        world_up = world_up.view(
            self.num_envs, self.NUM_OBJECTS, 3
        )

        upright = (
            world_up[..., 2] >= self.upright_cos_threshold
        )

        # Check that objects have settled.
        settled = (
            (linear_speeds <= self.max_linear_speed)
            & (angular_speeds <= self.max_angular_speed)
        )

        # Separation checks use the fixed plate as a reference.
        plate_pos = positions[:, 0]
        fork_pos = positions[:, 1]
        cup_pos = positions[:, 2]

        plate_fork_distance = torch.linalg.vector_norm(
            plate_pos - fork_pos, dim=-1
        )
        plate_cup_distance = torch.linalg.vector_norm(
            plate_pos - cup_pos, dim=-1
        )
        fork_cup_distance = torch.linalg.vector_norm(
            fork_pos - cup_pos, dim=-1
        )

        plate_fork_ok = (
            plate_fork_distance >= self.min_plate_fork_distance
        )
        plate_cup_ok = (
            plate_cup_distance >= self.min_plate_cup_distance
        )
        fork_cup_ok = (
            fork_cup_distance >= self.min_fork_cup_distance
        )

        no_overlap = (
            plate_fork_ok & plate_cup_ok & fork_cup_ok
        )

        # Plate index 0 is fixed and is not required to be inside
        # the target region or included in the movable-object checks.
        movable_objects_valid = (
            inside[:, 1:3].all(dim=-1)
            & upright[:, 1:3].all(dim=-1)
            & settled[:, 1:3].all(dim=-1)
        )

        return movable_objects_valid & no_overlap

    def compute_reward(self, actions):
        # This is a task-validity metric, not a preference reward.
        # Eureka's generated reward remains responsible for optimizing
        # the behavior selected by the human preference feedback.
        valid = self._basic_placement_validity()

        self.success_hold_count = torch.where(
            valid,
            self.success_hold_count + 1,
            torch.zeros_like(self.success_hold_count),
        )

        success = (
            self.success_hold_count >= self.success_hold_steps
        )

        timeout = (
            self.progress_buf >= self.max_episode_length - 1
        )

        self.reset_buf[:] = (
            success | timeout
        ).to(self.reset_buf.dtype)

        self.successes[:] = torch.maximum(
            self.successes,
            success.to(self.successes.dtype),
        )

        self.gt_rew_buf[:] = success.to(
            self.gt_rew_buf.dtype
        )

        self.consecutive_successes[:] = self.successes.mean()

        self.extras["gt_reward"] = self.gt_rew_buf.mean()
        self.extras["successes"] = self.successes
        self.extras["consecutive_successes"] = (
            self.consecutive_successes.mean()
        )

    def reset_idx(self, env_ids):
        if env_ids.numel() == 0:
            return

        env_ids_long = env_ids.to(
            dtype=torch.long, device=self.device
        )
        env_ids_int32 = env_ids_long.to(dtype=torch.int32)

        # Reset Franka to its fixed initial joint configuration.
        robot_pos = tensor_clamp(
            self.franka_default_dof_pos.unsqueeze(0).expand(
                len(env_ids_long), -1
            ),
            self.franka_dof_lower_limits,
            self.franka_dof_upper_limits,
        )

        self.franka_dof_pos[env_ids_long, :] = robot_pos
        self.franka_dof_vel[env_ids_long, :] = 0.0

        self.franka_dof_targets[
            env_ids_long, :self.num_franka_dofs
        ] = robot_pos

        # Reset only the movable objects: fork and cup.
        # The fixed plate is deliberately left untouched.
        selected_object_indices = self.object_actor_indices[
            env_ids_long, 1:3
        ]

        self.root_state_tensor[selected_object_indices] = (
            self.default_object_states[env_ids_long, 1:3]
        )

        flat_object_indices = (
            selected_object_indices.reshape(-1).to(torch.int32)
        )

        self.gym.set_actor_root_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.root_state_tensor),
            gymtorch.unwrap_tensor(flat_object_indices),
            flat_object_indices.numel(),
        )

        # Reset Franka DOF targets and states.
        selected_franka_indices = (
            self.franka_actor_indices[env_ids_long].to(torch.int32)
        )

        self.gym.set_dof_position_target_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.franka_dof_targets),
            gymtorch.unwrap_tensor(selected_franka_indices),
            selected_franka_indices.numel(),
        )

        self.gym.set_dof_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.dof_state),
            gymtorch.unwrap_tensor(selected_franka_indices),
            selected_franka_indices.numel(),
        )

        self.success_hold_count[env_ids_long] = 0
        self.progress_buf[env_ids_long] = 0
        self.reset_buf[env_ids_long] = 0
        self.successes[env_ids_long] = 0.0

    def pre_physics_step(self, actions):
        self.actions = actions.clone().to(self.device)

        targets = (
            self.franka_dof_targets[:, :self.num_franka_dofs]
            + self.franka_dof_speed_scales
            * self.dt
            * self.actions
            * self.action_scale
        )

        self.franka_dof_targets[
            :, :self.num_franka_dofs
        ] = tensor_clamp(
            targets,
            self.franka_dof_lower_limits,
            self.franka_dof_upper_limits,
        )

        self.gym.set_dof_position_target_tensor(
            self.sim,
            gymtorch.unwrap_tensor(self.franka_dof_targets),
        )

    def post_physics_step(self):
        self.progress_buf += 1

        env_ids = self.reset_buf.nonzero(
            as_tuple=False
        ).squeeze(-1)

        if env_ids.numel() > 0:
            self.reset_idx(env_ids)

        self.compute_observations()
        self.compute_reward(self.actions)
