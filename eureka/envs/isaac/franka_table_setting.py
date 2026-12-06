"""Franka table-setting task with fixed initial object poses.

This first implementation intentionally keeps preference-dependent layout out of
its ground-truth success predicate. It checks only basic placement validity:
objects are in the designated tabletop region, upright, settled, and separated.

The task follows the VecTask API and the position-controlled Franka setup used by
FrankaCabinet. It reports the environment's basic validity signal as
extras['gt_reward'], matching the custom Eureka task convention in the supplied
FrankaCabinet implementation.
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
    NUM_OBS = 60
    NUM_ACTIONS = 9

    def __init__(self, cfg, rl_device, sim_device, graphics_device_id,
                 headless, virtual_screen_capture, force_render):
        self.cfg = cfg
        env_cfg = self.cfg["env"]

        self.max_episode_length = int(env_cfg["episodeLength"])
        self.action_scale = float(env_cfg["actionScale"])
        self.dof_vel_scale = float(env_cfg["dofVelocityScale"])
        self.aggregate_mode = int(env_cfg.get("aggregateMode", 3))
        self.debug_viz = bool(env_cfg.get("enableDebugVis", False))
        self.dt = float(self.cfg.get("sim", {}).get("dt", 1.0 / 60.0))
        self.up_axis_idx = 2

        # Fixed local-frame geometry. Coordinates are relative to each Isaac Gym env.
        self.table_length = float(env_cfg["table"]["length"])
        self.table_width = float(env_cfg["table"]["width"])
        self.table_thickness = float(env_cfg["table"]["thickness"])
        self.table_center = tuple(float(v) for v in env_cfg["table"]["center"])
        self.table_top_z = self.table_center[2] + self.table_thickness / 2.0

        self.target_x_min = float(env_cfg["targetRegion"]["xMin"])
        self.target_x_max = float(env_cfg["targetRegion"]["xMax"])
        self.target_y_min = float(env_cfg["targetRegion"]["yMin"])
        self.target_y_max = float(env_cfg["targetRegion"]["yMax"])

        self.success_hold_steps = int(env_cfg.get("successHoldSteps", 10))
        self.max_linear_speed = float(env_cfg.get("maxLinearSpeed", 0.10))
        self.max_angular_speed = float(env_cfg.get("maxAngularSpeed", 0.80))
        self.upright_cos_threshold = float(env_cfg.get("uprightCosThreshold", 0.90))
        self.min_plate_fork_distance = float(env_cfg.get("minPlateForkDistance", 0.17))
        self.min_plate_cup_distance = float(env_cfg.get("minPlateCupDistance", 0.16))
        self.min_fork_cup_distance = float(env_cfg.get("minForkCupDistance", 0.12))

        self.cfg["env"]["numObservations"] = self.NUM_OBS
        self.cfg["env"]["numActions"] = self.NUM_ACTIONS

        super().__init__(config=self.cfg, rl_device=rl_device, sim_device=sim_device,
                         graphics_device_id=graphics_device_id, headless=headless,
                         virtual_screen_capture=virtual_screen_capture,
                         force_render=force_render)

        # Acquire simulation tensors after VecTask has created all environments.
        actor_root_state_tensor = self.gym.acquire_actor_root_state_tensor(self.sim)
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        rigid_body_tensor = self.gym.acquire_rigid_body_state_tensor(self.sim)

        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        self.root_state_tensor = gymtorch.wrap_tensor(actor_root_state_tensor)
        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        self.rigid_body_states = gymtorch.wrap_tensor(rigid_body_tensor).view(
            self.num_envs, -1, 13)

        self.num_dofs = self.gym.get_sim_dof_count(self.sim) // self.num_envs
        self.franka_dof_state = self.dof_state.view(self.num_envs, self.num_dofs, 2)
        self.franka_dof_pos = self.franka_dof_state[..., 0]
        self.franka_dof_vel = self.franka_dof_state[..., 1]

        self.franka_default_dof_pos = to_torch(
            [1.157, -1.066, -0.155, -2.239, -1.841, 1.003, 0.469, 0.035, 0.035],
            device=self.device)
        self.franka_dof_targets = torch.zeros(
            (self.num_envs, self.num_dofs), dtype=torch.float, device=self.device)
        self.actions = torch.zeros(
            (self.num_envs, self.NUM_ACTIONS), dtype=torch.float, device=self.device)

        # These are simulator-domain actor indices, not per-env actor offsets.
        self.franka_actor_indices = torch.as_tensor(
            self._franka_actor_indices, dtype=torch.int32, device=self.device)
        self.object_actor_indices = torch.as_tensor(
            self._object_actor_indices, dtype=torch.long, device=self.device)

        # Preserve each env's world-space initial object state (including env offset).
        self.default_object_states = self.root_state_tensor[
            self.object_actor_indices].clone()
        self.env_origins = to_torch(self._env_origins, device=self.device)

        self.success_hold_count = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device)
        self.successes = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.consecutive_successes = torch.zeros(1, dtype=torch.float, device=self.device)
        self.gt_rew_buf = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        self.compute_observations()

    def create_sim(self):
        self.sim_params.up_axis = gymapi.UP_AXIS_Z
        self.sim_params.gravity.x = 0.0
        self.sim_params.gravity.y = 0.0
        self.sim_params.gravity.z = -9.81
        self.sim = super().create_sim(
            self.device_id, self.graphics_device_id, self.physics_engine,
            self.sim_params)
        self._create_ground_plane()
        self._create_envs(
            self.num_envs, self.cfg["env"]["envSpacing"],
            int(np.sqrt(self.num_envs)))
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
        asset_root = os.path.normpath(os.path.join(task_dir, asset_cfg["assetRoot"]))
        franka_asset_file = asset_cfg["assetFileNameFranka"]
        fork_asset_file = asset_cfg["assetFileNameFork"]
        cup_asset_file = asset_cfg["assetFileNameCup"]

        # Franka: retain the cabinet task's fixed-base, position-control setup.
        franka_options = gymapi.AssetOptions()
        franka_options.flip_visual_attachments = True
        franka_options.fix_base_link = True
        franka_options.collapse_fixed_joints = True
        franka_options.disable_gravity = True
        franka_options.thickness = 0.001
        franka_options.default_dof_drive_mode = gymapi.DOF_MODE_POS
        franka_options.use_mesh_materials = True
        franka_asset = self.gym.load_asset(
            self.sim, asset_root, franka_asset_file, franka_options)

        # The table is a fixed box. The plate is a dynamic cylinder. Fork and cup
        # are small URDF assemblies whose fixed joints collapse to single bodies.
        table_options = gymapi.AssetOptions()
        table_options.fix_base_link = True
        table_options.disable_gravity = True
        table_options.density = 700.0
        table_asset = self.gym.create_box(
            self.sim, self.table_length, self.table_width,
            self.table_thickness, table_options)

        object_options = gymapi.AssetOptions()
        object_options.fix_base_link = False
        object_options.disable_gravity = False
        object_options.collapse_fixed_joints = True
        object_options.default_dof_drive_mode = gymapi.DOF_MODE_NONE
        object_options.density = 500.0
        object_options.armature = 0.001
        plate_radius = float(self.cfg["env"]["objects"]["plateRadius"])
        plate_height = float(self.cfg["env"]["objects"]["plateHeight"])
        plate_asset = self.gym.create_cylinder(
            self.sim, plate_radius, plate_height, object_options)
        fork_asset = self.gym.load_asset(
            self.sim, asset_root, fork_asset_file, object_options)
        cup_asset = self.gym.load_asset(
            self.sim, asset_root, cup_asset_file, object_options)

        self.num_franka_bodies = self.gym.get_asset_rigid_body_count(franka_asset)
        self.num_franka_dofs = self.gym.get_asset_dof_count(franka_asset)
        if self.num_franka_dofs != 9:
            raise RuntimeError(
                "Expected the supplied Franka asset to expose 9 DOFs; "
                f"found {self.num_franka_dofs}.")

        franka_dof_stiffness = to_torch(
            [400, 400, 400, 400, 400, 400, 400, 1.0e6, 1.0e6],
            dtype=torch.float, device=self.device)
        franka_dof_damping = to_torch(
            [80, 80, 80, 80, 80, 80, 80, 1.0e2, 1.0e2],
            dtype=torch.float, device=self.device)
        franka_dof_props = self.gym.get_asset_dof_properties(franka_asset)
        lower_limits, upper_limits = [], []
        for dof_index in range(self.num_franka_dofs):
            franka_dof_props["driveMode"][dof_index] = gymapi.DOF_MODE_POS
            if self.physics_engine == gymapi.SIM_PHYSX:
                franka_dof_props["stiffness"][dof_index] = franka_dof_stiffness[dof_index]
                franka_dof_props["damping"][dof_index] = franka_dof_damping[dof_index]
            else:
                franka_dof_props["stiffness"][dof_index] = 7000.0
                franka_dof_props["damping"][dof_index] = 50.0
            lower_limits.append(franka_dof_props["lower"][dof_index])
            upper_limits.append(franka_dof_props["upper"][dof_index])
        franka_dof_props["effort"][7] = 200.0
        franka_dof_props["effort"][8] = 200.0
        self.franka_dof_lower_limits = to_torch(lower_limits, device=self.device)
        self.franka_dof_upper_limits = to_torch(upper_limits, device=self.device)
        self.franka_dof_speed_scales = torch.ones_like(self.franka_dof_lower_limits)
        self.franka_dof_speed_scales[[7, 8]] = 0.1

        franka_start_pose = gymapi.Transform()
        franka_start_pose.p = gymapi.Vec3(1.0, 0.0, 0.0)
        franka_start_pose.r = gymapi.Quat(0.0, 0.0, 1.0, 0.0)

        table_pose = gymapi.Transform()
        table_pose.p = gymapi.Vec3(*self.table_center)

        # All three objects start on the same far-side strip of the tabletop.
        # Their initial poses are fixed in every episode and every environment.
        start_x = float(self.cfg["env"]["initialObjectX"])
        start_ys = [float(v) for v in self.cfg["env"]["initialObjectY"]]
        if len(start_ys) != self.NUM_OBJECTS:
            raise ValueError("initialObjectY must contain [plate, fork, cup] y values.")

        plate_pose = gymapi.Transform()
        plate_pose.p = gymapi.Vec3(
            start_x, start_ys[0], self.table_top_z + plate_height / 2.0)
        fork_pose = gymapi.Transform()
        fork_pose.p = gymapi.Vec3(start_x, start_ys[1], self.table_top_z + 0.003)
        cup_pose = gymapi.Transform()
        cup_pose.p = gymapi.Vec3(start_x, start_ys[2], self.table_top_z)

        # Actor aggregation bounds.
        body_counts = [
            self.gym.get_asset_rigid_body_count(a)
            for a in (franka_asset, table_asset, plate_asset, fork_asset, cup_asset)
        ]
        shape_counts = [
            self.gym.get_asset_rigid_shape_count(a)
            for a in (franka_asset, table_asset, plate_asset, fork_asset, cup_asset)
        ]
        max_agg_bodies = sum(body_counts)
        max_agg_shapes = sum(shape_counts)

        self.envs = []
        self.frankas = []
        self._franka_actor_indices = []
        self._object_actor_indices = []
        self._env_origins = []

        for env_index in range(num_envs):
            env_ptr = self.gym.create_env(self.sim, lower, upper, num_per_row)
            origin = self.gym.get_env_origin(env_ptr)
            self._env_origins.append([origin.x, origin.y, origin.z])

            if self.aggregate_mode >= 1:
                self.gym.begin_aggregate(
                    env_ptr, max_agg_bodies, max_agg_shapes, True)

            franka_actor = self.gym.create_actor(
                env_ptr, franka_asset, franka_start_pose, "franka", env_index, 1, 0)
            self.gym.set_actor_dof_properties(
                env_ptr, franka_actor, franka_dof_props)

            table_actor = self.gym.create_actor(
                env_ptr, table_asset, table_pose, "table", env_index, 2, 0)
            plate_actor = self.gym.create_actor(
                env_ptr, plate_asset, plate_pose, "plate", env_index, 0, 0)
            fork_actor = self.gym.create_actor(
                env_ptr, fork_asset, fork_pose, "fork", env_index, 0, 0)
            cup_actor = self.gym.create_actor(
                env_ptr, cup_asset, cup_pose, "cup", env_index, 0, 0)

            self._franka_actor_indices.append(
                self.gym.get_actor_index(env_ptr, franka_actor, gymapi.DOMAIN_SIM))
            self._object_actor_indices.append([
                self.gym.get_actor_index(env_ptr, plate_actor, gymapi.DOMAIN_SIM),
                self.gym.get_actor_index(env_ptr, fork_actor, gymapi.DOMAIN_SIM),
                self.gym.get_actor_index(env_ptr, cup_actor, gymapi.DOMAIN_SIM),
            ])

            if self.aggregate_mode >= 1:
                self.gym.end_aggregate(env_ptr)
            self.envs.append(env_ptr)
            self.frankas.append(franka_actor)

        self.hand_handle = self.gym.find_actor_rigid_body_handle(
            self.envs[0], self.frankas[0], "panda_link7")
        self.lfinger_handle = self.gym.find_actor_rigid_body_handle(
            self.envs[0], self.frankas[0], "panda_leftfinger")
        self.rfinger_handle = self.gym.find_actor_rigid_body_handle(
            self.envs[0], self.frankas[0], "panda_rightfinger")

    def compute_observations(self):
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        object_states = self.root_state_tensor[self.object_actor_indices]
        object_positions = object_states[..., 0:3] - self.env_origins.unsqueeze(1)
        object_features = torch.cat(
            (object_positions, object_states[..., 3:13]), dim=-1).flatten(start_dim=1)

        hand_pos = self.rigid_body_states[:, self.hand_handle, 0:3]
        hand_pos = hand_pos - self.env_origins
        dof_pos_scaled = (
            2.0 * (self.franka_dof_pos - self.franka_dof_lower_limits)
            / (self.franka_dof_upper_limits - self.franka_dof_lower_limits) - 1.0
        )
        self.obs_buf = torch.cat((
            dof_pos_scaled,
            self.franka_dof_vel * self.dof_vel_scale,
            hand_pos,
            object_features,
        ), dim=-1)
        return self.obs_buf

    def _basic_placement_validity(self):
        """Preference-neutral validity predicate; no left/right or handle-facing rule."""
        states = self.root_state_tensor[self.object_actor_indices]
        positions = states[..., 0:3] - self.env_origins.unsqueeze(1)
        quaternions = states[..., 3:7]
        linear_speeds = torch.linalg.vector_norm(states[..., 7:10], dim=-1)
        angular_speeds = torch.linalg.vector_norm(states[..., 10:13], dim=-1)

        inside = (
            (positions[..., 0] >= self.target_x_min)
            & (positions[..., 0] <= self.target_x_max)
            & (positions[..., 1] >= self.target_y_min)
            & (positions[..., 1] <= self.target_y_max)
        )

        local_up = torch.zeros(
            (self.num_envs, self.NUM_OBJECTS, 3), device=self.device)
        local_up[..., 2] = 1.0
        world_up = quat_apply(quaternions.reshape(-1, 4), local_up.reshape(-1, 3))
        world_up = world_up.view(self.num_envs, self.NUM_OBJECTS, 3)
        upright = world_up[..., 2] >= self.upright_cos_threshold

        settled = (
            (linear_speeds <= self.max_linear_speed)
            & (angular_speeds <= self.max_angular_speed)
        )

        plate_pos, fork_pos, cup_pos = positions[:, 0], positions[:, 1], positions[:, 2]
        plate_fork_ok = torch.linalg.vector_norm(plate_pos - fork_pos, dim=-1) >= self.min_plate_fork_distance
        plate_cup_ok = torch.linalg.vector_norm(plate_pos - cup_pos, dim=-1) >= self.min_plate_cup_distance
        fork_cup_ok = torch.linalg.vector_norm(fork_pos - cup_pos, dim=-1) >= self.min_fork_cup_distance
        no_overlap = plate_fork_ok & plate_cup_ok & fork_cup_ok

        return inside.all(dim=-1) & upright.all(dim=-1) & settled.all(dim=-1) & no_overlap

    def compute_reward(self, actions):
        # This is a task-validity metric, not a preference reward. The Eureka
        # reward-design pipeline remains responsible for the learned reward.
        valid = self._basic_placement_validity()
        self.success_hold_count = torch.where(
            valid, self.success_hold_count + 1,
            torch.zeros_like(self.success_hold_count))
        success = self.success_hold_count >= self.success_hold_steps

        timeout = self.progress_buf >= self.max_episode_length - 1
        self.reset_buf[:] = (success | timeout).to(self.reset_buf.dtype)
        self.successes[:] = torch.maximum(
            self.successes, success.to(self.successes.dtype))
        self.gt_rew_buf[:] = success.to(self.gt_rew_buf.dtype)
        self.consecutive_successes[:] = self.successes.mean()

        # Keep the same reporting contract as the supplied custom cabinet task.
        self.extras["gt_reward"] = self.gt_rew_buf.mean()
        self.extras["successes"] = self.successes
        self.extras["consecutive_successes"] = self.consecutive_successes.mean()

    def reset_idx(self, env_ids):
        if env_ids.numel() == 0:
            return
        env_ids_long = env_ids.to(dtype=torch.long, device=self.device)
        env_ids_int32 = env_ids_long.to(dtype=torch.int32)

        # Fixed Franka start pose: no per-episode joint noise in this first version.
        robot_pos = tensor_clamp(
            self.franka_default_dof_pos.unsqueeze(0).expand(len(env_ids_long), -1),
            self.franka_dof_lower_limits,
            self.franka_dof_upper_limits,
        )
        self.franka_dof_pos[env_ids_long, :] = robot_pos
        self.franka_dof_vel[env_ids_long, :] = 0.0
        self.franka_dof_targets[env_ids_long, :self.num_franka_dofs] = robot_pos

        # Restore all three dynamic object actors to their exact initial root states.
        selected_object_indices = self.object_actor_indices[env_ids_long]
        self.root_state_tensor[selected_object_indices] = self.default_object_states[env_ids_long]
        flat_object_indices = selected_object_indices.reshape(-1).to(torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.root_state_tensor),
            gymtorch.unwrap_tensor(flat_object_indices),
            flat_object_indices.numel(),
        )

        selected_franka_indices = self.franka_actor_indices[env_ids_long].to(torch.int32)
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
            + self.franka_dof_speed_scales * self.dt
            * self.actions * self.action_scale
        )
        self.franka_dof_targets[:, :self.num_franka_dofs] = tensor_clamp(
            targets, self.franka_dof_lower_limits, self.franka_dof_upper_limits)
        self.gym.set_dof_position_target_tensor(
            self.sim, gymtorch.unwrap_tensor(self.franka_dof_targets))

    def post_physics_step(self):
        self.progress_buf += 1
        env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if env_ids.numel() > 0:
            self.reset_idx(env_ids)
        self.compute_observations()
        self.compute_reward(self.actions)
