"""Franka table-setting task with a fixed plate and movable fork and cup.

The Franka manipulates a fork and a handleless cup around a fixed plate.
The plate provides a spatial reference for preference-dependent placement.

Ground-truth success checks only basic placement validity:
the fork and cup are inside the designated tabletop region, upright,
settled, released, supported on the tabletop, and separated from each other
and the plate, after both movable objects have been lifted.

Preference-dependent arrangements are intentionally excluded from the
ground-truth success predicate. They are learned through human pairwise
trajectory preferences and the Eureka reward-design pipeline.

The task follows the VecTask API and the position-controlled Franka setup
used by FrankaCabinet.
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

        # Table geometry, expressed in each environment's local coordinates.
        self.table_length = float(env_cfg["table"]["length"])
        self.table_width = float(env_cfg["table"]["width"])
        self.table_thickness = float(env_cfg["table"]["thickness"])
        self.table_center = tuple(
            float(v) for v in env_cfg["table"]["center"]
        )
        self.table_top_z = (
            self.table_center[2] + self.table_thickness / 2.0
        )

        # Valid placement region for the movable objects.
        self.target_x_min = float(env_cfg["targetRegion"]["xMin"])
        self.target_x_max = float(env_cfg["targetRegion"]["xMax"])
        self.target_y_min = float(env_cfg["targetRegion"]["yMin"])
        self.target_y_max = float(env_cfg["targetRegion"]["yMax"])

        self.success_hold_steps = int(
            env_cfg.get("successHoldSteps", 60)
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

        self.support_height_tolerance = float(env_cfg.get("supportHeightTolerance", 0.008))
        self.require_lift = bool(env_cfg.get("requireLift", True))
        self.lift_height = float(env_cfg.get("liftHeight", 0.03))
        self.release_distance = float(env_cfg.get("releaseDistance", 0.06))
        self.success_window = int(env_cfg.get("successWindow", 1000))
        if self.success_window < 1 or self.success_hold_steps < 1:
            raise ValueError("successWindow and successHoldSteps must be positive")

        self.min_plate_fork_distance = float(
            env_cfg.get("minPlateForkDistance", 0.17)
        )
        self.min_plate_cup_distance = float(
            env_cfg.get("minPlateCupDistance", 0.16)
        )
        self.min_fork_cup_distance = float(
            env_cfg.get("minForkCupDistance", 0.12)
        )

        # Tell VecTask and the policy network the observation/action sizes.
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

        # Acquire simulation tensors after VecTask creates the environments.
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

        default_pose = self.cfg["env"].get("robotDefaultDofPos",
            [0.0, -0.6, 0.0, -1.8, 0.0, 1.2, 0.785, 0.04, 0.04])
        if len(default_pose) != 9:
            raise ValueError("robotDefaultDofPos must contain nine joint positions")
        self.franka_default_dof_pos = to_torch(default_pose, device=self.device)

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

        # These are simulator-domain actor indices.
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

        # Object ordering is always:
        #   0 = fixed plate
        #   1 = movable fork
        #   2 = movable cup
        #
        # Keep the initial states for all three objects. The reset function
        # restores only the fork and cup because the plate is fixed.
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

        self.object_lifted = torch.zeros((self.num_envs, 2), dtype=torch.bool, device=self.device)
        self.episode_outcomes = torch.zeros(self.success_window, device=self.device)
        self.outcome_count = 0
        self.outcome_cursor = 0
        self.completed_episodes = 0
        self.successful_episodes = 0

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

        # ------------------------------------------------------------
        # Franka robot
        # ------------------------------------------------------------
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

        # ------------------------------------------------------------
        # Table
        # ------------------------------------------------------------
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

        # ------------------------------------------------------------
        # Fixed plate
        # ------------------------------------------------------------
        # The plate is a static reference object. It is not manipulated
        # by the Franka and must not move during an episode.
        plate_options = gymapi.AssetOptions()
        plate_options.fix_base_link = True
        plate_options.disable_gravity = True
        plate_options.collapse_fixed_joints = True
        plate_options.default_dof_drive_mode = gymapi.DOF_MODE_NONE
        plate_options.density = 500.0

        plate_asset = self.gym.load_asset(
            self.sim,
            asset_root,
            plate_asset_file,
            plate_options,
        )

        # ------------------------------------------------------------
        # Movable fork and cup
        # ------------------------------------------------------------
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

        # ------------------------------------------------------------
        # Franka DOF configuration
        # ------------------------------------------------------------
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
            franka_dof_props["driveMode"][
                dof_index
            ] = gymapi.DOF_MODE_POS

            if self.physics_engine == gymapi.SIM_PHYSX:
                franka_dof_props["stiffness"][
                    dof_index
                ] = franka_dof_stiffness[dof_index]
                franka_dof_props["damping"][
                    dof_index
                ] = franka_dof_damping[dof_index]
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

        # ------------------------------------------------------------
        # Initial actor poses
        # ------------------------------------------------------------
        franka_start_pose = gymapi.Transform()
        franka_start_pose.p = gymapi.Vec3(*self.cfg["env"].get("robotBasePosition", [1.0, 0.0, 0.0]))
        franka_start_pose.r = gymapi.Quat(0.0, 0.0, 1.0, 0.0)

        table_pose = gymapi.Transform()
        table_pose.p = gymapi.Vec3(*self.table_center)

        # All objects start at fixed, deterministic positions.
        plate_x = float(self.cfg["env"]["initialPlateX"])
        plate_y = float(self.cfg["env"]["initialPlateY"])

        movable_x = float(
            self.cfg["env"]["initialMovableObjectX"]
        )
        movable_ys = [
            float(v) for v in self.cfg["env"]["initialMovableObjectY"]
        ]

        if len(movable_ys) != 2:
            raise ValueError(
                "initialObjectY must contain [fork, cup] y values."
            )

        plate_height = float(
            self.cfg["env"]["objects"]["plateHeight"]
        )

        plate_pose = gymapi.Transform()
        plate_pose.p = gymapi.Vec3(
            plate_x,
            plate_y,
            self.table_top_z + plate_height / 2.0,
        )

        fork_pose = gymapi.Transform()
        fork_pose.p = gymapi.Vec3(
            movable_x,
            movable_ys[0],
            self.table_top_z + 0.003,
        )

        cup_pose = gymapi.Transform()
        cup_pose.p = gymapi.Vec3(
            movable_x,
            movable_ys[1],
            self.table_top_z,
        )

        # # All objects start at fixed, deterministic positions.
        # start_x = float(self.cfg["env"]["initialObjectX"])
        # start_ys = [
        #     float(v) for v in self.cfg["env"]["initialObjectY"]
        # ]

        # if len(start_ys) != self.NUM_OBJECTS:
        #     raise ValueError(
        #         "initialObjectY must contain [plate, fork, cup] y values."
        #     )

        # plate_height = float(
        #     self.cfg["env"]["objects"]["plateHeight"]
        # )

        # plate_pose = gymapi.Transform()
        # plate_pose.p = gymapi.Vec3(
        #     start_x,
        #     start_ys[0],
        #     self.table_top_z + plate_height / 2.0,
        # )

        # fork_pose = gymapi.Transform()
        # fork_pose.p = gymapi.Vec3(
        #     start_x,
        #     start_ys[1],
        #     self.table_top_z + 0.003,
        # )

        # cup_pose = gymapi.Transform()
        # cup_pose.p = gymapi.Vec3(
        #     start_x,
        #     start_ys[2],
        #     self.table_top_z,
        # )

        # ------------------------------------------------------------
        # Actor aggregation bounds
        # ------------------------------------------------------------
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

        # ------------------------------------------------------------
        # Create environments and actors
        # ------------------------------------------------------------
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

            table_actor = self.gym.create_actor(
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
                    env_ptr,
                    franka_actor,
                    gymapi.DOMAIN_SIM,
                )
            )

            # Preserve the reward-state ordering: plate, fork, cup.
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

    def _placement_checks(self):
        """Conservative collision bounds in local coordinates; cup uses cylinder bounds."""
        q = self.object_quat
        # World-space axes of each object's local coordinate frame (xyzw quaternions).
        axes = []
        for index in range(3):
            unit = torch.zeros((self.num_envs, 3, 3), device=self.device)
            unit[..., index] = 1.0
            axes.append(quat_apply(q.reshape(-1, 4), unit.reshape(-1, 3)).view(self.num_envs, 3, 3))
        x_axis, y_axis, z_axis = axes
        # Bounds derived from the checked-in URDF collision geometry.
        half = torch.tensor([[0.10, 0.10, 0.006], [0.09125, 0.0105, 0.002],
                             [0.035, 0.035, 0.045]], device=self.device)
        offset = torch.tensor([[0.0, 0.0, 0.0], [0.02875, 0.0, 0.0],
                               [0.0, 0.0, 0.045]], device=self.device)
        centers = self.object_pos + x_axis * offset[:, 0:1] + z_axis * offset[:, 2:3]
        extent = (x_axis.abs() * half[:, 0:1] + y_axis.abs() * half[:, 1:2]
                  + z_axis.abs() * half[:, 2:3])
        # A tilted cylinder's footprint/support differs from its enclosing box.
        extent[:, 2] = (0.035 * torch.sqrt(torch.clamp(1.0 - z_axis[:, 2] ** 2, min=0.0))
                         + 0.045 * z_axis[:, 2].abs())
        bottom = centers[:, 1:3, 2] - extent[:, 1:3, 2]
        supported = (bottom - self.table_top_z).abs() <= self.support_height_tolerance
        on_table = ((centers[:, 1:3, :2] - extent[:, 1:3, :2]
                     >= torch.tensor([self.table_center[0] - self.table_length / 2,
                                      self.table_center[1] - self.table_width / 2], device=self.device)).all(dim=-1)
                    & (centers[:, 1:3, :2] + extent[:, 1:3, :2]
                       <= torch.tensor([self.table_center[0] + self.table_length / 2,
                                        self.table_center[1] + self.table_width / 2], device=self.device)).all(dim=-1))
        pos = self.object_pos[:, 1:3]
        inside = ((pos[..., 0] >= self.target_x_min) & (pos[..., 0] <= self.target_x_max)
                  & (pos[..., 1] >= self.target_y_min) & (pos[..., 1] <= self.target_y_max))
        upright = z_axis[:, 1:3, 2] >= self.upright_cos_threshold
        settled = ((torch.linalg.vector_norm(self.object_lin_vel[:, 1:3], dim=-1) <= self.max_linear_speed)
                   & (torch.linalg.vector_norm(self.object_ang_vel[:, 1:3], dim=-1) <= self.max_angular_speed))
        separated = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        for left, right, distance in ((0, 1, self.min_plate_fork_distance),
                                       (0, 2, self.min_plate_cup_distance),
                                       (1, 2, self.min_fork_cup_distance)):
            delta = (centers[:, left, :2] - centers[:, right, :2]).abs()
            disjoint_bounds = (delta >= extent[:, left, :2] + extent[:, right, :2]).any(dim=-1)
            center_distance = torch.linalg.vector_norm(
                self.object_pos[:, left, :2] - self.object_pos[:, right, :2], dim=-1)
            separated &= disjoint_bounds & (center_distance >= distance)
        released = (torch.linalg.vector_norm(self.gripper_pos[:, None, :] - centers[:, 1:3], dim=-1)
                    >= self.release_distance).all(dim=-1)
        lifted = self.object_lifted.all(dim=-1) if self.require_lift else torch.ones_like(released)
        return {"on_table": (supported & on_table).all(dim=-1), "inside": inside.all(dim=-1),
                "upright": upright.all(dim=-1), "settled": settled.all(dim=-1),
                "separated": separated, "released": released, "lifted": lifted,
                "bottom": bottom}

    def _basic_placement_validity(self):
        checks = self._placement_checks()
        return (checks["on_table"] & checks["inside"] & checks["upright"] & checks["settled"]
                & checks["separated"] & checks["released"] & checks["lifted"])

    def compute_reward(self, actions):
        # Eureka inserts its learned reward at the top of this method.
        # Direct Isaac Gym runs use a sparse validity reward by default.
        checks = self._placement_checks()
        self.object_lifted |= checks["bottom"] > self.table_top_z + self.lift_height
        checks["lifted"] = self.object_lifted.all(dim=-1) if self.require_lift else checks["lifted"]
        valid = (checks["on_table"] & checks["inside"] & checks["upright"] & checks["settled"]
                 & checks["separated"] & checks["released"] & checks["lifted"])
        self.success_hold_count = torch.where(valid, self.success_hold_count + 1,
                                               torch.zeros_like(self.success_hold_count))
        success = self.success_hold_count >= self.success_hold_steps
        timeout = self.progress_buf >= self.max_episode_length - 1
        fallen = (self.object_pos[:, 1:3, 2] < self.table_top_z - 0.15).any(dim=-1)
        self.reset_buf[:] = (success | timeout | fallen).to(self.reset_buf.dtype)
        self.successes[:] = success.to(self.successes.dtype)
        self.gt_rew_buf[:] = self.successes
        if not getattr(self, "eureka_reward", False):
            self.rew_buf[:] = self.gt_rew_buf
        # Count each completed episode once, before its state is reset.
        completed = self.successes[self.reset_buf.bool()]
        count = completed.numel()
        if count:
            self.completed_episodes += count
            self.successful_episodes += int(completed.sum().item())
            recent = completed[-self.success_window:]
            size = recent.numel()
            indices = (torch.arange(size, device=self.device) + self.outcome_cursor) % self.success_window
            self.episode_outcomes[indices] = recent
            self.outcome_cursor = (self.outcome_cursor + size) % self.success_window
            self.outcome_count = min(self.success_window, self.outcome_count + size)
        rate = self.episode_outcomes.sum() / max(1, self.outcome_count)
        self.consecutive_successes[:] = rate
        self.extras["episode_success_rate"] = rate
        self.extras["completed_episodes"] = torch.tensor(float(self.completed_episodes), device=self.device)
        self.extras["gt_reward"] = self.gt_rew_buf.mean()
        self.extras["successes"] = self.successes
        self.extras["consecutive_successes"] = rate
        for name in ("on_table", "inside", "upright", "settled", "separated", "released", "lifted"):
            self.extras["placement_" + name] = checks[name].float().mean()

    def reset_idx(self, env_ids):
        if env_ids.numel() == 0:
            return

        env_ids_long = env_ids.to(
            dtype=torch.long,
            device=self.device,
        )
        env_ids_int32 = env_ids_long.to(
            dtype=torch.int32
        )

        # Reset Franka joints to the same fixed starting configuration.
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

        # Restore only the movable fork and cup.
        # The fixed plate is not reset or moved.
        selected_object_indices = (
            self.object_actor_indices[env_ids_long, 1:3]
        )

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

        self.actions[env_ids_long] = 0.0
        self.object_lifted[env_ids_long] = False
        self.success_hold_count[env_ids_long] = 0
        self.progress_buf[env_ids_long] = 0
        self.reset_buf[env_ids_long] = 0
        self.successes[env_ids_long] = 0.0

    def pre_physics_step(self, actions):
        # Reset before acting so terminal next-observations are preserved.
        self.reset_idx(self.reset_buf.nonzero(as_tuple=False).squeeze(-1))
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

        self.compute_observations()
        self.compute_reward(self.actions)
