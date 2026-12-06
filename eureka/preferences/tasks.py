"""Task-specific recording contracts, behavior features, and review questions."""


PROFILES = {
    "Humanoid": {
        "schema": "humanoid-root-v2", "state_size": 13, "observations": 108, "actions": 21,
        "question": "Which rollout shows better fast, controlled, upright running?",
        "features": ("height", "vx", "vy", "vz", "speed_xy", "upright",
                     "angular_speed", "action_energy"),
    },
    "ShadowHandDoorCloseInward": {
        "schema": "shadow-hand-door-close-inward-v1",
        "camera_version": "door-front-v1", "camera_horizontal_fov": 60.0,
        "state_size": 29, "observations": 417, "actions": 52,
        "question": "Which rollout closes the inward-open door more smoothly and reliably?",
        "features": ("handle_gap_y", "handle_gap_3d", "left_hand_handle_distance",
                     "right_hand_handle_distance", "door_joint_angle", "door_joint_speed",
                     "action_energy", "hand_joint_speed"),
    },
    "FrankaTableSetting": {
        "schema": "franka-table-setting-root-v1",
        "camera_version": "table-setting-front-v1",
        "camera_horizontal_fov": 60.0,
        "state_size": 39,  # 3 objects x 13 root-state values
        "observations": 60,
        "actions": 9,
        "question": "Which rollout produces a better arrangement of the plate, fork, and cup?",
        "features": (
            "plate_fork_dx",
            "plate_fork_dy",
            "plate_fork_distance",
            "plate_cup_dx",
            "plate_cup_dy",
            "plate_cup_distance",
            "fork_cup_distance",
            "fork_yaw_sin",
            "fork_yaw_cos",
            "cup_handle_toward_plate",
            "plate_upright",
            "fork_upright",
            "cup_upright",
            "mean_linear_speed",
            "mean_angular_speed",
            "action_energy",
        ),
    },
}


def profile(task):
    if task not in PROFILES:
        raise ValueError(f"Preference recording supports {', '.join(PROFILES)}; got {task}")
    return PROFILES[task]


def schema_for_task(task):
    return PROFILES.get(task, {}).get("schema")


def array(tensor):
    return tensor.detach().cpu().numpy().copy()


def reset(env, ids, task):
    if task == "ShadowHandDoorCloseInward":
        env.reset_idx(ids, ids)
    else:
        env.reset_idx(ids)
    env.pre_physics_step(env.zero_actions())
    env.compute_observations()


def state(env, task):
    import numpy as np

    if task == "Humanoid":
        return array(env.root_states[0])
    if task == "FrankaTableSetting":
        # Actor order: plate, fork, cup.
        # Each root state contains position, quaternion, linear velocity,
        # and angular velocity (13 values).
        object_states = array(
            env.root_state_tensor[env.object_actor_indices[0]]
        )
        return object_states.reshape(-1)
    root = array(env.root_state_tensor[env.object_indices[0]])
    return np.concatenate([
        root, array(env.object_dof_pos[0]), array(env.object_dof_vel[0]),
        array(env.left_hand_pos[0]), array(env.right_hand_pos[0]),
        array(env.door_left_handle_pos[0]), array(env.door_right_handle_pos[0]),
    ])


def behavior(env, task, after, action):
    import numpy as np

    if task == "Humanoid":
        qx, qy = after[3:5]
        return [
            after[2], after[7], after[8], after[9], np.linalg.norm(after[7:9]),
            1 - 2 * (qx*qx + qy*qy), np.linalg.norm(after[10:13]), np.mean(action**2),
        ]
    if task == "FrankaTableSetting":
        # Reconstruct the three object root states.
        # Quaternion convention is Isaac Gym's (x, y, z, w).
        objects = np.asarray(after).reshape(3, 13)

        plate, fork, cup = objects

        plate_pos = plate[0:3]
        fork_pos = fork[0:3]
        cup_pos = cup[0:3]

        plate_quat = plate[3:7]
        fork_quat = fork[3:7]
        cup_quat = cup[3:7]

        # Relative object positions. Using differences makes these
        # independent of the environment's world-space offset.
        plate_fork = fork_pos - plate_pos
        plate_cup = cup_pos - plate_pos
        fork_cup = cup_pos - fork_pos

        plate_fork_distance = np.linalg.norm(plate_fork)
        plate_cup_distance = np.linalg.norm(plate_cup)
        fork_cup_distance = np.linalg.norm(fork_cup)

        # Fork yaw, represented as sine/cosine to avoid the angle
        # discontinuity at +/- pi.
        fx, fy, fz, fw = fork_quat
        fork_yaw = np.arctan2(
            2.0 * (fw * fz + fx * fy),
            1.0 - 2.0 * (fy * fy + fz * fz),
        )

        # The cup URDF places its handle along local +X.
        # Rotate that direction into the world frame using the cup yaw.
        cx, cy, cz, cw = cup_quat
        cup_handle_x = 1.0 - 2.0 * (cy * cy + cz * cz)
        cup_handle_y = 2.0 * (cx * cy + cw * cz)
        cup_handle_direction = np.array([cup_handle_x, cup_handle_y])

        # Vector from the cup toward the plate.
        cup_to_plate = plate_pos[:2] - cup_pos[:2]
        cup_to_plate_norm = np.linalg.norm(cup_to_plate)

        # +1 means the handle points toward the plate;
        # -1 means it points away. This is a descriptive feature,
        # not a hard-coded preference.
        if cup_to_plate_norm > 1e-8:
            cup_handle_toward_plate = float(
                np.dot(
                    cup_handle_direction,
                    cup_to_plate / cup_to_plate_norm,
                )
            )
        else:
            cup_handle_toward_plate = 0.0

        # Uprightness: world-space vertical component of each object's
        # local +Z axis. A value near 1 indicates an upright object.
        def upright_score(quat):
            x, y, z, w = quat
            return 1.0 - 2.0 * (x * x + y * y)

        upright_scores = [
            upright_score(plate_quat),
            upright_score(fork_quat),
            upright_score(cup_quat),
        ]

        # Motion features help distinguish stable placements from
        # arrangements that are still sliding or rotating.
        linear_speeds = np.linalg.norm(objects[:, 7:10], axis=1)
        angular_speeds = np.linalg.norm(objects[:, 10:13], axis=1)

        return [
            plate_fork[0],
            plate_fork[1],
            plate_fork_distance,
            plate_cup[0],
            plate_cup[1],
            plate_cup_distance,
            fork_cup_distance,
            np.sin(fork_yaw),
            np.cos(fork_yaw),
            cup_handle_toward_plate,
            *upright_scores,
            np.mean(linear_speeds),
            np.mean(angular_speeds),
            np.mean(action**2),
        ]
    left, right = array(env.door_left_handle_pos[0]), array(env.door_right_handle_pos[0])
    joint_speed = np.concatenate([array(env.shadow_hand_dof_vel[0]),
                                  array(env.shadow_hand_another_dof_vel[0])])
    return [
        abs(left[1] - right[1]), np.linalg.norm(left - right),
        np.linalg.norm(array(env.left_hand_pos[0]) - left),
        np.linalg.norm(array(env.right_hand_pos[0]) - right),
        np.mean(np.abs(array(env.object_dof_pos[0]))),
        np.mean(np.abs(array(env.object_dof_vel[0]))),
        np.mean(action**2), np.mean(np.abs(joint_speed)),
    ]


def camera_pose(env, task, after):
    if task == "Humanoid":
        x, y, z = after[:3]
        return (float(x)+3, float(y)-4, 2.5), (float(x), float(y), max(0.5, float(z)))
    if task == "FrankaTableSetting":
        # Fixed camera relative to the environment origin.
        # The table is centered around local x=0.4, y=0, z=0.56.
        # View from the robot's side of the table, looking toward its center.
        origin = env.gym.get_env_origin(env.envs[0])
        return (
            (origin.x + 1.8, origin.y - 1.5, origin.z + 1.6),
            (origin.x + 0.4, origin.y, origin.z + 0.6),
        )
    # Hands start at x=0.9, y=+/-0.5 and face the door at x=0.
    # Look along -X from behind them, centered between the two palms.
    # Keep the view fixed so candidate motion does not change the framing.
    origin = env.gym.get_env_origin(env.envs[0])
    return ((origin.x + 1.65, origin.y, origin.z + 1.15),
            (origin.x, origin.y, origin.z + 0.75))
