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
    # Hands start at x=0.9, y=+/-0.5 and face the door at x=0.
    # Look along -X from behind them, centered between the two palms.
    # Keep the view fixed so candidate motion does not change the framing.
    origin = env.gym.get_env_origin(env.envs[0])
    return ((origin.x + 1.65, origin.y, origin.z + 1.15),
            (origin.x, origin.y, origin.z + 0.75))
