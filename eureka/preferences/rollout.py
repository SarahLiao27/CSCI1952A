"""Headless checkpoint playback with matched camera frames and numeric transitions."""
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from isaacgym import gymapi


def record(runner, cfg):
    import torch

    output = Path(cfg.preference_record_dir)
    output.mkdir(parents=True, exist_ok=True)
    player = runner.create_player()
    player.restore(cfg.checkpoint)
    env = player.env
    if env.num_envs != 1:
        raise ValueError("Preference recording requires num_envs=1")
    props = gymapi.CameraProperties()
    props.width, props.height = 640, 480
    camera = env.gym.create_camera_sensor(env.envs[0], props)
    if camera < 0:
        raise RuntimeError("Camera creation failed. Check Vulkan and graphics_device_id.")
    env.reset_idx(torch.tensor([0], device=env.device, dtype=torch.long))
    # Humanoid creates self.actions in pre_physics_step, and observations read it.
    env.pre_physics_step(env.zero_actions())
    env.compute_observations()
    observation = player.env_reset(env)
    player.get_batch_size(observation, 1)
    if player.is_rnn:
        player.init_rnn()
    states, next_states, actions, rewards, dones, observations, next_observations = [], [], [], [], [], [], []
    frame_features = []
    steps = int(cfg.preference_steps)
    dt = env.dt * env.control_freq_inv
    video = output / "rollout.mp4"
    try:
        with imageio.get_writer(str(video), fps=1.0 / dt, codec="libx264") as writer:
            for _ in range(steps):
                state = env.root_states[0].detach().cpu().numpy().copy()
                obs = env.obs_buf[0].detach().cpu().numpy().copy()
                with torch.no_grad():
                    action = player.get_action(observation, True)
                observation, reward, done, _ = player.env_step(env, action)
                after = env.root_states[0].detach().cpu().numpy().copy()
                action_array = action[0].detach().cpu().numpy().copy()
                terminal = bool(done[0])
                states.append(state)
                next_states.append(after)
                observations.append(obs)
                next_observations.append(env.obs_buf[0].detach().cpu().numpy().copy())
                actions.append(action_array)
                rewards.append(float(reward[0]))
                dones.append(terminal)
                qx, qy = after[3:5]
                frame_features.append([
                    float(after[2]), float(after[7]), float(after[8]), float(after[9]),
                    float(np.linalg.norm(after[7:9])), float(1 - 2 * (qx*qx + qy*qy)),
                    float(np.linalg.norm(after[10:13])), float(np.mean(action_array**2)),
                ])
                x, y, z = after[:3]
                env.gym.set_camera_location(
                    camera, env.envs[0], gymapi.Vec3(float(x)+3, float(y)-4, 2.5),
                    gymapi.Vec3(float(x), float(y), max(0.5, float(z))),
                )
                env.gym.fetch_results(env.sim, True)
                env.gym.step_graphics(env.sim)
                env.gym.render_all_camera_sensors(env.sim)
                rgba = env.gym.get_camera_image(env.sim, env.envs[0], camera, gymapi.IMAGE_COLOR)
                writer.append_data(np.asarray(rgba).reshape(props.height, props.width, 4)[..., :3])
                # Humanoid resets at the start of the next step. Stop before that reset.
                if terminal:
                    break
    finally:
        env.gym.destroy_camera_sensor(env.sim, env.envs[0], camera)

    np.savez_compressed(
        output / "transitions.npz", states=np.asarray(states), next_states=np.asarray(next_states),
        observations=np.asarray(observations), next_observations=np.asarray(next_observations),
        actions=np.asarray(actions), proxy_rewards=np.asarray(rewards), dones=np.asarray(dones),
        dt=dt, seed=int(cfg.seed),
    )
    values = np.asarray(frame_features)
    features = np.concatenate([values.mean(0), values.std(0),
                               [len(values) / steps, float(dones[-1])]])
    if not np.isfinite(features).all():
        raise ValueError("Rollout contains nonfinite features")
    metadata = {
        "schema": "humanoid-root-v1", "features": features.tolist(), "seed": int(cfg.seed),
        "steps": len(states), "max_steps": steps, "dt": dt, "terminal": dones[-1],
        "feature_names": [prefix + name for prefix in ("mean_", "std_") for name in
                          ("height", "vx", "vy", "vz", "speed_xy", "upright",
                           "angular_speed", "action_energy")] + ["duration_fraction", "terminal"],
        "checkpoint": str(cfg.checkpoint),
    }
    (output / "rollout.json").write_text(json.dumps(metadata, indent=2))
