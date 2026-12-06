"""Validate completed rollout artifacts before registering them or resuming."""
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from .tasks import profile


def load_rollout(directory, seed, steps, checkpoint, task="Humanoid"):
    contract = profile(task)
    directory = Path(directory)
    metadata = json.loads((directory / "rollout.json").read_text())
    if (metadata.get("schema") != contract["schema"] or metadata.get("seed") != seed
            or metadata.get("steps") != steps or metadata.get("max_steps") != steps
            or metadata.get("checkpoint") != str(checkpoint)):
        raise ValueError("Rollout metadata does not match the requested recording")
    features = np.asarray(metadata["features"], dtype=float)

    expected_feature_count = 2 * len(contract["features"]) + 2
    if features.shape != (expected_feature_count,) or not np.isfinite(features).all():
        raise ValueError(
            f"Rollout features must contain {expected_feature_count} finite values "
            f"for task {task}"
        )
    # if features.shape != (18,) or not np.isfinite(features).all():
    #     raise ValueError("Rollout features must contain 18 finite values")

    dt = float(metadata["dt"])
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Invalid simulation timestep")
    with np.load(directory / "transitions.npz", allow_pickle=False) as data:
        for key, width in (("states", contract["state_size"]), ("next_states", contract["state_size"]),
                           ("actions", contract["actions"]), ("observations", contract["observations"]),
                           ("next_observations", contract["observations"])):
            values = data[key]
            if values.shape != (steps, width) or not np.isfinite(values).all():
                raise ValueError(f"Incomplete or nonfinite transition field {key}")
        for key in ("proxy_rewards", "dones", "episode_ids"):
            if data[key].shape != (steps,) or not np.isfinite(data[key]).all():
                raise ValueError(f"Incomplete transition field {key}")
        if int(data["seed"]) != seed or not np.isclose(float(data["dt"]), dt):
            raise ValueError("Transition seed or timestep mismatch")
    with imageio.get_reader(str(directory / "rollout.mp4"), format="ffmpeg") as video:
        if video.count_frames() != steps:
            raise ValueError("Video frame count does not match the transitions")
        fps = float(video.get_meta_data()["fps"])
        if fps <= 0 or not np.isclose(steps / fps, steps * dt, atol=0.05):
            raise ValueError("Video timing does not match the simulation")
    return metadata
