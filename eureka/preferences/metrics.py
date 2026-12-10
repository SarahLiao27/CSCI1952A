"""Read completed PPO results without accepting killed or empty runs."""
from pathlib import Path

import numpy as np

from utils.file_utils import load_tensorboard_logs


def read_metrics(log_path, returncode):
    text = Path(log_path).read_text()
    if returncode:
        raise ValueError(f"Training exited with status {returncode}.\n{text[-2500:]}")
    directories = [line.split(":", 1)[1].strip() for line in text.splitlines()
                   if line.startswith("Tensorboard Directory:")]
    if not directories:
        raise ValueError("Training log has no Tensorboard Directory")
    try:
        loaded = load_tensorboard_logs(directories[-1])
    except Exception as exc:
        raise ValueError(f"Could not read TensorBoard results at {directories[-1]}: {exc}") from exc
    metrics = {key: np.asarray(values, dtype=float) for key, values
               in loaded.items() if len(values)}
    score_key = ("episode_success_rate" if "episode_success_rate" in metrics else
                 "consecutive_successes" if "consecutive_successes" in metrics else "gt_reward")
    if score_key not in metrics or not np.isfinite(metrics[score_key]).all():
        raise ValueError("Training has no finite task score")
    correlation = 0.0
    gt, generated = metrics.get("gt_reward"), metrics.get("gpt_reward")
    if gt is not None and generated is not None:
        length = min(len(gt), len(generated))
        if length > 1 and np.std(gt[:length]) > 0 and np.std(generated[:length]) > 0:
            value = np.corrcoef(gt[:length], generated[:length])[0, 1]
            if np.isfinite(value):
                correlation = float(value)
    score = metrics[score_key][-1] if score_key == "episode_success_rate" else np.max(metrics[score_key])
    return metrics, float(score), correlation
