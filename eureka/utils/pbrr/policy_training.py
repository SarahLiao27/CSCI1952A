
from pathlib import Path
from typing import Callable, Optional

from .preference_data import Preference


def train_policy(
    backend,
    proxy_reward_path,
    correction_checkpoint,
    output_dir,
    cfg,
):
    """
    Train a policy using the proxy reward plus the supplied correction.

    During one-shot PBRR collection, the correction checkpoint is
    zero-initialized, so training uses the original Eureka reward.
    """
    return backend.train_policy(
        proxy_reward_path=Path(proxy_reward_path),
        correction_checkpoint=Path(correction_checkpoint),
        output_dir=Path(output_dir),
        max_iterations=int(cfg.max_policy_iterations),
    )


def collect_trajectories(
    backend,
    checkpoint,
    proxy_reward_path,
    num_trajectories,
    output_dir,
):
    """
    Collect complete trajectories from a specified policy.

    The backend must preserve:
      - Current observations
      - Actions
      - True next observations
      - Original Eureka proxy rewards

    Terminal next observations must be captured before vectorized
    environment auto-reset.
    """
    trajectories = backend.collect_trajectories(
        checkpoint=Path(checkpoint),
        proxy_reward_path=Path(proxy_reward_path),
        num_trajectories=int(num_trajectories),
        output_dir=Path(output_dir),
    )

    return trajectories


def collect_preferences(
    current_trajectories,
    reference_trajectories,
    preference_collector: Optional[Callable],
    iteration: int,
    output_dir,
):
    """
    Collect human comparisons between Eureka-policy and reference-policy
    trajectories.

    The human annotation callback receives BOTH trajectory collections.

    It is responsible for:
      - Selecting cross-policy trajectory pairs
      - Presenting paired videos or other trajectory visualizations
      - Collecting human preference labels
      - Returning Preference objects referencing the original trajectories
    """
    if preference_collector is None:
        raise NotImplementedError(
            "A human preference collector must be supplied."
        )

    if not current_trajectories or not reference_trajectories:
        raise ValueError(
            "Both policy trajectory collections must be non-empty."
        )

    preferences = preference_collector(
        current_trajectories=current_trajectories,
        reference_trajectories=reference_trajectories,
        iteration=iteration,
        output_dir=Path(output_dir),
    )

    for preference in preferences:
        if not isinstance(preference, Preference):
            raise TypeError(
                "preference_collector must return Preference objects."
            )

    return preferences
