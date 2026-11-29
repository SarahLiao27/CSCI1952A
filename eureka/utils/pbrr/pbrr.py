
import logging
from pathlib import Path

import torch

from .correction_net import CorrectionNet
from .pbrr_training import fit_correction
from .policy_training import (
    collect_preferences,
    collect_trajectories,
    train_policy,
)
from .preference_data import PreferenceDataset


def _save_checkpoint(
    path,
    correction,
    state_dim,
    action_dim,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "state_dict": correction.state_dict(),
            "state_dim": int(state_dim),
            "action_dim": int(action_dim),
        },
        path,
    )

    return path


def run_pbrr(
    cfg,
    proxy_reward_path,
    reference_checkpoint,
    backend,
    preference_collector,
    workspace_dir,
):
    """
    One-shot PBRR workflow.

    1. Initialize zero correction.
    2. Train a proxy-reward policy for trajectory collection.
    3. Collect trajectories from the proxy policy.
    4. Collect trajectories from the reference policy.
    5. Gather human comparisons between both trajectory sets.
    6. Fit the correction model exactly once.
    7. Save and return the correction checkpoint.

    Final policy training and evaluation are handled by Eureka
    after the corrected reward artifact is generated.
    """

    workspace_dir = Path(workspace_dir)
    proxy_reward_path = Path(proxy_reward_path)
    reference_checkpoint = Path(reference_checkpoint)

    if not proxy_reward_path.is_file():
        raise FileNotFoundError(
            "Eureka proxy reward not found: {}".format(proxy_reward_path)
        )

    if not reference_checkpoint.is_file():
        raise FileNotFoundError(
            "Reference policy checkpoint not found: {}".format(
                reference_checkpoint
            )
        )

    if preference_collector is None:
        raise ValueError(
            "A human preference collector must be supplied."
        )

    state_dim = int(backend.state_dim)
    action_dim = int(backend.action_dim)
    device = torch.device(backend.device)

    workspace_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # 1. Initialize correction model.
    # Zero initialization ensures that initially:
    # r_total = r_proxy.
    # ---------------------------------------------------------

    correction = CorrectionNet(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=int(cfg.hidden_dim),
    ).to(device)

    checkpoint_dir = workspace_dir / "pbrr_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    initial_checkpoint = _save_checkpoint(
        checkpoint_dir / "correction_initial.pt",
        correction,
        state_dim,
        action_dim,
    )

    logging.info("Starting one-shot PBRR.")
    logging.info("Proxy reward: %s", proxy_reward_path)

    # ---------------------------------------------------------
    # 2. Train a policy using the original Eureka reward.
    # The zero correction means this is proxy-only training.
    # ---------------------------------------------------------

    collection_dir = workspace_dir / "pbrr_collection"

    proxy_policy_checkpoint = train_policy(
        backend=backend,
        proxy_reward_path=proxy_reward_path,
        correction_checkpoint=initial_checkpoint,
        output_dir=collection_dir / "proxy_policy",
        cfg=cfg,
    )

    # ---------------------------------------------------------
    # 3. Collect trajectories from the Eureka proxy policy.
    # ---------------------------------------------------------

    proxy_trajectories = collect_trajectories(
        backend=backend,
        checkpoint=proxy_policy_checkpoint,
        proxy_reward_path=proxy_reward_path,
        num_trajectories=cfg.trajectories_per_policy,
        output_dir=collection_dir / "proxy_trajectories",
    )

    if not proxy_trajectories:
        raise RuntimeError(
            "No trajectories collected from the Eureka proxy policy."
        )

    # ---------------------------------------------------------
    # 4. Collect trajectories from the reference policy.
    # The reference checkpoint remains fixed.
    # ---------------------------------------------------------

    reference_trajectories = collect_trajectories(
        backend=backend,
        checkpoint=reference_checkpoint,
        proxy_reward_path=proxy_reward_path,
        num_trajectories=cfg.trajectories_per_policy,
        output_dir=collection_dir / "reference_trajectories",
    )

    if not reference_trajectories:
        raise RuntimeError(
            "No trajectories collected from the reference policy."
        )

    logging.info(
        "Collected %d proxy trajectories and %d reference trajectories.",
        len(proxy_trajectories),
        len(reference_trajectories),
    )

    # ---------------------------------------------------------
    # 5. Gather human preferences.
    # The annotator receives both trajectory collections.
    # ---------------------------------------------------------

    preferences = collect_preferences(
        current_trajectories=proxy_trajectories,
        reference_trajectories=reference_trajectories,
        preference_collector=preference_collector,
        iteration=0,
        output_dir=collection_dir / "human_preferences",
    )

    if not preferences:
        raise RuntimeError(
            "The human preference collector returned no preferences."
        )

    dataset = PreferenceDataset()
    dataset.extend(preferences)

    logging.info(
        "Collected %d human preference comparisons.",
        len(dataset),
    )

    # ---------------------------------------------------------
    # 6. Fit the correction model exactly once.
    # ---------------------------------------------------------

    correction, metrics = fit_correction(
        cfg=cfg,
        preference_dataset=dataset,
        correction=correction,
        device=device,
    )

    logging.info("One-shot PBRR fitting metrics: %s", metrics)

    # ---------------------------------------------------------
    # 7. Save final correction checkpoint.
    # ---------------------------------------------------------

    final_checkpoint = _save_checkpoint(
        checkpoint_dir / "correction_final.pt",
        correction,
        state_dim,
        action_dim,
    )

    logging.info(
        "One-shot PBRR completed. Correction checkpoint: %s",
        final_checkpoint,
    )

    return final_checkpoint
