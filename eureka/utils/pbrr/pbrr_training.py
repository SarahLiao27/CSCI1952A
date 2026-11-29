from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from .correction_net import CorrectionNet
from .preference_data import Preference, PreferenceDataset, Trajectory


def _proxy_return(trajectory: Trajectory, gamma: float) -> torch.Tensor:
    return trajectory.discounted_proxy_return(gamma)


def _correction_return(
    correction: CorrectionNet,
    trajectory: Trajectory,
    gamma: float,
) -> torch.Tensor:
    return correction.trajectory_correction(trajectory, gamma)


def _proxy_agrees_with_preference(
    preference: Preference,
    gamma: float,
    tie_tolerance: float = 1e-6,
) -> bool:
    """
    PBRR Eq. 3 partitions pairs according to whether the original proxy
    reward's trajectory ranking agrees with the human label.

    Paper convention:
      label 0: A preferred, so proxy_return(A) > proxy_return(B)
      label 1: B preferred, so proxy_return(B) > proxy_return(A)
      label .5: tie, so proxy returns should tie
    """
    a = _proxy_return(preference.trajectory_a, gamma).detach()
    b = _proxy_return(preference.trajectory_b, gamma).detach()
    difference = (b - a).item()

    if preference.label == 0.0:
        return difference < -tie_tolerance
    if preference.label == 1.0:
        return difference > tie_tolerance
    return abs(difference) <= tie_tolerance


def fit_correction(
    cfg,
    preference_dataset: PreferenceDataset,
    correction: CorrectionNet,
    device,
) -> Tuple[CorrectionNet, Dict[str, float]]:
    """
    Update the EXISTING correction model using PBRR's Eq. 3.

    The model is deliberately passed in and updated in place. Reinitializing
    it at every PBRR iteration would discard previous reward repairs.

    Objective:
      L = L_pref(r_proxy + g)
          + lambda_1 * mean_{D+}[g(tau_A)^2 + g(tau_B)^2]
          + lambda_2 * mean_{D-}[
                1{A preferred} g(tau_A)^2
              + 1{B preferred} g(tau_B)^2
            ]

    The preference likelihood is Bradley-Terry. With the dataset label
    convention above, the target probability that A is preferred is 1-label.

    Note: the paper's Appendix E.6 describes an additional normalization of
    the regularization weights by |D+|. The implementation below follows the
    displayed Eq. 3 directly (means over D+ and D- with configurable lambda
    values). If reproducing the appendix's implementation exactly, confirm
    the intended normalization against the paper version used in the study.
    """
    preferences = preference_dataset.get_all()
    if not preferences:
        raise ValueError("Cannot fit the correction model without preferences.")

    gamma = float(cfg.gamma)
    epochs = int(cfg.fit_epochs)
    learning_rate = float(cfg.learning_rate)
    lambda_1 = float(cfg.lambda1)
    lambda_2 = float(cfg.lambda2)

    correction.to(device)
    optimizer = torch.optim.Adam(correction.parameters(), lr=learning_rate)

    # The partition is based on the ORIGINAL proxy reward, not the repaired
    # reward. This partition is fixed for a given accumulated dataset.
    d_plus: List[Preference] = []
    d_minus: List[Preference] = []
    for preference in preferences:
        (d_plus if _proxy_agrees_with_preference(
            preference, gamma, float(getattr(cfg, "tie_tolerance", 1e-6))
        ) else d_minus).append(preference)

    d_plus_ids = {id(preference) for preference in d_plus}
    last_metrics: Dict[str, float] = {}

    for _ in range(epochs):
        optimizer.zero_grad()

        preference_losses = []
        plus_penalties = []
        minus_penalties = []

        for preference in preferences:
            tau_a = preference.trajectory_a.to(device)
            tau_b = preference.trajectory_b.to(device)

            proxy_a = tau_a.discounted_proxy_return(gamma)
            proxy_b = tau_b.discounted_proxy_return(gamma)
            correction_a = correction.trajectory_correction(tau_a, gamma)
            correction_b = correction.trajectory_correction(tau_b, gamma)

            # P(A preferred) = sigmoid(R_A - R_B).
            logit_a_preferred = (proxy_a + correction_a) - (proxy_b + correction_b)
            target_a_preferred = torch.as_tensor(
                1.0 - preference.label,
                dtype=logit_a_preferred.dtype,
                device=device,
            )
            preference_losses.append(
                F.binary_cross_entropy_with_logits(
                    logit_a_preferred, target_a_preferred
                )
            )

            if id(preference) in d_plus_ids:
                plus_penalties.append(correction_a.square() + correction_b.square())
            else:
                # L- penalizes correction on the HUMAN-PREFERRED trajectory,
                # encouraging the repair to reduce reward on the dispreferred
                # trajectory rather than inflate reward on the preferred one.
                if preference.label == 0.0:       # A preferred
                    minus_penalties.append(correction_a.square())
                elif preference.label == 1.0:     # B preferred
                    minus_penalties.append(correction_b.square())
                # For ties, neither trajectory is designated preferred.

        l_pref = torch.stack(preference_losses).mean()
        zero = torch.zeros((), device=device, dtype=l_pref.dtype)
        l_plus = torch.stack(plus_penalties).mean() if plus_penalties else zero
        l_minus = torch.stack(minus_penalties).mean() if minus_penalties else zero

        loss = l_pref + lambda_1 * l_plus + lambda_2 * l_minus
        loss.backward()
        optimizer.step()

        last_metrics = {
            "loss": float(loss.detach().cpu()),
            "preference_loss": float(l_pref.detach().cpu()),
            "l_plus": float(l_plus.detach().cpu()),
            "l_minus": float(l_minus.detach().cpu()),
            "num_preferences": float(len(preferences)),
            "num_d_plus": float(len(d_plus)),
            "num_d_minus": float(len(d_minus)),
        }

    return correction, last_metrics
