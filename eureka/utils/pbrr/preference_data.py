from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch


@dataclass
class Trajectory:
    """
    One complete episode (or explicitly defined fixed-length segment).

    All tensor fields have one row per transition:
      observations:      [T, state_dim]
      actions:           [T, action_dim]
      next_observations: [T, state_dim]
      proxy_rewards:     [T] or [T, 1]

    `observations` and `next_observations` must use the same state
    representation that the correction model will receive. They should
    contain the true next state for terminal transitions, not the state
    after an auto-reset.

    Metadata can hold video paths, environment IDs, episode IDs, etc. It
    should not be needed by the PBRR optimizer.
    """
    observations: torch.Tensor
    actions: torch.Tensor
    next_observations: torch.Tensor
    proxy_rewards: torch.Tensor
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        tensors = (
            self.observations,
            self.actions,
            self.next_observations,
            self.proxy_rewards,
        )
        if not all(torch.is_tensor(x) for x in tensors):
            raise TypeError("All trajectory fields must be torch.Tensor objects.")

        if self.observations.ndim != 2:
            raise ValueError("observations must have shape [T, state_dim].")
        if self.actions.ndim != 2:
            raise ValueError("actions must have shape [T, action_dim].")
        if self.next_observations.ndim != 2:
            raise ValueError("next_observations must have shape [T, state_dim].")

        t = self.observations.shape[0]
        if self.actions.shape[0] != t or self.next_observations.shape[0] != t:
            raise ValueError("All trajectory fields must have the same T dimension.")
        if self.proxy_rewards.numel() != t:
            raise ValueError("proxy_rewards must contain exactly one scalar per transition.")
        if self.observations.shape[1] != self.next_observations.shape[1]:
            raise ValueError("observations and next_observations must have the same state_dim.")
        if t == 0:
            raise ValueError("A trajectory must contain at least one transition.")

    @property
    def length(self) -> int:
        return int(self.actions.shape[0])

    def discounted_proxy_return(self, gamma: float) -> torch.Tensor:
        rewards = self.proxy_rewards.reshape(-1)
        discounts = torch.pow(
            torch.as_tensor(gamma, device=rewards.device, dtype=rewards.dtype),
            torch.arange(self.length, device=rewards.device, dtype=rewards.dtype),
        )
        return torch.sum(discounts * rewards)

    def to(self, device: torch.device) -> "Trajectory":
        return Trajectory(
            observations=self.observations.to(device),
            actions=self.actions.to(device),
            next_observations=self.next_observations.to(device),
            proxy_rewards=self.proxy_rewards.to(device),
            metadata=dict(self.metadata),
        )


@dataclass
class Preference:
    """
    Human preference over two trajectories.

    Label convention follows the PBRR paper:
      0.0 = trajectory A is preferred (tau_A ≻ tau_B)
      1.0 = trajectory B is preferred (tau_B ≻ tau_A)
      0.5 = tie

    This convention is intentionally explicit because reversing it silently
    reverses the learned reward correction.
    """
    trajectory_a: Trajectory
    trajectory_b: Trajectory
    label: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.label not in (0.0, 0.5, 1.0):
            raise ValueError("Preference label must be exactly 0.0, 0.5, or 1.0.")


class PreferenceDataset:
    def __init__(self):
        self.preferences: List[Preference] = []

    def add(self, preference: Preference) -> None:
        if not isinstance(preference, Preference):
            raise TypeError("Expected a Preference instance.")
        self.preferences.append(preference)

    def extend(self, preferences) -> None:
        for preference in preferences:
            self.add(preference)

    def __len__(self) -> int:
        return len(self.preferences)

    def get_all(self) -> List[Preference]:
        return list(self.preferences)
