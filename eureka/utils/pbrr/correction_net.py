import torch
import torch.nn as nn


class CorrectionNet(nn.Module):
    """
    Transition-dependent additive reward correction:

        g(s, a, s') -> scalar

    `state_dim` is the dimension of the state representation supplied by the
    task adapter. It need not be the policy's observation dimension, provided
    the adapter consistently supplies the same representation during
    training, preference fitting, and final policy optimization.
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        if state_dim <= 0 or action_dim <= 0:
            raise ValueError("state_dim and action_dim must be positive.")

        input_dim = 2 * state_dim + action_dim
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.initialize_zero()

    def initialize_zero(self) -> None:
        # Initially, r_total = r_proxy exactly.
        final_layer = self.network[-1]
        nn.init.zeros_(final_layer.weight)
        nn.init.zeros_(final_layer.bias)

    def forward(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        next_observations: torch.Tensor,
    ) -> torch.Tensor:
        if observations.shape[:-1] != actions.shape[:-1]:
            raise ValueError("State and action batch dimensions must match.")
        if observations.shape[:-1] != next_observations.shape[:-1]:
            raise ValueError("Current and next-state batch dimensions must match.")

        x = torch.cat((observations, actions, next_observations), dim=-1)
        return self.network(x).squeeze(-1)

    def trajectory_correction(self, trajectory, gamma: float) -> torch.Tensor:
        corrections = self(
            trajectory.observations,
            trajectory.actions,
            trajectory.next_observations,
        ).reshape(-1)

        discounts = torch.pow(
            torch.as_tensor(
                gamma, device=corrections.device, dtype=corrections.dtype
            ),
            torch.arange(
                corrections.numel(),
                device=corrections.device,
                dtype=corrections.dtype,
            ),
        )
        return torch.sum(discounts * corrections)

    def corrected_reward(
        self,
        proxy_reward: torch.Tensor,
        observations: torch.Tensor,
        actions: torch.Tensor,
        next_observations: torch.Tensor,
    ) -> torch.Tensor:
        return proxy_reward + self(
            observations, actions, next_observations
        )
