from abc import ABC, abstractmethod
from pathlib import Path
from typing import List

from .preference_data import Trajectory


class PBRRBackend(ABC):
    """
    Task/simulator boundary for PBRR.

    Implement this interface once for the Isaac Gym / Dexterity training
    stack, with task-specific state extraction delegated to the selected
    environment. The PBRR algorithm itself must not import task classes.

    state_dim/action_dim describe the tensors returned in Trajectory.
    `state_dim` is the PBRR transition-state representation dimension, not
    necessarily the policy observation dimension.
    """

    state_dim: int
    action_dim: int
    device: str

    @abstractmethod
    def train_policy(
        self,
        proxy_reward_path: Path,
        correction_checkpoint: Path,
        output_dir: Path,
        max_iterations: int,
    ) -> Path:
        """Train from scratch (or according to configured policy init) with r_proxy + g."""
        raise NotImplementedError

    @abstractmethod
    def collect_trajectories(
        self,
        checkpoint: Path,
        proxy_reward_path: Path,
        num_trajectories: int,
        output_dir: Path,
    ) -> List[Trajectory]:
        """
        Return complete trajectories with state, action, true next-state, and
        ORIGINAL proxy reward at each transition.

        Preserve terminal next-state before vectorized auto-reset. Do not
        accidentally use the next episode's initial state as next_state.
        """
        raise NotImplementedError

    @abstractmethod
    def make_final_reward_artifact(
        self,
        proxy_reward_path: Path,
        correction_checkpoint: Path,
        output_path: Path,
    ) -> Path:
        """
        Optional export hook. The returned artifact must make the training
        environment evaluate r_proxy(s,a,s') + g(s,a,s').

        This may be a generated wrapper/module or a configuration/checkpoint
        pair understood by the training stack. It is simulator-specific.
        """
        raise NotImplementedError
