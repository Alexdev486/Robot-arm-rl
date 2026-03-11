"""
agent/policy_network.py
=======================
Actor-Critic neural network for PPO.

Architecture:
    - Shared feature extractor: Linear → ReLU → Linear → ReLU
    - Actor head: outputs mean μ and log-std σ of a Gaussian distribution
    - Critic head: outputs scalar state value V(s)

The policy is a diagonal Gaussian: π(a|s) = N(μ(s), diag(σ²(s)))
Actions are sampled and optionally squashed (not squashed here, since the
environment clips them anyway).
"""

import torch
import torch.nn as nn
from torch.distributions import Normal

from config.config import NETWORK_CONFIG


def _init_weights(module: nn.Module, gain: float = 1.0) -> None:
    """Orthogonal initialisation for linear layers (recommended for PPO)."""
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        nn.init.zeros_(module.bias)


class PolicyNetwork(nn.Module):
    """
    Actor-Critic network.

    Parameters
    ----------
    state_dim : int
        Dimension of the observation vector.
    action_dim : int
        Dimension of the action vector.
    hidden_dims : list[int]
        Sizes of hidden layers shared between actor and critic.
    log_std_init : float
        Initial value of log-standard-deviation (learned, per-action).
    """

    def __init__(
        self,
        state_dim: int | None = None,
        action_dim: int | None = None,
        hidden_dims: list[int] | None = None,
        log_std_init: float | None = None,
    ):
        super().__init__()
        cfg = NETWORK_CONFIG
        state_dim = state_dim or cfg["state_dim"]
        action_dim = action_dim or cfg["action_dim"]
        hidden_dims = hidden_dims or cfg["hidden_dims"]
        log_std_init = log_std_init if log_std_init is not None else cfg["log_std_init"]

        self._log_std_min: float = cfg["log_std_min"]
        self._log_std_max: float = cfg["log_std_max"]

        # ---- Shared feature extractor ----
        layers: list[nn.Module] = []
        in_dim = state_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.Tanh()]
            in_dim = h
        self.shared = nn.Sequential(*layers)

        # ---- Actor head ----
        self.actor_mean = nn.Linear(in_dim, action_dim)
        # log_std as a learnable parameter (not state-dependent)
        self.log_std = nn.Parameter(
            torch.full((action_dim,), log_std_init, dtype=torch.float32)
        )

        # ---- Critic head ----
        self.critic = nn.Linear(in_dim, 1)

        # Initialisation
        self.shared.apply(lambda m: _init_weights(m, gain=1.0))
        _init_weights(self.actor_mean, gain=0.01)  # small init → near-uniform policy
        _init_weights(self.critic, gain=1.0)

    # ------------------------------------------------------------------
    # Forward passes
    # ------------------------------------------------------------------

    def forward(self, state: torch.Tensor) -> tuple[Normal, torch.Tensor]:
        """
        Returns (distribution, value).

        Parameters
        ----------
        state : Tensor  [batch, state_dim]

        Returns
        -------
        dist  : Normal distribution over actions
        value : Tensor  [batch, 1]
        """
        features = self.shared(state)
        mean = self.actor_mean(features)
        log_std = torch.clamp(self.log_std, self._log_std_min, self._log_std_max)
        std = log_std.exp().expand_as(mean)
        dist = Normal(mean, std)
        value = self.critic(features)
        return dist, value

    def get_value(self, state: torch.Tensor) -> torch.Tensor:
        """Return only the critic value (used during rollout collection)."""
        features = self.shared(state)
        return self.critic(features)

    def get_action_and_value(
        self, state: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample an action (or evaluate a given one) and return diagnostics.

        Returns
        -------
        action      : sampled (or provided) action
        log_prob    : log π(action|state)
        entropy     : entropy H[π(·|state)]
        value       : V(state)
        """
        dist, value = self.forward(state)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)
        return action, log_prob, entropy, value
