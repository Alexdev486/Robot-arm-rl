"""
agent/rl_agent.py
=================
PPO (Proximal Policy Optimization) agent with GAE advantage estimation
and RunningMeanStd observation normalisation.

Key components:
    RunningMeanStd – online mean/variance tracker for obs normalisation.
    RolloutBuffer  – stores (state, action, log_prob, reward, done, value)
                     tuples for a fixed number of env steps before each
                     policy update.
    PPOAgent       – wraps PolicyNetwork, fills the buffer, normalises
                     observations, and performs the PPO update (multiple
                     epochs with mini-batch SGD).

Algorithm sketch
----------------
1. Collect T env steps (rollout); normalise observations online.
2. Compute returns and GAE advantages.
3. For K epochs, iterate over mini-batches and update:
       L = L_clip - c1·L_value + c2·L_entropy
4. Clear buffer and repeat.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from agent.policy_network import PolicyNetwork
from config.config import NETWORK_CONFIG, PPO_CONFIG


# ---------------------------------------------------------------------------
# Running statistics for observation normalisation
# ---------------------------------------------------------------------------

class RunningMeanStd:
    """
    Online Welford estimator of mean and variance.

    Used to normalise observations so every input feature has zero mean
    and unit variance from the network's perspective.  This is critical
    for PPO in continuous control: without it the critic sees inputs on
    wildly different scales and learns slowly.
    """

    def __init__(self, shape: tuple = ()):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var  = np.ones(shape,  dtype=np.float64)
        self.count = 1e-4   # small prior avoids division by zero at start

    def update(self, x: np.ndarray) -> None:
        """Update statistics from a batch of observations (shape [N, dim])."""
        batch_mean  = x.mean(axis=0)
        batch_var   = x.var(axis=0)
        batch_count = x.shape[0]
        self._update_moments(batch_mean, batch_var, batch_count)

    def update_single(self, x: np.ndarray) -> None:
        """Update from a single observation (shape [dim])."""
        self._update_moments(x, np.zeros_like(x), 1)

    def _update_moments(self, batch_mean, batch_var, batch_count):
        delta     = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean  = self.mean + delta * batch_count / tot_count
        m_a       = self.var * self.count
        m_b       = batch_var * batch_count
        m_2       = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        self.mean  = new_mean
        self.var   = m_2 / tot_count
        self.count = tot_count

    def normalize(self, x: np.ndarray) -> np.ndarray:
        """Return (x - mean) / std, clipped to ±10 for stability."""
        normed = (x - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(normed, -10.0, 10.0).astype(np.float32)

    def state_dict(self) -> dict:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, d: dict) -> None:
        self.mean  = d["mean"]
        self.var   = d["var"]
        self.count = d["count"]


# ---------------------------------------------------------------------------
# Rollout buffer
# ---------------------------------------------------------------------------

class RolloutBuffer:
    """Fixed-size buffer that stores one rollout of environment transitions."""

    def __init__(self, buffer_size: int, state_dim: int, action_dim: int):
        self.buffer_size = buffer_size
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.reset()

    def reset(self) -> None:
        self.states    = np.zeros((self.buffer_size, self.state_dim),  dtype=np.float32)
        self.actions   = np.zeros((self.buffer_size, self.action_dim), dtype=np.float32)
        self.log_probs = np.zeros((self.buffer_size, 1),               dtype=np.float32)
        self.rewards   = np.zeros((self.buffer_size, 1),               dtype=np.float32)
        self.dones     = np.zeros((self.buffer_size, 1),               dtype=np.float32)
        self.values    = np.zeros((self.buffer_size, 1),               dtype=np.float32)
        self._ptr = 0

    def add(
        self,
        state:    np.ndarray,
        action:   np.ndarray,
        log_prob: float,
        reward:   float,
        done:     bool,
        value:    float,
    ) -> None:
        assert self._ptr < self.buffer_size, "Buffer is full."
        self.states[self._ptr]    = state
        self.actions[self._ptr]   = action
        self.log_probs[self._ptr] = log_prob
        self.rewards[self._ptr]   = reward
        self.dones[self._ptr]     = float(done)
        self.values[self._ptr]    = value
        self._ptr += 1

    def is_full(self) -> bool:
        return self._ptr >= self.buffer_size

    def compute_returns_and_advantages(
        self,
        last_value: float,
        gamma:      float,
        gae_lambda: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute discounted returns and GAE advantages.

        Parameters
        ----------
        last_value : bootstrap value for the step after the last stored step
        gamma      : discount factor
        gae_lambda : smoothing factor λ for GAE

        Returns
        -------
        returns    : shape (T, 1)
        advantages : shape (T, 1)  – normalised in update_policy()
        """
        advantages = np.zeros_like(self.rewards)
        gae = 0.0
        for t in reversed(range(self.buffer_size)):
            next_value = last_value if t == self.buffer_size - 1 else self.values[t + 1]
            delta = (
                self.rewards[t]
                + gamma * next_value * (1.0 - self.dones[t])
                - self.values[t]
            )
            gae = delta + gamma * gae_lambda * (1.0 - self.dones[t]) * gae
            advantages[t] = gae

        returns = advantages + self.values
        return returns, advantages


# ---------------------------------------------------------------------------
# PPO agent
# ---------------------------------------------------------------------------

class PPOAgent:
    """
    PPO agent for continuous action spaces.

    Improvements over baseline:
    - RunningMeanStd observation normalisation (critical for stable learning)
    - target_kl removed (was causing π_loss ≈ 0 after 200k steps)
    - entropy_coef=0.01 prevents premature policy collapse
    - anneal_lr disabled so learning continues at full rate until the end

    Parameters
    ----------
    device : 'cpu' | 'cuda' | 'mps'  (auto-detected if not provided)
    """

    def __init__(self, device: str | None = None):
        cfg_net = NETWORK_CONFIG
        cfg_ppo = PPO_CONFIG

        self.state_dim:    int   = cfg_net["state_dim"]
        self.action_dim:   int   = cfg_net["action_dim"]
        self.gamma:        float = cfg_ppo["gamma"]
        self.gae_lambda:   float = cfg_ppo["gae_lambda"]
        self.clip_epsilon: float = cfg_ppo["clip_epsilon"]
        self.value_coef:   float = cfg_ppo["value_coef"]
        self.entropy_coef: float = cfg_ppo["entropy_coef"]
        self.max_grad_norm:float = cfg_ppo["max_grad_norm"]
        self.ppo_epochs:   int   = cfg_ppo["ppo_epochs"]
        self.batch_size:   int   = cfg_ppo["batch_size"]
        self.buffer_size:  int   = cfg_ppo["buffer_size"]
        self.anneal_lr:        bool  = cfg_ppo.get("anneal_lr", False)
        self._initial_lr:      float = cfg_ppo["learning_rate"]
        self.anneal_entropy:   bool  = cfg_ppo.get("anneal_entropy", False)
        self._entropy_coef_end:float = cfg_ppo.get("entropy_coef_end", 0.001)
        self._initial_entropy: float = cfg_ppo["entropy_coef"]
        # target_kl removed — it was stopping policy updates too early

        self._obs_normalize: bool = cfg_net.get("obs_normalize", True)

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.policy    = PolicyNetwork().to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=self._initial_lr)
        self.buffer    = RolloutBuffer(self.buffer_size, self.state_dim, self.action_dim)

        # Observation normaliser (tracks stats from env observations)
        self.obs_rms = RunningMeanStd(shape=(self.state_dim,))

        # Diagnostics logged during training
        self.train_stats: dict[str, float] = {}

    # ------------------------------------------------------------------
    # Observation normalisation
    # ------------------------------------------------------------------

    def _normalize_obs(self, obs: np.ndarray) -> np.ndarray:
        """Normalise a single observation using the running statistics."""
        if not self._obs_normalize:
            return obs
        return self.obs_rms.normalize(obs)

    def observe(self, obs: np.ndarray) -> np.ndarray:
        """
        Update running stats with a new observation and return the
        normalised version.  Call this every time the env returns an obs.
        """
        if self._obs_normalize:
            self.obs_rms.update_single(obs)
        return self._normalize_obs(obs)

    # ------------------------------------------------------------------
    # Learning-rate annealing
    # ------------------------------------------------------------------

    def update_learning_rate(self, progress_remaining: float) -> None:
        """Linearly anneal LR from initial to 0 as training progresses."""
        new_lr = self._initial_lr * progress_remaining
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = new_lr

    def update_entropy_coef(self, progress: float) -> None:
        """
        Linearly anneal entropy_coef from initial to entropy_coef_end.

        Parameters
        ----------
        progress : float in [0, 1] — fraction of total_timesteps elapsed
        """
        self.entropy_coef = self._initial_entropy + (
            self._entropy_coef_end - self._initial_entropy
        ) * min(progress, 1.0)

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    @torch.no_grad()
    def select_action(
        self, state: np.ndarray
    ) -> tuple[np.ndarray, float, float]:
        """
        Sample action from the current policy.

        Expects a RAW (unnormalised) observation — normalisation is done
        here before passing to the network.

        Returns
        -------
        action   : np.ndarray  [action_dim]
        log_prob : float
        value    : float
        """
        norm_state = self._normalize_obs(state)
        state_t = torch.FloatTensor(norm_state).unsqueeze(0).to(self.device)
        action_t, log_prob_t, _, value_t = self.policy.get_action_and_value(state_t)
        action   = action_t.squeeze(0).cpu().numpy()
        log_prob = log_prob_t.squeeze().item()
        value    = value_t.squeeze().item()
        return action, log_prob, value

    def store_experience(
        self,
        state:    np.ndarray,
        action:   np.ndarray,
        log_prob: float,
        reward:   float,
        done:     bool,
        value:    float,
    ) -> None:
        """Add a (normalised) transition to the rollout buffer."""
        norm_state = self._normalize_obs(state)
        self.buffer.add(norm_state, action, log_prob, reward, done, value)

    # ------------------------------------------------------------------
    # Policy update
    # ------------------------------------------------------------------

    def update_policy(self, last_state: np.ndarray) -> dict[str, float]:
        """
        Run PPO update on the filled rollout buffer.

        Parameters
        ----------
        last_state : RAW observation after the last stored step (bootstrap)

        Returns
        -------
        Dictionary of training statistics for logging.
        """
        norm_last = self._normalize_obs(last_state)
        with torch.no_grad():
            last_state_t = torch.FloatTensor(norm_last).unsqueeze(0).to(self.device)
            last_value   = self.policy.get_value(last_state_t).squeeze().item()

        # Update obs normaliser from all states in the buffer (batch update)
        if self._obs_normalize:
            self.obs_rms.update(self.buffer.states)

        returns, advantages = self.buffer.compute_returns_and_advantages(
            last_value, self.gamma, self.gae_lambda
        )

        # Convert buffer to tensors (states are already normalised)
        states_t       = torch.FloatTensor(self.buffer.states).to(self.device)
        actions_t      = torch.FloatTensor(self.buffer.actions).to(self.device)
        old_log_probs_t= torch.FloatTensor(self.buffer.log_probs).to(self.device)
        returns_t      = torch.FloatTensor(returns).to(self.device)
        advantages_t   = torch.FloatTensor(advantages).to(self.device)

        # Normalise advantages across the full rollout
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

        dataset = TensorDataset(
            states_t, actions_t, old_log_probs_t, returns_t, advantages_t
        )
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        total_policy_loss = 0.0
        total_value_loss  = 0.0
        total_entropy     = 0.0
        n_updates         = 0

        for _ in range(self.ppo_epochs):
            for batch in loader:
                b_states, b_actions, b_old_log_probs, b_returns, b_advantages = batch

                _, new_log_probs, entropy, new_values = self.policy.get_action_and_value(
                    b_states, b_actions
                )

                log_ratio = new_log_probs - b_old_log_probs
                ratio     = log_ratio.exp()

                # Clipped surrogate objective
                surr1 = ratio * b_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * b_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_loss = nn.functional.mse_loss(new_values, b_returns)

                # Entropy bonus (negative because we maximise entropy)
                entropy_loss = -entropy.mean()

                loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss  += value_loss.item()
                total_entropy     += (-entropy_loss).item()
                n_updates         += 1

        self.buffer.reset()

        self.train_stats = {
            "policy_loss": total_policy_loss / max(n_updates, 1),
            "value_loss":  total_value_loss  / max(n_updates, 1),
            "entropy":     total_entropy     / max(n_updates, 1),
        }
        return self.train_stats

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Save policy weights, optimiser state, and obs normaliser."""
        torch.save(
            {
                "policy_state_dict":    self.policy.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "obs_rms":              self.obs_rms.state_dict(),
                "entropy_coef":         self.entropy_coef,
            },
            path,
        )

    def load(self, path: str) -> None:
        """Load policy weights, optimiser state, and obs normaliser."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(checkpoint["policy_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "obs_rms" in checkpoint:
            self.obs_rms.load_state_dict(checkpoint["obs_rms"])
        if "entropy_coef" in checkpoint:
            self.entropy_coef = checkpoint["entropy_coef"]
        self.policy.to(self.device)

