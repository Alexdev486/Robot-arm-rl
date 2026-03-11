"""
env/robot_arm_env.py
====================
Gymnasium environment for a 2-joint planar robot arm.

Kinematics (forward):
    x_ee = L1·cos(θ1) + L2·cos(θ1+θ2)
    y_ee = L1·sin(θ1) + L2·sin(θ1+θ2)

State vector (10 dims):
    [cos(θ1), sin(θ1), cos(θ2), sin(θ2), ω1, ω2, ee_x, ee_y, tgt_x, tgt_y]

Action vector (2 dims):
    [Δθ1, Δθ2]  – clipped to ±max_angle_delta
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from config.config import ENV_CONFIG


class RobotArmEnv(gym.Env):
    """Planar 2-joint robot arm environment compatible with Gymnasium API."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, config: dict | None = None, render_mode: str | None = None):
        super().__init__()
        cfg = config or ENV_CONFIG

        self.num_joints: int = cfg["num_joints"]
        self.link_lengths: list[float] = cfg["link_lengths"]
        self.max_angle_delta: float = cfg["max_angle_delta"]
        self.max_steps: int = cfg["max_steps"]
        self.target_threshold: float = cfg["target_threshold"]
        self.success_bonus: float = cfg["success_bonus"]
        self.time_penalty: float = cfg["time_penalty"]
        self.progress_weight: float = cfg.get("progress_weight", 10.0)
        self.render_mode = render_mode

        # Max reachable radius (used for normalisation)
        self._max_reach = float(sum(self.link_lengths))

        # Observation: 10-dimensional (see module docstring)
        obs_high = np.ones(10, dtype=np.float32) * 2.0  # generous bound
        self.observation_space = spaces.Box(-obs_high, obs_high, dtype=np.float32)

        # Action: continuous Δθ per joint
        act_high = np.full(self.num_joints, self.max_angle_delta, dtype=np.float32)
        self.action_space = spaces.Box(-act_high, act_high, dtype=np.float32)

        # Internal state
        self._angles = np.zeros(self.num_joints, dtype=np.float64)
        self._velocities = np.zeros(self.num_joints, dtype=np.float64)
        self._target = np.zeros(2, dtype=np.float64)
        self._prev_distance: float = 0.0
        self._step_count: int = 0

        # Rendering
        self._fig = None
        self._ax = None

    # ------------------------------------------------------------------
    # Gymnasium interface
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)

        # Random joint angles in [-π, π]
        self._angles = self.np_random.uniform(-np.pi, np.pi, size=self.num_joints)
        self._velocities = np.zeros(self.num_joints, dtype=np.float64)
        self._step_count = 0

        # Random reachable target
        self._target = self._sample_reachable_target()

        # Initialise previous distance for progress reward
        self._prev_distance = self._distance_to_target()

        obs = self._get_obs()
        info = {"distance": self._prev_distance}
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        action = np.clip(action, -self.max_angle_delta, self.max_angle_delta)

        prev_distance = self._prev_distance

        # Simple velocity model: velocity ← action (no inertia for simplicity)
        self._velocities = action.astype(np.float64)
        self._angles = self._angles + self._velocities
        # Wrap angles to [-π, π]
        self._angles = ((self._angles + np.pi) % (2 * np.pi)) - np.pi

        self._step_count += 1

        distance = self._distance_to_target()
        self._prev_distance = distance
        reward, success = self._compute_reward(distance, prev_distance)

        terminated = success
        truncated = self._step_count >= self.max_steps

        obs = self._get_obs()
        info = {
            "distance": distance,
            "success": success,
            "step": self._step_count,
        }

        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        import os
        import matplotlib
        if self._fig is None:
            # Suppress harmless Wayland requestActivate warnings
            os.environ.setdefault("QT_LOGGING_RULES", "qt.qpa.wayland=false")
            # Must set platform BEFORE Qt initialises (first figure creation)
            if os.environ.get("WAYLAND_DISPLAY"):
                os.environ.setdefault("QT_QPA_PLATFORM", "wayland")

            # Switch away from non-interactive Agg if needed
            if matplotlib.get_backend().lower() == "agg":
                for backend in ["Qt5Agg", "TkAgg", "GTK3Agg", "wxAgg"]:
                    try:
                        matplotlib.use(backend)
                        break
                    except Exception:
                        pass

        import matplotlib.pyplot as plt

        if self._fig is None:
            plt.ion()
            self._fig, self._ax = plt.subplots(figsize=(6, 6))
            self._fig.canvas.manager.set_window_title("Robot Arm RL")

        self._ax.cla()
        self._draw_arm(self._ax)
        self._fig.canvas.draw()
        self._fig.canvas.flush_events()
        plt.pause(0.001)
        return None

    def close(self):
        if self._fig is not None:
            import matplotlib.pyplot as plt
            plt.close(self._fig)
            self._fig = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _forward_kinematics(self, angles: np.ndarray) -> tuple[list, np.ndarray]:
        """Return joint positions list and end-effector (x, y)."""
        positions = [np.array([0.0, 0.0])]
        cumulative_angle = 0.0
        for i, (theta, length) in enumerate(zip(angles, self.link_lengths)):
            cumulative_angle += theta
            prev = positions[-1]
            next_pos = prev + length * np.array(
                [np.cos(cumulative_angle), np.sin(cumulative_angle)]
            )
            positions.append(next_pos)
        return positions, positions[-1]

    def _get_obs(self) -> np.ndarray:
        _, ee = self._forward_kinematics(self._angles)
        obs = np.array(
            [
                np.cos(self._angles[0]),
                np.sin(self._angles[0]),
                np.cos(self._angles[1]),
                np.sin(self._angles[1]),
                self._velocities[0] / self.max_angle_delta,  # normalised
                self._velocities[1] / self.max_angle_delta,
                ee[0] / self._max_reach,
                ee[1] / self._max_reach,
                self._target[0] / self._max_reach,
                self._target[1] / self._max_reach,
            ],
            dtype=np.float32,
        )
        return obs

    def _distance_to_target(self) -> float:
        _, ee = self._forward_kinematics(self._angles)
        return float(np.linalg.norm(ee - self._target))

    def _compute_reward(self, distance: float, prev_distance: float) -> tuple[float, bool]:
        """
        Simple dense reward:
          reward = -dist/max_reach   (proximity penalty, range [-1, 0])
                 - time_penalty      (efficiency incentive per step)
                 + success_bonus     (one-time bonus when goal is reached)

        The previous progress-weight term was removed because it could be
        gamed by oscillation (move away → come back → earn reward).
        """
        reward = -distance / self._max_reach - self.time_penalty
        success = distance < self.target_threshold
        if success:
            reward += self.success_bonus
        return reward, success

    def _sample_reachable_target(self) -> np.ndarray:
        """Sample a random (x, y) within the arm's reachable workspace."""
        while True:
            # Polar coords: radius in [min_reach, max_reach]
            min_reach = abs(self.link_lengths[0] - self.link_lengths[1]) + 0.05
            r = self.np_random.uniform(min_reach, self._max_reach * 0.95)
            theta = self.np_random.uniform(-np.pi, np.pi)
            candidate = np.array([r * np.cos(theta), r * np.sin(theta)])
            # Verify reachability via inverse kinematics feasibility check
            if self._is_reachable(candidate):
                return candidate

    def _is_reachable(self, point: np.ndarray) -> bool:
        dist = np.linalg.norm(point)
        L1, L2 = self.link_lengths[0], self.link_lengths[1]
        return abs(L1 - L2) <= dist <= (L1 + L2)

    def _draw_arm(self, ax):
        """Draw arm segments and target on a matplotlib axes."""
        import matplotlib.pyplot as plt

        positions, _ = self._forward_kinematics(self._angles)
        xs = [p[0] for p in positions]
        ys = [p[1] for p in positions]

        ax.plot(xs, ys, "bo-", linewidth=3, markersize=8, label="Arm")
        ax.plot(xs[-1], ys[-1], "r*", markersize=15, label="End-effector")
        ax.plot(self._target[0], self._target[1], "g^", markersize=12, label="Target")
        circle = plt.Circle(
            self._target, self.target_threshold, color="g", fill=False, linestyle="--"
        )
        ax.add_patch(circle)

        lim = self._max_reach * 1.2
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")
        ax.set_title(
            f"Step {self._step_count} | Dist: {self._distance_to_target():.3f}"
        )
