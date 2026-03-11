"""
config/config.py
================
Centralised configuration for the Robot Arm RL project.

All hyper-parameters live here so that every other module can import
them without hard-coding magic numbers.
"""

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
ENV_CONFIG = {
    # Arm geometry
    "num_joints": 2,
    "link_lengths": [1.0, 0.8],          # metres (or arbitrary units)

    # Action magnitude: max angle change per step (radians).
    # Set to 0.5 so the initial Gaussian std (~0.6 rad) covers the action
    # range; this gives ~60% of samples within bounds → proper gradients.
    # As training progresses the std shrinks (log_std_min=-3 → std≈0.05 rad),
    # enabling precise fine-grained control near the target.
    "max_angle_delta": 0.5,

    # Episode termination
    "max_steps": 300,                    # more time per episode (was 200)
    "target_threshold": 0.1,            # success if dist < this value

    # Reward: simple dense signal.
    # reward = -dist/max_reach - time_penalty + success_bonus (on goal reach)
    # No progress_weight — it can be gamed by oscillation.
    "success_bonus": 50.0,              # large bonus drives the agent toward success
    "time_penalty": 0.01,               # small per-step cost incentivises efficiency
    "progress_weight": 0.0,             # disabled — gameable oscillation artefact

    # Rendering
    "render_mode": None,                # None | 'human'
}

# ---------------------------------------------------------------------------
# Neural-network architecture
# ---------------------------------------------------------------------------
# State vector layout (10 dims for a 2-joint arm):
#   cos(θ1), sin(θ1), cos(θ2), sin(θ2)   — joint angles (encoded)
#   ω1, ω2                                — angular velocities (normalised)
#   ee_x, ee_y                            — end-effector position (normalised)
#   target_x, target_y                    — target position (normalised)
NETWORK_CONFIG = {
    "state_dim": 10,
    "action_dim": 2,                     # Δθ per joint
    "hidden_dims": [256, 256],
    "log_std_init": -0.5,               # initial log-std → std ≈ 0.6 rad
    "log_std_min": -3.0,                # min std ≈ 0.05 rad (less restrictive than -4)
    "log_std_max": 0.5,
    "obs_normalize": True,              # RunningMeanStd observation normalisation
}

# ---------------------------------------------------------------------------
# PPO hyper-parameters
# ---------------------------------------------------------------------------
PPO_CONFIG = {
    "learning_rate": 3e-4,
    "gamma": 0.99,                      # discount factor
    "gae_lambda": 0.95,                 # GAE λ
    "clip_epsilon": 0.2,                # PPO clip ratio ε
    "value_coef": 0.5,                  # weight for critic loss
    "entropy_coef": 0.01,              # higher: prevents premature convergence (was 0.003)
    "max_grad_norm": 0.5,              # gradient clipping
    "ppo_epochs": 10,                  # full 10 epochs now that KL early-stop is removed
    "batch_size": 256,
    "buffer_size": 8192,               # larger rollout (was 4096) → lower variance updates
    "target_kl": None,                 # REMOVED — was causing π_loss ≈ 0 after 300k steps
    "anneal_lr": False,                # DISABLED — stable LR avoids learning collapse at end
    # Entropy annealing: decay entropy_coef from entropy_coef to entropy_coef_end
    # over the first half of training.  This prevents the policy from re-randomising
    # after it has found a good solution (the entropy regression we saw at 550k+ steps).
    "anneal_entropy": True,
    "entropy_coef_end": 0.001,        # target entropy coef at end of training
}

# ---------------------------------------------------------------------------
# Training schedule
# ---------------------------------------------------------------------------
TRAINING_CONFIG = {
    "total_timesteps": 2_000_000,      # 4× more steps (was 500k)
    "save_interval": 200_000,          # checkpoint every 200k steps
    "log_interval": 8192,              # log every buffer (matches buffer_size)
    "eval_interval": 200_000,
    "eval_episodes": 20,
    "models_dir": "models",
    "logs_dir": "logs",
    "plots_dir": "plots",
}
