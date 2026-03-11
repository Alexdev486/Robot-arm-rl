"""
training/train.py
=================
Main PPO training loop for the robot arm environment.

Usage (from project root, with venv active):
    python -m training.train
    python -m training.train --timesteps 300000 --seed 42

Checkpoints are saved to models/ every TRAINING_CONFIG['save_interval'] steps.
Logs (CSV) are saved to logs/training_log.csv.
"""

from __future__ import annotations

import os
if os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "wayland")
    os.environ.setdefault("QT_LOGGING_RULES", "qt.qpa.wayland=false")

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np

from agent.rl_agent import PPOAgent
from config.config import PPO_CONFIG, TRAINING_CONFIG
from env.robot_arm_env import RobotArmEnv


def train(
    total_timesteps: int | None = None,
    seed: int = 0,
    render: bool = False,
    resume: str | None = None,
) -> PPOAgent:
    """
    Run PPO training loop.

    Parameters
    ----------
    total_timesteps : total env steps (overrides config if provided)
    seed            : random seed for reproducibility
    render          : if True, render every episode (slow)
    resume          : path to a checkpoint to resume/fine-tune from

    Returns
    -------
    Trained PPOAgent.
    """
    cfg = TRAINING_CONFIG
    total_timesteps = total_timesteps or cfg["total_timesteps"]

    # ---- Setup directories ----
    Path(cfg["models_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["logs_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["plots_dir"]).mkdir(parents=True, exist_ok=True)

    # ---- Environment & agent ----
    render_mode = "human" if render else None
    env = RobotArmEnv(render_mode=render_mode)
    env.action_space.seed(seed)
    agent = PPOAgent()

    if resume:
        agent.load(resume)
        print(f"  ✓ Resumed from {resume}")
        # Lower LR slightly for fine-tuning to avoid destabilising a good policy
        for pg in agent.optimizer.param_groups:
            pg["lr"] = min(pg["lr"], 1e-4)

    # ---- Logging ----
    log_path = os.path.join(cfg["logs_dir"], "training_log.csv")
    log_fields = [
        "timestep", "episode", "ep_reward", "ep_length",
        "ep_distance", "success", "policy_loss", "value_loss", "entropy",
    ]
    log_file = open(log_path, "w", newline="")
    writer = csv.DictWriter(log_file, fieldnames=log_fields)
    writer.writeheader()

    # ---- State trackers ----
    state, _ = env.reset(seed=seed)
    state = agent.observe(state)   # initialise obs normaliser with first obs
    episode_reward = 0.0
    episode_length = 0
    episode_num = 0
    last_distance = 0.0

    # Running stats for console output
    recent_rewards: list[float] = []
    recent_success: list[bool] = []

    policy_loss = value_loss = entropy = 0.0
    start_time = time.time()

    print(f"\n{'='*60}")
    print(f"  Robot Arm RL — PPO Training")
    print(f"  Total timesteps : {total_timesteps:,}")
    print(f"  Buffer size     : {PPO_CONFIG['buffer_size']}")
    print(f"  Device          : {agent.device}")
    print(f"{'='*60}\n")

    for t in range(1, total_timesteps + 1):
        # ---- Collect one transition ----
        # observe() updates RunningMeanStd stats and returns normalised obs
        action, log_prob, value = agent.select_action(state)
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        # Store normalised state in buffer (normalisation happens inside store_experience)
        agent.store_experience(state, action, log_prob, reward, done, value)
        # Update obs normaliser with the new observation
        next_state = agent.observe(next_state)

        episode_reward += reward
        episode_length += 1
        last_distance = info["distance"]
        state = next_state

        # ---- End of episode ----
        if done:
            recent_rewards.append(episode_reward)
            recent_success.append(info.get("success", False))
            episode_num += 1

            raw_state, _ = env.reset()
            state = agent.observe(raw_state)
            episode_reward = 0.0
            episode_length = 0

        # ---- PPO update when buffer is full ----
        if agent.buffer.is_full():
            # LR annealing: decay linearly to 0 over training
            if agent.anneal_lr:
                progress_remaining = max(0.0, 1.0 - t / total_timesteps)
                agent.update_learning_rate(progress_remaining)

            # Entropy annealing: decay entropy_coef → entropy_coef_end over training.
            # This prevents the policy from re-randomising after finding a good solution.
            if agent.anneal_entropy:
                agent.update_entropy_coef(t / total_timesteps)

            stats = agent.update_policy(state)
            policy_loss = stats["policy_loss"]
            value_loss = stats["value_loss"]
            entropy = stats["entropy"]

        # ---- Logging (every log_interval steps) ----
        if t % cfg["log_interval"] == 0 and recent_rewards:
            mean_reward = np.mean(recent_rewards[-50:])
            success_rate = np.mean(recent_success[-50:]) * 100
            elapsed = time.time() - start_time
            fps = t / elapsed

            print(
                f"[{t:>9,}/{total_timesteps:,}] "
                f"ep={episode_num:>5} | "
                f"reward={mean_reward:>8.2f} | "
                f"success={success_rate:>5.1f}% | "
                f"π_loss={policy_loss:.4f} | "
                f"v_loss={value_loss:.4f} | "
                f"entropy={entropy:.3f} | "
                f"FPS={fps:.0f}"
            )

            writer.writerow({
                "timestep": t,
                "episode": episode_num,
                "ep_reward": mean_reward,
                "ep_length": episode_length,
                "ep_distance": last_distance,
                "success": int(info.get("success", False)),
                "policy_loss": policy_loss,
                "value_loss": value_loss,
                "entropy": entropy,
            })
            log_file.flush()

        # ---- Checkpointing ----
        if t % cfg["save_interval"] == 0:
            ckpt_path = os.path.join(cfg["models_dir"], f"ppo_checkpoint_{t}.pt")
            agent.save(ckpt_path)
            print(f"  ✓ Checkpoint saved → {ckpt_path}")

    # ---- Save final model ----
    final_path = os.path.join(cfg["models_dir"], "ppo_final.pt")
    agent.save(final_path)
    print(f"\n  ✓ Final model saved → {final_path}")

    log_file.close()
    env.close()

    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"  Training complete in {total_time/60:.1f} min")
    print(f"  Episodes         : {episode_num}")
    if recent_rewards:
        print(f"  Final mean reward: {np.mean(recent_rewards[-100:]):.2f}")
        print(f"  Final success %  : {np.mean(recent_success[-100:])*100:.1f}%")
    print(f"{'='*60}\n")

    return agent


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PPO on Robot Arm environment")
    parser.add_argument("--timesteps", type=int, default=None, help="Total env steps")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--render", action="store_true", help="Render during training")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from")
    args = parser.parse_args()

    train(total_timesteps=args.timesteps, seed=args.seed, render=args.render, resume=args.resume)
