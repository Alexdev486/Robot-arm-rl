"""
evaluation/evaluate.py
======================
Evaluate a trained PPO agent on the robot arm environment.

Usage (from project root, with venv active):
    python -m evaluation.evaluate --model models/ppo_final.pt
    python -m evaluation.evaluate --model models/ppo_final.pt --episodes 50 --render

Metrics reported:
    • Success rate
    • Mean / std of final distance to target
    • Mean episode reward
    • Mean steps to reach goal (successful episodes only)
"""

from __future__ import annotations

import argparse
import os
if os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "wayland")
    os.environ.setdefault("QT_LOGGING_RULES", "qt.qpa.wayland=false")

from pathlib import Path

import numpy as np

from agent.rl_agent import PPOAgent
from config.config import TRAINING_CONFIG
from env.robot_arm_env import RobotArmEnv
from utils.visualization import plot_arm_trajectory, plot_evaluation_results


def evaluate(
    model_path: str,
    num_episodes: int = 20,
    render: bool = False,
    save_plots: bool = True,
    seed: int = 42,
) -> dict:
    """
    Run evaluation episodes and return metrics.

    Parameters
    ----------
    model_path   : path to a saved .pt checkpoint
    num_episodes : number of evaluation episodes
    render       : render arm during evaluation
    save_plots   : save trajectory + summary plots to plots/
    seed         : random seed

    Returns
    -------
    Dictionary with keys:
        success_rate, mean_reward, std_reward, mean_distance, std_distance,
        mean_steps, distances, rewards, steps_list
    """
    cfg = TRAINING_CONFIG

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    render_mode = "human" if render else None
    env = RobotArmEnv(render_mode=render_mode)
    agent = PPOAgent()
    agent.load(model_path)
    agent.policy.eval()

    all_rewards: list[float] = []
    all_distances: list[float] = []
    all_steps: list[int] = []
    successes: list[bool] = []
    example_trajectory: list[dict] | None = None  # store first episode trajectory

    print(f"\n{'='*55}")
    print(f"  Evaluating: {model_path}")
    print(f"  Episodes  : {num_episodes}")
    print(f"{'='*55}")

    for ep in range(num_episodes):
        state, _ = env.reset(seed=seed + ep)
        ep_reward = 0.0
        ep_steps = 0
        trajectory: list[dict] = [{"angles": env._angles.copy()}]

        while True:
            action, _, _ = agent.select_action(state)
            state, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            ep_steps += 1
            trajectory.append({"angles": env._angles.copy()})

            if terminated or truncated:
                break

        success = info.get("success", False)
        distance = info["distance"]

        all_rewards.append(ep_reward)
        all_distances.append(distance)
        successes.append(success)
        if success:
            all_steps.append(ep_steps)

        if ep == 0:
            example_trajectory = trajectory
            example_target = env._target.copy()

        status = "✓" if success else "✗"
        print(
            f"  [{status}] Episode {ep+1:>3}/{num_episodes} | "
            f"reward={ep_reward:>8.2f} | dist={distance:.4f} | steps={ep_steps}"
        )

    env.close()

    # ---- Compute metrics ----
    success_rate = float(np.mean(successes))
    mean_reward = float(np.mean(all_rewards))
    std_reward = float(np.std(all_rewards))
    mean_distance = float(np.mean(all_distances))
    std_distance = float(np.std(all_distances))
    mean_steps = float(np.mean(all_steps)) if all_steps else float("nan")

    print(f"\n{'='*55}")
    print(f"  RESULTS ({num_episodes} episodes)")
    print(f"  Success rate  : {success_rate*100:.1f}%")
    print(f"  Mean reward   : {mean_reward:.2f} ± {std_reward:.2f}")
    print(f"  Mean distance : {mean_distance:.4f} ± {std_distance:.4f}")
    if all_steps:
        print(f"  Mean steps (success) : {mean_steps:.1f}")
    print(f"{'='*55}\n")

    results = {
        "success_rate": success_rate,
        "mean_reward": mean_reward,
        "std_reward": std_reward,
        "mean_distance": mean_distance,
        "std_distance": std_distance,
        "mean_steps": mean_steps,
        "distances": all_distances,
        "rewards": all_rewards,
        "steps_list": all_steps,
    }

    # ---- Plots ----
    if save_plots:
        plots_dir = cfg["plots_dir"]
        Path(plots_dir).mkdir(parents=True, exist_ok=True)

        if example_trajectory is not None:
            from config.config import ENV_CONFIG
            plot_arm_trajectory(
                trajectory=example_trajectory,
                link_lengths=ENV_CONFIG["link_lengths"],
                target=example_target,
                target_threshold=ENV_CONFIG["target_threshold"],
                save_path=os.path.join(plots_dir, "example_trajectory.png"),
            )

        plot_evaluation_results(results, save_dir=plots_dir)

    return results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate PPO agent on Robot Arm")
    parser.add_argument(
        "--model",
        type=str,
        default=os.path.join(TRAINING_CONFIG["models_dir"], "ppo_final.pt"),
        help="Path to model checkpoint",
    )
    parser.add_argument("--episodes", type=int, default=20, help="Number of eval episodes")
    parser.add_argument("--render", action="store_true", help="Render during evaluation")
    parser.add_argument("--no-plots", action="store_true", help="Disable saving plots")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    evaluate(
        model_path=args.model,
        num_episodes=args.episodes,
        render=args.render,
        save_plots=not args.no_plots,
        seed=args.seed,
    )
