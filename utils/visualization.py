"""
utils/visualization.py
=======================
Matplotlib-based plotting utilities for training analysis and arm animation.

Functions
---------
plot_training_curves  – reward, success-rate, loss curves from the CSV log
plot_arm_trajectory   – animate / save a sequence of arm configurations
plot_evaluation       – bar/box charts for evaluation metrics
"""

from __future__ import annotations

import os
from pathlib import Path

# Force non-interactive Agg backend for file output (avoids Qt/xcb issues).
# Must happen before the first matplotlib.pyplot import.
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


# ---------------------------------------------------------------------------
# Training curves
# ---------------------------------------------------------------------------

def plot_training_curves(
    log_path: str,
    save_dir: str = "plots",
    show: bool = False,
) -> None:
    """
    Read training_log.csv and produce three-panel figure:
        1. Episode reward (rolling mean)
        2. Success rate (rolling mean)
        3. Policy loss & value loss

    Parameters
    ----------
    log_path : path to the CSV produced by training/train.py
    save_dir : directory where the PNG is saved
    show     : if True, call plt.show() (blocks execution)
    """
    import csv

    if not os.path.exists(log_path):
        print(f"[viz] Log not found: {log_path}")
        return

    timesteps, rewards, successes, p_losses, v_losses, entropies = [], [], [], [], [], []

    with open(log_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            timesteps.append(int(row["timestep"]))
            rewards.append(float(row["ep_reward"]))
            successes.append(float(row["success"]) * 100)
            p_losses.append(float(row["policy_loss"]))
            v_losses.append(float(row["value_loss"]))
            entropies.append(float(row["entropy"]))

    if not timesteps:
        print("[viz] Log is empty, nothing to plot.")
        return

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fig.suptitle("PPO Training — Robot Arm RL", fontsize=14, fontweight="bold")

    def smooth(data: list[float], w: int = 5) -> np.ndarray:
        if len(data) < w:
            return np.array(data)
        return np.convolve(data, np.ones(w) / w, mode="valid")

    xs = np.array(timesteps)
    w = min(10, len(xs))
    xs_s = xs[w - 1:] if w > 1 else xs

    # Panel 1 – reward
    axes[0].plot(xs, rewards, alpha=0.3, color="steelblue", linewidth=0.8)
    axes[0].plot(xs_s, smooth(rewards, w), color="steelblue", linewidth=2, label="Reward (smoothed)")
    axes[0].set_ylabel("Episode Reward")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Panel 2 – success rate
    axes[1].plot(xs, successes, alpha=0.3, color="green", linewidth=0.8)
    axes[1].plot(xs_s, smooth(successes, w), color="green", linewidth=2, label="Success % (smoothed)")
    axes[1].set_ylabel("Success Rate (%)")
    axes[1].set_ylim(0, 105)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Panel 3 – losses
    axes[2].plot(xs, p_losses, alpha=0.4, color="crimson", linewidth=0.8)
    axes[2].plot(xs_s, smooth(p_losses, w), color="crimson", linewidth=2, label="Policy loss")
    axes[2].plot(xs, v_losses, alpha=0.4, color="orange", linewidth=0.8)
    axes[2].plot(xs_s, smooth(v_losses, w), color="orange", linewidth=2, label="Value loss")
    axes[2].set_ylabel("Loss")
    axes[2].set_xlabel("Timestep")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    out_path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(out_path, dpi=150)
    print(f"[viz] Training curves saved → {out_path}")
    if show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Arm trajectory
# ---------------------------------------------------------------------------

def plot_arm_trajectory(
    trajectory: list[dict],
    link_lengths: list[float],
    target: np.ndarray,
    target_threshold: float = 0.05,
    save_path: str | None = None,
    show: bool = False,
    title: str = "Robot Arm Trajectory",
) -> None:
    """
    Plot a sequence of arm configurations overlaid on each other.

    Parameters
    ----------
    trajectory      : list of dicts with key 'angles' (np.ndarray [n_joints])
    link_lengths    : list of link lengths
    target          : (x, y) target position
    target_threshold: success radius
    save_path       : if provided, save figure to this path
    show            : display interactively
    title           : figure title
    """
    fig, ax = plt.subplots(figsize=(7, 7))
    max_reach = sum(link_lengths)
    n = len(trajectory)

    cmap = plt.cm.cool
    for i, step in enumerate(trajectory):
        angles = step["angles"]
        alpha = 0.2 + 0.8 * (i / max(n - 1, 1))
        color = cmap(i / max(n - 1, 1))

        positions = [np.array([0.0, 0.0])]
        cumulative = 0.0
        for theta, length in zip(angles, link_lengths):
            cumulative += theta
            positions.append(
                positions[-1] + length * np.array([np.cos(cumulative), np.sin(cumulative)])
            )

        xs = [p[0] for p in positions]
        ys = [p[1] for p in positions]
        ax.plot(xs, ys, "-o", color=color, alpha=alpha, linewidth=1.5, markersize=4)

    # End-effector path
    ee_xs = []
    ee_ys = []
    for step in trajectory:
        angles = step["angles"]
        cumulative = 0.0
        pos = np.array([0.0, 0.0])
        for theta, length in zip(angles, link_lengths):
            cumulative += theta
            pos = pos + length * np.array([np.cos(cumulative), np.sin(cumulative)])
        ee_xs.append(pos[0])
        ee_ys.append(pos[1])

    ax.plot(ee_xs, ee_ys, "r--", linewidth=1.2, alpha=0.7, label="EE path")
    ax.plot(ee_xs[0], ee_ys[0], "bo", markersize=10, label="Start EE")
    ax.plot(ee_xs[-1], ee_ys[-1], "r*", markersize=15, label="Final EE")

    # Target
    ax.plot(target[0], target[1], "g^", markersize=14, label="Target")
    circle = mpatches.Circle(target, target_threshold, color="g", fill=False, linestyle="--")
    ax.add_patch(circle)

    # Colourbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, n))
    plt.colorbar(sm, ax=ax, label="Step")

    lim = max_reach * 1.2
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    ax.set_title(title)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"[viz] Trajectory saved → {save_path}")
    if show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Evaluation summary
# ---------------------------------------------------------------------------

def plot_evaluation_results(
    results: dict,
    save_dir: str = "plots",
    show: bool = False,
) -> None:
    """
    Plot evaluation metrics as a summary figure.

    Parameters
    ----------
    results : dict with keys:
        'success_rate'      – float 0-1
        'mean_distance'     – float (mean final distance across episodes)
        'mean_steps'        – float (mean steps per episode)
        'distances'         – list of final distances (one per episode)
        'rewards'           – list of total rewards per episode
    save_dir : output directory
    show     : display interactively
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle("Evaluation Results — Robot Arm RL", fontsize=14, fontweight="bold")

    # 1. Reward distribution
    axes[0].hist(results.get("rewards", []), bins=20, color="steelblue", edgecolor="white")
    axes[0].set_title("Episode Rewards")
    axes[0].set_xlabel("Total Reward")
    axes[0].set_ylabel("Count")
    axes[0].axvline(np.mean(results.get("rewards", [0])), color="red",
                    linestyle="--", label=f"Mean: {np.mean(results.get('rewards', [0])):.1f}")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 2. Final distance distribution
    axes[1].hist(results.get("distances", []), bins=20, color="coral", edgecolor="white")
    axes[1].set_title("Final Distance to Target")
    axes[1].set_xlabel("Distance")
    axes[1].set_ylabel("Count")
    axes[1].axvline(results.get("mean_distance", 0), color="darkred",
                    linestyle="--", label=f"Mean: {results.get('mean_distance', 0):.3f}")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # 3. Summary bar
    metrics = {
        "Success Rate": results.get("success_rate", 0) * 100,
    }
    bars = axes[2].bar(list(metrics.keys()), list(metrics.values()), color=["green"])
    axes[2].set_ylim(0, 105)
    axes[2].set_title("Performance Summary")
    axes[2].set_ylabel("Value")
    for bar, val in zip(bars, metrics.values()):
        axes[2].text(bar.get_x() + bar.get_width() / 2, val + 1,
                     f"{val:.1f}%", ha="center", fontweight="bold")
    axes[2].grid(True, alpha=0.3, axis="y")

    # Annotate mean steps
    axes[2].text(
        0.5, -0.15,
        f"Mean steps: {results.get('mean_steps', 0):.1f} | "
        f"Mean dist: {results.get('mean_distance', 0):.3f}",
        ha="center", transform=axes[2].transAxes, fontsize=9, color="gray"
    )

    plt.tight_layout()
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    out_path = os.path.join(save_dir, "evaluation_results.png")
    plt.savefig(out_path, dpi=150)
    print(f"[viz] Evaluation results saved → {out_path}")
    if show:
        plt.show()
    plt.close(fig)
