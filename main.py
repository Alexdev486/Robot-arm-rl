"""
main.py
=======
Entry point for the Robot Arm RL project.

Modes
-----
  train    – Run PPO training loop
  eval     – Evaluate a saved checkpoint
  demo     – Render one episode with the trained agent (visual demo)

Usage examples (from project root, with venv active):
    python main.py train
    python main.py train --timesteps 300000 --seed 42
    python main.py eval --model models/ppo_final.pt --episodes 30
    python main.py demo --model models/ppo_final.pt
    python main.py plot --log logs/training_log.csv
"""

from __future__ import annotations

import argparse
import os
import sys

# Configure Qt platform before any import can trigger Qt initialisation.
# On Wayland sessions xcb (X11) is unavailable; use the native Wayland plugin.
if os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "wayland")
    os.environ.setdefault("QT_LOGGING_RULES", "qt.qpa.wayland=false")


def cmd_train(args: argparse.Namespace) -> None:
    from training.train import train
    train(
        total_timesteps=args.timesteps,
        seed=args.seed,
        render=args.render,
        resume=getattr(args, "resume", None),
    )
    # Auto-plot training curves after training finishes
    from utils.visualization import plot_training_curves
    from config.config import TRAINING_CONFIG
    log_path = os.path.join(TRAINING_CONFIG["logs_dir"], "training_log.csv")
    plot_training_curves(log_path, save_dir=TRAINING_CONFIG["plots_dir"])


def cmd_eval(args: argparse.Namespace) -> None:
    from evaluation.evaluate import evaluate
    evaluate(
        model_path=args.model,
        num_episodes=args.episodes,
        render=args.render,
        save_plots=not args.no_plots,
        seed=args.seed,
    )


def cmd_demo(args: argparse.Namespace) -> None:
    """Professional visual demo with dark theme, trajectory trail and stats panel."""
    from utils.demo_visual import run_demo
    run_demo(
        model_path=args.model,
        num_episodes=args.episodes,
        speed=args.speed,
        seed=args.seed,
    )


def cmd_plot(args: argparse.Namespace) -> None:
    from utils.visualization import plot_training_curves
    from config.config import TRAINING_CONFIG
    log_path = args.log or os.path.join(TRAINING_CONFIG["logs_dir"], "training_log.csv")
    plot_training_curves(log_path, save_dir=TRAINING_CONFIG["plots_dir"], show=args.show)


# ---------------------------------------------------------------------------
# CLI definition
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Robot Arm RL — PPO training & evaluation",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- train ----
    p_train = sub.add_parser("train", help="Run PPO training")
    p_train.add_argument("--timesteps", type=int, default=None,
                         help="Total environment steps (default: from config)")
    p_train.add_argument("--seed", type=int, default=0, help="Random seed")
    p_train.add_argument("--render", action="store_true",
                         help="Render environment during training (slow)")
    p_train.add_argument("--resume", type=str, default=None,
                         help="Checkpoint to resume / fine-tune from (path to .pt file)")

    # ---- eval ----
    p_eval = sub.add_parser("eval", help="Evaluate a trained model")
    p_eval.add_argument("--model", type=str, default="models/ppo_final.pt",
                        help="Path to .pt checkpoint")
    p_eval.add_argument("--episodes", type=int, default=20,
                        help="Number of evaluation episodes")
    p_eval.add_argument("--render", action="store_true",
                        help="Render during evaluation")
    p_eval.add_argument("--no-plots", action="store_true",
                        help="Disable plot generation")
    p_eval.add_argument("--seed", type=int, default=42, help="Random seed")

    # ---- demo ----
    p_demo = sub.add_parser("demo", help="Professional visual demo (multi-episode)")
    p_demo.add_argument("--model", type=str, default="models/ppo_final.pt",
                        help="Path to .pt checkpoint")
    p_demo.add_argument("--episodes", type=int, default=5,
                        help="Number of episodes to show (default: 5)")
    p_demo.add_argument("--speed", type=float, default=1.0,
                        help="Playback speed multiplier (1.0=30fps, 2.0=2× faster)")
    p_demo.add_argument("--seed", type=int, default=0, help="Random seed")

    # ---- plot ----
    p_plot = sub.add_parser("plot", help="Plot training curves from log CSV")
    p_plot.add_argument("--log", type=str, default=None,
                        help="Path to training_log.csv (default: logs/training_log.csv)")
    p_plot.add_argument("--show", action="store_true",
                        help="Display plot interactively")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    dispatch = {
        "train": cmd_train,
        "eval": cmd_eval,
        "demo": cmd_demo,
        "plot": cmd_plot,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
