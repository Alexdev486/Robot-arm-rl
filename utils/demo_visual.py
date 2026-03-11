"""
utils/demo_visual.py
====================
Professional visual demo of the trained PPO robot arm agent.

Designed for class presentations:
  · Dark GitHub-inspired theme
  · End-effector trajectory trail (alpha-faded)
  · Real-time stats panel — episode, step progress, distance meter,
    cumulative reward, per-episode history
  · Pulsing target crosshair
  · Success / timeout overlay with glow
  · Multi-episode loop with configurable speed
"""

from __future__ import annotations

import os
from collections import deque
from pathlib import Path

import numpy as np

# ── Colour palette (GitHub Dark) ──────────────────────────────────────────────
_C = {
    "bg":       "#0d1117",
    "panel":    "#161b22",
    "border":   "#30363d",
    "blue":     "#58a6ff",
    "cyan":     "#79c0ff",
    "green":    "#3fb950",
    "red":      "#f85149",
    "yellow":   "#e3b341",
    "orange":   "#ffa657",
    "text_pri": "#e6edf3",
    "text_sec": "#8b949e",
    "grid":     "#21262d",
}

# ── Lazy matplotlib setup (backend is switched before first plt.show) ──────────
_plt = None
_mpatches = None
_LineCollection = None
_mpl = None


def _init_matplotlib() -> None:
    """Switch to an interactive backend and import matplotlib modules."""
    global _plt, _mpatches, _LineCollection, _mpl

    if _plt is not None:
        return

    import matplotlib as mpl

    if mpl.get_backend().lower() == "agg":
        for backend in ["Qt5Agg", "TkAgg", "GTK3Agg", "wxAgg"]:
            try:
                mpl.use(backend)
                break
            except Exception:
                pass

    # Apply global style
    mpl.rcParams.update(
        {
            "font.family":       "monospace",
            "figure.facecolor":  _C["bg"],
            "axes.facecolor":    _C["bg"],
            "axes.edgecolor":    _C["border"],
            "axes.labelcolor":   _C["text_sec"],
            "xtick.color":       _C["text_sec"],
            "ytick.color":       _C["text_sec"],
            "xtick.labelsize":   8,
            "ytick.labelsize":   8,
            "text.color":        _C["text_pri"],
        }
    )

    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.collections import LineCollection

    _plt = plt
    _mpatches = mpatches
    _LineCollection = LineCollection
    _mpl = mpl


# ── Figure factory ────────────────────────────────────────────────────────────

def _make_figure():
    """Create the two-panel demo figure (arm view 70% | stats panel 30%)."""
    import matplotlib.gridspec as gridspec

    plt = _plt
    fig = plt.figure(figsize=(14, 8), dpi=100)
    fig.patch.set_facecolor(_C["bg"])

    try:
        fig.canvas.manager.set_window_title("Robot Arm RL — PPO Demo")
    except Exception:
        pass

    # Header text above the panels
    fig.text(
        0.5, 0.977,
        "ROBOT ARM RL",
        color=_C["text_pri"], fontsize=17, fontweight="bold",
        ha="center", va="top", fontfamily="monospace",
    )
    fig.text(
        0.5, 0.940,
        "Proximal Policy Optimization  ·  2-Joint Planar Arm  ·  98% Success Rate",
        color=_C["text_sec"], fontsize=9, ha="center", va="top",
    )

    gs = gridspec.GridSpec(
        1, 2, figure=fig,
        width_ratios=[7, 3],
        left=0.04, right=0.97, top=0.893, bottom=0.065, wspace=0.03,
    )
    ax_arm   = fig.add_subplot(gs[0, 0])
    ax_stats = fig.add_subplot(gs[0, 1])

    # Arm axes style
    ax_arm.set_facecolor(_C["bg"])
    for sp in ax_arm.spines.values():
        sp.set_edgecolor(_C["border"])

    # Stats axes: plain canvas in data-coords 0→1
    ax_stats.set_facecolor(_C["panel"])
    ax_stats.set_xlim(0, 1)
    ax_stats.set_ylim(0, 1)
    ax_stats.axis("off")
    for sp in ax_stats.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(_C["border"])
        sp.set_linewidth(1.0)

    return fig, ax_arm, ax_stats


# ── Arm view ──────────────────────────────────────────────────────────────────

def _draw_arm_view(
    ax,
    env,
    trail: deque,
    frame: int,
    success: bool,
    done: bool,
    step: int,
) -> None:
    """Render the arm, workspace ring, trail, and target onto ax."""
    mpatches     = _mpatches
    LineCollection = _LineCollection
    mpl          = _mpl

    ax.cla()
    ax.set_facecolor(_C["bg"])
    for sp in ax.spines.values():
        sp.set_edgecolor(_C["border"])

    R      = env._max_reach
    L1, L2 = env.link_lengths
    min_r  = abs(L1 - L2) + 0.05
    thr    = env.target_threshold
    tx, ty = env._target
    lim    = R * 1.14

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.grid(True, color=_C["grid"], linewidth=0.5, zorder=0)
    ax.set_xlabel("x  (m)", color=_C["text_sec"], fontsize=9)
    ax.set_ylabel("y  (m)", color=_C["text_sec"], fontsize=9)
    ax.tick_params(colors=_C["text_sec"], labelsize=8)

    # ── Workspace ring ────────────────────────────────────────────────────────
    ax.add_patch(mpatches.Circle((0, 0), R * 0.95,
                                 color=_C["blue"], alpha=0.045, zorder=1))
    ax.add_patch(mpatches.Circle((0, 0), min_r,
                                 color=_C["bg"], alpha=1.0, zorder=1))
    ax.add_patch(mpatches.Circle((0, 0), R * 0.95, fill=False,
                                 edgecolor=_C["blue"], linewidth=0.9,
                                 alpha=0.28, zorder=2))
    ax.add_patch(mpatches.Circle((0, 0), min_r, fill=False,
                                 edgecolor=_C["blue"], linewidth=0.9,
                                 alpha=0.18, zorder=2))

    # Base origin dot
    ax.plot(0, 0, "o", color=_C["border"], markersize=7, zorder=3)
    ax.text(0.07, -0.15, "base", color=_C["text_sec"],
            fontsize=6, alpha=0.6, zorder=3)

    # ── Trajectory trail ──────────────────────────────────────────────────────
    if len(trail) > 1:
        pts  = np.array(list(trail))
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        n    = len(segs)
        # Alpha grows toward the newest point
        alphas = np.linspace(0.04, 0.70, n)
        rgba   = [(*mpl.colors.to_rgb(_C["cyan"]), a) for a in alphas]
        ax.add_collection(
            LineCollection(segs, colors=rgba, linewidths=2.0, zorder=4)
        )
        # Faint dot on the oldest trail point
        ax.plot(pts[0, 0], pts[0, 1], "o",
                color=_C["cyan"], markersize=2, alpha=0.25, zorder=4)

    # ── Target ───────────────────────────────────────────────────────────────
    pulse = 1.0 + 0.14 * np.sin(frame * 0.22)
    t_col = _C["green"]

    if success:
        # Layered glow behind the target
        for mult, alpha in [(5.0, 0.04), (3.0, 0.08), (1.9, 0.14)]:
            ax.add_patch(mpatches.Circle(
                (tx, ty), thr * mult, color=t_col, alpha=alpha, zorder=4
            ))

    ax.add_patch(mpatches.Circle(
        (tx, ty), thr, color=t_col, alpha=0.13, zorder=5
    ))
    ax.add_patch(mpatches.Circle(
        (tx, ty), thr * pulse,
        fill=False, edgecolor=t_col, linewidth=1.6,
        linestyle="--", alpha=0.65, zorder=5,
    ))

    ch = thr * 0.75
    ax.plot([tx - ch, tx + ch], [ty, ty],
            color=t_col, lw=1.0, alpha=0.85, zorder=6)
    ax.plot([tx, tx], [ty - ch, ty + ch],
            color=t_col, lw=1.0, alpha=0.85, zorder=6)
    ax.plot(tx, ty, "o", color=t_col, markersize=4, zorder=6)
    ax.text(tx, ty + thr * 1.75, "TARGET",
            color=t_col, fontsize=6.5, ha="center", va="bottom",
            alpha=0.80, zorder=6)

    # ── Forward kinematics ────────────────────────────────────────────────────
    positions, ee = env._forward_kinematics(env._angles)
    xs = [p[0] for p in positions]
    ys = [p[1] for p in positions]
    dist = float(np.linalg.norm(ee - np.array([tx, ty])))

    # Distance line (end-effector → target)
    if not success:
        d_col = (
            _C["green"] if dist < thr else
            _C["yellow"] if dist < thr * 4 else
            _C["red"]
        )
        ax.plot([ee[0], tx], [ee[1], ty],
                color=d_col, lw=1, ls=":", alpha=0.45, zorder=5)
        mx, my = (ee[0] + tx) * 0.5, (ee[1] + ty) * 0.5
        ax.text(mx, my, f" {dist:.2f} m",
                color=d_col, fontsize=7, ha="left", va="bottom",
                alpha=0.70, zorder=6)

    # Link colours: blue → cyan along the kinematic chain
    link_cols = [_C["blue"], _C["cyan"]]

    # Shadow pass
    for i in range(len(xs) - 1):
        ax.plot(
            [xs[i], xs[i + 1]], [ys[i], ys[i + 1]],
            color="black", lw=14, alpha=0.28,
            zorder=7, solid_capstyle="round",
        )

    # Link segments with labels
    for i in range(len(xs) - 1):
        ax.plot(
            [xs[i], xs[i + 1]], [ys[i], ys[i + 1]],
            color=link_cols[i], lw=7, alpha=0.92,
            zorder=8, solid_capstyle="round",
        )
        # Small label along the link
        angle = float(np.degrees(
            np.arctan2(ys[i + 1] - ys[i], xs[i + 1] - xs[i])
        ))
        mx = (xs[i] + xs[i + 1]) * 0.5
        my = (ys[i] + ys[i + 1]) * 0.5
        perp_x = mx - 0.13 * np.sin(np.radians(angle))
        perp_y = my + 0.13 * np.cos(np.radians(angle))
        ax.text(
            perp_x, perp_y,
            f"L{i + 1} = {env.link_lengths[i]} m",
            color=link_cols[i], fontsize=6, ha="center", va="center",
            alpha=0.52, rotation=angle, zorder=8,
        )

    # Joints (all except end-effector)
    j_names = ["BASE", "J₁"]
    for i in range(len(xs) - 1):
        ax.plot(xs[i], ys[i], "o", color="black",    markersize=17, zorder=9)
        ax.plot(xs[i], ys[i], "o", color=_C["blue"], markersize=12, zorder=10)
        ax.plot(xs[i], ys[i], "o", color="white",    markersize=5,  zorder=11)
        ax.text(
            xs[i], ys[i] - 0.20, j_names[i],
            color=_C["text_sec"], fontsize=5.5, ha="center",
            alpha=0.70, zorder=12,
        )

    # End-effector
    ee_col = _C["green"] if success else _C["orange"]
    if success:
        ax.add_patch(mpatches.Circle(
            (ee[0], ee[1]), 0.17, color=ee_col, alpha=0.25, zorder=9
        ))
    ax.plot(ee[0], ee[1], "o", color="black",  markersize=22, zorder=10)
    ax.plot(ee[0], ee[1], "o", color=ee_col,   markersize=15, zorder=11)
    ax.plot(ee[0], ee[1], "*", color="white",  markersize=10, zorder=12)
    ax.text(ee[0], ee[1] + 0.23, "EE",
            color=ee_col, fontsize=6.5, ha="center", va="bottom", zorder=12)

    # ── Status overlay ────────────────────────────────────────────────────────
    if done:
        label = "✓  TARGET REACHED!" if success else "✗  TIME OUT"
        col   = _C["green"] if success else _C["red"]
        bg    = "#0d2218" if success else "#2d1010"
        ax.text(
            0, -lim * 0.81, label,
            color=col, fontsize=21, fontweight="bold",
            ha="center", va="center", zorder=20,
            bbox=dict(
                boxstyle="round,pad=0.55",
                facecolor=bg, edgecolor=col,
                linewidth=2.5, alpha=0.96,
            ),
        )

    # Step counter (top-left of arm view)
    ax.text(
        0.015, 0.985, f"step  {step:>3}",
        transform=ax.transAxes,
        color=_C["text_sec"], fontsize=9, va="top", fontfamily="monospace",
    )

    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="*", color="w",
               markerfacecolor=_C["orange"], markersize=10, label="End-effector",
               linestyle="None"),
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=_C["green"], markersize=8, label="Target",
               linestyle="None"),
        Line2D([0], [0], color=_C["cyan"],  linewidth=2, label="Trajectory"),
        Line2D([0], [0], color=_C["blue"],  linewidth=4, label="Link 1"),
        Line2D([0], [0], color=_C["cyan"],  linewidth=4, label="Link 2"),
    ]
    ax.legend(
        handles=legend_elements,
        loc="lower right",
        framealpha=0.65, facecolor=_C["panel"],
        edgecolor=_C["border"], labelcolor=_C["text_sec"],
        fontsize=7.5, handlelength=1.2, markerscale=0.9,
    )


# ── Stats panel ───────────────────────────────────────────────────────────────

def _draw_stats_panel(
    ax,
    ep: int,
    num_eps: int,
    step: int,
    max_steps: int,
    ep_reward: float,
    dist: float,
    thr: float,
    ep_results: list[dict],
    success: bool,
    max_reach: float,
    model_name: str,
) -> None:
    """Render the right-side information panel (data coords 0–1)."""
    mpatches = _mpatches

    ax.cla()
    ax.set_facecolor(_C["panel"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(_C["border"])
        sp.set_linewidth(1.0)

    # Helpers -----------------------------------------------------------------
    def txt(x, y, s, **kw):
        kw.setdefault("va", "top")
        ax.text(x, y, s, **kw)

    def hline(y):
        ax.plot([0.04, 0.96], [y, y],
                color=_C["border"], linewidth=0.8, zorder=1)

    def progress_bar(x0, y0, w, h, frac, fill_col):
        """Draw a rounded progress bar at (x0, y0) size (w, h)."""
        ax.add_patch(mpatches.FancyBboxPatch(
            (x0, y0), w, h, boxstyle="round,pad=0.004",
            facecolor=_C["bg"], edgecolor=_C["border"], linewidth=0.6, zorder=2,
        ))
        fw = w * max(min(frac, 1.0), 0.0)
        if fw > 0.004:
            ax.add_patch(mpatches.FancyBboxPatch(
                (x0, y0), fw, h, boxstyle="round,pad=0.004",
                facecolor=fill_col, edgecolor="none", zorder=3,
            ))

    # ── Header ────────────────────────────────────────────────────────────────
    txt(0.5, 0.980, "ROBOT ARM RL",
        color=_C["text_pri"], fontsize=14, fontweight="bold",
        ha="center", fontfamily="monospace")
    txt(0.5, 0.923, "PPO  ·  2 Joints  ·  Gymnasium",
        color=_C["blue"], fontsize=8, ha="center")
    hline(0.893)

    # ── Episode counter ───────────────────────────────────────────────────────
    txt(0.5, 0.862, f"Episode  {ep}  /  {num_eps}",
        color=_C["text_pri"], fontsize=13, fontweight="bold", ha="center")

    sr = (sum(r["success"] for r in ep_results) / len(ep_results) * 100
          if ep_results else 0.0)
    sr_col = (
        _C["green"]  if sr >= 80 else
        _C["yellow"] if sr >= 50 else
        _C["red"]
    )
    txt(0.5, 0.807, f"Success rate  {sr:.0f}%",
        color=sr_col, fontsize=10, fontweight="bold", ha="center")
    hline(0.773)

    # ── Step progress bar ──────────────────────────────────────────────────────
    txt(0.05, 0.748, "Steps", color=_C["text_sec"], fontsize=8)
    txt(0.95, 0.748, f"{step} / {max_steps}",
        color=_C["text_sec"], fontsize=8, ha="right")
    s_col = _C["green"] if success else _C["blue"]
    progress_bar(0.05, 0.710, 0.90, 0.027, step / max_steps, s_col)
    hline(0.685)

    # ── Distance meter ────────────────────────────────────────────────────────
    d_col = (
        _C["green"]  if dist < thr else
        _C["yellow"] if dist < thr * 4 else
        _C["red"]
    )
    txt(0.05, 0.660, "Distance to target",
        color=_C["text_sec"], fontsize=8)
    txt(0.95, 0.660, f"{dist:.3f} m",
        color=d_col, fontsize=9, fontweight="bold", ha="right")
    progress_bar(0.05, 0.622, 0.90, 0.027, dist / max_reach, d_col)

    # Threshold marker (white tick on the bar)
    thr_x = 0.05 + 0.90 * (thr / max_reach)
    ax.plot([thr_x, thr_x], [0.617, 0.654],
            color="white", linewidth=1.8, zorder=5)
    txt(thr_x, 0.613, "✓", color="white", fontsize=6.5, ha="center")
    hline(0.596)

    # ── Reward ────────────────────────────────────────────────────────────────
    rew_col = (
        _C["green"]  if ep_reward > 0 else
        _C["red"]    if ep_reward < -100 else
        _C["yellow"]
    )
    txt(0.5, 0.567, f"Reward  {ep_reward:+.1f}",
        color=rew_col, fontsize=13, fontweight="bold", ha="center")
    hline(0.530)

    # ── Episode history ───────────────────────────────────────────────────────
    txt(0.5, 0.507, "Episode History",
        color=_C["text_sec"], fontsize=8, ha="center")

    show_n = min(5, len(ep_results))
    for i, res in enumerate(ep_results[-show_n:]):
        ep_num = len(ep_results) - show_n + i + 1
        yrow   = 0.468 - i * 0.074
        icon_c = _C["green"] if res["success"] else _C["red"]
        row_c  = "#1a2a1a" if res["success"] else "#2a1a1a"

        ax.add_patch(mpatches.FancyBboxPatch(
            (0.04, yrow - 0.057), 0.92, 0.060,
            boxstyle="round,pad=0.004",
            facecolor=row_c, edgecolor=icon_c,
            linewidth=0.5, alpha=0.65, zorder=1,
        ))
        txt(0.09, yrow, "✓" if res["success"] else "✗",
            color=icon_c, fontsize=11)
        txt(0.23, yrow, f"Ep {ep_num:>2}",
            color=_C["text_pri"], fontsize=8)
        txt(0.96, yrow, f"{res['reward']:+.0f}",
            color=_C["text_sec"], fontsize=8.5, ha="right")
        txt(0.96, yrow - 0.030, f"{res['steps']} steps",
            color=_C["text_sec"], fontsize=6.5, ha="right", alpha=0.65)

    # ── Footer ────────────────────────────────────────────────────────────────
    hline(0.085)
    txt(0.5, 0.060, model_name,
        color=_C["text_sec"], fontsize=7, ha="center", alpha=0.55)
    txt(0.5, 0.030, "Robot Arm RL  ·  PPO  ·  PyTorch",
        color=_C["text_sec"], fontsize=6.5, ha="center", alpha=0.45)


# ── Main entry point ──────────────────────────────────────────────────────────

def run_demo(
    model_path: str,
    num_episodes: int = 5,
    speed: float = 1.0,
    seed: int = 0,
) -> None:
    """
    Run the professional visual demo of a trained PPO agent.

    Parameters
    ----------
    model_path   : path to a .pt checkpoint
    num_episodes : number of episodes to show (default 5)
    speed        : playback speed multiplier — 1.0 = ~30 fps, 2.0 = 2× faster
    seed         : random seed for reproducible episode sequences
    """
    _init_matplotlib()

    from agent.rl_agent import PPOAgent
    from env.robot_arm_env import RobotArmEnv

    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    env   = RobotArmEnv(render_mode=None)
    agent = PPOAgent()
    agent.load(model_path)
    agent.policy.eval()

    plt = _plt
    fig, ax_arm, ax_stats = _make_figure()
    plt.ion()
    plt.show()

    fps       = 30.0 * speed
    pause_dt  = 1.0 / fps
    trail     = deque(maxlen=90)
    ep_results: list[dict] = []
    frame     = 0
    max_reach = env._max_reach
    model_name = Path(model_path).name

    print(f"\n  {'─' * 52}")
    print(f"   ROBOT ARM RL  ·  PPO Demo")
    print(f"   {num_episodes} episodes  ·  speed {speed}×")
    print(f"   Model : {model_path}")
    print(f"  {'─' * 52}\n")

    try:
        for ep in range(1, num_episodes + 1):
            state, _ = env.reset(seed=seed + ep)
            ep_reward = 0.0
            trail.clear()
            success = False
            step    = 0

            _, ee = env._forward_kinematics(env._angles)
            trail.append(ee.copy())

            # ── Episode loop ───────────────────────────────────────────────────
            while True:
                action, _, _ = agent.select_action(state)
                state, reward, terminated, truncated, info = env.step(action)
                ep_reward += reward
                step      += 1
                success    = info.get("success", False)

                _, ee = env._forward_kinematics(env._angles)
                trail.append(ee.copy())

                _draw_arm_view(ax_arm, env, trail, frame, success,
                               terminated or truncated, step)
                _draw_stats_panel(
                    ax_stats, ep, num_episodes, step, env.max_steps,
                    ep_reward, info["distance"], env.target_threshold,
                    ep_results, success, max_reach, model_name,
                )
                fig.canvas.draw()
                fig.canvas.flush_events()
                plt.pause(pause_dt)
                frame += 1

                if terminated or truncated:
                    break

            ep_results.append(
                {
                    "success": success,
                    "reward":  ep_reward,
                    "steps":   step,
                    "dist":    info["distance"],
                }
            )

            icon = "✓" if success else "✗"
            print(
                f"  [{icon}] Ep {ep:>2}/{num_episodes} | "
                f"reward={ep_reward:+7.1f} | "
                f"dist={info['distance']:.3f} m | "
                f"steps={step}"
            )

            # Hold the result screen so the audience can see the outcome
            hold = int((72 if success else 48) / max(speed, 0.5))
            for _ in range(hold):
                _draw_arm_view(ax_arm, env, trail, frame, success, True, step)
                _draw_stats_panel(
                    ax_stats, ep, num_episodes, step, env.max_steps,
                    ep_reward, info["distance"], env.target_threshold,
                    ep_results, success, max_reach, model_name,
                )
                fig.canvas.draw()
                fig.canvas.flush_events()
                plt.pause(pause_dt)
                frame += 1

    except KeyboardInterrupt:
        print("\n  Demo interrupted.")

    # Summary
    if ep_results:
        sr = sum(r["success"] for r in ep_results) / len(ep_results) * 100
        print(f"\n  Result: {sr:.0f}% success over {len(ep_results)} episodes")

    plt.ioff()
    print("  Close the window to exit.")
    try:
        plt.show(block=True)
    except Exception:
        input("  Press Enter to close...")

    env.close()
    try:
        plt.close(fig)
    except Exception:
        pass
