"""Generate the submission figures from persisted training/evaluation metrics.

Reads the ``.npz`` files written by :mod:`src.agents.train` and produces two
figures in ``outputs/``:

    1. ``fidelity_vs_depth.png`` - scatter of final circuit depth vs achieved
       fidelity for all evaluations, agent against the Qiskit transpiler baseline.
    2. ``reward_ablation.png``   - the shaped reward components (progress reward
       and depth penalty) per episode over training, showing convergence.

Usage
-----
    python -m src.utils.plotter
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")  # headless / file-only backend
import matplotlib.pyplot as plt

logger = logging.getLogger("plotter")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

OUTPUT_DIR = Path("outputs")
EVAL_METRICS = OUTPUT_DIR / "eval_metrics.npz"
TRAINING_METRICS = OUTPUT_DIR / "training_metrics.npz"

FIDELITY_PLOT = OUTPUT_DIR / "fidelity_vs_depth.png"
ABLATION_PLOT = OUTPUT_DIR / "reward_ablation.png"


def _smooth(values: np.ndarray, window: int = 50) -> np.ndarray:
    """Simple moving average to expose the trend through PPO's noise."""
    if values.size < window or window < 2:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def plot_fidelity_vs_depth(path: Path = EVAL_METRICS, out: Path = FIDELITY_PLOT) -> None:
    """Scatter the agent's depth/fidelity against the Qiskit baseline depth."""
    with np.load(path) as data:
        agent_depths = data["agent_depths"]
        baseline_depths = data["baseline_depths"]
        agent_fidelities = data["agent_fidelities"]

    fig, ax = plt.subplots(figsize=(8, 6))

    # Agent: colour points by achieved fidelity to show solved vs unsolved.
    sc = ax.scatter(
        agent_depths,
        agent_fidelities,
        c=agent_fidelities,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        s=45,
        edgecolors="k",
        linewidths=0.4,
        label="RL agent",
        zorder=3,
    )
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Agent fidelity")

    # Baseline depth shown as a reference band (transpilation is exact, F~1).
    mean_baseline = float(np.mean(baseline_depths))
    ax.axvline(
        mean_baseline,
        color="crimson",
        linestyle="--",
        linewidth=1.8,
        label=f"Qiskit baseline mean depth = {mean_baseline:.1f}",
        zorder=2,
    )
    ax.axhline(0.99, color="gray", linestyle=":", linewidth=1.2, label="Fidelity target 0.99")

    ax.set_xlabel("Final circuit depth")
    ax.set_ylabel("Final state fidelity")
    ax.set_title("Agent fidelity vs. circuit depth (100 evaluations)")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)  # release the figure to avoid accumulating state
    logger.info("Wrote %s", out)


def plot_reward_ablation(path: Path = TRAINING_METRICS, out: Path = ABLATION_PLOT) -> None:
    """Plot the shaped reward components per episode across training."""
    with np.load(path) as data:
        timesteps = data["timesteps"]
        progress = data["progress_reward"]
        penalty = data["depth_penalty"]
        total = data["total_reward"]

    fig, ax = plt.subplots(figsize=(9, 6))

    # Raw components (faint) plus smoothed trend (bold) for readability.
    ax.plot(timesteps, progress, color="tab:green", alpha=0.18)
    ax.plot(timesteps, penalty, color="tab:red", alpha=0.18)
    ax.plot(timesteps, total, color="tab:blue", alpha=0.18)

    w = 50
    if timesteps.size >= w:
        ts = timesteps[w - 1 :]
        ax.plot(ts, _smooth(progress, w), color="tab:green", linewidth=2.2,
                label="Progress reward  d_prev - d_curr")
        ax.plot(ts, _smooth(penalty, w), color="tab:red", linewidth=2.2,
                label="Penalty  (-0.1/step + anti-toggle)")
        ax.plot(ts, _smooth(total, w), color="tab:blue", linewidth=2.2,
                label="Total shaped reward")
    else:
        ax.plot(timesteps, progress, color="tab:green", linewidth=2.2, label="Progress reward")
        ax.plot(timesteps, penalty, color="tab:red", linewidth=2.2, label="Depth penalty")
        ax.plot(timesteps, total, color="tab:blue", linewidth=2.2, label="Total shaped reward")

    ax.set_xlabel("Training timestep")
    ax.set_ylabel("Per-episode reward contribution")
    ax.set_title("Reward-shaping ablation: components over training")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    logger.info("Wrote %s", out)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    missing = [p for p in (EVAL_METRICS, TRAINING_METRICS) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing metrics files: {missing}. Run `python -m src.agents.train` first."
        )
    plot_fidelity_vs_depth()
    plot_reward_ablation()
    logger.info("All figures written to %s/", OUTPUT_DIR)


if __name__ == "__main__":
    main()
