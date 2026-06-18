"""DQN + Hindsight Experience Replay training on the goal-conditioned env.

This is the off-policy counterpart to :mod:`src.agents.train`. Where vanilla PPO
discards each rare success after a single gradient step, DQN replays transitions
from a buffer and :class:`~stable_baselines3.HerReplayBuffer` *relabels* failed
rollouts with a unitary the agent actually built -- so every episode becomes a
solved example. Combined with the adaptive curriculum, this is the configuration
intended to push average fidelity toward the >= 0.99 target on reachable unitaries.

The agent is benchmarked against the *same* Qiskit ``transpile(opt_level=3)``
baseline as the PPO path, on the same reachable targets, for a like-for-like
comparison.

Usage
-----
    python -m src.agents.train_dqn                               # full run + eval
    python -m src.agents.train_dqn --timesteps 5000 --n-eval 20  # quick smoke run
    python -m src.agents.train_dqn --skip-train                  # eval saved model
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from stable_baselines3 import DQN, HerReplayBuffer

from src.env.goal_env import GoalConditionedQuantumEnv
from src.env.quantum_env import FIDELITY_SOLVED_THRESHOLD
from src.agents.train import (
    CurriculumCallback,
    MAX_STEPS,
    N_EVAL_UNITARIES,
    N_QUBITS,
    OUTPUT_DIR,
    SEED,
    TARGET_MAX_GATES,
    TARGET_MIN_GATES,
    TENSORBOARD_DIR,
    CURRICULUM_START_GATES,
    _print_summary,
    baseline_transpile,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_dqn")
logging.getLogger("qiskit").setLevel(logging.WARNING)

TOTAL_TIMESTEPS = 50_000
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "dqn_her_quantum_agent.zip"
EVAL_METRICS = OUTPUT_DIR / "eval_metrics_dqn.npz"


def make_env(curriculum: bool = False) -> GoalConditionedQuantumEnv:
    """Goal-conditioned env; with ``curriculum`` it starts on 1-gate targets."""
    min_gates = CURRICULUM_START_GATES if curriculum else TARGET_MIN_GATES
    max_gates = CURRICULUM_START_GATES if curriculum else TARGET_MAX_GATES
    return GoalConditionedQuantumEnv(
        n_qubits=N_QUBITS,
        max_steps=MAX_STEPS,
        target_min_gates=min_gates,
        target_max_gates=max_gates,
    )


def build_agent(env: GoalConditionedQuantumEnv) -> DQN:
    """DQN with a Dict policy and an online Hindsight-Experience-Replay buffer."""
    Path(TENSORBOARD_DIR).mkdir(parents=True, exist_ok=True)
    return DQN(
        policy="MultiInputPolicy",
        env=env,
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs=dict(n_sampled_goal=4, goal_selection_strategy="future"),
        learning_rate=1e-3,
        buffer_size=100_000,
        learning_starts=1000,
        batch_size=256,
        gamma=0.98,
        train_freq=1,
        gradient_steps=1,
        target_update_interval=500,
        exploration_fraction=0.3,
        exploration_final_eps=0.05,
        seed=SEED,
        tensorboard_log=TENSORBOARD_DIR,
        verbose=1,
    )


def train(total_timesteps: int = TOTAL_TIMESTEPS) -> DQN:
    """Train DQN+HER with the adaptive curriculum and serialise the weights."""
    env = make_env(curriculum=True)
    agent = build_agent(env)

    logger.info("Starting DQN+HER training for %d timesteps...", total_timesteps)
    agent.learn(
        total_timesteps=total_timesteps,
        callback=CurriculumCallback(),
        progress_bar=False,
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    agent.save(str(MODEL_PATH))
    logger.info("Saved trained model to %s", MODEL_PATH)
    return agent


def run_agent_episode(
    agent: DQN, env: GoalConditionedQuantumEnv, target: np.ndarray
) -> tuple[int, float]:
    """Roll out the policy on a fixed target and return (depth, fidelity)."""
    obs, _ = env.reset(options={"target_unitary": target})
    terminated = truncated = False
    fidelity = 0.0
    while not (terminated or truncated):
        action, _ = agent.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(int(action))
        fidelity = info["fidelity"]
    return env.circuit.depth(), fidelity


def evaluate(agent: DQN, n_eval: int = N_EVAL_UNITARIES, seed: int = SEED) -> dict[str, float]:
    """Benchmark DQN+HER against the Qiskit baseline on reachable targets."""
    env = make_env(curriculum=False)
    rng = np.random.default_rng(seed)

    agent_fidelities: list[float] = []
    agent_depths: list[int] = []
    baseline_depths: list[int] = []
    baseline_fidelities: list[float] = []
    depth_improvements: list[float] = []
    solved = 0

    logger.info("Evaluating DQN+HER on %d reachable target unitaries...", n_eval)
    for _ in range(n_eval):
        target = env.generate_reachable_target(rng)
        a_depth, a_fid = run_agent_episode(agent, env, target)
        b_depth, b_fid = baseline_transpile(target)

        agent_fidelities.append(a_fid)
        agent_depths.append(a_depth)
        baseline_depths.append(b_depth)
        baseline_fidelities.append(b_fid)
        if a_fid >= FIDELITY_SOLVED_THRESHOLD:
            solved += 1
        if b_depth > 0:
            depth_improvements.append(100.0 * (b_depth - a_depth) / b_depth)

    avg_fidelity = float(np.mean(agent_fidelities))
    avg_agent_depth = float(np.mean(agent_depths))
    avg_baseline_depth = float(np.mean(baseline_depths))
    avg_depth_improvement = float(np.mean(depth_improvements)) if depth_improvements else 0.0
    solve_rate = 100.0 * solved / n_eval

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        EVAL_METRICS,
        agent_depths=np.asarray(agent_depths, dtype=np.int64),
        baseline_depths=np.asarray(baseline_depths, dtype=np.int64),
        agent_fidelities=np.asarray(agent_fidelities, dtype=np.float64),
        baseline_fidelities=np.asarray(baseline_fidelities, dtype=np.float64),
    )
    logger.info("Saved evaluation metrics to %s", EVAL_METRICS)

    _print_summary(
        n_eval=n_eval,
        avg_fidelity=avg_fidelity,
        solve_rate=solve_rate,
        avg_agent_depth=avg_agent_depth,
        avg_baseline_depth=avg_baseline_depth,
        avg_depth_improvement=avg_depth_improvement,
    )
    return {
        "avg_fidelity": avg_fidelity,
        "solve_rate": solve_rate,
        "avg_agent_depth": avg_agent_depth,
        "avg_baseline_depth": avg_baseline_depth,
        "avg_depth_improvement": avg_depth_improvement,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=TOTAL_TIMESTEPS)
    parser.add_argument("--n-eval", type=int, default=N_EVAL_UNITARIES)
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip training and evaluate the model already saved at MODEL_PATH.",
    )
    args = parser.parse_args()

    if args.skip_train:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"No saved model at {MODEL_PATH}; train first.")
        logger.info("Loading existing model from %s", MODEL_PATH)
        agent = DQN.load(str(MODEL_PATH), env=make_env(curriculum=False))
    else:
        agent = train(total_timesteps=args.timesteps)

    evaluate(agent, n_eval=args.n_eval)


if __name__ == "__main__":
    main()
