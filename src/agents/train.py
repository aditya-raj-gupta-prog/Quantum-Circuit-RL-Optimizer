"""DQN+HER training and Qiskit-baseline evaluation for the quantum circuit env.

Run directly to train a DQN agent with Hindsight Experience Replay on the
goal-conditioned :class:`QuantumCircuitEnv` for 50k steps, serialise the weights,
and benchmark the learned policy against Qiskit's
``transpile(optimization_level=3)`` on 100 target unitaries.

Targets are sampled in 'reachable' mode: each one is the unitary of a random
sequence of the environment's own gates, so an exact (fidelity 1.0) solution is
guaranteed to exist within the agent's action budget. The same target is handed
to both the agent and the Qiskit baseline for a like-for-like depth comparison.

Metrics are persisted to ``outputs/`` for :mod:`src.utils.plotter`:
    - ``training_metrics.npz`` : per-episode reward components vs timesteps
    - ``eval_metrics.npz``     : per-evaluation agent/baseline depth and fidelity

Usage
-----
    python -m src.agents.train                 # full 50k-step run + evaluation
    python -m src.agents.train --timesteps 2000 --n-eval 10   # quick smoke run
    python -m src.agents.train --skip-train     # evaluate an existing model
"""

from __future__ import annotations

import argparse
import logging
from collections import deque
from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.exceptions import QiskitError

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.her.her_replay_buffer import HerReplayBuffer

from src.env.quantum_env import QuantumCircuitEnv, FIDELITY_SOLVED_THRESHOLD

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train")

# Qiskit's transpiler passes log verbosely at INFO; keep the console clean so the
# evaluation summary is readable.
logging.getLogger("qiskit").setLevel(logging.WARNING)
logging.getLogger("stevedore").setLevel(logging.WARNING)

# ---------------------------------------------------------------------------
# Configuration constants (defaults match the project manual).
# ---------------------------------------------------------------------------
N_QUBITS = 3
MAX_STEPS = 20
TARGET_MIN_GATES = 3
TARGET_MAX_GATES = 4
TOTAL_TIMESTEPS = 50_000
N_EVAL_UNITARIES = 100

# Adaptive curriculum: training starts on trivial 1-gate targets and the upper
# gate count is widened by one (up to CURRICULUM_MAX_GATES) each time the rolling
# solve-rate over the last CURRICULUM_WINDOW episodes clears CURRICULUM_SOLVE_RATE.
# The lower bound stays at 1 so easy targets remain in the mix for retention.
CURRICULUM_START_GATES = 1
CURRICULUM_MAX_GATES = TARGET_MAX_GATES
CURRICULUM_WINDOW = 100
CURRICULUM_SOLVE_RATE = 0.6

# Fixed seed so training is reproducible: a given code revision yields the same
# saved model and metrics, keeping the README results table in sync with the
# artifacts in outputs/. Passed to PPO (which seeds python/numpy/torch and the
# env) and used as the evaluation RNG seed.
SEED = 42

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "dqn_her_agent.zip"
TENSORBOARD_DIR = "./tensorboard_logs/"
OUTPUT_DIR = Path("outputs")

# Standard universal basis used for the Qiskit baseline transpilation.
BASELINE_BASIS_GATES = ["u", "cx"]


# ---------------------------------------------------------------------------
# Reward-component tracking callback (for the ablation plot)
# ---------------------------------------------------------------------------
class RewardComponentCallback(BaseCallback):
    """Accumulate per-episode reward components emitted by the environment.

    The env exposes ``progress_reward`` and ``depth_penalty`` in each step's
    ``info`` dict. We sum them per episode and record them against the global
    timestep so the plotter can visualise how the shaped components evolve and
    stabilise over training.
    """

    def __init__(self) -> None:
        super().__init__()
        self.timesteps: list[int] = []
        self.ep_progress: list[float] = []
        self.ep_penalty: list[float] = []
        self.ep_total: list[float] = []
        self.ep_fidelity: list[float] = []
        self._cur_progress = 0.0
        self._cur_penalty = 0.0

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        for info, done in zip(infos, dones):
            if "progress_reward" in info:
                self._cur_progress += float(info["progress_reward"])
                # Both penalty components (per-step depth + anti-toggle) are summed
                # into the penalty bucket so the tracked total matches the reward.
                self._cur_penalty += float(info["depth_penalty"])
                self._cur_penalty += float(info.get("toggle_penalty", 0.0))
            if done:
                self.timesteps.append(int(self.num_timesteps))
                self.ep_progress.append(self._cur_progress)
                self.ep_penalty.append(self._cur_penalty)
                self.ep_total.append(self._cur_progress + self._cur_penalty)
                self.ep_fidelity.append(float(info.get("fidelity", np.nan)))
                self._cur_progress = 0.0
                self._cur_penalty = 0.0
        return True

    def save(self, path: Path) -> None:
        np.savez(
            path,
            timesteps=np.asarray(self.timesteps, dtype=np.int64),
            progress_reward=np.asarray(self.ep_progress, dtype=np.float64),
            depth_penalty=np.asarray(self.ep_penalty, dtype=np.float64),
            total_reward=np.asarray(self.ep_total, dtype=np.float64),
            fidelity=np.asarray(self.ep_fidelity, dtype=np.float64),
        )
        logger.info("Saved %d episodes of training metrics to %s", len(self.timesteps), path)


# ---------------------------------------------------------------------------
# Adaptive-curriculum callback
# ---------------------------------------------------------------------------
class CurriculumCallback(BaseCallback):
    """Widen the target gate-count range as the agent's solve-rate rises.

    Maintains a rolling window of recent episode outcomes (solved iff terminal
    ``fidelity >= FIDELITY_SOLVED_THRESHOLD``). Once the window is full and the
    solve-rate clears ``solve_rate``, it bumps the env's upper gate count by one
    (up to ``max_gates``) via ``env_method("set_curriculum", ...)`` and clears
    the window so the next level is judged afresh. Works for any env exposing
    ``set_curriculum``.
    """

    def __init__(
        self,
        start_gates: int = CURRICULUM_START_GATES,
        max_gates: int = CURRICULUM_MAX_GATES,
        window: int = CURRICULUM_WINDOW,
        solve_rate: float = CURRICULUM_SOLVE_RATE,
    ) -> None:
        super().__init__()
        self.max_gates = max_gates
        self.window = window
        self.solve_rate = solve_rate
        self._current_max = start_gates
        self._recent: deque[bool] = deque(maxlen=window)

    def _on_step(self) -> bool:
        for info, done in zip(self.locals.get("infos", []), self.locals.get("dones", [])):
            if not done:
                continue
            self._recent.append(float(info.get("fidelity", 0.0)) >= FIDELITY_SOLVED_THRESHOLD)
            if (
                self._current_max < self.max_gates
                and len(self._recent) == self.window
                and (sum(self._recent) / self.window) >= self.solve_rate
            ):
                self._current_max += 1
                self.training_env.env_method("set_curriculum", 1, self._current_max)
                self._recent.clear()
                logger.info(
                    "Curriculum advanced to targets of [1, %d] gates at %d timesteps",
                    self._current_max,
                    self.num_timesteps,
                )
        return True


# ---------------------------------------------------------------------------
# Agent construction / training
# ---------------------------------------------------------------------------
def make_env(curriculum: bool = False) -> QuantumCircuitEnv:
    """Instantiate the goal-conditioned environment for DQN + HER.

    The env is built in ``goal_conditioned`` mode so its observation is the
    ``{observation, achieved_goal, desired_goal}`` Dict that
    :class:`HerReplayBuffer` requires. With ``curriculum=True`` it starts on
    1-gate targets (widened during training by :class:`CurriculumCallback`);
    evaluation uses ``curriculum=False`` for the full difficulty.
    """
    min_gates = CURRICULUM_START_GATES if curriculum else TARGET_MIN_GATES
    max_gates = CURRICULUM_START_GATES if curriculum else TARGET_MAX_GATES
    return QuantumCircuitEnv(
        n_qubits=N_QUBITS,
        max_steps=MAX_STEPS,
        target_mode="reachable",
        target_min_gates=min_gates,
        target_max_gates=max_gates,
        goal_conditioned=True,
    )


def build_agent(env: QuantumCircuitEnv) -> DQN:
    """Initialise a DQN agent with Hindsight Experience Replay.

    HER relabels failed trajectories with goals the agent *did* reach, turning the
    sparse goal reward into a dense learning signal — the standard remedy for the
    sparse-reward landscape of unitary inversion. Hyperparameters favour sample
    efficiency so learning makes progress within the 50k-step budget.
    """
    Path(TENSORBOARD_DIR).mkdir(parents=True, exist_ok=True)
    return DQN(
        policy="MultiInputPolicy",
        env=env,
        learning_rate=3e-4,
        max_grad_norm=1.0,
        buffer_size=100_000,
        learning_starts=1_000,
        batch_size=256,
        gamma=0.98,
        train_freq=1,
        gradient_steps=1,
        target_update_interval=1_000,
        exploration_fraction=0.5,
        exploration_final_eps=0.05,
        policy_kwargs=dict(net_arch=[256, 256, 256]),
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs=dict(
            n_sampled_goal=8,
            goal_selection_strategy="future",
        ),
        seed=SEED,
        tensorboard_log=TENSORBOARD_DIR,
        verbose=1,
    )


def train(total_timesteps: int = TOTAL_TIMESTEPS) -> DQN:
    """Train the DQN+HER agent, persist reward metrics, and serialise the weights."""
    # Global determinism for Python/NumPy/PyTorch. DQN(seed=SEED) additionally
    # seeds the env's action/observation spaces and the first reset, so a given
    # code revision reproduces the same run bit-for-bit.
    set_random_seed(SEED)
    env = make_env(curriculum=True)
    agent = build_agent(env)
    reward_cb = RewardComponentCallback()
    curriculum_cb = CurriculumCallback()

    logger.info("Starting DQN+HER training for %d timesteps...", total_timesteps)
    agent.learn(
        total_timesteps=total_timesteps,
        callback=[reward_cb, curriculum_cb],
        progress_bar=False,
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    agent.save(str(MODEL_PATH))
    logger.info("Saved trained model to %s", MODEL_PATH)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    reward_cb.save(OUTPUT_DIR / "training_metrics.npz")
    return agent


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def _gate_fidelity(target: np.ndarray, achieved: np.ndarray) -> float:
    """Global-phase invariant gate fidelity, matching the environment's metric."""
    dim = target.shape[0]
    return float(np.abs(np.trace(target.conj().T @ achieved)) / dim)


def baseline_transpile(target: np.ndarray) -> tuple[int, float]:
    """Transpile ``target`` to the standard basis (opt level 3).

    Returns the resulting circuit depth and its fidelity to the target (which is
    ~1.0, since transpilation is exact up to numerical precision).
    """
    qc = QuantumCircuit(N_QUBITS)
    qc.append(UnitaryGate(target), range(N_QUBITS))
    transpiled = transpile(qc, basis_gates=BASELINE_BASIS_GATES, optimization_level=3)
    fidelity = _gate_fidelity(target, Operator(transpiled).data)
    return transpiled.depth(), fidelity


def run_agent_episode(
    agent: DQN, env: QuantumCircuitEnv, target: np.ndarray
) -> tuple[int, int, float]:
    """Roll out the policy on a fixed ``target``.

    Returns ``(native_depth, transpiled_depth, fidelity)``:
        - ``native_depth``     : depth of the agent's circuit in its own discrete
          gate set {X, Y, Z, H, CNOT}.
        - ``transpiled_depth`` : depth after transpiling that circuit to the *same*
          basis and optimization level as the Qiskit baseline
          (``['u','cx']``, ``optimization_level=3``). This is the like-for-like
          number: the agent's native single-qubit gates (e.g. an ``X`` then ``H``
          on one qubit) overcount versus a single ``u`` rotation, so comparing
          native depth to the baseline is biased against the agent.
    """
    obs, _ = env.reset(options={"target_unitary": target})
    terminated = truncated = False
    fidelity = 0.0
    while not (terminated or truncated):
        action, _ = agent.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(int(action))
        fidelity = info["fidelity"]
    native_depth = env.circuit.depth()
    transpiled = transpile(
        env.circuit, basis_gates=BASELINE_BASIS_GATES, optimization_level=3
    )
    return native_depth, transpiled.depth(), fidelity


def evaluate(agent: DQN, n_eval: int = N_EVAL_UNITARIES, seed: int = SEED) -> dict[str, float]:
    """Benchmark the agent against the Qiskit baseline on reachable targets."""
    env = make_env()
    rng = np.random.default_rng(seed)

    agent_fidelities: list[float] = []
    agent_depths_native: list[int] = []
    agent_depths: list[int] = []  # transpiled to the baseline basis (fair compare)
    baseline_depths: list[int] = []
    baseline_fidelities: list[float] = []
    depth_improvements: list[float] = []
    solved = 0
    baseline_failures = 0

    logger.info("Evaluating on %d reachable target unitaries...", n_eval)
    for _ in range(n_eval):
        target = env.generate_reachable_target(rng)

        # The agent is evaluated on every target (it needs no transpiler).
        a_native, a_depth, a_fid = run_agent_episode(agent, env, target)
        agent_fidelities.append(a_fid)
        agent_depths_native.append(a_native)
        agent_depths.append(a_depth)
        agent_solved = a_fid >= FIDELITY_SOLVED_THRESHOLD
        if agent_solved:
            solved += 1

        # Qiskit's 3-qubit unitary synthesis occasionally crashes ('Schur
        # decomposition failed') on certain unitaries — a transpiler bug, not an
        # agent failure. Such targets have no computable baseline, so they are
        # excluded from the depth comparison only (the agent's fidelity above is
        # still counted on all n_eval targets).
        try:
            b_depth, b_fid = baseline_transpile(target)
        except QiskitError:
            baseline_failures += 1
            continue
        baseline_depths.append(b_depth)
        baseline_fidelities.append(b_fid)
        # Depth reduction is only meaningful on episodes the agent actually
        # SOLVED: an unsolved rollout's circuit does not implement the target, so
        # its depth is not a synthesis to compare. Both depths are measured after
        # transpilation to ['u','cx'] at optimization_level=3 (like-for-like).
        if agent_solved and b_depth > 0:
            depth_improvements.append(100.0 * (b_depth - a_depth) / b_depth)

    avg_fidelity = float(np.mean(agent_fidelities))
    avg_agent_depth = float(np.mean(agent_depths))
    avg_agent_depth_native = float(np.mean(agent_depths_native))
    avg_baseline_depth = float(np.mean(baseline_depths)) if baseline_depths else float("nan")
    avg_depth_improvement = float(np.mean(depth_improvements)) if depth_improvements else 0.0
    solve_rate = 100.0 * solved / n_eval
    n_baseline = n_eval - baseline_failures
    n_depth_compared = len(depth_improvements)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUTPUT_DIR / "eval_metrics.npz",
        agent_depths=np.asarray(agent_depths, dtype=np.int64),
        agent_depths_native=np.asarray(agent_depths_native, dtype=np.int64),
        baseline_depths=np.asarray(baseline_depths, dtype=np.int64),
        agent_fidelities=np.asarray(agent_fidelities, dtype=np.float64),
        baseline_fidelities=np.asarray(baseline_fidelities, dtype=np.float64),
    )
    logger.info("Saved evaluation metrics to %s", OUTPUT_DIR / "eval_metrics.npz")

    _print_summary(
        n_eval=n_eval,
        avg_fidelity=avg_fidelity,
        solve_rate=solve_rate,
        avg_agent_depth=avg_agent_depth,
        avg_agent_depth_native=avg_agent_depth_native,
        avg_baseline_depth=avg_baseline_depth,
        avg_depth_improvement=avg_depth_improvement,
        n_baseline=n_baseline,
        baseline_failures=baseline_failures,
        n_depth_compared=n_depth_compared,
    )

    return {
        "avg_fidelity": avg_fidelity,
        "solve_rate": solve_rate,
        "avg_agent_depth": avg_agent_depth,
        "avg_agent_depth_native": avg_agent_depth_native,
        "avg_baseline_depth": avg_baseline_depth,
        "avg_depth_improvement": avg_depth_improvement,
        "n_baseline": float(n_baseline),
        "baseline_failures": float(baseline_failures),
        "n_depth_compared": float(n_depth_compared),
    }


def _print_summary(
    *,
    n_eval: int,
    avg_fidelity: float,
    solve_rate: float,
    avg_agent_depth: float,
    avg_agent_depth_native: float,
    avg_baseline_depth: float,
    avg_depth_improvement: float,
    n_baseline: int,
    baseline_failures: int,
    n_depth_compared: int,
) -> None:
    fid_ok = "PASS" if avg_fidelity >= 0.99 else "FAIL"
    # Depth reduction is only over SOLVED episodes; it is meaningful only when the
    # solve-rate is high, so it can never stand in for fidelity. Flag it as PASS
    # only if it also clears the bar AND there was something to compare.
    depth_ok = "PASS" if (avg_depth_improvement >= 15.0 and n_depth_compared > 0) else "FAIL"

    print("\n" + "=" * 60)
    print(f"  EVALUATION SUMMARY ({n_eval} target unitaries)")
    print("=" * 60)
    print(f"  Avg agent fidelity        : {avg_fidelity:.4f}   target >=0.99  [{fid_ok}]")
    print(f"  Episodes solved (>=0.99)  : {solve_rate:.1f}%")
    print(f"  Avg agent depth (native)  : {avg_agent_depth_native:.2f}")
    print(f"  Avg agent depth ([u,cx])  : {avg_agent_depth:.2f}   (transpiled, like-for-like)")
    print(f"  Avg Qiskit baseline depth : {avg_baseline_depth:.2f}  (over {n_baseline} targets)")
    print(
        f"  Depth reduction ([u,cx])  : {avg_depth_improvement:.1f}%  target >=15%  "
        f"[{depth_ok}]  (over {n_depth_compared} SOLVED targets)"
    )
    if n_depth_compared < n_baseline:
        print(
            f"  NOTE: depth reduction is over the {n_depth_compared} SOLVED targets "
            f"only (solve-rate {solve_rate:.1f}%), not all evaluated."
        )
    if baseline_failures:
        print(f"  Baseline excluded         : {baseline_failures} target(s) - Qiskit transpiler crashed")
    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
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

    set_random_seed(SEED)

    if args.skip_train:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"No saved model at {MODEL_PATH}; train first.")
        logger.info("Loading existing model from %s", MODEL_PATH)
        agent = DQN.load(str(MODEL_PATH), env=make_env())
    else:
        agent = train(total_timesteps=args.timesteps)

    evaluate(agent, n_eval=args.n_eval)


if __name__ == "__main__":
    main()
