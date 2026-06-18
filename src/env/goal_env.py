"""Goal-conditioned quantum-synthesis environment for DQN + Hindsight Replay.

This is the *forward-construction* counterpart to
:class:`src.env.quantum_env.QuantumCircuitEnv`. The circuit is built up from the
identity toward a target unitary, and the observation is a ``Dict`` of
``observation`` / ``achieved_goal`` / ``desired_goal`` so that Stable-Baselines3's
:class:`~stable_baselines3.HerReplayBuffer` can relabel goals.

Why a separate env from the PPO one:

- **HER needs a goal to relabel.** The PPO env reframes synthesis as reduction to
  the *fixed* identity (great for on-policy learning, but there is only one goal,
  so there is nothing for HER to relabel). Here the goal is the per-episode target
  unitary, and HER can relabel a failed rollout's ``desired_goal`` with a unitary
  the agent *actually* built -- turning every episode into a solved example and
  fixing the sample-inefficiency wall that stalled on-policy PPO.
- **The reward is sparse** (``0`` on reaching the target, ``-1`` otherwise) and
  computed by a *vectorised* :meth:`compute_reward`, exactly as SB3's HER requires.

The action set, gate semantics, and reachable-target generation mirror the PPO
env so the two are benchmarked on the same task against the same Qiskit baseline.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np

import gymnasium as gym
from gymnasium import spaces

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, random_unitary

from src.env.quantum_env import FIDELITY_SOLVED_THRESHOLD

logger = logging.getLogger(__name__)


class GoalConditionedQuantumEnv(gym.Env):
    """Forward-construction unitary synthesis with Dict goal spaces for HER.

    Observation
        ``Dict`` with three equal-length ``Box`` entries, each the flattened
        ``[Re(U), Im(U)]`` of a ``dim x dim`` unitary (length ``2 * dim**2``):
        ``observation`` and ``achieved_goal`` both hold the current circuit
        unitary, ``desired_goal`` holds the target.

    Action
        ``Discrete`` index into the same gate table as the PPO env: single-qubit
        ``X, Y, Z, H`` per qubit plus ``CNOT`` on every ordered pair.

    Reward
        Sparse and goal-based: ``0`` when the achieved unitary matches the desired
        one to ``FIDELITY_SOLVED_THRESHOLD``, else ``-1`` (computed by the
        vectorised :meth:`compute_reward` so HER can relabel in batch).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        n_qubits: int = 2,
        max_steps: int = 20,
        target_min_gates: int = 2,
        target_max_gates: int = 3,
    ) -> None:
        super().__init__()

        if n_qubits < 1:
            raise ValueError(f"n_qubits must be >= 1, got {n_qubits}")
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        if target_min_gates < 1:
            raise ValueError(f"target_min_gates must be >= 1, got {target_min_gates}")
        if target_max_gates < target_min_gates:
            raise ValueError(
                f"target_max_gates ({target_max_gates}) must be >= "
                f"target_min_gates ({target_min_gates})"
            )

        self.n_qubits = int(n_qubits)
        self.max_steps = int(max_steps)
        self.target_min_gates = int(target_min_gates)
        self.target_max_gates = int(target_max_gates)

        self.dim = 2 ** self.n_qubits
        self._identity = np.eye(self.dim, dtype=np.complex128)

        self._action_table = self._build_action_table()
        self._action_matrices = self._build_action_matrices()
        self.action_space = spaces.Discrete(len(self._action_table))

        self._goal_dim = 2 * self.dim * self.dim
        goal_box = spaces.Box(-1.0, 1.0, shape=(self._goal_dim,), dtype=np.float32)
        self.observation_space = spaces.Dict(
            {
                "observation": goal_box,
                "achieved_goal": goal_box,
                "desired_goal": goal_box,
            }
        )

        # Episode state, fully (re)initialised in reset().
        self._target_unitary = self._identity.copy()
        self._current_unitary = self._identity.copy()
        self.circuit = QuantumCircuit(self.n_qubits)
        self._current_step = 0

    # ------------------------------------------------------------------
    # Action table / gate matrices (mirrors QuantumCircuitEnv)
    # ------------------------------------------------------------------
    def _build_action_table(self) -> list[tuple[str, tuple[int, ...]]]:
        table: list[tuple[str, tuple[int, ...]]] = []
        for gate in ("x", "y", "z", "h"):
            for q in range(self.n_qubits):
                table.append((gate, (q,)))
        for control in range(self.n_qubits):
            for target in range(self.n_qubits):
                if control != target:
                    table.append(("cx", (control, target)))
        return table

    def _apply_gate(self, circuit: QuantumCircuit, action: int) -> None:
        gate, qubits = self._action_table[action]
        getattr(circuit, gate)(*qubits)

    def _build_action_matrices(self) -> list[np.ndarray]:
        matrices: list[np.ndarray] = []
        for action in range(len(self._action_table)):
            qc = QuantumCircuit(self.n_qubits)
            self._apply_gate(qc, action)
            matrices.append(Operator(qc).data)
        return matrices

    def set_curriculum(self, target_min_gates: int, target_max_gates: int) -> None:
        """Adjust the reachable-target gate-count range mid-training (curriculum)."""
        if target_min_gates < 1:
            raise ValueError(f"target_min_gates must be >= 1, got {target_min_gates}")
        if target_max_gates < target_min_gates:
            raise ValueError(
                f"target_max_gates ({target_max_gates}) must be >= "
                f"target_min_gates ({target_min_gates})"
            )
        self.target_min_gates = int(target_min_gates)
        self.target_max_gates = int(target_max_gates)

    def generate_reachable_target(self, rng: np.random.Generator) -> np.ndarray:
        """Build a target unitary from a random sequence of the env's own gates."""
        qc = QuantumCircuit(self.n_qubits)
        n_actions = len(self._action_table)
        n_gates = int(rng.integers(self.target_min_gates, self.target_max_gates + 1))
        for _ in range(n_gates):
            self._apply_gate(qc, int(rng.integers(0, n_actions)))
        return Operator(qc).data

    # ------------------------------------------------------------------
    # Goal encoding / reward
    # ------------------------------------------------------------------
    def _encode(self, unitary: np.ndarray) -> np.ndarray:
        """Flatten a complex unitary to ``[Re, Im]`` float32 of length 2*dim**2."""
        return np.concatenate(
            [np.real(unitary).ravel(), np.imag(unitary).ravel()]
        ).astype(np.float32)

    def _obs(self) -> dict[str, np.ndarray]:
        achieved = self._encode(self._current_unitary)
        return {
            "observation": achieved.copy(),
            "achieved_goal": achieved,
            "desired_goal": self._encode(self._target_unitary),
        }

    def compute_reward(
        self,
        achieved_goal: np.ndarray,
        desired_goal: np.ndarray,
        info: Any,
    ) -> np.ndarray | float:
        """Sparse goal reward, vectorised for HER relabelling.

        Accepts either a single goal pair (1-D arrays) or a batch (2-D, one goal
        per row). Returns ``0.0`` where the global-phase-invariant gate fidelity
        between the achieved and desired unitary reaches the solve threshold and
        ``-1.0`` otherwise. The fidelity ``|Tr(A^dagger B)| / dim`` equals
        ``|sum(conj(A) * B)| / dim`` elementwise, which vectorises cleanly.
        """
        ag = np.asarray(achieved_goal, dtype=np.float32)
        dg = np.asarray(desired_goal, dtype=np.float32)
        single = ag.ndim == 1
        if single:
            ag = ag[None, :]
            dg = dg[None, :]

        half = ag.shape[1] // 2
        d = self.dim
        a = (ag[:, :half] + 1j * ag[:, half:]).reshape(-1, d, d)
        b = (dg[:, :half] + 1j * dg[:, half:]).reshape(-1, d, d)
        overlap = np.abs(np.sum(np.conj(a) * b, axis=(1, 2))) / d
        reward = np.where(overlap >= FIDELITY_SOLVED_THRESHOLD, 0.0, -1.0)
        return float(reward[0]) if single else reward

    def _fidelity_to_target(self) -> float:
        overlap = np.trace(self._target_unitary.conj().T @ self._current_unitary)
        return float(np.abs(overlap) / self.dim)

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)

        injected = None if options is None else options.get("target_unitary")
        if injected is not None:
            target = np.asarray(getattr(injected, "data", injected), dtype=np.complex128)
            if target.shape != (self.dim, self.dim):
                raise ValueError(
                    f"target_unitary must have shape {(self.dim, self.dim)}, "
                    f"got {target.shape}"
                )
            self._target_unitary = target
        else:
            self._target_unitary = self.generate_reachable_target(self.np_random)

        # Forward construction: start from the identity and build toward the target.
        self._current_unitary = self._identity.copy()
        self.circuit = QuantumCircuit(self.n_qubits)
        self._current_step = 0
        return self._obs(), {}

    def step(
        self, action: int
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(
                f"Invalid action {action}; expected 0 <= action < {self.action_space.n}"
            )

        self._apply_gate(self.circuit, action)
        self._current_unitary = self._action_matrices[action] @ self._current_unitary
        self._current_step += 1

        obs = self._obs()
        reward = float(self.compute_reward(obs["achieved_goal"], obs["desired_goal"], None))
        fidelity = self._fidelity_to_target()
        terminated = fidelity >= FIDELITY_SOLVED_THRESHOLD
        truncated = self._current_step >= self.max_steps

        info = {
            "fidelity": fidelity,
            "is_success": bool(terminated),
            "step": self._current_step,
            "gate": self._action_table[action],
        }
        return obs, reward, terminated, truncated, info
