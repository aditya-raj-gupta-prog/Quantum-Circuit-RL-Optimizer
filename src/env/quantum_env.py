"""Custom Gymnasium environment for quantum circuit synthesis with RL.

This environment frames synthesis as *inverse-to-identity reduction*: the episode
starts with a running unitary equal to a sampled target ``U_target``, and each
action left-multiplies it by the chosen gate. Because every gate in the action
set is its own inverse, applying the target's generating gates in the right order
drives the running unitary back to the identity. The agent therefore learns to
*disassemble* the target; its applied gate sequence (reversed) is a synthesis of
``U_target``. Casting the goal as the *fixed* identity matrix — and observing only
the single running unitary — makes the RL problem markedly better conditioned
than goal-conditioned matrix matching.

This module deliberately depends only on the modern Qiskit API
(``qiskit.quantum_info``) and avoids deprecated execute/Aer-based unitary
extraction. Gate matrices are obtained directly via
:class:`qiskit.quantum_info.Operator`.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np

import gymnasium as gym
from gymnasium import spaces

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, random_unitary

logger = logging.getLogger(__name__)

# Fidelity (to the identity) above which the target is considered reduced/solved.
FIDELITY_SOLVED_THRESHOLD: float = 0.99

# Reward shaping coefficients.
#
# These were rescaled to fix the high-variance return problem that stalled PPO:
# the old SUCCESS_BONUS (+100) was ~30-50x the dense progress signal (Frobenius
# delta, ~1-3 per episode), so each rollout's mean was dominated by how many rare
# solves happened to land and the value function could not fit it. We now amplify
# the dense term (PROGRESS_SCALE) and shrink the terminal bonus so the two are of
# comparable magnitude, giving PPO a smooth, low-variance signal to climb.
PROGRESS_SCALE: float = 5.0  # alpha: scales the dense distance-reduction reward
STEP_PENALTY: float = -0.1  # beta: per-action penalty to discourage depth
SUCCESS_BONUS: float = 10.0  # gamma: flat bonus for reaching the identity (flat mode)
TOGGLE_PENALTY: float = -0.5  # delta: penalty for immediately undoing the prior
#                               action (repeating a self-inverse gate is a no-op
#                               loop, since M @ M = I for every gate in the set)

# Goal-conditioned (DQN+HER) sparse reward, Markovian in the goals so HER can
# recompute it for relabelled goals. The standard sparse {0, -1} gave the
# strongest result (0.926 fidelity / 92% solved); a dense -log(distance) variant
# was tried and regressed it to ~0.76 (reward hacking), so we keep sparse.
GOAL_SUCCESS_REWARD: float = 0.0   # reward on reaching the desired goal
GOAL_STEP_REWARD: float = -1.0     # reward on every non-goal step


class QuantumCircuitEnv(gym.Env):
    """A Gymnasium environment for unitary synthesis by inverse-to-identity.

    The episode starts with a running unitary equal to the target ``U_target``;
    each action left-multiplies it by the chosen gate. Since every gate in the
    action set is its own inverse, applying the target's generating gates in the
    right order drives the running unitary to the identity. The agent's applied
    gate sequence (reversed) is therefore a synthesis of ``U_target``.

    Observation
        Flat ``Box`` of ``float32`` holding the real and imaginary parts of the
        *current running unitary only*, concatenated as ``[Re(U_run), Im(U_run)]``.
        The goal is the fixed identity, so the target need not appear in the
        observation. Total length is ``2 * (2**n * 2**n)``.

    Action
        ``Discrete`` index into a fixed table of universal gates: single-qubit
        ``X, Y, Z, H`` on every qubit, plus ``CNOT`` on every ordered
        control/target pair.

    Reward
        Dense progress toward the identity in Frobenius distance:
        ``(d_prev - d_curr) + STEP_PENALTY`` where ``d = ||U_run - I||_F``, plus a
        flat ``SUCCESS_BONUS`` when the running unitary reaches the identity
        (identity fidelity ``>= FIDELITY_SOLVED_THRESHOLD``).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        n_qubits: int = 2,
        max_steps: int = 20,
        target_mode: str = "reachable",
        target_min_gates: int = 2,
        target_max_gates: int = 3,
        goal_conditioned: bool = False,
    ) -> None:
        super().__init__()

        if n_qubits < 1:
            raise ValueError(f"n_qubits must be >= 1, got {n_qubits}")
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        if target_mode not in ("reachable", "haar"):
            raise ValueError(
                f"target_mode must be 'reachable' or 'haar', got {target_mode!r}"
            )
        if target_min_gates < 1:
            raise ValueError(f"target_min_gates must be >= 1, got {target_min_gates}")
        if target_max_gates < target_min_gates:
            raise ValueError(
                f"target_max_gates ({target_max_gates}) must be >= "
                f"target_min_gates ({target_min_gates})"
            )

        self.n_qubits: int = int(n_qubits)
        self.max_steps: int = int(max_steps)
        # 'reachable' targets are built from a random sequence of the env's own
        # gates, guaranteeing an exact (identity-reducible) solution exists. Each
        # target uses a random gate count drawn uniformly from
        # [target_min_gates, target_max_gates]; keeping this short (2-3 gates)
        # makes the reduction path shallow and the task learnable. 'haar' samples
        # a continuous random unitary, which the finite gate set generally cannot
        # reduce to the identity.
        self.target_mode: str = target_mode
        self.target_min_gates: int = int(target_min_gates)
        self.target_max_gates: int = int(target_max_gates)

        # Dimension of the Hilbert space, i.e. the unitary is dim x dim.
        self.dim: int = 2 ** self.n_qubits
        self._identity: np.ndarray = np.eye(self.dim, dtype=np.complex128)

        # Static action table mapping discrete integers to gates, plus the
        # corresponding dim x dim gate matrices so the running unitary can be
        # updated by a cheap left-multiplication each step.
        self._action_table: list[tuple[str, tuple[int, ...]]] = self._build_action_table()
        self._action_matrices: list[np.ndarray] = self._build_action_matrices()
        self.action_space = spaces.Discrete(len(self._action_table))

        # An observation packs the real and imaginary parts of a dim x dim
        # unitary (entries have magnitude <= 1, so parts lie in [-1, 1]).
        self._goal_size: int = 2 * (self.dim * self.dim)
        self._identity_flat: np.ndarray = self._flatten(self._identity)

        # Two observation modes:
        #   * flat (default)      : a single Box of the running unitary, for PPO.
        #   * goal_conditioned     : a Dict {observation, achieved_goal,
        #     desired_goal} required by Stable-Baselines3's HerReplayBuffer.
        #     'achieved_goal' is the running unitary; 'desired_goal' is the unitary
        #     to reach (the identity in inverse-to-identity mode, or a relabelled
        #     goal injected by HER). The sparse reward is computed by
        #     ``compute_reward`` so HER can recompute it for relabelled goals.
        self.goal_conditioned: bool = bool(goal_conditioned)
        if self.goal_conditioned:
            box = spaces.Box(low=-1.0, high=1.0, shape=(self._goal_size,), dtype=np.float32)
            self.observation_space = spaces.Dict(
                {"observation": box, "achieved_goal": box, "desired_goal": box}
            )
        else:
            self.observation_space = spaces.Box(
                low=-1.0,
                high=1.0,
                shape=(self._goal_size,),
                dtype=np.float32,
            )

        # Episode state, fully (re)initialised in reset(). The running unitary
        # starts at the target and is driven toward the identity.
        self._target_unitary: np.ndarray = self._identity.copy()
        self._running_unitary: np.ndarray = self._identity.copy()
        self.circuit: QuantumCircuit = QuantumCircuit(self.n_qubits)
        self._current_step: int = 0
        self._last_fidelity: float = 0.0
        self._last_distance: float = 0.0

        logger.debug(
            "Initialised QuantumCircuitEnv(n_qubits=%d, max_steps=%d, "
            "goal_conditioned=%s): %d actions, goal vector size %d",
            self.n_qubits,
            self.max_steps,
            self.goal_conditioned,
            self.action_space.n,
            self._goal_size,
        )

    # ------------------------------------------------------------------
    # Action table construction / decoding
    # ------------------------------------------------------------------
    def _build_action_table(self) -> list[tuple[str, tuple[int, ...]]]:
        """Enumerate every available gate as a ``(name, qubits)`` entry.

        Single-qubit gates ``X, Y, Z, H`` are mapped to each qubit, and ``CNOT``
        is mapped to every ordered ``(control, target)`` pair with distinct
        qubits.
        """
        table: list[tuple[str, tuple[int, ...]]] = []

        for gate in ("x", "y", "z", "h"):
            for q in range(self.n_qubits):
                table.append((gate, (q,)))

        for control in range(self.n_qubits):
            for target in range(self.n_qubits):
                if control != target:
                    table.append(("cx", (control, target)))

        return table

    def _build_action_matrices(self) -> list[np.ndarray]:
        """Precompute the ``dim x dim`` unitary matrix for each action.

        These let ``step`` advance the running unitary with a single
        left-multiplication (``U_run <- M_action @ U_run``) instead of rebuilding
        and re-simulating a Qiskit circuit each step.
        """
        matrices: list[np.ndarray] = []
        for action in range(len(self._action_table)):
            qc = QuantumCircuit(self.n_qubits)
            self._apply_gate(qc, action)
            matrices.append(Operator(qc).data)
        return matrices

    def _apply_gate(self, circuit: QuantumCircuit, action: int) -> None:
        """Append the gate referenced by ``action`` to an arbitrary circuit."""
        gate, qubits = self._action_table[action]

        if gate == "x":
            circuit.x(*qubits)
        elif gate == "y":
            circuit.y(*qubits)
        elif gate == "z":
            circuit.z(*qubits)
        elif gate == "h":
            circuit.h(*qubits)
        elif gate == "cx":
            circuit.cx(*qubits)
        else:  # pragma: no cover - guarded by _build_action_table
            raise ValueError(f"Unknown gate '{gate}' for action {action}")

    def _apply_action(self, action: int) -> None:
        """Append the gate referenced by ``action`` to the active circuit.

        The circuit records the agent's applied gates purely so its depth (the
        synthesis path length) can be read out and compared against the Qiskit
        baseline; the running unitary itself is advanced separately in ``step``.
        """
        self._apply_gate(self.circuit, action)

    def generate_reachable_target(self, rng: np.random.Generator) -> np.ndarray:
        """Build a target unitary from a random sequence of the env's own gates.

        The number of gates is drawn uniformly from
        ``[target_min_gates, target_max_gates]`` so that targets stay shallow and
        a sequence reducing them exactly to the identity is guaranteed to exist
        within the agent's action budget. ``rng`` makes the draw reproducible and
        lets callers (e.g. evaluation) generate the same target for the agent and
        the Qiskit baseline without disturbing internal episode state.
        """
        qc = QuantumCircuit(self.n_qubits)
        n_actions = len(self._action_table)
        n_gates = int(rng.integers(self.target_min_gates, self.target_max_gates + 1))
        for _ in range(n_gates):
            self._apply_gate(qc, int(rng.integers(0, n_actions)))
        return Operator(qc).data

    def set_curriculum(self, target_min_gates: int, target_max_gates: int) -> None:
        """Adjust the reachable-target gate-count range mid-training.

        Driven by the training curriculum callback: start with trivial 1-gate
        targets (which the agent can master quickly) and widen the range only as
        the rolling solve-rate rises, so the policy learns short inversions before
        being exposed to the full 2-3-gate difficulty. Takes effect on the next
        ``reset()``.
        """
        if target_min_gates < 1:
            raise ValueError(f"target_min_gates must be >= 1, got {target_min_gates}")
        if target_max_gates < target_min_gates:
            raise ValueError(
                f"target_max_gates ({target_max_gates}) must be >= "
                f"target_min_gates ({target_min_gates})"
            )
        self.target_min_gates = int(target_min_gates)
        self.target_max_gates = int(target_max_gates)
        logger.debug(
            "set_curriculum(): targets now drawn from [%d, %d] gates",
            self.target_min_gates,
            self.target_max_gates,
        )

    # ------------------------------------------------------------------
    # Observation / metric helpers
    # ------------------------------------------------------------------
    def _flatten(self, matrix: np.ndarray) -> np.ndarray:
        """Flatten a complex dim x dim matrix to ``[Re, Im]`` float32."""
        return np.concatenate(
            [np.real(matrix).ravel(), np.imag(matrix).ravel()]
        ).astype(np.float32)

    def _build_observation(self, running_unitary: np.ndarray):
        """Return the observation for the current mode (flat array or goal Dict)."""
        flat = self._flatten(running_unitary)
        if not self.goal_conditioned:
            return flat
        return {
            "observation": flat,
            "achieved_goal": flat,
            "desired_goal": self._identity_flat.copy(),
        }

    def _identity_fidelity(self, running_unitary: np.ndarray) -> float:
        r"""Global-phase invariant fidelity of the running unitary to the identity.

        ``F = (1 / 2**n) * | Tr(I^\dagger @ U_run) | = | Tr(U_run) | / 2**n``
        """
        return float(np.abs(np.trace(running_unitary)) / self.dim)

    def _identity_distance(self, running_unitary: np.ndarray) -> float:
        """Frobenius distance of the running unitary to the identity."""
        return float(np.linalg.norm(running_unitary - self._identity))

    def _unflatten_goals(self, flat: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`_flatten`, vectorised over a leading batch axis.

        ``flat`` has shape ``(..., 2 * dim * dim)``; returns complex matrices of
        shape ``(..., dim, dim)``.
        """
        flat = np.asarray(flat, dtype=np.float64)
        half = self.dim * self.dim
        real = flat[..., :half].reshape(*flat.shape[:-1], self.dim, self.dim)
        imag = flat[..., half:].reshape(*flat.shape[:-1], self.dim, self.dim)
        return real + 1j * imag

    def compute_reward(self, achieved_goal, desired_goal, info=None):
        """Sparse goal reward used by HER (must be Markovian in the goals).

        Returns ``GOAL_SUCCESS_REWARD`` when the achieved unitary matches the
        desired one to within ``FIDELITY_SOLVED_THRESHOLD`` (global-phase-invariant
        gate fidelity), and ``GOAL_STEP_REWARD`` otherwise. Vectorised over a
        leading batch axis so that Stable-Baselines3's :class:`HerReplayBuffer` can
        recompute rewards for relabelled goals in batches.
        """
        a = self._unflatten_goals(achieved_goal)
        d = self._unflatten_goals(desired_goal)
        single = a.ndim == 2
        if single:
            a = a[None]
            d = d[None]
        # fidelity = | Tr(A^dagger D) | / dim, computed per batch element.
        overlap = np.abs(np.sum(np.conj(a) * d, axis=(-2, -1))) / self.dim
        reward = np.where(
            overlap >= FIDELITY_SOLVED_THRESHOLD, GOAL_SUCCESS_REWARD, GOAL_STEP_REWARD
        ).astype(np.float32)
        return float(reward[0]) if single else reward

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Sample a target and set the running unitary to it.

        By default a target is generated according to ``target_mode``
        ('reachable' builds it from a random sequence of the env's own gates;
        'haar' samples a continuous random unitary). For evaluation against a
        fixed benchmark, a specific target can be injected via
        ``options={"target_unitary": U}`` where ``U`` is a ``dim x dim`` unitary
        matrix (NumPy array or anything exposing ``.data``). The running unitary
        is initialised to the target; the agent's job is to reduce it to ``I``.
        """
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
            logger.debug("reset(): using injected target unitary")
        elif self.target_mode == "reachable":
            self._target_unitary = self.generate_reachable_target(self.np_random)
            logger.debug("reset(): generated reachable target")
        else:
            # Derive a seed for Qiskit's sampler from Gymnasium's seeded RNG so
            # that a given ``seed`` yields a reproducible target unitary.
            qiskit_seed = int(self.np_random.integers(0, 2**32 - 1))
            self._target_unitary = random_unitary(self.dim, seed=qiskit_seed).data
            logger.debug("reset(): haar target sampled with qiskit_seed=%d", qiskit_seed)

        # Running unitary starts AT the target; the agent reduces it to identity.
        self._running_unitary = self._target_unitary.copy()
        self.circuit = QuantumCircuit(self.n_qubits)
        self._current_step = 0
        # Track the previous action so step() can penalise immediately undoing it.
        self.last_action: Optional[int] = None

        # Cache fidelity/distance so step() need not recompute the pre-action state.
        self._last_fidelity = self._identity_fidelity(self._running_unitary)
        self._last_distance = self._identity_distance(self._running_unitary)
        observation = self._build_observation(self._running_unitary)

        return observation, {}

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Left-multiply the running unitary by ``action`` and return the transition."""
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(
                f"Invalid action {action}; expected 0 <= action < {self.action_space.n}"
            )

        # Distance to identity before this gate was cached on reset / the previous
        # step, so no extra computation is needed here.
        prev_distance = self._last_distance

        # Record the gate for depth read-out and advance the running unitary by a
        # left-multiplication: U_run <- M_action @ U_run.
        self._apply_action(action)
        self._running_unitary = self._action_matrices[action] @ self._running_unitary
        self._current_step += 1

        fidelity = self._identity_fidelity(self._running_unitary)
        distance = self._identity_distance(self._running_unitary)
        self._last_fidelity = fidelity
        self._last_distance = distance

        observation = self._build_observation(self._running_unitary)

        terminated = fidelity >= FIDELITY_SOLVED_THRESHOLD
        truncated = self._current_step >= self.max_steps

        is_toggle = self.last_action is not None and action == self.last_action
        # Remember this action for the next step's toggle check.
        self.last_action = action

        if self.goal_conditioned:
            # Sparse goal reward (Markovian in achieved/desired) so HER can
            # relabel and recompute it. 0 on reaching the goal, -1 per step
            # otherwise — the per-step penalty already encourages short circuits.
            reward = self.compute_reward(
                self._flatten(self._running_unitary), self._identity_flat, info=None
            )
            info: dict[str, Any] = {
                "fidelity": fidelity,
                "distance": distance,
                "is_success": bool(terminated),
                # Surface the sparse return under the names the reward-tracking
                # callback expects, so the training curve still plots.
                "progress_reward": float(reward),
                "depth_penalty": 0.0,
                "step": self._current_step,
                "gate": self._action_table[action],
            }
        else:
            # Shaped reward: dense progress = reduction in distance-to-identity, a
            # per-step depth penalty, a terminal bonus for reaching I, and an
            # anti-toggle penalty for immediately undoing the prior action
            # (repeating a self-inverse gate is a wasteful no-op loop).
            toggle_penalty = TOGGLE_PENALTY if is_toggle else 0.0
            progress_reward = PROGRESS_SCALE * (prev_distance - distance)
            depth_penalty = STEP_PENALTY
            reward = progress_reward + depth_penalty + toggle_penalty
            if terminated:
                reward += SUCCESS_BONUS

            info = {
                "fidelity": fidelity,
                "distance": distance,
                "prev_distance": prev_distance,
                "progress_reward": progress_reward,
                "depth_penalty": depth_penalty,
                "toggle_penalty": toggle_penalty,
                "is_toggle": is_toggle,
                "step": self._current_step,
                "gate": self._action_table[action],
            }

        logger.debug(
            "step(action=%d -> %s): F_to_I=%.4f, d_to_I=%.4f (dd=%+.4f), "
            "reward=%.4f, terminated=%s, truncated=%s",
            action,
            self._action_table[action],
            fidelity,
            distance,
            prev_distance - distance,
            reward,
            terminated,
            truncated,
        )

        return observation, reward, terminated, truncated, info
