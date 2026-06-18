# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A reinforcement-learning system ("Skibidi Schrödinger" team project) that trains a PPO
agent to synthesize a 2-qubit quantum circuit matching a target unitary, benchmarked
against Qiskit's `transpile(optimization_level=3)`. `README.md` is written as an honest
**post-mortem**: the pipeline runs end-to-end but the manual's quantitative targets
(avg fidelity ≥ 0.99, ≥ 15 % depth reduction) are not met and are argued to be
structurally unattainable under this formulation. Do not "fix the numbers" to hit the
targets — the README's analysis (and the metrics in `outputs/`) are the deliverable.

## Commands

The venv lives at `.venv/`. On Windows use `.venv\Scripts\python.exe`; activate with
`.\.venv\Scripts\Activate.ps1`. Run modules with `-m` from the repo root (the package is
`src`, imported as `from src.env...`).

```powershell
.\.venv\Scripts\python.exe -m src.agents.train                          # full 50k-step train + 100-unitary eval
.\.venv\Scripts\python.exe -m src.agents.train --timesteps 2000 --n-eval 10   # quick smoke run
.\.venv\Scripts\python.exe -m src.agents.train --skip-train             # eval the saved model only
.\.venv\Scripts\python.exe -m src.utils.plotter                         # regenerate figures from saved .npz
```

There is **no test suite, linter, or build step** configured. `pip install -r requirements.txt`
to set up (Python 3.14; pinned Qiskit 2.4.2, Gymnasium 1.3.0, stable-baselines3 2.9.0,
torch 2.12.1 CPU). `--skip-train` and `plotter` require pre-existing artifacts in
`models/` and `outputs/`.

## Architecture

Three modules, a one-way data flow: **env → train → plotter**, with `outputs/*.npz` as
the handoff between training and plotting.

- **`src/env/quantum_env.py` — `QuantumCircuitEnv` (`gymnasium.Env`).** The agent appends
  gates to a Qiskit `QuantumCircuit` to match a target unitary.
  - *Observation*: flat `Box(float32)` of `[Re(U_target), Im(U_target), Re(U_current), Im(U_current)]`,
    size `2·2·(2ⁿ)²` = 64 for n=2.
  - *Action*: `Discrete` table built by `_build_action_table()` — `X,Y,Z,H` on each qubit
    plus `CNOT` on each ordered pair (10 actions for n=2).
  - *Reward* (per step): `PROGRESS_SCALE·(F − F_prev) + STEP_PENALTY`, plus `SUCCESS_BONUS`
    when `F ≥ FIDELITY_SOLVED_THRESHOLD` (0.99). `F` is global-phase-invariant gate
    fidelity `|Tr(U_target†·U_current)| / 2ⁿ`.
  - *Targets*: `target_mode="reachable"` (the only mode used) — `generate_reachable_target()`
    builds the target from a random 2–3-gate sequence of the env's **own** gates, so an
    exact solution provably exists. A `haar` mode exists but the finite gate set cannot
    reach continuous unitaries. Evaluation injects a fixed target via
    `reset(options={"target_unitary": U})` so the agent and Qiskit baseline see the same one.

- **`src/agents/train.py`** — PPO (`MlpPolicy`, lr 3e-4, n_steps 2048, batch 64, gamma 0.99).
  `RewardComponentCallback` sums the env's per-step `info["progress_reward"]`/`["depth_penalty"]`
  per episode for the ablation plot. `evaluate()` rolls out the policy deterministically and
  calls `baseline_transpile()` (Qiskit opt-level 3, basis `['u','cx']`) on the same target.
  Config constants (`N_QUBITS`, `TOTAL_TIMESTEPS`, etc.) are module-level at the top.

- **`src/utils/plotter.py`** — reads `outputs/eval_metrics.npz` + `training_metrics.npz`,
  writes `fidelity_vs_depth.png` and `reward_ablation.png`. Headless (`matplotlib.use("Agg")`).

Artifacts: `models/ppo_quantum_agent.zip`, `outputs/{training,eval}_metrics.npz` +
two PNGs, `tensorboard_logs/PPO_*/`.

## Gotchas

- **Training is not seeded.** PPO's RNG is left at default, so each `train.py` run produces
  slightly different metrics (fidelity, solve rate, depth) and overwrites `models/` and
  `outputs/`. The README's results table is a snapshot of one run; re-running shifts the
  numbers by a few points while the qualitative story (both targets FAIL) is stable. Do not
  re-run the full pipeline casually if you need the artifacts to match the README table.
- The 0.99 fidelity / 15 % depth targets are unreachable by design under this formulation
  (see `README.md` Failure Analysis and the memory note on the fidelity ceiling). Treat them
  as documented limitations, not bugs to chase.
