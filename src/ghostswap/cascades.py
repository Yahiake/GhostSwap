"""Normalized linear and nonlinear component cascades with explicit replacement semantics."""
from __future__ import annotations

from typing import Sequence
import numpy as np

DEFAULT_POLES: tuple[float, ...] = (0.12, 0.33, 0.58, 0.81)
DEFAULT_REPLACEMENT_POLE: float = 0.05


def simulate_linear_cascade(
    poles: Sequence[float],
    u: np.ndarray,
    initial_states: np.ndarray | None = None,
    input_gain: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a DC-normalized serial cascade of first-order LTI stages.

    Each stage j satisfies:
        s_j[t+1] = p_j * s_j[t] + (1 - p_j) * v_j[t]
    where v_0[t] = (input_gain / (1 - p_0)) * u[t] if input_gain is provided,
    otherwise v_0[t] = u[t] (unit DC gain overall).
    Returns (output_y, full_state_history) with length len(u) + 1.
    """
    p = np.asarray(poles, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    n = len(p)
    states = np.zeros((n, len(u) + 1), dtype=np.float64)
    if initial_states is not None:
        states[:, 0] = np.asarray(initial_states, dtype=np.float64)

    drive_scale = (1.0 - p[0]) if input_gain is None else (input_gain / np.prod(1.0 - p[1:]))
    for t in range(len(u)):
        states[0, t + 1] = p[0] * states[0, t] + drive_scale * u[t]
        for j in range(1, n):
            states[j, t + 1] = p[j] * states[j, t] + (1.0 - p[j]) * states[j - 1, t]
    return states[-1].copy(), states


def simulate_nonlinear_cascade(
    poles: Sequence[float],
    u: np.ndarray,
    initial_states: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a saturating tanh cascade: s_j[t+1] = p_j * s_j[t] + (1 - p_j) * tanh(v_j[t])."""
    p = np.asarray(poles, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    n = len(p)
    states = np.zeros((n, len(u) + 1), dtype=np.float64)
    if initial_states is not None:
        states[:, 0] = np.asarray(initial_states, dtype=np.float64)

    for t in range(len(u)):
        states[0, t + 1] = p[0] * states[0, t] + (1.0 - p[0]) * np.tanh(u[t])
        for j in range(1, n):
            states[j, t + 1] = p[j] * states[j, t] + (1.0 - p[j]) * np.tanh(states[j - 1, t])
    return states[-1].copy(), states


def simulate_cascade_batch(
    poles_batch: np.ndarray,
    u: np.ndarray,
    initial_states: np.ndarray | None = None,
    nonlinear: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized cascade simulation for a batch of pole vectors (batch, n_stages)."""
    p = np.asarray(poles_batch, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    b, n = p.shape
    states = np.zeros((b, n, len(u) + 1), dtype=np.float64)
    if initial_states is not None:
        states[:, :, 0] = np.asarray(initial_states, dtype=np.float64)

    one_minus_p = 1.0 - p
    u_eff = np.tanh(u) if nonlinear else u
    for t in range(len(u)):
        states[:, 0, t + 1] = p[:, 0] * states[:, 0, t] + one_minus_p[:, 0] * u_eff[t]
        for j in range(1, n):
            inp = np.tanh(states[:, j - 1, t]) if nonlinear else states[:, j - 1, t]
            states[:, j, t + 1] = p[:, j] * states[:, j, t] + one_minus_p[:, j] * inp
    return states[:, -1, :].copy(), states


def replace_stage_and_simulate(
    pre_poles: Sequence[float],
    stage_index: int,
    new_pole: float,
    u_pre: np.ndarray,
    u_post: np.ndarray,
    carry_state: bool = True,
    nonlinear: bool = False,
) -> tuple[np.ndarray, np.ndarray, tuple[float, ...]]:
    """Run pre-replacement trajectory, replace a named stage, and continue simulation.

    When carry_state=True, each internal stage keeps its state at replacement time
    (the new stage replaces the old stage's parameter while carrying its state).
    When carry_state=False, all states are reset to zero at replacement.
    """
    sim_fn = simulate_nonlinear_cascade if nonlinear else simulate_linear_cascade
    _, pre_states = sim_fn(pre_poles, u_pre)
    init = pre_states[:, -1] if carry_state else None
    post_poles = tuple(
        float(new_pole) if i == stage_index else float(v)
        for i, v in enumerate(pre_poles)
    )
    post_y, post_states = sim_fn(post_poles, u_post, initial_states=init)
    return post_y, post_states, post_poles
