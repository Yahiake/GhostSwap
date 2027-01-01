"""GhostSwap v0.7: Augmented-Lagrangian epsilon-constrained CF-Dis solver.

Directly solves the constrained version of DivDis Def. 1 for virtual module swaps:
    max_{theta_1..theta_K}  SwapSpread(do(A := A_new))
    subject to              L_pre(theta_k) <= eps   for all k = 1..K

Stage 1 drives every hypothesis to the noise floor first (cosine-annealed Adam), fixing
the underfitting bug discovered in v0.6. Stage 2 uses per-hypothesis dual multipliers
mu_k >= 0 to slam any hypothesis back onto the pre-swap data manifold the moment it
tries to hack disagreement by degrading pre-swap fit.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .modular_wm import (
    ModularHypothesis,
    get_default_device,
    simulate_actuator_batch_torch,
)


def train_lagrangian_modular(
    u_train: np.ndarray,
    x_train_obs: np.ndarray,
    alpha_new: float,
    n_hypotheses: int = 2,
    init_mode: str = "tight",
    use_lagrangian_dis: bool = True,
    slack_factor: float = 1.40,
    dis_beta: float = 0.002,
    dis_margin: float = 0.65,
    rho_init: float = 50.0,
    lambda_unit: float = 0.005,
    lambda_delta: float = 0.0002,
    epochs_stage1: int = 350,
    epochs_stage2: int = 200,
    lr_stage1: float = 0.012,
    lr_stage2: float = 0.004,
    hidden: int = 16,
    nonlinear_new_actuator: bool = False,
    seed: int = 0,
    device: torch.device | None = None,
) -> tuple[list[ModularHypothesis], dict]:
    """Train K modular pairs with noise-floor Stage 1 + optional Lagrangian CF-Dis Stage 2."""
    dev = device or get_default_device()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    u_arr = np.atleast_2d(np.asarray(u_train, dtype=np.float32))
    x_arr = np.atleast_2d(np.asarray(x_train_obs, dtype=np.float32))
    u_t = torch.tensor(u_arr, device=dev)
    x_t = torch.tensor(x_arr, device=dev)

    hyps = nn.ModuleList()
    for _ in range(n_hypotheses):
        if init_mode == "tight":
            b_a = float(rng.normal(0.0, 0.1))
            b_p = float(rng.normal(0.0, 0.1))
        elif init_mode == "wide":
            b_a = float(rng.uniform(-1.5, 1.5))
            b_p = float(rng.uniform(-1.5, 1.5))
        else:
            raise ValueError(f"Unknown init_mode: {init_mode!r}")
        hyps.append(ModularHypothesis(hidden=hidden, init_a_bias=b_a, init_p_bias=b_p)).to(dev)

    c_grid = torch.linspace(-1.0, 1.0, 17, device=dev)
    probe_u = torch.tensor(
        rng.normal(scale=float(max(0.5, np.std(u_arr))), size=(8, 60)).astype(np.float32),
        device=dev,
    )
    q_new_probe = simulate_actuator_batch_torch(alpha_new, probe_u, nonlinear=nonlinear_new_actuator)

    # --- Stage 1: pure data fit down to the noise floor ---
    opt1 = torch.optim.Adam(hyps.parameters(), lr=lr_stage1)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=epochs_stage1, eta_min=5e-4)
    for _ in range(epochs_stage1):
        opt1.zero_grad()
        total = torch.tensor(0.0, device=dev)
        for h in hyps:
            x_hat, _ = h.rollout_full(u_t)
            fit = torch.mean((x_hat - x_t) ** 2)
            unit = torch.mean((h.actuator(c_grid, c_grid) - c_grid) ** 2) + torch.mean((h.plant(c_grid, c_grid) - c_grid) ** 2)
            delt = torch.mean(h.actuator.delta_magnitude(c_grid, -c_grid) ** 2) + torch.mean(h.plant.delta_magnitude(c_grid, -c_grid) ** 2)
            total = total + fit + lambda_unit * unit + lambda_delta * delt
        total.backward()
        torch.nn.utils.clip_grad_norm_(hyps.parameters(), max_norm=1.0)
        opt1.step()
        sched1.step()

    with torch.no_grad():
        s1_mses = [float(torch.mean((h.rollout_full(u_t)[0] - x_t) ** 2)) for h in hyps]
    eps_target = float(slack_factor * min(s1_mses))

    # --- Stage 2: augmented-Lagrangian epsilon-constrained disagreement (or matched-compute fit) ---
    opt2 = torch.optim.Adam(hyps.parameters(), lr=lr_stage2)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(1, epochs_stage2), eta_min=2e-4)
    mu = torch.zeros(n_hypotheses, device=dev)
    rho = rho_init
    swap_rms_hist = []
    max_viol_hist = []

    for ep in range(epochs_stage2):
        opt2.zero_grad()
        fits, regs, swaps = [], [], []
        for h in hyps:
            x_hat, _ = h.rollout_full(u_t)
            fits.append(torch.mean((x_hat - x_t) ** 2))
            unit = torch.mean((h.actuator(c_grid, c_grid) - c_grid) ** 2) + torch.mean((h.plant(c_grid, c_grid) - c_grid) ** 2)
            delt = torch.mean(h.actuator.delta_magnitude(c_grid, -c_grid) ** 2) + torch.mean(h.plant.delta_magnitude(c_grid, -c_grid) ** 2)
            regs.append(lambda_unit * unit + lambda_delta * delt)
            if use_lagrangian_dis:
                swaps.append(h.rollout_plant_with_actuator_trace(q_new_probe))

        total = torch.tensor(0.0, device=dev)
        viols = []
        for k in range(n_hypotheses):
            if use_lagrangian_dis:
                v_k = torch.relu(fits[k] - eps_target)
                viols.append(v_k)
                # Augmented Lagrangian enforces L_fit_k <= eps_target!
                total = total + 0.1 * fits[k] + mu[k] * v_k + 0.5 * rho * (v_k ** 2) + regs[k]
            else:
                total = total + fits[k] + regs[k]

        mean_rms = torch.tensor(0.0, device=dev)
        if use_lagrangian_dis and n_hypotheses >= 2:
            # Bounded hinge repulsion across virtual swap trajectories.
            pair_losses, pair_rms = [], []
            for i in range(n_hypotheses):
                for j in range(i + 1, n_hypotheses):
                    r_ij = torch.sqrt(torch.mean((swaps[i] - swaps[j]) ** 2) + 1e-8)
                    pair_rms.append(r_ij)
                    pair_losses.append(torch.relu(dis_margin - r_ij) ** 2)
            total = total + dis_beta * torch.stack(pair_losses).mean()
            mean_rms = torch.stack(pair_rms).mean()

        total.backward()
        torch.nn.utils.clip_grad_norm_(hyps.parameters(), max_norm=1.0)
        opt2.step()
        sched2.step()

        if use_lagrangian_dis:
            with torch.no_grad():
                v_vec = torch.stack([v.detach() for v in viols])
                mu = torch.clamp(mu + rho * v_vec, min=0.0, max=5e4)
                if ep % 40 == 0 or ep == epochs_stage2 - 1:
                    swap_rms_hist.append(float(mean_rms.cpu()))
                    max_viol_hist.append(float(v_vec.max().cpu()))

    with torch.no_grad():
        s2_mses = [float(torch.mean((h.rollout_full(u_t)[0] - x_t) ** 2)) for h in hyps]

    info = {
        "stage1_train_rmses": [float(np.sqrt(m)) for m in s1_mses],
        "stage2_train_rmses": [float(np.sqrt(m)) for m in s2_mses],
        "eps_rmse_target": float(np.sqrt(eps_target)),
        "final_dual_mu": [float(x) for x in mu.cpu().tolist()],
        "final_swap_rms": swap_rms_hist[-1] if swap_rms_hist else 0.0,
        "max_viol_hist": max_viol_hist,
    }
    return list(hyps), info
