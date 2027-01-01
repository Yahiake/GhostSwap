"""Monotonic-parsimonious modular stages & constrained CF-Dis.

Tests the exact hypothesis raised:
  Can minimal, equation-free physical priors — (1) monotonic nonlinearity passing
  through 0, (2) small-signal unit-gain interface contract phi'(0) = 1 (holds for
  linear, tanh, arctan, v/sqrt(1+v^2), asinh, etc.), and (3) Occam parsimony penalty
  toward identity — shrink the neural epsilon-optimal set F^eps down to the true
  physical equivalence class so augmented-Lagrangian CF-Dis finally recovers BOTH
  real modes (and refuses to hallucinate fake modes on identifiable nonlinear tasks)?

Note (honest prior disclosure):
  This is a Hammerstein-like structured neural prior (separating scalar memory from
  a flexible monotonic 1D input map). It is stronger than an unconstrained 2D MLP,
  and much weaker than handing the learner exact linear or tanh equations.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .modular_wm import get_default_device, simulate_actuator_batch_torch


def simulate_general_actuator_plant_np(
    alpha: float,
    plant_pole: float,
    u: np.ndarray,
    phi_name: str = "linear",
    q0: float = 0.0,
    x0: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate unit-small-signal-gain 2-module Actuator -> Plant with pluggable nonlinearity."""
    def phi(z: float) -> float:
        if phi_name == "linear":
            return z
        if phi_name == "tanh":
            return float(np.tanh(z))
        if phi_name == "alg":
            # Algebraic saturation v / sqrt(1 + v^2): unseen by any tanh-biased design!
            return float(z / np.sqrt(1.0 + z * z))
        if phi_name == "arctan":
            return float(np.arctan(z))
        raise ValueError(f"Unknown phi_name: {phi_name!r}")

    u = np.asarray(u, dtype=np.float64)
    T = len(u)
    q = np.zeros(T + 1, dtype=np.float64)
    x = np.zeros(T + 1, dtype=np.float64)
    q[0], x[0] = q0, x0
    for t in range(T):
        q[t + 1] = alpha * q[t] + (1.0 - alpha) * phi(float(u[t]))
        x[t + 1] = plant_pole * x[t] + (1.0 - plant_pole) * phi(float(q[t]))
    return x, q


class Monotonic1D(nn.Module):
    """Flexible strictly increasing 1D map phi(v) with phi(0) = 0 (no hardcoded tanh/linear).

    Uses positive weights (softplus) over smooth tanh hidden units mixed with a linear
    skip connection, so it can fit linear, tanh, algebraic saturation, arctan, or asymmetric
    curves while remaining provably monotonic (blocking unphysical fake inversions).
    """

    def __init__(self, width: int = 10, init_nl_logit: float = -2.2):
        super().__init__()
        self.raw_lin = nn.Parameter(torch.tensor(0.54))  # softplus(0.54) ~= 1.0
        self.nl_logit = nn.Parameter(torch.tensor(init_nl_logit))
        self.w1_raw = nn.Parameter(torch.randn(width) * 0.3 - 0.5)
        self.b1 = nn.Parameter(torch.linspace(-1.5, 1.5, width))
        self.w2_raw = nn.Parameter(torch.randn(width) * 0.2 - 1.2)

    def _psi(self, v: torch.Tensor) -> torch.Tensor:
        w1 = F.softplus(self.w1_raw)
        w2 = F.softplus(self.w2_raw)
        h = torch.tanh(v.unsqueeze(-1) * w1 + self.b1)
        h0 = torch.tanh(self.b1)
        return torch.sum((h - h0) * w2, dim=-1)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        lin_scale = F.softplus(self.raw_lin)
        s = torch.sigmoid(self.nl_logit)
        return (1.0 - s) * (lin_scale * v) + s * self._psi(v)

    def deviation_from_identity(self, v_grid: torch.Tensor) -> torch.Tensor:
        return torch.mean((self.forward(v_grid) - v_grid) ** 2)

    def small_signal_slope_penalty(self, eps: float = 1e-3) -> torch.Tensor:
        z_p = torch.tensor(eps, device=self.raw_lin.device, dtype=self.raw_lin.dtype)
        z_m = torch.tensor(-eps, device=self.raw_lin.device, dtype=self.raw_lin.dtype)
        slope = (self.forward(z_p) - self.forward(z_m)) / (2.0 * eps)
        return (slope - 1.0) ** 2


class ParsimoniousStage(nn.Module):
    """First-order stage with learned pole alpha in (0, 1) and flexible monotonic input map."""

    def __init__(self, init_pole_logit: float = 0.0, width: int = 10):
        super().__init__()
        self.pole_logit = nn.Parameter(torch.tensor(init_pole_logit, dtype=torch.float32))
        self.phi = Monotonic1D(width=width)

    @property
    def pole(self) -> torch.Tensor:
        return torch.sigmoid(self.pole_logit)

    def forward(self, state: torch.Tensor, inp: torch.Tensor) -> torch.Tensor:
        a = self.pole
        return a * state + (1.0 - a) * self.phi(inp)


class ParsimoniousHypothesis(nn.Module):
    """Pair of learned (Actuator, Plant) parsimonious monotonic stages."""

    def __init__(self, init_a_logit: float = 0.0, init_p_logit: float = 0.0, width: int = 10):
        super().__init__()
        self.actuator = ParsimoniousStage(init_pole_logit=init_a_logit, width=width)
        self.plant = ParsimoniousStage(init_pole_logit=init_p_logit, width=width)

    def rollout_full(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = u.shape
        q = torch.zeros(B, device=u.device, dtype=u.dtype)
        x = torch.zeros(B, device=u.device, dtype=u.dtype)
        xs, qs = [x], [q]
        for t in range(T):
            q_next = self.actuator(q, u[:, t])
            x_next = self.plant(x, q)
            q, x = q_next, x_next
            xs.append(x)
            qs.append(q)
        return torch.stack(xs, dim=1), torch.stack(qs, dim=1)

    def rollout_plant_with_actuator_trace(self, q_trace: torch.Tensor, x0: torch.Tensor | None = None) -> torch.Tensor:
        B, Tp1 = q_trace.shape
        x = torch.zeros(B, device=q_trace.device, dtype=q_trace.dtype) if x0 is None else x0
        xs = [x]
        for t in range(Tp1 - 1):
            x = self.plant(x, q_trace[:, t])
            xs.append(x)
        return torch.stack(xs, dim=1)


def simulate_general_actuator_batch_torch(alpha: float, u: torch.Tensor, phi_name: str = "linear") -> torch.Tensor:
    B, T = u.shape
    q = torch.zeros(B, device=u.device, dtype=u.dtype)
    qs = [q]
    for t in range(T):
        z = u[:, t]
        if phi_name == "linear":
            inp = z
        elif phi_name == "tanh":
            inp = torch.tanh(z)
        elif phi_name == "alg":
            inp = z / torch.sqrt(1.0 + z * z)
        elif phi_name == "arctan":
            inp = torch.atan(z)
        else:
            raise ValueError(f"Unknown phi_name: {phi_name!r}")
        q = alpha * q + (1.0 - alpha) * inp
        qs.append(q)
    return torch.stack(qs, dim=1)


def train_parsimonious_ensemble(
    u_train: np.ndarray,
    x_train_obs: np.ndarray,
    alpha_new: float,
    n_hypotheses: int = 2,
    init_mode: str = "tight",
    use_lagrangian_dis: bool = True,
    slack_factor: float = 1.35,
    dis_beta: float = 0.004,
    dis_margin: float = 0.65,
    lambda_slope: float = 0.01,
    lambda_nl: float = 1e-4,
    epochs_stage1: int = 300,
    epochs_stage2: int = 200,
    lr_stage1: float = 0.03,
    lr_stage2: float = 0.015,
    new_actuator_phi: str = "linear",
    seed: int = 0,
    device: torch.device | None = None,
) -> tuple[list[ParsimoniousHypothesis], dict]:
    """Train K monotonic-parsimonious modular hypotheses with optional Lagrangian CF-Dis."""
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
            b_a = float(rng.uniform(-1.8, 1.8))
            b_p = float(rng.uniform(-1.8, 1.8))
        else:
            raise ValueError(f"Unknown init_mode: {init_mode!r}")
        hyps.append(ParsimoniousHypothesis(init_a_logit=b_a, init_p_logit=b_p)).to(dev)

    v_grid = torch.linspace(-2.5, 2.5, 41, device=dev)
    probe_u = torch.tensor(
        rng.normal(scale=float(max(0.5, np.std(u_arr))), size=(8, 60)).astype(np.float32),
        device=dev,
    )
    q_new_probe = simulate_general_actuator_batch_torch(alpha_new, probe_u, phi_name=new_actuator_phi)

    def reg_loss(h: ParsimoniousHypothesis) -> torch.Tensor:
        slope_p = h.actuator.phi.small_signal_slope_penalty() + h.plant.phi.small_signal_slope_penalty()
        nl_p = h.actuator.phi.deviation_from_identity(v_grid) + h.plant.phi.deviation_from_identity(v_grid)
        return lambda_slope * slope_p + lambda_nl * nl_p

    # Stage 1: fit cleanly to the noise floor.
    opt1 = torch.optim.Adam(hyps.parameters(), lr=lr_stage1)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=epochs_stage1, eta_min=1e-3)
    for _ in range(epochs_stage1):
        opt1.zero_grad()
        total = torch.tensor(0.0, device=dev)
        for h in hyps:
            x_hat, _ = h.rollout_full(u_t)
            total = total + torch.mean((x_hat - x_t) ** 2) + reg_loss(h)
        total.backward()
        torch.nn.utils.clip_grad_norm_(hyps.parameters(), max_norm=2.0)
        opt1.step()
        sched1.step()

    with torch.no_grad():
        s1_mses = [float(torch.mean((h.rollout_full(u_t)[0] - x_t) ** 2)) for h in hyps]
    eps_target = float(slack_factor * min(s1_mses))

    # Stage 2: augmented-Lagrangian epsilon-constrained swap disagreement.
    opt2 = torch.optim.Adam(hyps.parameters(), lr=lr_stage2)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(1, epochs_stage2), eta_min=5e-4)
    mu = torch.zeros(n_hypotheses, device=dev)
    rho = 80.0

    for _ in range(epochs_stage2):
        opt2.zero_grad()
        fits, regs, swaps = [], [], []
        for h in hyps:
            x_hat, _ = h.rollout_full(u_t)
            fits.append(torch.mean((x_hat - x_t) ** 2))
            regs.append(reg_loss(h))
            if use_lagrangian_dis:
                swaps.append(h.rollout_plant_with_actuator_trace(q_new_probe))

        total = torch.tensor(0.0, device=dev)
        viols = []
        for k in range(n_hypotheses):
            if use_lagrangian_dis:
                v_k = torch.relu(fits[k] - eps_target)
                viols.append(v_k)
                total = total + 0.1 * fits[k] + mu[k] * v_k + 0.5 * rho * (v_k ** 2) + regs[k]
            else:
                total = total + fits[k] + regs[k]

        if use_lagrangian_dis and n_hypotheses >= 2:
            pair_losses = []
            for i in range(n_hypotheses):
                for j in range(i + 1, n_hypotheses):
                    r_ij = torch.sqrt(torch.mean((swaps[i] - swaps[j]) ** 2) + 1e-8)
                    pair_losses.append(torch.relu(dis_margin - r_ij) ** 2)
            total = total + dis_beta * torch.stack(pair_losses).mean()

        total.backward()
        torch.nn.utils.clip_grad_norm_(hyps.parameters(), max_norm=2.0)
        opt2.step()
        sched2.step()

        if use_lagrangian_dis:
            with torch.no_grad():
                v_vec = torch.stack([v.detach() for v in viols])
                mu = torch.clamp(mu + rho * v_vec, min=0.0, max=5e4)

    with torch.no_grad():
        s2_mses = [float(torch.mean((h.rollout_full(u_t)[0] - x_t) ** 2)) for h in hyps]
        learned_poles = [(float(h.actuator.pole.cpu()), float(h.plant.pole.cpu())) for h in hyps]

    return list(hyps), {
        "stage1_train_rmses": [float(np.sqrt(m)) for m in s1_mses],
        "stage2_train_rmses": [float(np.sqrt(m)) for m in s2_mses],
        "eps_rmse_target": float(np.sqrt(eps_target)),
        "learned_poles": learned_poles,
        "final_dual_mu": [float(x) for x in mu.cpu().tolist()],
    }


@torch.no_grad()
def predict_parsimonious_post_swap(
    hyps: list[ParsimoniousHypothesis],
    alpha_new: float,
    u_pre: np.ndarray,
    u_post: np.ndarray,
    carry_state: bool = True,
    new_actuator_phi: str = "linear",
) -> np.ndarray:
    dev = next(hyps[0].parameters()).device
    u_pre_t = torch.tensor(np.asarray(u_pre, dtype=np.float32)[None, :], device=dev)
    u_post_t = torch.tensor(np.asarray(u_post, dtype=np.float32)[None, :], device=dev)
    q_new = simulate_general_actuator_batch_torch(alpha_new, u_post_t, phi_name=new_actuator_phi)
    preds = []
    for h in hyps:
        h.eval()
        x0 = h.rollout_full(u_pre_t)[0][:, -1] if carry_state else None
        y_post = h.rollout_plant_with_actuator_trace(q_new, x0=x0)
        preds.append(y_post[0].cpu().numpy().astype(np.float64))
    return np.asarray(preds, dtype=np.float64)


class NStageParsimoniousCascade(nn.Module):
    """General n-stage cascade of learned monotonic-parsimonious modules (no equations given)."""

    def __init__(self, n_stages: int = 4, init_logits: list[float] | None = None, width: int = 8):
        super().__init__()
        self.n_stages = n_stages
        logits = [0.0] * n_stages if init_logits is None else init_logits
        self.stages = nn.ModuleList([
            ParsimoniousStage(init_pole_logit=float(l), width=width) for l in logits
        ])

    def rollout_full(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (output_y: (B, T+1), all_states: (B, n_stages, T+1))."""
        B, T = u.shape
        n = self.n_stages
        s = [torch.zeros(B, device=u.device, dtype=u.dtype) for _ in range(n)]
        hist = [torch.stack(s, dim=1)]
        for t in range(T):
            s_new = [self.stages[0](s[0], u[:, t])]
            for j in range(1, n):
                s_new.append(self.stages[j](s[j], s[j - 1]))
            s = s_new
            hist.append(torch.stack(s, dim=1))
        states = torch.stack(hist, dim=2)  # (B, n_stages, T+1)
        return states[:, -1, :], states

    def rollout_with_replaced_stage0(self, alpha_new: float, u_post: torch.Tensor, init_states: torch.Tensor | None = None) -> torch.Tensor:
        """Replace stage 0 with a known linear pole alpha_new and roll out the remaining learned stages."""
        B, T = u_post.shape
        n = self.n_stages
        if init_states is not None:
            s = [init_states[:, j] for j in range(n)]
        else:
            s = [torch.zeros(B, device=u_post.device, dtype=u_post.dtype) for _ in range(n)]
        ys = [s[-1]]
        for t in range(T):
            s_new = [alpha_new * s[0] + (1.0 - alpha_new) * u_post[:, t]]
            for j in range(1, n):
                s_new.append(self.stages[j](s[j], s[j - 1]))
            s = s_new
            ys.append(s[-1])
        return torch.stack(ys, dim=1)

    @property
    def poles(self) -> list[float]:
        return [float(st.pole.detach().cpu()) for st in self.stages]
