"""Modular Actuator-Plant swap benchmark & Counterfactual-Disagreement (CF-Dis) probe.

Explicit structural assumptions (do NOT misdescribe as zero-prior black-box):
  1. Two-stage serial graph: u -> Actuator -> q -> Plant -> x.
  2. Static unit-DC-gain interface contract (f(c, c) ~= c) so learned Plant accepts
     the physical units of a known replacement Actuator A_new (analogous to protocol
     matching in BRICKS-WM, arXiv:2606.16489, Prop. 4.6).
  3. No parametric linear/tanh equation is supplied to the neural stages.

Relation to prior work:
  - DivDis (arXiv:2202.03418) and D-BAT (arXiv:2202.04414) diversify hypotheses using
    unlabeled OOD inputs D_T/D_ood under a fixed input->output mapping.
  - CF-Dis instead applies disagreement on *virtual internal module swaps* do(A := A_new)
    using the same input distribution, plus a pre-swap epsilon-consistency filter
    (matching DivDis Definition 1: F^eps = {f : L_pre(f) <= eps}).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def get_default_device(prefer_cuda: bool = False) -> torch.device:
    # For tiny hidden=24 recurrent loops, CPU avoids CUDA kernel-launch overhead (~10x faster).
    # Pass prefer_cuda=True for larger batched/high-dim world models.
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def simulate_actuator_plant_np(
    alpha: float,
    plant_pole: float,
    u: np.ndarray,
    nonlinear: bool = False,
    q0: float = 0.0,
    x0: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a DC-normalized two-module Actuator -> Plant system.

    q[t+1] = alpha * q[t] + (1 - alpha) * phi(u[t])
    x[t+1] = plant_pole * x[t] + (1 - plant_pole) * phi(q[t])
    where phi is identity (linear) or tanh (nonlinear).
    """
    u = np.asarray(u, dtype=np.float64)
    T = len(u)
    q = np.zeros(T + 1, dtype=np.float64)
    x = np.zeros(T + 1, dtype=np.float64)
    q[0], x[0] = q0, x0
    for t in range(T):
        u_eff = np.tanh(u[t]) if nonlinear else u[t]
        q_eff = np.tanh(q[t]) if nonlinear else q[t]
        q[t + 1] = alpha * q[t] + (1.0 - alpha) * u_eff
        x[t + 1] = plant_pole * x[t] + (1.0 - plant_pole) * q_eff
    return x, q


def simulate_actuator_batch_torch(
    alpha: float,
    u: torch.Tensor,
    nonlinear: bool = False,
) -> torch.Tensor:
    """Roll out a known (scalar pole) replacement actuator on batched inputs u: (B, T)."""
    B, T = u.shape
    q = torch.zeros(B, device=u.device, dtype=u.dtype)
    qs = [q]
    for t in range(T):
        inp = torch.tanh(u[:, t]) if nonlinear else u[:, t]
        q = alpha * q + (1.0 - alpha) * inp
        qs.append(q)
    return torch.stack(qs, dim=1)


class GatedResidualStage(nn.Module):
    """General equation-free neural dynamics module: s' = s + gate(s, v)*(v - s) + delta(s, v).

    Expresses arbitrary linear OR nonlinear first-order stage dynamics without being told
    the true formula. Gate starts near 0.5; residual delta starts near zero for stability.
    """

    def __init__(self, hidden: int = 24, init_gate_bias: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.gate_head = nn.Linear(hidden, 1)
        self.delta_head = nn.Linear(hidden, 1)
        nn.init.constant_(self.gate_head.bias, init_gate_bias)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

    def forward(self, state: torch.Tensor, inp: torch.Tensor) -> torch.Tensor:
        h = self.net(torch.stack([state, inp], dim=-1))
        gate = torch.sigmoid(self.gate_head(h).squeeze(-1))
        delta = self.delta_head(h).squeeze(-1)
        return state + gate * (inp - state) + delta

    def delta_magnitude(self, state: torch.Tensor, inp: torch.Tensor) -> torch.Tensor:
        h = self.net(torch.stack([state, inp], dim=-1))
        return self.delta_head(h).squeeze(-1)


class ModularHypothesis(nn.Module):
    """One learned (Actuator, Plant) neural pair."""

    def __init__(self, hidden: int = 24, init_a_bias: float = 0.0, init_p_bias: float = 0.0):
        super().__init__()
        self.actuator = GatedResidualStage(hidden=hidden, init_gate_bias=init_a_bias)
        self.plant = GatedResidualStage(hidden=hidden, init_gate_bias=init_p_bias)

    def rollout_full(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Roll out (Actuator, Plant) on u: (B, T). Returns (x, q) of shape (B, T+1)."""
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
        """Virtual swap: feed a known replacement actuator's trace q_trace (B, T+1) into this Plant."""
        B, Tp1 = q_trace.shape
        x = torch.zeros(B, device=q_trace.device, dtype=q_trace.dtype) if x0 is None else x0
        xs = [x]
        for t in range(Tp1 - 1):
            x = self.plant(x, q_trace[:, t])
            xs.append(x)
        return torch.stack(xs, dim=1)


def train_modular_ensemble(
    u_train: np.ndarray,
    x_train_obs: np.ndarray,
    alpha_new: float,
    n_hypotheses: int = 2,
    init_mode: str = "tight",
    lambda_dis: float = 0.0,
    dis_margin: float = 0.55,
    lambda_unit: float = 0.05,
    lambda_delta: float = 0.01,
    epochs_warmup: int = 50,
    epochs_main: int = 100,
    lr: float = 1e-2,
    hidden: int = 16,
    nonlinear_new_actuator: bool = False,
    seed: int = 0,
    device: torch.device | None = None,
) -> tuple[list[ModularHypothesis], dict]:
    """Train K modular neural pairs on noisy (u_train, x_train_obs).

    init_mode:
      - "tight": small N(0, 0.1) gate biases (simplicity-bias baseline; isolates loss effect).
      - "wide":  uniform U(-1.5, 1.5) gate biases (isolates initialization diversity alone).
    lambda_dis:
      - 0.0: standard modular ensemble (no counterfactual disagreement term).
      - >0.0: adds hinge repulsion on virtual module swap do(Actuator := alpha_new).
    No learner sees true poles, true ODE/difference equations, or any real post-swap data.
    """
    dev = device or get_default_device()
    torch.manual_seed(seed)
    np.random.seed(seed)

    u_arr = np.asarray(u_train, dtype=np.float32)
    x_arr = np.asarray(x_train_obs, dtype=np.float32)
    if u_arr.ndim == 1:
        u_arr = u_arr[None, :]
        x_arr = x_arr[None, :]

    u_t = torch.tensor(u_arr, device=dev)
    x_t = torch.tensor(x_arr, device=dev)

    rng = np.random.default_rng(seed)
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

    opt = torch.optim.Adam(hyps.parameters(), lr=lr)

    # Fixed synthetic probe input for virtual swap evaluation (uses NO real post-swap data!).
    probe_u = torch.tensor(
        rng.normal(scale=1.0, size=(8, 60)).astype(np.float32),
        device=dev,
    )
    q_new_probe = simulate_actuator_batch_torch(alpha_new, probe_u, nonlinear=nonlinear_new_actuator)
    # Probe grid for unit DC-gain anchor: steady-state f(c, c) ~= c.
    c_grid = torch.linspace(-1.0, 1.0, 17, device=dev)

    total_epochs = epochs_warmup + epochs_main
    history = {"fit_mse": [], "dis_rms": []}

    for ep in range(total_epochs):
        opt.zero_grad()
        fit_losses = []
        unit_losses = []
        delta_losses = []
        swap_trajs = []

        for h in hyps:
            x_hat, _ = h.rollout_full(u_t)
            fit_losses.append(torch.mean((x_hat - x_t) ** 2))
            # Unit DC-gain anchor on Actuator and Plant (static interface contract only).
            a_ss = h.actuator(c_grid, c_grid)
            p_ss = h.plant(c_grid, c_grid)
            unit_losses.append(torch.mean((a_ss - c_grid) ** 2) + torch.mean((p_ss - c_grid) ** 2))
            # Gentle simplicity prior on nonlinear residual delta (keeps dynamics smooth, never blocks tanh).
            d_a = h.actuator.delta_magnitude(c_grid, -c_grid)
            d_p = h.plant.delta_magnitude(c_grid, -c_grid)
            delta_losses.append(torch.mean(d_a ** 2) + torch.mean(d_p ** 2))

            if lambda_dis > 0.0 and ep >= epochs_warmup:
                swap_trajs.append(h.rollout_plant_with_actuator_trace(q_new_probe))

        loss_fit = torch.stack(fit_losses).mean()
        loss_unit = torch.stack(unit_losses).mean()
        loss_delta = torch.stack(delta_losses).mean()
        loss = loss_fit + lambda_unit * loss_unit + lambda_delta * loss_delta

        mean_dis = torch.tensor(0.0, device=dev)
        if lambda_dis > 0.0 and ep >= epochs_warmup and n_hypotheses >= 2:
            # Pairwise hinge repulsion across virtual-swap trajectories.
            # Bounded at dis_margin so repulsion stops once hypotheses span distinct modes.
            pair_losses = []
            pair_rms = []
            for i in range(n_hypotheses):
                for j in range(i + 1, n_hypotheses):
                    rms_ij = torch.sqrt(torch.mean((swap_trajs[i] - swap_trajs[j]) ** 2) + 1e-8)
                    pair_rms.append(rms_ij)
                    pair_losses.append(torch.relu(dis_margin - rms_ij) ** 2)
            # For K=2: push the pair apart. For K>2: push EACH hypothesis away from its NEAREST neighbor!
            if n_hypotheses == 2:
                loss_dis = pair_losses[0]
                mean_dis = pair_rms[0]
            else:
                nn_losses = []
                nn_rms = []
                for i in range(n_hypotheses):
                    dists = [
                        torch.sqrt(torch.mean((swap_trajs[i] - swap_trajs[j]) ** 2) + 1e-8)
                        for j in range(n_hypotheses)
                        if j != i
                    ]
                    min_d = torch.stack(dists).min()
                    nn_rms.append(min_d)
                    nn_losses.append(torch.relu(dis_margin - min_d) ** 2)
                loss_dis = torch.stack(nn_losses).mean()
                mean_dis = torch.stack(nn_rms).mean()
            loss = loss + lambda_dis * loss_dis

        loss.backward()
        torch.nn.utils.clip_grad_norm_(hyps.parameters(), max_norm=2.0)
        opt.step()

        if ep % 20 == 0 or ep == total_epochs - 1:
            history["fit_mse"].append(float(loss_fit.detach().cpu()))
            history["dis_rms"].append(float(mean_dis.detach().cpu()))

    return list(hyps), history


@torch.no_grad()
def filter_consistent_hypotheses(
    hyps: list[ModularHypothesis],
    u_val: np.ndarray,
    x_val_obs: np.ndarray,
    abs_rmse_cap: float,
    rel_factor: float = 1.5,
) -> tuple[list[ModularHypothesis], list[float], list[bool]]:
    """Pre-swap epsilon-consistency filter (approximates DivDis Def. 1 F^eps).

    Uses ONLY held-out pre-swap validation data (zero post-swap peeking).
    Keeps hypothesis k iff val_rmse_k <= max(abs_rmse_cap, rel_factor * min_j(val_rmse_j)).
    Always retains at least the single best pre-swap hypothesis.
    """
    dev = next(hyps[0].parameters()).device
    u_t = torch.tensor(np.atleast_2d(np.asarray(u_val, dtype=np.float32)), device=dev)
    x_np = np.atleast_2d(np.asarray(x_val_obs, dtype=np.float64))
    rmses = []
    for h in hyps:
        h.eval()
        pred = h.rollout_full(u_t)[0].cpu().numpy().astype(np.float64)
        rmses.append(float(np.sqrt(np.mean((pred - x_np) ** 2))))
    best = min(rmses)
    threshold = max(abs_rmse_cap, rel_factor * best)
    kept_mask = [r <= threshold for r in rmses]
    if not any(kept_mask):
        kept_mask[int(np.argmin(rmses))] = True
    kept = [h for h, ok in zip(hyps, kept_mask) if ok]
    return kept, rmses, kept_mask


@torch.no_grad()
def predict_modular_post_swap(
    hyps: list[ModularHypothesis],
    alpha_new: float,
    u_pre: np.ndarray,
    u_post: np.ndarray,
    carry_state: bool = True,
    nonlinear_new_actuator: bool = False,
) -> np.ndarray:
    """Predict post-swap trajectories (n_hypotheses, len(u_post)+1) using learned Plants + known new Actuator."""
    dev = next(hyps[0].parameters()).device
    u_pre_t = torch.tensor(np.asarray(u_pre, dtype=np.float32)[None, :], device=dev)
    u_post_t = torch.tensor(np.asarray(u_post, dtype=np.float32)[None, :], device=dev)
    q_new = simulate_actuator_batch_torch(alpha_new, u_post_t, nonlinear=nonlinear_new_actuator)

    preds = []
    for h in hyps:
        h.eval()
        if carry_state:
            x_pre, _ = h.rollout_full(u_pre_t)
            x0 = x_pre[:, -1]
        else:
            x0 = None
        y_post = h.rollout_plant_with_actuator_trace(q_new, x0=x0)
        preds.append(y_post[0].cpu().numpy().astype(np.float64))
    return np.asarray(preds, dtype=np.float64)


def train_blackbox_mlp_with_conformal(
    u_train: np.ndarray,
    x_train_obs: np.ndarray,
    u_cal: np.ndarray,
    x_cal_obs: np.ndarray,
    n_members: int = 5,
    epochs: int = 80,
    level: float = 0.90,
    seed: int = 0,
    device: torch.device | None = None,
) -> tuple[list, float]:
    """Train a 5-seed black-box MLP ensemble and calibrate split conformal radius on pre-swap data.

    Directly tests the failure mode when conformal calibration assumes fixed dynamics P(Y|X)=Q(Y|X).
    """
    dev = device or get_default_device()

    def make_xy(u_seqs, x_seqs):
        u_seqs = np.atleast_2d(np.asarray(u_seqs, dtype=np.float32))
        x_seqs = np.atleast_2d(np.asarray(x_seqs, dtype=np.float32))
        xs, ys = [], []
        for u, x in zip(u_seqs, x_seqs):
            # Predict x[t+2] from [x[t+1], x[t], u[t]] (exact order-2 markov lags).
            feat = np.column_stack([x[1:-1], x[:-2], u[:-1]])
            tgt = x[2:, None]
            xs.append(feat)
            ys.append(tgt)
        return np.concatenate(xs), np.concatenate(ys)

    Xtr, Ytr = make_xy(u_train, x_train_obs)
    xm = torch.tensor(Xtr.mean(0), device=dev)
    xs = torch.tensor(Xtr.std(0) + 1e-6, device=dev)
    ym = torch.tensor(Ytr.mean(0), device=dev)
    ys = torch.tensor(Ytr.std(0) + 1e-6, device=dev)
    xt = (torch.tensor(Xtr, device=dev) - xm) / xs
    yt = (torch.tensor(Ytr, device=dev) - ym) / ys

    predictors = []
    for m in range(n_members):
        torch.manual_seed(seed + m)
        net = nn.Sequential(
            nn.Linear(3, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 1),
        ).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-6)
        for _ in range(epochs):
            perm = torch.randperm(len(xt), device=dev)
            for ids in perm.split(512):
                loss = ((net(xt[ids]) - yt[ids]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

        def make_fn(model):
            def fn(x_np: np.ndarray) -> np.ndarray:
                with torch.no_grad():
                    z = (torch.tensor(x_np, dtype=torch.float32, device=dev) - xm) / xs
                    return (model(z) * ys + ym).cpu().numpy()
            return fn

        predictors.append(make_fn(net))

    # Calibrate split conformal quantile on rollout residuals of the HELD-OUT pre-swap cal sequence(s).
    u_cal = np.atleast_2d(np.asarray(u_cal, dtype=np.float64))
    x_cal_obs = np.atleast_2d(np.asarray(x_cal_obs, dtype=np.float64))
    scores = []
    for u, x_obs in zip(u_cal, x_cal_obs):
        roll = rollout_blackbox_mlp(predictors, u, x_init=x_obs[:2]).mean(axis=0)
        scores.append(np.abs(x_obs[2:] - roll[2:]))
    all_scores = np.concatenate(scores)
    n = len(all_scores)
    q_level = min(1.0, np.ceil((n + 1) * level) / n)
    q_hat = float(np.quantile(all_scores, q_level))
    return predictors, q_hat


def rollout_blackbox_mlp(
    predictors: list,
    u: np.ndarray,
    x_init: np.ndarray | None = None,
) -> np.ndarray:
    """Autoregressively roll out each MLP member on u; returns (n_members, len(u)+1)."""
    u = np.asarray(u, dtype=np.float64)
    T = len(u)
    x0, x1 = (0.0, 0.0) if x_init is None else (float(x_init[0]), float(x_init[1]))
    members = []
    for pred in predictors:
        y = np.zeros(T + 1, dtype=np.float64)
        y[0], y[1] = x0, x1
        for t in range(T - 1):
            row = np.array([[y[t + 1], y[t], u[t]]], dtype=np.float32)
            y[t + 2] = float(pred(row)[0, 0])
        members.append(y)
    return np.asarray(members, dtype=np.float64)
