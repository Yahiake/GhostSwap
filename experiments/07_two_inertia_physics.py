"""GhostSwap 07 — Continuous-Time Physics Benchmark: Servo Motor + Damped Load Drive.

A concrete mechatronics / robotics system integrated with 4th-order Runge-Kutta (RK4):
  Motor:  tau_m * d(w_m)/dt = -w_m + phi(u(t))       (command -> motor shaft speed w_m)
  Load:   tau_L * d(w_L)/dt = -w_L + phi(w_m(t))     (motor speed -> load speed w_L)

Classic continuous-time physical aliasing:
  World A: fast servo motor (tau_m = 0.08 s) + heavy load  (tau_L = 0.55 s)
  World B: slow servo motor (tau_m = 0.55 s) + light load  (tau_L = 0.08 s)
Both yield IDENTICAL load velocity curves w_L(t) under command u(t) (max diff ~1e-16)!

Important engineering note (discretization bug caught & fixed):
  Unlike a 1-step-delayed discrete cascade, a continuous-time 2nd-order ODE couples
  u(t) -> w_m -> w_L within the same sample interval dt. Using a discrete 1-step-delayed
  module causes a relative-degree mismatch (Gap = 0.57!). Here each learned module is a
  continuous-time parsimonious neural ODE integrated with RK4 (still NO linear equation!).

Intervention: replace the servo motor with a new brushless servo (tau_m_new = 0.02 s).
Compares on a STRICT 4-way leak-free split (3 seeds):
  1. Black-box MLP ensemble
  2. Split conformal prediction (2610.35877)
  3. Single-decomposition modular baseline (BRICKS-WM-style single split)
  4. GhostSwap continuous-time Swap-and-Polish + Conformalized Union Bands
  5. Oracle 2-mode physical ceiling
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ghostswap as gs
from ghostswap import modular_wm as mw
from ghostswap import parsimonious as pm

DT = 0.05
TAU_A = (0.08, 0.55)
TAU_B = (0.55, 0.08)
TAU_M_NEW = 0.02
NOISE_SD = 0.01


def simulate_motor_load_rk4(tau_m: float, tau_L: float, u: np.ndarray, dt: float = DT, w_m0: float = 0.0, w_L0: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    u = np.asarray(u, dtype=np.float64)
    T = len(u)
    wm = np.zeros(T + 1, dtype=np.float64)
    wL = np.zeros(T + 1, dtype=np.float64)
    wm[0], wL[0] = w_m0, w_L0

    def deriv(m: float, l: float, cmd: float) -> tuple[float, float]:
        return (-m + cmd) / tau_m, (-l + m) / tau_L

    for t in range(T):
        cmd = float(u[t])
        m0, l0 = wm[t], wL[t]
        k1m, k1l = deriv(m0, l0, cmd)
        k2m, k2l = deriv(m0 + 0.5 * dt * k1m, l0 + 0.5 * dt * k1l, cmd)
        k3m, k3l = deriv(m0 + 0.5 * dt * k2m, l0 + 0.5 * dt * k2l, cmd)
        k4m, k4l = deriv(m0 + dt * k3m, l0 + dt * k3l, cmd)
        wm[t + 1] = m0 + (dt / 6.0) * (k1m + 2 * k2m + 2 * k3m + k4m)
        wL[t + 1] = l0 + (dt / 6.0) * (k1l + 2 * k2l + 2 * k3l + k4l)
    return wL, wm


class NeuralODEStage(nn.Module):
    """Continuous-time parsimonious module: tau * ds/dt = -s + phi(v), phi = Monotonic1D."""

    def __init__(self, init_log_tau: float = -1.2, width: int = 8):
        super().__init__()
        self.log_tau = nn.Parameter(torch.tensor(init_log_tau, dtype=torch.float32))
        self.phi = pm.Monotonic1D(width=width)

    @property
    def tau(self) -> torch.Tensor:
        return torch.clamp(torch.exp(self.log_tau), min=0.01, max=5.0)

    def rhs(self, state: torch.Tensor, inp: torch.Tensor) -> torch.Tensor:
        return (-state + self.phi(inp)) / self.tau


class ContinuousMotorLoad(nn.Module):
    """Pair of continuous-time (Motor, Load) neural ODE stages integrated via RK4."""

    def __init__(self, init_log_tau_m: float = -1.5, init_log_tau_L: float = -0.7, width: int = 8):
        super().__init__()
        self.motor = NeuralODEStage(init_log_tau=init_log_tau_m, width=width)
        self.load = NeuralODEStage(init_log_tau=init_log_tau_L, width=width)

    def rollout_rk4(self, u: torch.Tensor, dt: float = DT, fixed_tau_m: float | None = None, m0: torch.Tensor | None = None, l0: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = u.shape
        wm = torch.zeros(B, device=u.device, dtype=u.dtype) if m0 is None else m0
        wL = torch.zeros(B, device=u.device, dtype=u.dtype) if l0 is None else l0
        ws_L, ws_m = [wL], [wm]

        def f(m: torch.Tensor, l: torch.Tensor, cmd: torch.Tensor):
            dm = (-m + cmd) / fixed_tau_m if fixed_tau_m is not None else self.motor.rhs(m, cmd)
            dl = self.load.rhs(l, m)
            return dm, dl

        for t in range(T):
            cmd = u[:, t]
            k1m, k1l = f(wm, wL, cmd)
            k2m, k2l = f(wm + 0.5 * dt * k1m, wL + 0.5 * dt * k1l, cmd)
            k3m, k3l = f(wm + 0.5 * dt * k2m, wL + 0.5 * dt * k2l, cmd)
            k4m, k4l = f(wm + dt * k3m, wL + dt * k3l, cmd)
            wm = wm + (dt / 6.0) * (k1m + 2 * k2m + 2 * k3m + k4m)
            wL = wL + (dt / 6.0) * (k1l + 2 * k2l + 2 * k3l + k4l)
            ws_m.append(wm)
            ws_L.append(wL)
        return torch.stack(ws_L, dim=1), torch.stack(ws_m, dim=1)


def _fit_ode(model: ContinuousMotorLoad, u_t: torch.Tensor, y_t: torch.Tensor, v_grid: torch.Tensor, epochs: int, lr: float) -> None:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    for _ in range(epochs):
        opt.zero_grad()
        y_hat, _ = model.rollout_rk4(u_t)
        fit = torch.mean((y_hat - y_t) ** 2)
        sp = model.motor.phi.small_signal_slope_penalty() + model.load.phi.small_signal_slope_penalty()
        nl = model.motor.phi.deviation_from_identity(v_grid) + model.load.phi.deviation_from_identity(v_grid)
        loss = fit + 0.02 * sp + 2e-4 * nl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()


def swap_and_polish_ode(u_tr, y_tr, u_val, y_val, seed: int = 0) -> tuple[list[ContinuousMotorLoad], dict]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    u_t = torch.tensor(np.atleast_2d(np.asarray(u_tr, dtype=np.float32)))
    y_t = torch.tensor(np.atleast_2d(np.asarray(y_tr, dtype=np.float32)))
    u_vt = torch.tensor(np.atleast_2d(np.asarray(u_val, dtype=np.float32)))
    y_vnp = np.atleast_2d(np.asarray(y_val, dtype=np.float64))
    v_grid = torch.linspace(-2.5, 2.5, 33)

    best_h, best_val = None, float("inf")
    for _ in range(2):
        h = ContinuousMotorLoad(
            init_log_tau_m=float(rng.uniform(-2.6, -0.4)),
            init_log_tau_L=float(rng.uniform(-2.6, -0.4)),
            width=8,
        )
        _fit_ode(h, u_t, y_t, v_grid, epochs=260, lr=0.05)
        with torch.no_grad():
            vr = float(np.sqrt(np.mean((h.rollout_rk4(u_vt)[0].numpy() - y_vnp) ** 2)))
        if vr < best_val:
            best_val, best_h = vr, h

    swapped = ContinuousMotorLoad(width=8)
    swapped.motor = copy.deepcopy(best_h.load)
    swapped.load = copy.deepcopy(best_h.motor)

    _fit_ode(best_h, u_t, y_t, v_grid, epochs=120, lr=0.02)
    _fit_ode(swapped, u_t, y_t, v_grid, epochs=120, lr=0.02)

    cands = [best_h, swapped]
    v_rmses, v_radii = [], []
    with torch.no_grad():
        for h in cands:
            pv = h.rollout_rk4(u_vt)[0].numpy().astype(np.float64)
            res = np.abs(pv - y_vnp)
            v_rmses.append(float(np.sqrt(np.mean(res ** 2))))
            flat = res.ravel()
            ql = min(1.0, np.ceil((len(flat) + 1) * 0.90) / len(flat))
            v_radii.append(float(np.quantile(flat, ql)))
    min_v = min(v_rmses)
    mask = [r <= 1.35 * min_v for r in v_rmses]
    kept = [h for h, ok in zip(cands, mask) if ok]
    kept_radii = [r for r, ok in zip(v_radii, mask) if ok]
    return kept, {
        "val_rmses": v_rmses,
        "kept_radii": kept_radii,
        "n_kept": len(kept),
        "learned_taus": [(float(h.motor.tau.detach()), float(h.load.tau.detach())) for h in kept],
    }


def _write_svg_bars(path: Path, title: str, ylabel: str, labels: list[str], values: list[float], colors: list[str], ref_y: float | None = None, ref_lbl: str = "") -> None:
    w, h, pad_l, pad_r, pad_t, pad_b = 760, 340, 62, 24, 44, 60
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    ymax = max(max(values), ref_y or 0.0) * 1.18
    sy = lambda v: pad_t + ph - (v / ymax) * ph
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="system-ui, -apple-system, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="24" text-anchor="middle" font-size="13.5" font-weight="600" fill="#1d2433">{title}</text>',
        f'<line x1="{pad_l}" y1="{pad_t+ph}" x2="{w-pad_r}" y2="{pad_t+ph}" stroke="#495057" stroke-width="1.2"/>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+ph}" stroke="#495057" stroke-width="1.2"/>',
    ]
    bw = pw / (len(values) * 1.75)
    step = pw / len(values)
    for i, (lbl, val, col) in enumerate(zip(labels, values, colors)):
        cx = pad_l + step * (i + 0.5)
        ytop = sy(val)
        lines.append(f'<rect x="{cx-bw/2:.1f}" y="{ytop:.1f}" width="{bw:.1f}" height="{pad_t+ph-ytop:.1f}" rx="3" fill="{col}"/>')
        lines.append(f'<text x="{cx:.1f}" y="{ytop-6:.1f}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#212529">{val:.3f}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{h-pad_b+18}" text-anchor="middle" font-size="9.8" fill="#343a40">{lbl}</text>')
    if ref_y is not None:
        ry = sy(ref_y)
        lines.append(f'<line x1="{pad_l}" y1="{ry:.1f}" x2="{w-pad_r}" y2="{ry:.1f}" stroke="#212529" stroke-dasharray="5,4" stroke-width="1.3"/>')
        lines.append(f'<text x="{w-pad_r-4}" y="{ry-5:.1f}" text-anchor="end" font-size="10" fill="#212529">{ref_lbl}</text>')
    lines.append(f'<text x="16" y="{pad_t + ph/2:.1f}" text-anchor="middle" font-size="11" fill="#343a40" transform="rotate(-90 16 {pad_t + ph/2:.1f})">{ylabel}</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    print("Running GhostSwap 07 — Continuous-Time RK4 Neural ODE Motor + Load Benchmark...")
    rng_chk = np.random.default_rng(0)
    u_chk = rng_chk.normal(size=400)
    wA, mA = simulate_motor_load_rk4(TAU_A[0], TAU_A[1], u_chk)
    wB, mB = simulate_motor_load_rk4(TAU_B[0], TAU_B[1], u_chk)
    alias_diff = float(np.max(np.abs(wA - wB)))
    hidden_diff = float(np.sqrt(np.mean((mA - mB) ** 2)))
    print(f"Physical aliasing check: max |w_L,A - w_L,B| = {alias_diff:.3e} | hidden motor speed RMSE = {hidden_diff:.4f}")

    seeds = [0, 1, 2]
    rows = []
    for s in seeds:
        rng = np.random.default_rng(s)
        u_tr = rng.normal(size=(24, 80))
        y_tr = np.stack([simulate_motor_load_rk4(TAU_A[0], TAU_A[1], u)[0] for u in u_tr]) + rng.normal(scale=NOISE_SD, size=(24, 81))
        u_val = rng.normal(size=(12, 80))
        y_val = np.stack([simulate_motor_load_rk4(TAU_A[0], TAU_A[1], u)[0] for u in u_val]) + rng.normal(scale=NOISE_SD, size=(12, 81))
        u_tpre = rng.normal(size=(8, 80))
        y_tpre = np.stack([simulate_motor_load_rk4(TAU_A[0], TAU_A[1], u)[0] for u in u_tpre]) + rng.normal(scale=NOISE_SD, size=(8, 81))

        u_pre = rng.normal(size=200)
        u_post = rng.normal(size=80)
        wLa, _ = simulate_motor_load_rk4(TAU_A[0], TAU_A[1], u_pre)
        wLb, _ = simulate_motor_load_rk4(TAU_B[0], TAU_B[1], u_pre)
        ya, _ = simulate_motor_load_rk4(TAU_M_NEW, TAU_A[1], u_post, w_L0=wLa[-1])
        yb, _ = simulate_motor_load_rk4(TAU_M_NEW, TAU_B[1], u_post, w_L0=wLb[-1])
        true_modes = np.stack([ya, yb])
        y_obs_list = [ya + rng.normal(scale=NOISE_SD, size=ya.shape), yb + rng.normal(scale=NOISE_SD, size=yb.shape)]

        mlp_p, q_roll = mw.train_blackbox_mlp_with_conformal(u_tr, y_tr, u_val, y_val, n_members=5, epochs=60, level=0.90, seed=s)
        cp_pre_cov = float(np.mean([
            np.mean(np.abs(y[2:] - mw.rollout_blackbox_mlp(mlp_p, u, x_init=y[:2]).mean(0)[2:]) <= q_roll)
            for u, y in zip(u_tpre, y_tpre)
        ]))
        mlp_post = mw.rollout_blackbox_mlp(mlp_p, u_post, x_init=wLa[-2:])
        mlp_mean = mlp_post.mean(0)
        cp_post_cov = float(np.mean([np.mean((y >= mlp_mean - q_roll) & (y <= mlp_mean + q_roll)) for y in y_obs_list]))
        mlp_crps = float(np.mean([gs.crps_from_samples(mlp_post, y) for y in y_obs_list]))

        kept, info = swap_and_polish_ode(u_tr, y_tr, u_val, y_val, seed=s)
        u_pre_t = torch.tensor(u_pre.astype(np.float32)[None, :])
        u_post_t = torch.tensor(u_post.astype(np.float32)[None, :])
        swap_preds = []
        with torch.no_grad():
            for h in kept:
                l_pre, _ = h.rollout_rk4(u_pre_t)
                y_p, _ = h.rollout_rk4(u_post_t, fixed_tau_m=TAU_M_NEW, l0=l_pre[:, -1])
                swap_preds.append(y_p[0].numpy().astype(np.float64))
        swap_preds = np.asarray(swap_preds)
        single_pred = swap_preds[:1]

        def score(preds, radii):
            reps = np.repeat(preds, 50, axis=0)
            sn = reps + rng.normal(scale=NOISE_SD, size=reps.shape)
            cr = float(np.mean([gs.crps_from_samples(sn, y) for y in y_obs_list]))
            uc, uw = zip(*[gs.union_interval_coverage_radii(preds, radii, y) for y in y_obs_list])
            mr = gs.mode_recall_and_precision(preds, true_modes, tol_rmse=0.06)
            return cr, float(np.mean(uc)), float(np.mean(uw)), mr["recall"], mr["precision"], mr["max_true_mode_gap"]

        s_crps, s_uc, s_uw, s_r, s_p, s_g = score(single_pred, np.asarray([info["kept_radii"][0]]))
        g_crps, g_uc, g_uw, g_r, g_p, g_g = score(swap_preds, np.asarray(info["kept_radii"]))
        reps_o = np.repeat(true_modes, 50, axis=0)
        sn_o = reps_o + rng.normal(scale=NOISE_SD, size=reps_o.shape)
        o_crps = float(np.mean([gs.crps_from_samples(sn_o, y) for y in y_obs_list]))
        o_uc, o_uw = zip(*[gs.union_interval_coverage(true_modes, NOISE_SD, y, level=0.90) for y in y_obs_list])

        row = {
            "seed": s,
            "true_sep": float(np.sqrt(np.mean((ya - yb) ** 2))),
            "cp_pre_cov90": cp_pre_cov,
            "cp_post_cov90": cp_post_cov,
            "mlp_crps": mlp_crps,
            "single_crps": s_crps, "single_conf_ucov": s_uc, "single_rec": s_r,
            "ghostswap_kept": info["n_kept"],
            "ghostswap_crps": g_crps, "ghostswap_conf_ucov": g_uc, "ghostswap_conf_uwid": g_uw,
            "ghostswap_rec": g_r, "ghostswap_prec": g_p, "ghostswap_gap": g_g,
            "oracle_crps": o_crps, "oracle_ucov": float(np.mean(o_uc)), "oracle_uwid": float(np.mean(o_uw)),
            "learned_taus": info["learned_taus"],
            "val_rmses": info["val_rmses"],
        }
        rows.append(row)
        print(
            f"  seed {s} | taus={[(round(a,2), round(b,2)) for a,b in info['learned_taus']]} | CP {cp_pre_cov:.1%}->{cp_post_cov:.1%} "
            f"| GhostSwap CRPS={g_crps:.4f} (ora {o_crps:.4f}) confU={g_uc:.1%}({g_uw:.2f}) R={g_r:.2f} P={g_p:.2f} Gap={g_g:.4f}"
        )

    skip = {"seed", "learned_taus", "val_rmses"}
    agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in skip}
    out = {"benchmark": "GhostSwap 07 (RK4 continuous-time Neural ODE motor + damped load)", "alias_max_diff": alias_diff, "hidden_motor_rmse": hidden_diff, "mean": agg, "runs": rows}
    res_path = ROOT / "results" / "07_two_inertia_physics.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    _write_svg_bars(
        ROOT / "results" / "figures" / "09_motor_load_physics.svg",
        "RK4 Motor + Load Physics Swap: Post-Swap 90% Coverage (3 seeds)",
        "Empirical 90% coverage",
        ["CP Pre", "CP Post", "Single Mod", "GhostSwap U", "Oracle U"],
        [agg["cp_pre_cov90"], agg["cp_post_cov90"], agg["single_conf_ucov"], agg["ghostswap_conf_ucov"], agg["oracle_ucov"]],
        ["#2a9d8f", "#e76f51", "#f4a261", "#1d3557", "#264653"],
        ref_y=0.90, ref_lbl="Target 90%",
    )

    print("\n=== TWO-INERTIA MOTOR + LOAD SUMMARY (3 seeds, continuous-time RK4 Neural ODE) ===")
    print(f"True mode separation: {agg['true_sep']:.3f} | Pre->Post Conformal: {agg['cp_pre_cov90']:.1%} -> {agg['cp_post_cov90']:.1%}")
    print(f"MLP CRPS={agg['mlp_crps']:.4f} | Single-Module CRPS={agg['single_crps']:.4f} (U={agg['single_conf_ucov']:.1%}, R={agg['single_rec']:.2f})")
    print(f"GhostSwap CRPS={agg['ghostswap_crps']:.4f} (ora {agg['oracle_crps']:.4f}) | confU={agg['ghostswap_conf_ucov']:.1%}({agg['ghostswap_conf_uwid']:.2f}) | R={agg['ghostswap_rec']:.2f} P={agg['ghostswap_prec']:.2f} Gap={agg['ghostswap_gap']:.4f}")
    print(f"Saved: {res_path}")


if __name__ == "__main__":
    main()
