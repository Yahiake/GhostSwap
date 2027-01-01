"""GhostSwap 08 — Heterogeneous Robotics Benchmark: Servo-Driven Nonlinear Pendulum.

A 3-state continuous-time rigid-body robot joint integrated with RK4 (dt = 0.05 s):
  Actuator (1st-order):  tau_a * dq/dt = -q + u(t)
  Pendulum (2nd-order):  d(theta)/dt = omega
                         d(omega)/dt = -wn2 * sin(theta) - gamma * omega + wn2 * q

Small-angle physical aliasing for roots (r1, r2, r3) = (0.5, 2.0, 6.0):
  World A: fast servo (tau_a = 1/6 s), heavy/soft pendulum (gamma = 2.5, wn2 = 1.0)
  World B: mid  servo (tau_a = 1/2 s), mid pendulum        (gamma = 6.5, wn2 = 3.0)
  World C: slow servo (tau_a = 2.0 s), light/stiff pendulum(gamma = 8.0, wn2 = 12.0)

Under gentle swings (~10 deg), all three are 26x-166x below sensor noise (SD=0.005 rad).
Under vigorous swings (~93 deg), gravity nonlinearity sin(theta) breaks the aliasing.
Intervention: upgrade the servo motor to tau_a_new = 0.04 s.

Because Actuator (1st-order) and Pendulum (2nd-order) are HETEROGENEOUS modules, you
cannot simply swap (M0, M1) -> (M1, M0). Instead, GhostSwap generalizes Swap-and-Polish
via O(n) characteristic-root reassignment:
  1. Fit one (tau_a, gamma, wn2) coupled ODE model to noisy pre-swap (u, theta_obs).
  2. Extract the 3 linearized characteristic roots {r1, r2, r3} (real roots).
  3. Generate the n = 3 heterogeneous reassignments: assign root r_j to the 1st-order
     actuator (tau_a = 1/r_j) and the remaining 2 roots to the 2nd-order pendulum.
  4. Polish each candidate on the full nonlinear sin(theta) RK4 ODE (pre-swap data only!).
  5. Filter strictly by held-out pre-swap RMSE + wrap each kept mode in its pre-swap
     split-conformal residual band (union interval).

Disclosure: the learner knows the 1st-order actuator + damped rigid-body pendulum family,
NOT the true parameters or which world generated the data.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ghostswap as gs
from ghostswap import modular_wm as mw

DT = 0.05
TAU_NEW = 0.04
NOISE_SD = 0.005
WORLDS = {
    "A": (1.0 / 6.0, 2.5, 1.0),
    "B": (1.0 / 2.0, 6.5, 3.0),
    "C": (1.0 / 0.5, 8.0, 12.0),
}


def ou_torque(rng: np.random.Generator, length: int, scale: float, rho: float = 0.92) -> np.ndarray:
    u = np.zeros(length, dtype=np.float64)
    s = np.sqrt(1.0 - rho * rho)
    for t in range(1, length):
        u[t] = rho * u[t - 1] + s * rng.normal()
    return u * scale


def simulate_pendulum_rk4(tau_a: float, gamma: float, wn2: float, u: np.ndarray, dt: float = DT, q0: float = 0.0, th0: float = 0.0, om0: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.asarray(u, dtype=np.float64)
    T = len(u)
    q = np.zeros(T + 1, dtype=np.float64)
    th = np.zeros(T + 1, dtype=np.float64)
    om = np.zeros(T + 1, dtype=np.float64)
    q[0], th[0], om[0] = q0, th0, om0

    def deriv(qv, thv, omv, cmd):
        return (-qv + cmd) / tau_a, omv, -wn2 * np.sin(thv) - gamma * omv + wn2 * qv

    for t in range(T):
        cmd = float(u[t])
        k1 = deriv(q[t], th[t], om[t], cmd)
        k2 = deriv(q[t] + 0.5 * dt * k1[0], th[t] + 0.5 * dt * k1[1], om[t] + 0.5 * dt * k1[2], cmd)
        k3 = deriv(q[t] + 0.5 * dt * k2[0], th[t] + 0.5 * dt * k2[1], om[t] + 0.5 * dt * k2[2], cmd)
        k4 = deriv(q[t] + dt * k3[0], th[t] + dt * k3[1], om[t] + dt * k3[2], cmd)
        q[t + 1] = q[t] + (dt / 6.0) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        th[t + 1] = th[t] + (dt / 6.0) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        om[t + 1] = om[t] + (dt / 6.0) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
    return th, om, q


def simulate_batch(tau_a: float, gamma: float, wn2: float, u_batch: np.ndarray) -> np.ndarray:
    return np.stack([simulate_pendulum_rk4(tau_a, gamma, wn2, u)[0] for u in u_batch])


def _fit_pendulum(u_tr: np.ndarray, th_tr_obs: np.ndarray, init_params: tuple[float, float, float], max_nfev: int = 80) -> tuple[float, float, float]:
    def resid(log_p: np.ndarray) -> np.ndarray:
        ta, gm, w2 = np.exp(np.clip(log_p, -4.0, 4.0))
        preds = simulate_batch(float(ta), float(gm), float(w2), u_tr)
        # Guard against rare explosive trial parameters during line search.
        if not np.all(np.isfinite(preds)) or np.max(np.abs(preds)) > 50.0:
            return np.full(th_tr_obs.size, 10.0)
        return (preds - th_tr_obs).ravel()

    x0 = np.log(np.clip(np.asarray(init_params, dtype=np.float64), 0.03, 40.0))
    res = least_squares(resid, x0, method="trf", bounds=(-4.0, 4.0), max_nfev=max_nfev)
    ta, gm, w2 = np.exp(res.x)
    return float(ta), float(gm), float(w2)


def _char_roots(tau_a: float, gamma: float, wn2: float) -> list[float]:
    r_a = 1.0 / tau_a
    # Pendulum linearized quadratic: s^2 + gamma*s + wn2 = 0 -> roots -r2, -r3
    disc = gamma * gamma - 4.0 * wn2
    if disc < 0.0:
        return [r_a]
    sq = float(np.sqrt(disc))
    r1 = 0.5 * (gamma - sq)
    r2 = 0.5 * (gamma + sq)
    return sorted([float(r_a), float(r1), float(r2)])


def _dedupe_candidates(
    params_list: list[tuple[float, float, float]],
    radii_list: list[float],
    val_rmses: list[float],
    u_pre: np.ndarray,
    u_post: np.ndarray,
    tol_rmse: float = 0.015,
) -> tuple[list[tuple[float, float, float]], list[float], np.ndarray]:
    """Keep distinct post-swap trajectories (prefers lowest pre-swap val_RMSE per cluster)."""
    order = np.argsort(val_rmses)
    kept_p, kept_r, kept_traj = [], [], []
    for idx in order:
        p = params_list[int(idx)]
        th_pr, om_pr, _ = simulate_pendulum_rk4(*p, u_pre)
        th_po, _, _ = simulate_pendulum_rk4(TAU_NEW, p[1], p[2], u_post, th0=th_pr[-1], om0=om_pr[-1])
        is_dup = any(float(np.sqrt(np.mean((th_po - tr) ** 2))) <= tol_rmse for tr in kept_traj)
        if not is_dup:
            kept_p.append(p)
            kept_r.append(radii_list[int(idx)])
            kept_traj.append(th_po)
    return kept_p, kept_r, np.asarray(kept_traj)


def random_multistart_baseline(
    u_tr, th_tr_obs, u_val, th_val_obs, n_starts: int = 9, seed: int = 0
) -> tuple[list[tuple[float, float, float]], list[float], list[float]]:
    """Brute-force random multi-start WITHOUT root-exchange jumps (more compute than O(n)=3)."""
    rng = np.random.default_rng(seed + 999)
    polished, val_rmses, val_radii = [], [], []
    for _ in range(n_starts):
        init = (float(rng.uniform(0.08, 3.0)), float(rng.uniform(1.0, 11.0)), float(rng.uniform(0.5, 16.0)))
        p = _fit_pendulum(u_tr, th_tr_obs, init, max_nfev=65)
        pv = simulate_batch(*p, u_val)
        res = np.abs(pv - th_val_obs)
        vr = float(np.sqrt(np.mean(res ** 2)))
        flat = res.ravel()
        ql = min(1.0, np.ceil((len(flat) + 1) * 0.90) / len(flat))
        polished.append(p)
        val_rmses.append(vr)
        val_radii.append(float(np.quantile(flat, ql)))
    min_v = min(val_rmses)
    mask = [r <= 1.35 * min_v for r in val_rmses]
    return (
        [p for p, ok in zip(polished, mask) if ok],
        [r for r, ok in zip(val_radii, mask) if ok],
        [v for v, ok in zip(val_rmses, mask) if ok],
    )


def heterogeneous_swap_and_polish(u_tr, th_tr_obs, u_val, th_val_obs, seed: int = 0) -> tuple[list[tuple[float, float, float]], dict]:
    rng = np.random.default_rng(seed)
    # 1. Fit ONE base model (best of 2 random starts, ZERO knowledge of Worlds A/B/C!).
    best_p, best_vr = None, float("inf")
    for _ in range(2):
        init = (float(rng.uniform(0.1, 1.5)), float(rng.uniform(1.5, 9.0)), float(rng.uniform(0.8, 8.0)))
        cand = _fit_pendulum(u_tr, th_tr_obs, init, max_nfev=70)
        pv = simulate_batch(*cand, u_val)
        vr = float(np.sqrt(np.mean((pv - th_val_obs) ** 2)))
        if vr < best_vr:
            best_vr, best_p = vr, cand

    # 2. Extract linearized roots & generate O(n) = 3 heterogeneous reassignments!
    roots = _char_roots(*best_p)
    if len(roots) == 3 and all(r > 0.05 for r in roots):
        proposals = []
        for j in range(3):
            rest = [roots[i] for i in range(3) if i != j]
            proposals.append((1.0 / roots[j], rest[0] + rest[1], rest[0] * rest[1]))
    else:
        proposals = [best_p]

    # 3. Polish EVERY proposal symmetrically on the full nonlinear sin(theta) ODE (pre-swap only!).
    polished, val_rmses, val_radii = [], [], []
    for prop in proposals:
        p = _fit_pendulum(u_tr, th_tr_obs, prop, max_nfev=60)
        pv = simulate_batch(*p, u_val)
        res = np.abs(pv - th_val_obs)
        vr = float(np.sqrt(np.mean(res ** 2)))
        flat = res.ravel()
        ql = min(1.0, np.ceil((len(flat) + 1) * 0.90) / len(flat))
        polished.append(p)
        val_rmses.append(vr)
        val_radii.append(float(np.quantile(flat, ql)))

    # 4. Strict pre-swap epsilon-consistency filter (drops worlds ruled out by sin(theta)!).
    min_v = min(val_rmses)
    # Use a tight relative tolerance so vigorous-swing mismatches are cleanly rejected.
    mask = [r <= 1.35 * min_v for r in val_rmses]
    kept = [p for p, ok in zip(polished, mask) if ok]
    kept_radii = [r for r, ok in zip(val_radii, mask) if ok]
    return kept, {
        "base_params": best_p,
        "roots_extracted": roots,
        "polished_params": polished,
        "val_rmses": val_rmses,
        "kept_mask": mask,
        "kept_radii": kept_radii,
        "n_kept": len(kept),
    }


def _write_svg_pendulum(
    path: Path,
    t: np.ndarray,
    true_gentle: dict[str, np.ndarray],
    pred_gentle: np.ndarray,
    true_vig: dict[str, np.ndarray],
    pred_vig: np.ndarray,
) -> None:
    w, h, pad_l, pad_r, pad_t, pad_b = 820, 380, 62, 24, 44, 58
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    gap = 40
    hw = (pw - gap) / 2.0

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="system-ui, -apple-system, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="24" text-anchor="middle" font-size="13.5" font-weight="600" fill="#1d2433">Nonlinear Servo-Pendulum Swap: Gentle (~10 deg) vs. Vigorous (~93 deg) Training</text>',
    ]
    all_y = np.concatenate(
        [v for v in true_gentle.values()]
        + [v for v in true_vig.values()]
        + [pred_gentle.ravel(), pred_vig.ravel()]
    )
    y0, y1 = float(all_y.min()), float(all_y.max())
    ym = 0.08 * (y1 - y0)
    y0, y1 = y0 - ym, y1 + ym
    x0, x1 = float(t.min()), float(t.max())
    sy = lambda y: pad_t + ph - (y - y0) / max(y1 - y0, 1e-9) * ph

    panels = [
        ("Gentle training: keeps 3 modes (A, B, C)", true_gentle, pred_gentle),
        ("Vigorous training: sin(theta) isolates World A", true_vig, pred_vig),
    ]
    for panel_idx, (subtitle, t_modes, preds) in enumerate(panels):
        ox = pad_l + panel_idx * (hw + gap)
        sx = lambda x, ox=ox: ox + (x - x0) / max(x1 - x0, 1e-9) * hw
        poly = lambda ys, ox=ox: " ".join(f"{sx(float(x), ox):.1f},{sy(float(y)):.1f}" for x, y in zip(t, ys))
        lines.append(f'<text x="{ox+hw/2:.1f}" y="{pad_t-6}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">{subtitle}</text>')
        for i in range(5):
            gy = y0 + i * (y1 - y0) / 4
            py = sy(gy)
            lines.append(f'<line x1="{ox:.1f}" y1="{py:.1f}" x2="{ox+hw:.1f}" y2="{py:.1f}" stroke="#e9ecef" stroke-width="1"/>')
            if panel_idx == 0:
                lines.append(f'<text x="{ox-8:.1f}" y="{py+4:.1f}" text-anchor="end" font-size="10" fill="#5c667a">{gy:.2f}</text>')
        lines.append(f'<line x1="{ox:.1f}" y1="{pad_t+ph}" x2="{ox+hw:.1f}" y2="{pad_t+ph}" stroke="#495057" stroke-width="1.2"/>')
        lines.append(f'<line x1="{ox:.1f}" y1="{pad_t}" x2="{ox:.1f}" y2="{pad_t+ph}" stroke="#495057" stroke-width="1.2"/>')
        for wk, row in t_modes.items():
            if panel_idx == 1 and wk != "A":
                lines.append(f'<polyline fill="none" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="3,4" points="{poly(row)}"/>')
            else:
                lines.append(f'<polyline fill="none" stroke="#1d3557" stroke-width="2.6" stroke-dasharray="5,4" points="{poly(row)}"/>')
        for row in preds:
            lines.append(f'<polyline fill="none" stroke="#2a9d8f" stroke-width="2.1" points="{poly(row)}"/>')
        lines.append(f'<text x="{ox+hw/2:.1f}" y="{h-pad_b+20}" text-anchor="middle" font-size="10.5" fill="#343a40">Time step after motor upgrade (tau_a = 0.04 s)</text>')

    lines.append(f'<line x1="185" y1="{h-16}" x2="205" y2="{h-16}" stroke="#1d3557" stroke-width="2.6" stroke-dasharray="5,4"/>')
    lines.append(f'<text x="211" y="{h-12}" font-size="10.2" fill="#212529">Valid true worlds (dashed)</text>')
    lines.append(f'<line x1="375" y1="{h-16}" x2="395" y2="{h-16}" stroke="#94a3b8" stroke-width="1.6" stroke-dasharray="3,4"/>')
    lines.append(f'<text x="401" y="{h-12}" font-size="10.2" fill="#475569">Ruled-out B, C</text>')
    lines.append(f'<line x1="500" y1="{h-16}" x2="520" y2="{h-16}" stroke="#2a9d8f" stroke-width="2.6"/>')
    lines.append(f'<text x="526" y="{h-12}" font-size="10.2" fill="#212529">GhostSwap kept modes</text>')
    lines.append(f'<text x="16" y="{pad_t + ph/2:.1f}" text-anchor="middle" font-size="11" fill="#343a40" transform="rotate(-90 16 {pad_t + ph/2:.1f})">Joint angle theta (rad)</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def run_regime(amp: float, seeds: list[int], true_world_names: list[str]) -> tuple[dict, dict]:
    true_wA = WORLDS["A"]
    rows, vis0 = [], None
    for s in seeds:
        rng = np.random.default_rng(s + (0 if amp < 1.0 else 50))
        u_tr = np.stack([ou_torque(rng, 180, amp) for _ in range(10)])
        th_tr = simulate_batch(*true_wA, u_tr) + rng.normal(scale=NOISE_SD, size=(10, 181))
        u_val = np.stack([ou_torque(rng, 180, amp) for _ in range(6)])
        th_val = simulate_batch(*true_wA, u_val) + rng.normal(scale=NOISE_SD, size=(6, 181))
        u_tpre = np.stack([ou_torque(rng, 180, amp) for _ in range(6)])
        th_tpre = simulate_batch(*true_wA, u_tpre) + rng.normal(scale=NOISE_SD, size=(6, 181))

        u_pre = ou_torque(rng, 200, amp)
        u_post = ou_torque(rng, 140, 1.5, rho=0.80)
        true_modes = {}
        for wk in ("A", "B", "C"):
            tp = WORLDS[wk]
            th_pre, om_pre, _ = simulate_pendulum_rk4(*tp, u_pre)
            th_p, _, _ = simulate_pendulum_rk4(TAU_NEW, tp[1], tp[2], u_post, th0=th_pre[-1], om0=om_pre[-1])
            true_modes[wk] = th_p
        target_mat = np.stack([true_modes[wk] for wk in true_world_names])
        y_obs_list = [m + rng.normal(scale=NOISE_SD, size=m.shape) for m in target_mat]

        # 1. Split Conformal baseline on black-box MLP ensemble (rollout)
        mlp_p, q_roll = mw.train_blackbox_mlp_with_conformal(u_tr, th_tr, u_val, th_val, n_members=5, epochs=50, level=0.90, seed=s)
        cp_pre = float(np.mean([np.mean(np.abs(y[2:] - mw.rollout_blackbox_mlp(mlp_p, u, x_init=y[:2]).mean(0)[2:]) <= q_roll) for u, y in zip(u_tpre, th_tpre)]))
        th_pre_a, _, _ = simulate_pendulum_rk4(*true_wA, u_pre)
        mlp_post = mw.rollout_blackbox_mlp(mlp_p, u_post, x_init=np.array([th_pre_a[-2], th_pre_a[-1]]))
        mm = mlp_post.mean(0)
        cp_post = float(np.mean([np.mean((y >= mm - q_roll) & (y <= mm + q_roll)) for y in y_obs_list]))
        mlp_crps = float(np.mean([gs.crps_from_samples(mlp_post, y) for y in y_obs_list]))

        # 2. GhostSwap Heterogeneous Root-Exchange Swap-and-Polish (+ deduplication!)
        kept_raw, info = heterogeneous_swap_and_polish(u_tr, th_tr_obs=th_tr, u_val=u_val, th_val_obs=th_val, seed=s)
        kept_v_raw = [v for v, ok in zip(info["val_rmses"], info["kept_mask"]) if ok]
        kept, kept_radii, preds = _dedupe_candidates(kept_raw, info["kept_radii"], kept_v_raw, u_pre, u_post, tol_rmse=0.015)

        # 3. Brute-force 9-start random multi-start baseline (NO root-exchange, ~2x more fits!)
        ms_p, ms_r, ms_v = random_multistart_baseline(u_tr, th_tr, u_val, th_val, n_starts=9, seed=s)
        ms_kept, ms_radii, ms_preds = _dedupe_candidates(ms_p, ms_r, ms_v, u_pre, u_post, tol_rmse=0.015)
        ms_mr = gs.mode_recall_and_precision(ms_preds, target_mat, tol_rmse=0.04)
        ms_reps = np.repeat(ms_preds, 40, axis=0)
        ms_sn = ms_reps + rng.normal(scale=NOISE_SD, size=ms_reps.shape)
        ms_crps = float(np.mean([gs.crps_from_samples(ms_sn, y) for y in y_obs_list]))

        reps = np.repeat(preds, 40, axis=0)
        sn = reps + rng.normal(scale=NOISE_SD, size=reps.shape)
        crps = float(np.mean([gs.crps_from_samples(sn, y) for y in y_obs_list]))
        uc, uw = zip(*[gs.union_interval_coverage_radii(preds, np.asarray(kept_radii), y) for y in y_obs_list])
        mr = gs.mode_recall_and_precision(preds, target_mat, tol_rmse=0.04)

        reps_o = np.repeat(target_mat, 40, axis=0)
        sn_o = reps_o + rng.normal(scale=NOISE_SD, size=reps_o.shape)
        ora_crps = float(np.mean([gs.crps_from_samples(sn_o, y) for y in y_obs_list]))

        row = {
            "seed": s,
            "n_kept_raw": info["n_kept"],
            "n_kept": len(kept),
            "val_rmses": [round(r, 5) for r in info["val_rmses"]],
            "cp_pre_cov90": cp_pre,
            "cp_post_cov90": cp_post,
            "mlp_crps": mlp_crps,
            "ms9_kept": len(ms_kept),
            "ms9_crps": ms_crps,
            "ms9_recall": ms_mr["recall"],
            "ms9_precision": ms_mr["precision"],
            "ghostswap_crps": crps,
            "oracle_crps": ora_crps,
            "conf_ucov90": float(np.mean(uc)),
            "conf_uwid90": float(np.mean(uw)),
            "recall": mr["recall"],
            "precision": mr["precision"],
            "max_gap": mr["max_true_mode_gap"],
        }
        rows.append(row)
        if s == seeds[0]:
            vis0 = {"t": np.arange(len(u_post) + 1), "true_modes": true_modes, "preds": preds}
        print(
            f"  amp={amp:3.1f} s={s} | kept={len(kept)} (raw={info['n_kept']}) | ms9={len(ms_kept)} R={ms_mr['recall']:.2f} "
            f"| CP {cp_pre:.1%}->{cp_post:.1%} | CRPS={crps:.4f} (ora {ora_crps:.4f}, ms9 {ms_crps:.4f}) | confU={row['conf_ucov90']:.1%} | R={mr['recall']:.2f} P={mr['precision']:.2f}"
        )

    skip = {"seed", "val_rmses"}
    n = len(rows)
    agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in skip}
    ci95 = {k: float(1.96 * np.std([r[k] for r in rows], ddof=1) / np.sqrt(n)) if n > 1 else 0.0 for k in rows[0] if k not in skip}
    return {"amp": amp, "n_seeds": n, "true_worlds": true_world_names, "mean": agg, "ci95": ci95, "runs": rows}, vis0


def main():
    print("Running GhostSwap 08 — Heterogeneous 3-State Nonlinear Servo-Pendulum (10 seeds, deduplicated + 9-start baseline)...")
    seeds = list(range(10))
    gentle, vis_g = run_regime(0.3, seeds, ["A", "B", "C"])
    vigorous, vis_v = run_regime(2.0, seeds, ["A"])

    out = {"benchmark": "GhostSwap 08 (3-state RK4 nonlinear servo-pendulum, 10 seeds, deduplicated)", "gentle_ambiguous": gentle, "vigorous_identifiable": vigorous}
    res_path = ROOT / "results" / "08_robot_pendulum_swap.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    _write_svg_pendulum(
        ROOT / "results" / "figures" / "10_robot_pendulum_swap.svg",
        vis_g["t"],
        vis_g["true_modes"],
        vis_g["preds"],
        vis_v["true_modes"],
        vis_v["preds"],
    )

    print("\n=== SERVO-PENDULUM SUMMARY (10 seeds, mean ± 95% CI, deduplicated, tol=0.04 rad) ===")
    for label, blk in [("GENTLE (~10 deg, 3 worlds A/B/C)", gentle), ("VIGOROUS (~93 deg, 1 world A)", vigorous)]:
        m, c = blk["mean"], blk["ci95"]
        print(
            f"{label:35s} | uniq={m['n_kept']:.2f}±{c['n_kept']:.2f} (raw {m['n_kept_raw']:.2f}) "
            f"| CP {m['cp_pre_cov90']:.1%}->{m['cp_post_cov90']:.1%} "
            f"| GS CRPS={m['ghostswap_crps']:.4f}±{c['ghostswap_crps']:.4f} (ora {m['oracle_crps']:.4f}, ms9 {m['ms9_crps']:.4f}, mlp {m['mlp_crps']:.4f}) "
            f"| confU={m['conf_ucov90']:.1%}±{c['conf_ucov90']:.1%} ({m['conf_uwid90']:.2f}) "
            f"| R={m['recall']:.2f} (ms9 {m['ms9_recall']:.2f}) P={m['precision']:.2f} Gap={m['max_gap']:.4f}"
        )
    print(f"Saved: {res_path}")


if __name__ == "__main__":
    main()
