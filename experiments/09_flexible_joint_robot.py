"""GhostSwap 09 — Bidirectional Coupled Multi-Body Robot: Flexible-Joint Manipulator.

A 4-state continuous-time flexible-joint robot arm (Spong 1987 harmonic-drive model)
integrated with RK4 (dt = 0.02 s). Unlike cascades 01-08, motor and arm link exert
BIDIRECTIONAL reaction torque through a compliant shaft:

  tau_c = k_s * (theta_m - theta_L) + d_s * (omega_m - omega_L)
  J_m * d(omega_m)/dt = tau(t) - b_m * omega_m - tau_c
  J_L * d(omega_L)/dt = tau_c - b_L * omega_L - mgl * sin(theta_L)

Only the load/end-effector angle theta_L(t) is observed; the motor encoder theta_m(t)
is hidden. Intervention: upgrade the servo motor to (J_m_new, b_m_new) = (0.03, 0.08).

Two regimes (10 seeds each, strict disjoint train/val-cal/pre-test/post-test splits):
  1. Horizontal free-space arm (mgl = 0.0):
       World A: light motor (0.10, 0.15) + heavy arm (0.80, 0.60)
       World B: heavy motor (0.80, 0.60) + light arm (0.10, 0.15)
       Exact algebraic equivalence in theta_L(t) (~1e-15 rad) with hidden motor error!
  2. Vertical gravity-loaded arm (mgl = 0.5, vigorous OU torque):
       Nonlinear gravity mgl * sin(theta_L) breaks bidirectional symmetry, collapsing
       GhostSwap to the single true arm configuration (World A) after deduplication.

Learner (main benchmark): given the datasheet coupling (k_s, d_s), fits the 4 unknown
inertia/damping parameters (J_m, b_m, J_L, b_L) to noisy theta_L only (no true values,
no post-swap data), jumps across the loss barrier via the O(1) inertia-pair swap
(J_m, b_m) <-> (J_L, b_L), polishes symmetrically, deduplicates merged basins, and
wraps each kept mode in its pre-swap split-conformal residual band.

Note on 6 unknown parameters: when (k_s, d_s) are also unknown at mgl = 0, the linear
load transfer function Theta_L(s)/T(s) has only 5 independent coefficients for 6
parameters (1D continuous non-identifiability manifold in addition to the 2-way swap).
The script logs a concrete 6-parameter diagnostic demonstrating that ridge.

Also measures active single-sensor placement: adding one noisy motor-side encoder
theta_m(t) (SD = 0.05 rad) on the horizontal arm resolves the ambiguity completely.

Disclosure: learner knows the 2-inertia flexible-joint structure, coupling datasheet
(k_s, d_s), and gravity setting mgl — NOT the true inertias, dampings, or world.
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

DT = 0.02
NOISE_SD = 0.008
KS_TRUE, DS_TRUE = 6.0, 0.40
WORLD_A = (0.10, 0.15, 0.80, 0.60, KS_TRUE, DS_TRUE)  # (Jm, bm, JL, bL, ks, ds)
WORLD_B = (0.80, 0.60, 0.10, 0.15, KS_TRUE, DS_TRUE)
JM_NEW, BM_NEW = 0.03, 0.08
DEDUPE_TOL = 0.05
EVAL_TOL = 0.15


def ou_torque(rng: np.random.Generator, length: int, scale: float, rho: float = 0.92) -> np.ndarray:
    u = np.zeros(length, dtype=np.float64)
    s = np.sqrt(1.0 - rho * rho)
    for t in range(1, length):
        u[t] = rho * u[t - 1] + s * rng.normal()
    return u * scale


def simulate_flex_rk4(
    params: tuple[float, float, float, float, float, float],
    u: np.ndarray,
    mgl: float = 0.0,
    dt: float = DT,
    state0: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    Jm, bm, JL, bL, ks, ds = params
    u = np.asarray(u, dtype=np.float64)
    T = len(u)
    th_l = np.zeros(T + 1, dtype=np.float64)
    th_m = np.zeros(T + 1, dtype=np.float64)
    tm, om, tl, ol = state0
    th_m[0], th_l[0] = tm, tl

    def deriv(tmv: float, omv: float, tlv: float, olv: float, tau: float):
        tc = ks * (tmv - tlv) + ds * (omv - olv)
        return omv, (tau - bm * omv - tc) / Jm, olv, (tc - bL * olv - mgl * np.sin(tlv)) / JL

    for t in range(T):
        tau = float(u[t])
        k1 = deriv(tm, om, tl, ol, tau)
        k2 = deriv(tm + 0.5 * dt * k1[0], om + 0.5 * dt * k1[1], tl + 0.5 * dt * k1[2], ol + 0.5 * dt * k1[3], tau)
        k3 = deriv(tm + 0.5 * dt * k2[0], om + 0.5 * dt * k2[1], tl + 0.5 * dt * k2[2], ol + 0.5 * dt * k2[3], tau)
        k4 = deriv(tm + dt * k3[0], om + dt * k3[1], tl + dt * k3[2], ol + dt * k3[3], tau)
        tm += (dt / 6.0) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        om += (dt / 6.0) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        tl += (dt / 6.0) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        ol += (dt / 6.0) * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3])
        th_m[t + 1], th_l[t + 1] = tm, tl
    return th_l, th_m, (tm, om, tl, ol)


def sim_batch_load(params: tuple[float, float, float, float, float, float], u_batch: np.ndarray, mgl: float) -> np.ndarray:
    return np.stack([simulate_flex_rk4(params, u, mgl=mgl)[0] for u in u_batch])


def _fit_flex(
    u_tr: np.ndarray,
    tl_tr_obs: np.ndarray,
    init_params: tuple[float, float, float, float, float, float],
    mgl: float,
    max_nfev: int = 60,
    fix_coupling: bool = True,
) -> tuple[float, float, float, float, float, float]:
    if fix_coupling:
        ks_fix, ds_fix = init_params[4], init_params[5]
        lb = np.log(np.array([0.02, 0.02, 0.02, 0.02]))
        ub = np.log(np.array([3.0, 3.0, 3.0, 3.0]))

        def resid(log_p: np.ndarray) -> np.ndarray:
            v = np.exp(np.clip(log_p, lb, ub))
            p = (float(v[0]), float(v[1]), float(v[2]), float(v[3]), float(ks_fix), float(ds_fix))
            preds = sim_batch_load(p, u_tr, mgl=mgl)
            if not np.all(np.isfinite(preds)) or np.max(np.abs(preds)) > 40.0:
                return np.full(tl_tr_obs.size, 10.0)
            return (preds - tl_tr_obs).ravel()

        x0 = np.clip(np.log(np.asarray(init_params[:4], dtype=np.float64)), lb + 1e-4, ub - 1e-4)
        res = least_squares(resid, x0, method="trf", bounds=(lb, ub), max_nfev=max_nfev)
        v = np.exp(res.x)
        return (float(v[0]), float(v[1]), float(v[2]), float(v[3]), float(ks_fix), float(ds_fix))

    lb = np.log(np.array([0.02, 0.02, 0.02, 0.02, 0.5, 0.02]))
    ub = np.log(np.array([3.0, 3.0, 3.0, 3.0, 30.0, 3.0]))

    def resid6(log_p: np.ndarray) -> np.ndarray:
        p = tuple(float(x) for x in np.exp(np.clip(log_p, lb, ub)))
        preds = sim_batch_load(p, u_tr, mgl=mgl)
        if not np.all(np.isfinite(preds)) or np.max(np.abs(preds)) > 40.0:
            return np.full(tl_tr_obs.size, 10.0)
        return (preds - tl_tr_obs).ravel()

    x0 = np.clip(np.log(np.asarray(init_params, dtype=np.float64)), lb + 1e-4, ub - 1e-4)
    res = least_squares(resid6, x0, method="trf", bounds=(lb, ub), max_nfev=max_nfev)
    return tuple(float(x) for x in np.exp(res.x))


def _post_swap_rollout(params: tuple[float, float, float, float, float, float], u_pre: np.ndarray, u_post: np.ndarray, mgl: float) -> np.ndarray:
    _, _, s_end = simulate_flex_rk4(params, u_pre, mgl=mgl)
    swapped_p = (JM_NEW, BM_NEW, params[2], params[3], params[4], params[5])
    tl_post, _, _ = simulate_flex_rk4(swapped_p, u_post, mgl=mgl, state0=s_end)
    return tl_post


def _dedupe(
    params_list: list[tuple[float, float, float, float, float, float]],
    radii_list: list[float],
    val_rmses: list[float],
    u_pre: np.ndarray,
    u_post: np.ndarray,
    mgl: float,
    tol: float = DEDUPE_TOL,
) -> tuple[list[tuple[float, float, float, float, float, float]], list[float], list[np.ndarray]]:
    order = np.argsort(val_rmses)
    kept_p, kept_r, kept_preds = [], [], []
    for idx in order:
        p = params_list[int(idx)]
        pred = _post_swap_rollout(p, u_pre, u_post, mgl=mgl)
        if not any(float(np.sqrt(np.mean((pred - kp) ** 2))) < tol for kp in kept_preds):
            kept_p.append(p)
            kept_r.append(radii_list[int(idx)])
            kept_preds.append(pred)
    return kept_p, kept_r, kept_preds


def _eval_candidates(
    cands: list[tuple[float, float, float, float, float, float]],
    u_val: np.ndarray,
    tl_val_obs: np.ndarray,
    u_pre: np.ndarray,
    u_post: np.ndarray,
    mgl: float,
    rel_eps_tol: float = 1.30,
) -> tuple[list[tuple[float, float, float, float, float, float]], list[float], list[np.ndarray], int]:
    vrmses, rads = [], []
    for p in cands:
        resid = np.abs(sim_batch_load(p, u_val, mgl=mgl) - tl_val_obs)
        vrmses.append(float(np.sqrt(np.mean(resid ** 2))))
        fr = resid.ravel()
        n = len(fr)
        rads.append(float(np.quantile(fr, min(1.0, np.ceil((n + 1) * 0.90) / n))))
    thresh = rel_eps_tol * min(vrmses)
    ok_idx = [i for i, v in enumerate(vrmses) if v <= thresh]
    kp_raw = [cands[i] for i in ok_idx]
    kr_raw = [rads[i] for i in ok_idx]
    kv_raw = [vrmses[i] for i in ok_idx]
    kp, kr, preds = _dedupe(kp_raw, kr_raw, kv_raw, u_pre, u_post, mgl=mgl)
    return kp, kr, preds, len(kp_raw)


def _mean_ci95(vals: list[float]) -> tuple[float, float]:
    a = np.asarray(vals, dtype=np.float64)
    if len(a) < 2:
        return float(np.mean(a)), 0.0
    return float(np.mean(a)), float(1.96 * np.std(a, ddof=1) / np.sqrt(len(a)))


def run_regime(name: str, mgl: float, amp: float, ambiguous: bool, seeds: list[int]) -> tuple[dict, dict]:
    runs = []
    vis0 = None
    for s in seeds:
        rng = np.random.default_rng(s + (0 if ambiguous else 500))
        u_tr = np.stack([ou_torque(rng, 160, amp) for _ in range(8)])
        u_val = np.stack([ou_torque(rng, 160, amp) for _ in range(5)])
        u_pre = ou_torque(rng, 220, amp)
        u_post = ou_torque(rng, 220, amp)

        tl_tr = sim_batch_load(WORLD_A, u_tr, mgl=mgl) + rng.normal(scale=NOISE_SD, size=(8, 161))
        tl_val = sim_batch_load(WORLD_A, u_val, mgl=mgl) + rng.normal(scale=NOISE_SD, size=(5, 161))

        ya_pre, tm_a_pre, s_a = simulate_flex_rk4(WORLD_A, u_pre, mgl=mgl)
        ya_post, _, _ = simulate_flex_rk4((JM_NEW, BM_NEW, WORLD_A[2], WORLD_A[3], KS_TRUE, DS_TRUE), u_post, mgl=mgl, state0=s_a)
        if ambiguous:
            yb_pre, _, s_b = simulate_flex_rk4(WORLD_B, u_pre, mgl=mgl)
            yb_post, _, _ = simulate_flex_rk4((JM_NEW, BM_NEW, WORLD_B[2], WORLD_B[3], KS_TRUE, DS_TRUE), u_post, mgl=mgl, state0=s_b)
            true_modes = np.stack([ya_post, yb_post])
            y_obs_list = [ya_post + rng.normal(scale=NOISE_SD, size=ya_post.shape), yb_post + rng.normal(scale=NOISE_SD, size=yb_post.shape)]
        else:
            true_modes = ya_post[None, :]
            y_obs_list = [ya_post + rng.normal(scale=NOISE_SD, size=ya_post.shape)]

        # 1. GhostSwap: fit base (best of 2 starts) + O(1) inertia-pair swap (Jm,bm) <-> (JL,bL) + polish.
        best_p, best_v = None, float("inf")
        for _ in range(2):
            init = (
                float(rng.uniform(0.05, 1.2)), float(rng.uniform(0.05, 0.8)),
                float(rng.uniform(0.05, 1.2)), float(rng.uniform(0.05, 0.8)),
                KS_TRUE, DS_TRUE,
            )
            p_fit = _fit_flex(u_tr, tl_tr, init, mgl=mgl, max_nfev=60, fix_coupling=True)
            vr = float(np.sqrt(np.mean((sim_batch_load(p_fit, u_val, mgl=mgl) - tl_val) ** 2)))
            if vr < best_v:
                best_v, best_p = vr, p_fit
        swapped_init = (best_p[2], best_p[3], best_p[0], best_p[1], KS_TRUE, DS_TRUE)
        p_base = _fit_flex(u_tr, tl_tr, best_p, mgl=mgl, max_nfev=50, fix_coupling=True)
        p_swap = _fit_flex(u_tr, tl_tr, swapped_init, mgl=mgl, max_nfev=50, fix_coupling=True)
        kp, kr, g_preds_list, n_raw = _eval_candidates([p_base, p_swap], u_val, tl_val, u_pre, u_post, mgl=mgl)
        g_preds = np.stack(g_preds_list)

        reps = np.repeat(g_preds, 60, axis=0)
        s_noisy = reps + rng.normal(scale=NOISE_SD, size=reps.shape)
        g_crps = float(np.mean([gs.crps_from_samples(s_noisy, y) for y in y_obs_list]))
        ucov, uwid = zip(*[gs.union_interval_coverage_radii(g_preds, np.asarray(kr), y) for y in y_obs_list])
        mr = gs.mode_recall_and_precision(g_preds, true_modes, tol_rmse=EVAL_TOL)

        # Independent pre-swap test set for honest split-conformal calibration check.
        u_tpre = np.stack([ou_torque(rng, 160, amp) for _ in range(5)])
        tl_tpre = sim_batch_load(WORLD_A, u_tpre, mgl=mgl) + rng.normal(scale=NOISE_SD, size=(5, 161))

        # Black-box MLP ensemble + split conformal baseline (no physics prior).
        mlp_p, q_roll = mw.train_blackbox_mlp_with_conformal(u_tr, tl_tr, u_val, tl_val, n_members=5, epochs=50, level=0.90, seed=s)
        cp_pre_cov = float(np.mean([
            np.mean(np.abs(y[2:] - mw.rollout_blackbox_mlp(mlp_p, u, x_init=y[:2]).mean(0)[2:]) <= q_roll)
            for u, y in zip(u_tpre, tl_tpre)
        ]))
        mlp_post = mw.rollout_blackbox_mlp(mlp_p, u_post, x_init=np.array([ya_pre[-2], ya_pre[-1]]))
        mm = mlp_post.mean(0)
        cp_post_cov = float(np.mean([np.mean((y >= mm - q_roll) & (y <= mm + q_roll)) for y in y_obs_list]))
        mlp_crps = float(np.mean([gs.crps_from_samples(mlp_post, y) for y in y_obs_list]))

        # 9-start brute-force random multi-start (no inertia-pair swap jump!).
        ms_cands = []
        for _ in range(9):
            init = (
                float(rng.uniform(0.04, 1.5)), float(rng.uniform(0.04, 1.0)),
                float(rng.uniform(0.04, 1.5)), float(rng.uniform(0.04, 1.0)),
                KS_TRUE, DS_TRUE,
            )
            ms_cands.append(_fit_flex(u_tr, tl_tr, init, mgl=mgl, max_nfev=60, fix_coupling=True))
        _, _, ms_preds_list, _ = _eval_candidates(ms_cands, u_val, tl_val, u_pre, u_post, mgl=mgl)
        ms_preds = np.stack(ms_preds_list)
        ms_reps = np.repeat(ms_preds, 60, axis=0)
        ms_crps = float(np.mean([gs.crps_from_samples(ms_reps + rng.normal(scale=NOISE_SD, size=ms_reps.shape), y) for y in y_obs_list]))
        ms_mr = gs.mode_recall_and_precision(ms_preds, true_modes, tol_rmse=EVAL_TOL)

        # Oracle reference.
        ro = np.repeat(true_modes, 60, axis=0)
        o_crps = float(np.mean([gs.crps_from_samples(ro + rng.normal(scale=NOISE_SD, size=ro.shape), y) for y in y_obs_list]))

        row = {
            "seed": s,
            "n_kept_raw": n_raw,
            "n_kept": len(kp),
            "cp_pre_cov90": cp_pre_cov,
            "cp_post_cov90": cp_post_cov,
            "mlp_crps": mlp_crps,
            "ms9_kept": len(ms_preds_list),
            "ms9_crps": ms_crps,
            "ms9_recall": ms_mr["recall"],
            "ms9_precision": ms_mr["precision"],
            "ghostswap_crps": g_crps,
            "oracle_crps": o_crps,
            "conf_ucov90": float(np.mean(ucov)),
            "conf_uwid90": float(np.mean(uwid)),
            "recall": mr["recall"],
            "precision": mr["precision"],
            "max_gap": mr["max_true_mode_gap"],
        }
        if ambiguous and len(kp) >= 1:
            tm_obs = tm_a_pre + rng.normal(scale=0.05, size=tm_a_pre.shape)
            m_mses = [float(np.mean((simulate_flex_rk4(p, u_pre, mgl=mgl)[1] - tm_obs) ** 2)) for p in kp]
            best_k = int(np.argmin(m_mses))
            row["motor_sensor_post_rmse"] = float(np.sqrt(np.mean((g_preds[best_k] - ya_post) ** 2)))

        runs.append(row)
        if s == seeds[0]:
            vis0 = {"t": np.arange(len(u_post) + 1) * DT, "true_modes": true_modes, "kept_preds": g_preds}
        print(
            f"  {name:18s} s={s} | kept={row['n_kept']}(raw {n_raw}) | CP={cp_pre_cov:.1%}->{cp_post_cov:.1%} "
            f"| ms9={ms_crps:.4f}(R={ms_mr['recall']:.2f}) | GS={g_crps:.4f}(ora {o_crps:.4f}) "
            f"| confU={row['conf_ucov90']:.1%}({row['conf_uwid90']:.3f}) | R={row['recall']:.2f} P={row['precision']:.2f} Gap={row['max_gap']:.4f}"
        )

    keys = [
        "n_kept_raw", "n_kept", "cp_pre_cov90", "cp_post_cov90", "mlp_crps",
        "ms9_kept", "ms9_crps", "ms9_recall", "ms9_precision",
        "ghostswap_crps", "oracle_crps", "conf_ucov90", "conf_uwid90",
        "recall", "precision", "max_gap",
    ]
    if ambiguous:
        keys.append("motor_sensor_post_rmse")
    mean_d, ci_d = {}, {}
    for k in keys:
        m, c = _mean_ci95([r[k] for r in runs])
        mean_d[k], ci_d[k] = m, c
    return {"mgl": mgl, "amp": amp, "n_seeds": len(seeds), "mean": mean_d, "ci95": ci_d, "runs": runs}, vis0


def _write_svg_dual(path: Path, vis_h: dict, vis_v: dict) -> None:
    w, h = 840, 340
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="system-ui, -apple-system, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="22" text-anchor="middle" font-size="13.5" font-weight="600" fill="#1d2433">Bidirectional 4-State Flexible-Joint Robot Arm (Motor Upgrade Swap)</text>',
    ]
    panels = [
        (vis_h, 58, "Horizontal free-space (mgl = 0): 2 aliased modes"),
        (vis_v, 456, "Vertical gravity-loaded (mgl = 0.5): 1 unique mode"),
    ]
    pw, ph, pad_t = 350, 215, 58
    for vis, pad_l, title in panels:
        t = vis["t"]
        tm = vis["true_modes"]
        kp = vis["kept_preds"]
        all_y = np.concatenate([tm.ravel(), kp.ravel()])
        y0, y1 = float(all_y.min()), float(all_y.max())
        ym = max(0.08 * (y1 - y0), 0.1)
        y0, y1 = y0 - ym, y1 + ym
        x0, x1 = float(t.min()), float(t.max())
        sx = lambda x: pad_l + (x - x0) / max(x1 - x0, 1e-9) * pw
        sy = lambda y: pad_t + ph - (y - y0) / max(y1 - y0, 1e-9) * ph
        poly = lambda ys: " ".join(f"{sx(float(x)):.1f},{sy(float(y)):.1f}" for x, y in zip(t, ys))
        lines.append(f'<text x="{pad_l + pw/2:.1f}" y="44" text-anchor="middle" font-size="11.2" font-weight="600" fill="#343a40">{title}</text>')
        for i in range(5):
            gy = y0 + i * (y1 - y0) / 4
            py = sy(gy)
            lines.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l+pw}" y2="{py:.1f}" stroke="#e9ecef" stroke-width="1"/>')
            lines.append(f'<text x="{pad_l-6}" y="{py+3.5:.1f}" text-anchor="end" font-size="9.5" fill="#5c667a">{gy:.1f}</text>')
        lines.append(f'<line x1="{pad_l}" y1="{pad_t+ph}" x2="{pad_l+pw}" y2="{pad_t+ph}" stroke="#495057" stroke-width="1.2"/>')
        lines.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+ph}" stroke="#495057" stroke-width="1.2"/>')
        for row in tm:
            lines.append(f'<polyline fill="none" stroke="#1d3557" stroke-width="2.8" stroke-dasharray="6,4" points="{poly(row)}"/>')
        for row in kp:
            lines.append(f'<polyline fill="none" stroke="#2a9d8f" stroke-width="2.0" points="{poly(row)}"/>')
        lines.append(f'<text x="{pad_l + pw/2:.1f}" y="{pad_t+ph+24}" text-anchor="middle" font-size="10.2" fill="#343a40">Time after motor swap (s)</text>')
    lines.append(f'<text x="16" y="{pad_t+ph/2:.1f}" text-anchor="middle" font-size="10.5" fill="#343a40" transform="rotate(-90 16 {pad_t+ph/2:.1f})">Load angle (rad)</text>')
    lx = 230
    for col, lbl, dash in [("#1d3557", "True post-swap modes (dashed)", "6,4"), ("#2a9d8f", "GhostSwap O(1) swap-and-polish", None)]:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<line x1="{lx}" y1="{h-16}" x2="{lx+18}" y2="{h-16}" stroke="{col}" stroke-width="2.8"{d}/>')
        lines.append(f'<text x="{lx+24}" y="{h-12}" font-size="10.5" fill="#212529">{lbl}</text>')
        lx += 24 + len(lbl) * 6.0 + 34
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    print("Running GhostSwap 09 — Bidirectional 4-State Flexible-Joint Robot Arm (10 seeds/regime)...")
    rng0 = np.random.default_rng(0)
    u_chk = ou_torque(rng0, 250, 1.5)
    lA, mA, _ = simulate_flex_rk4(WORLD_A, u_chk, mgl=0.0)
    lB, mB, _ = simulate_flex_rk4(WORLD_B, u_chk, mgl=0.0)
    alias_diff = float(np.max(np.abs(lA - lB)))
    hidden_motor_rmse = float(np.sqrt(np.mean((mA - mB) ** 2)))
    u_vchk = ou_torque(rng0, 250, 2.0)
    lAg, _, _ = simulate_flex_rk4(WORLD_A, u_vchk, mgl=0.5)
    lBg, _, _ = simulate_flex_rk4(WORLD_B, u_vchk, mgl=0.5)
    grav_break_rmse = float(np.sqrt(np.mean((lAg - lBg) ** 2)))
    print(f"Horizontal exact alias diff = {alias_diff:.2e} rad | hidden motor RMSE = {hidden_motor_rmse:.4f} rad | vertical mgl=0.5 pre-swap A-B RMSE = {grav_break_rmse:.4f} rad")

    seeds = list(range(10))
    horiz, vis_h = run_regime("horizontal_exact", mgl=0.0, amp=1.5, ambiguous=True, seeds=seeds)
    vert, vis_v = run_regime("vertical_gravity", mgl=0.5, amp=2.0, ambiguous=False, seeds=seeds)

    # 6-parameter continuous non-identifiability check (unknown k_s, d_s at mgl=0).
    r_g = np.random.default_rng(0)
    u_g = np.stack([ou_torque(r_g, 160, 1.5) for _ in range(6)])
    tl_g = sim_batch_load(WORLD_A, u_g, mgl=0.0) + r_g.normal(scale=NOISE_SD, size=(6, 161))
    p6 = _fit_flex(u_g, tl_g, (0.25, 0.30, 0.50, 0.30, 4.0, 0.20), mgl=0.0, max_nfev=160, fix_coupling=False)
    p6_rmse = float(np.sqrt(np.mean((sim_batch_load(p6, u_g, mgl=0.0) - tl_g) ** 2)))
    six_param_check = {
        "true_params": list(WORLD_A),
        "recovered_params": [round(x, 4) for x in p6],
        "train_rmse": p6_rmse,
        "noise_sd": NOISE_SD,
        "note": "5 transfer-function invariants for 6 unknowns create a 1D continuous manifold at mgl=0.",
    }
    print(f"6-param gauge check: tr_rmse={p6_rmse:.5f} (noise {NOISE_SD}), recovered={[round(x,3) for x in p6]} vs true={WORLD_A}")

    out = {
        "benchmark": "GhostSwap 09 (Bidirectional 4-state flexible-joint robot manipulator, RK4)",
        "alias_max_diff_horizontal": alias_diff,
        "hidden_motor_rmse_horizontal": hidden_motor_rmse,
        "gravity_pre_swap_ab_rmse": grav_break_rmse,
        "six_param_gauge_check": six_param_check,
        "horizontal_exact": horiz,
        "vertical_gravity": vert,
    }
    res_path = ROOT / "results" / "09_flexible_joint_robot.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _write_svg_dual(ROOT / "results" / "figures" / "11_flexible_joint_robot.svg", vis_h, vis_v)

    print("\n=== GHOSTSWAP 09 SUMMARY (10 seeds, mean +/- 95% CI) ===")
    for lbl, blk in [("Horizontal mgl=0 (2 modes)", horiz), ("Vertical mgl=0.5 (1 mode)", vert)]:
        m, c = blk["mean"], blk["ci95"]
        print(
            f"{lbl:28s} | uniq={m['n_kept']:.2f}+/-{c['n_kept']:.2f} (raw {m['n_kept_raw']:.2f}) "
            f"| CP={m['cp_pre_cov90']:.1%}->{m['cp_post_cov90']:.1%} "
            f"| ms9={m['ms9_crps']:.4f}(R={m['ms9_recall']:.2f}) | MLP={m['mlp_crps']:.4f} "
            f"| GS={m['ghostswap_crps']:.4f}+/-{c['ghostswap_crps']:.4f} (ora {m['oracle_crps']:.4f}) "
            f"| confU={m['conf_ucov90']:.1%}+/-{c['conf_ucov90']:.1%}({m['conf_uwid90']:.3f}) "
            f"| R={m['recall']:.2f} P={m['precision']:.2f} Gap={m['max_gap']:.4f}"
        )
    print(f"Motor-side encoder (SD=0.05 rad) post-swap RMSE on horizontal arm: {horiz['mean']['motor_sensor_post_rmse']:.4f} rad")
    print(f"Saved: {res_path}")


if __name__ == "__main__":
    main()
