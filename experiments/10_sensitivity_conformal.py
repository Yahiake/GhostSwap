"""GhostSwap 10 — Post-Swap Sensitivity-Scaled Conformal Union Bands (Zero Leakage).

Addresses the post-swap under-coverage observed in experiments 08 (gentle: 77.9%) and
09 (horizontal: 59.9%), where plain per-mode split conformal wraps each mode in a
constant pre-swap residual quantile r_k and ignores how replacing one component amplifies
parameter estimation uncertainty through the swapped Jacobian.

For each kept mode theta_hat_k using PRE-SWAP data only:
  1. Estimate parameter covariance from the pre-swap training Jacobian (Gauss-Newton)
     and held-out pre-swap residual variance:
       Sigma_k = sigma_hat_k^2 * (J_tr^T J_tr + lam * I)^{-1}
  2. Compute the trajectory sensitivity Jacobian J_pre(i, t) on pre-swap validation and
     J_post(t) on the swapped model under u_post (NO post-swap targets y_post!).
     Epistemic variance: sigma_ep^2(t) = diag(J(t) Sigma_k J(t)^T).
  3. Compare three uncertainty bands at nominal 90% level:
       - plain_confU : constant pre-swap split-conformal quantile r_k
       - sens_gauss  : z_0.90 * sqrt(sigma_hat_k^2 + sigma_ep_post^2(t))
       - sens_confU  : c_k * sqrt(sigma_hat_k^2 + sigma_ep_post^2(t)), where c_k is the
                       90th-percentile normalized residual on pre-swap validation:
                       s_{i,t} = |y_val - y_hat_val| / sqrt(sigma_hat_k^2 + sigma_ep_pre^2)

Note: delta-method covariance propagation and normalized split conformal are both
classical tools. This experiment measures honestly whether combining them with per-mode
union sets closes the post-swap coverage gap without bloating interval width (verified
via coverage, exact merged Lebesgue width, and union Winkler interval score).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from statistics import NormalDist
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ghostswap as gs


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E08 = _load_module("e08", ROOT / "experiments" / "08_robot_pendulum_swap.py")
E09 = _load_module("e09", ROOT / "experiments" / "09_flexible_joint_robot.py")
Z90 = NormalDist().inv_cdf(0.95)


def _gauss_newton_cov(
    resid_fn,
    log_p: np.ndarray,
    sigma_hat: float,
    ridge: float = 1e-6,
    eps: float = 1e-4,
) -> np.ndarray:
    """Finite-difference Gauss-Newton covariance in log-parameter space."""
    r0 = resid_fn(log_p)
    d = len(log_p)
    J = np.empty((len(r0), d), dtype=np.float64)
    for j in range(d):
        step = np.zeros(d, dtype=np.float64)
        step[j] = eps
        J[:, j] = (resid_fn(log_p + step) - resid_fn(log_p - step)) / (2.0 * eps)
    info = J.T @ J + ridge * np.eye(d)
    return (sigma_hat ** 2) * np.linalg.inv(info)


def _fd_traj_jac(fn, log_p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Finite-difference Jacobian of output array shape (...) w.r.t. log_p -> (..., d)."""
    y0 = fn(log_p)
    d = len(log_p)
    J = np.empty((*y0.shape, d), dtype=np.float64)
    for j in range(d):
        step = np.zeros(d, dtype=np.float64)
        step[j] = eps
        J[..., j] = (fn(log_p + step) - fn(log_p - step)) / (2.0 * eps)
    return J


def _epistemic_var(J: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Compute diag(J @ cov @ J^T) over arbitrary leading dimensions."""
    return np.maximum(0.0, np.einsum("...i,ij,...j->...", J, cov, J))


def _compute_three_radii(
    sim_pre_fn,
    sim_post_fn,
    log_p: np.ndarray,
    u_tr: np.ndarray,
    y_tr: np.ndarray,
    u_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (r_plain, r_gauss, r_sens_conf) each shape (T_post,), plus pre-swap sigma_hat."""
    # Held-out pre-swap residual SD (noise + any residual bias).
    pred_val = sim_pre_fn(log_p, u_val)
    resid_val = np.abs(pred_val - y_val)
    sigma_hat = float(np.sqrt(np.mean(resid_val ** 2)))

    # 1. Plain split conformal (constant across post-swap time steps).
    flat = resid_val.ravel()
    n = len(flat)
    q_lvl = min(1.0, np.ceil((n + 1) * 0.90) / n)
    r_plain_scalar = float(np.quantile(flat, q_lvl))

    # 2. Pre-swap Gauss-Newton parameter covariance in log-parameter space.
    cov = _gauss_newton_cov(
        lambda lp: (sim_pre_fn(lp, u_tr) - y_tr).ravel(),
        log_p,
        sigma_hat=sigma_hat,
        ridge=1e-6,
    )

    # 3. Pre-swap normalized nonconformity score calibration (zero post-swap leakage!).
    J_pre = _fd_traj_jac(lambda lp: sim_pre_fn(lp, u_val), log_p)
    var_pre = sigma_hat ** 2 + _epistemic_var(J_pre, cov)
    scores = (resid_val / np.sqrt(var_pre)).ravel()
    c_k = float(np.quantile(scores, q_lvl))

    # 4. Post-swap sensitivity propagation (only u_pre, u_post, known replacement!).
    J_post = _fd_traj_jac(sim_post_fn, log_p)
    var_post = sigma_hat ** 2 + _epistemic_var(J_post, cov)
    std_post = np.sqrt(var_post)

    r_plain = np.full(std_post.shape, r_plain_scalar, dtype=np.float64)
    r_gauss = Z90 * std_post
    r_sens_conf = c_k * std_post
    return r_plain, r_gauss, r_sens_conf, sigma_hat


def _score_methods(
    preds: np.ndarray,
    r_plain_mat: np.ndarray,
    r_gauss_mat: np.ndarray,
    r_sconf_mat: np.ndarray,
    y_obs_list: list[np.ndarray],
) -> dict[str, float]:
    out = {}
    for tag, rmat in [("plain", r_plain_mat), ("gauss", r_gauss_mat), ("sconf", r_sconf_mat)]:
        covs, wids, scores = [], [], []
        for y in y_obs_list:
            c, w = gs.union_interval_coverage_radii(preds, rmat, y)
            sc = gs.union_interval_score(preds, rmat, y, alpha=0.10)
            covs.append(c)
            wids.append(w)
            scores.append(sc)
        out[f"{tag}_cov"] = float(np.mean(covs))
        out[f"{tag}_wid"] = float(np.mean(wids))
        out[f"{tag}_score"] = float(np.mean(scores))
    return out


def _eval_08(amp: float, true_names: list[str], seeds: list[int]) -> dict:
    rows = []
    for s in seeds:
        rng = np.random.default_rng(s + (0 if amp < 1.0 else 50))
        u_tr = np.stack([E08.ou_torque(rng, 180, amp) for _ in range(10)])
        th_tr = E08.simulate_batch(*E08.WORLDS["A"], u_tr) + rng.normal(scale=E08.NOISE_SD, size=(10, 181))
        u_val = np.stack([E08.ou_torque(rng, 180, amp) for _ in range(6)])
        th_val = E08.simulate_batch(*E08.WORLDS["A"], u_val) + rng.normal(scale=E08.NOISE_SD, size=(6, 181))
        # Match RNG sequence with 08_robot_pendulum_swap.py!
        _ = np.stack([E08.ou_torque(rng, 180, amp) for _ in range(6)])
        _ = rng.normal(scale=E08.NOISE_SD, size=(6, 181))
        u_pre = E08.ou_torque(rng, 200, amp)
        u_post = E08.ou_torque(rng, 140, 1.5, rho=0.80)

        target_mat = []
        for wk in true_names:
            tp = E08.WORLDS[wk]
            th_pre, om_pre, _ = E08.simulate_pendulum_rk4(*tp, u_pre)
            th_p, _, _ = E08.simulate_pendulum_rk4(E08.TAU_NEW, tp[1], tp[2], u_post, th0=th_pre[-1], om0=om_pre[-1])
            target_mat.append(th_p)
        y_obs_list = [m + rng.normal(scale=E08.NOISE_SD, size=m.shape) for m in target_mat]

        kept_raw, info = E08.heterogeneous_swap_and_polish(u_tr, th_tr_obs=th_tr, u_val=u_val, th_val_obs=th_val, seed=s)
        kv = [v for v, ok in zip(info["val_rmses"], info["kept_mask"]) if ok]
        kept, _, preds = E08._dedupe_candidates(kept_raw, info["kept_radii"], kv, u_pre, u_post, tol_rmse=0.015)

        def sim_pre(lp, u_b):
            ta, gm, w2 = np.exp(lp)
            return E08.simulate_batch(float(ta), float(gm), float(w2), u_b)

        def sim_post(lp):
            ta, gm, w2 = np.exp(lp)
            th_pre, om_pre, _ = E08.simulate_pendulum_rk4(float(ta), float(gm), float(w2), u_pre)
            return E08.simulate_pendulum_rk4(E08.TAU_NEW, float(gm), float(w2), u_post, th0=th_pre[-1], om0=om_pre[-1])[0]

        rp, rg, rs = [], [], []
        for p in kept:
            a, b, c, _ = _compute_three_radii(sim_pre, sim_post, np.log(np.asarray(p, dtype=np.float64)), u_tr, th_tr, u_val, th_val)
            rp.append(a); rg.append(b); rs.append(c)
        row = _score_methods(preds, np.stack(rp), np.stack(rg), np.stack(rs), y_obs_list)
        row["seed"] = s
        row["n_kept"] = len(kept)
        rows.append(row)
    return _agg(rows)


def _eval_09(mgl: float, amp: float, ambiguous: bool, seeds: list[int]) -> dict:
    rows = []
    for s in seeds:
        rng = np.random.default_rng(s + (0 if ambiguous else 500))
        u_tr = np.stack([E09.ou_torque(rng, 160, amp) for _ in range(8)])
        u_val = np.stack([E09.ou_torque(rng, 160, amp) for _ in range(5)])
        u_pre = E09.ou_torque(rng, 220, amp)
        u_post = E09.ou_torque(rng, 220, amp)
        tl_tr = E09.sim_batch_load(E09.WORLD_A, u_tr, mgl=mgl) + rng.normal(scale=E09.NOISE_SD, size=(8, 161))
        tl_val = E09.sim_batch_load(E09.WORLD_A, u_val, mgl=mgl) + rng.normal(scale=E09.NOISE_SD, size=(5, 161))

        _, _, s_a = E09.simulate_flex_rk4(E09.WORLD_A, u_pre, mgl=mgl)
        ya_post, _, _ = E09.simulate_flex_rk4((E09.JM_NEW, E09.BM_NEW, *E09.WORLD_A[2:]), u_post, mgl=mgl, state0=s_a)
        if ambiguous:
            _, _, s_b = E09.simulate_flex_rk4(E09.WORLD_B, u_pre, mgl=mgl)
            yb_post, _, _ = E09.simulate_flex_rk4((E09.JM_NEW, E09.BM_NEW, *E09.WORLD_B[2:]), u_post, mgl=mgl, state0=s_b)
            y_obs_list = [ya_post + rng.normal(scale=E09.NOISE_SD, size=ya_post.shape), yb_post + rng.normal(scale=E09.NOISE_SD, size=yb_post.shape)]
        else:
            y_obs_list = [ya_post + rng.normal(scale=E09.NOISE_SD, size=ya_post.shape)]

        best_p, best_v = None, float("inf")
        for _ in range(2):
            init = (
                float(rng.uniform(0.05, 1.2)), float(rng.uniform(0.05, 0.8)),
                float(rng.uniform(0.05, 1.2)), float(rng.uniform(0.05, 0.8)),
                E09.KS_TRUE, E09.DS_TRUE,
            )
            p_fit = E09._fit_flex(u_tr, tl_tr, init, mgl=mgl, max_nfev=60, fix_coupling=True)
            vr = float(np.sqrt(np.mean((E09.sim_batch_load(p_fit, u_val, mgl=mgl) - tl_val) ** 2)))
            if vr < best_v:
                best_v, best_p = vr, p_fit
        sw_init = (best_p[2], best_p[3], best_p[0], best_p[1], E09.KS_TRUE, E09.DS_TRUE)
        p_base = E09._fit_flex(u_tr, tl_tr, best_p, mgl=mgl, max_nfev=50, fix_coupling=True)
        p_swap = E09._fit_flex(u_tr, tl_tr, sw_init, mgl=mgl, max_nfev=50, fix_coupling=True)
        kp, _, preds_list, _ = E09._eval_candidates([p_base, p_swap], u_val, tl_val, u_pre, u_post, mgl=mgl)
        preds = np.stack(preds_list)

        def sim_pre(lp, u_b):
            v = np.exp(lp)
            return E09.sim_batch_load((float(v[0]), float(v[1]), float(v[2]), float(v[3]), E09.KS_TRUE, E09.DS_TRUE), u_b, mgl=mgl)

        def sim_post(lp):
            v = np.exp(lp)
            p = (float(v[0]), float(v[1]), float(v[2]), float(v[3]), E09.KS_TRUE, E09.DS_TRUE)
            return E09._post_swap_rollout(p, u_pre, u_post, mgl=mgl)

        rp, rg, rs = [], [], []
        for p in kp:
            a, b, c, _ = _compute_three_radii(sim_pre, sim_post, np.log(np.asarray(p[:4], dtype=np.float64)), u_tr, tl_tr, u_val, tl_val)
            rp.append(a); rg.append(b); rs.append(c)
        row = _score_methods(preds, np.stack(rp), np.stack(rg), np.stack(rs), y_obs_list)
        row["seed"] = s
        row["n_kept"] = len(kp)
        rows.append(row)
    return _agg(rows)


def _agg(rows: list[dict]) -> dict:
    keys = [k for k in rows[0] if k != "seed"]
    mean_d, ci_d = {}, {}
    n = len(rows)
    for k in keys:
        vals = [r[k] for r in rows]
        mean_d[k] = float(np.mean(vals))
        ci_d[k] = float(1.96 * np.std(vals, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return {"n_seeds": n, "mean": mean_d, "ci95": ci_d, "runs": rows}


def _write_svg(path: Path, results: dict[str, dict]) -> None:
    labels = ["08 Gentle\n(3 modes)", "08 Vigorous\n(1 mode)", "09 Flex Horiz\n(2 modes)", "09 Flex Vert\n(1 mode)"]
    keys = ["08_gentle", "08_vigorous", "09_horizontal", "09_vertical"]
    w, h, pad_l, pad_r, pad_t, pad_b = 820, 355, 60, 26, 48, 66
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    sy = lambda v: pad_t + ph - v * ph

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="system-ui, -apple-system, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="24" text-anchor="middle" font-size="13.5" font-weight="600" fill="#1d2433">Post-Swap Union 90% Coverage: Plain vs. Sensitivity-Scaled Conformal (10 seeds/regime)</text>',
    ]
    for g in [0.0, 0.25, 0.50, 0.75, 0.90, 1.0]:
        py = sy(g)
        dash = ' stroke-dasharray="5,4"' if g == 0.90 else ""
        col = "#1d2433" if g == 0.90 else "#e9ecef"
        sw = "1.3" if g == 0.90 else "1"
        lines.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{w-pad_r}" y2="{py:.1f}" stroke="{col}" stroke-width="{sw}"{dash}/>')
        lines.append(f'<text x="{pad_l-8}" y="{py+3.5:.1f}" text-anchor="end" font-size="9.5" fill="#495057">{int(round(g*100))}%</text>')
    lines.append(f'<line x1="{pad_l}" y1="{pad_t+ph}" x2="{w-pad_r}" y2="{pad_t+ph}" stroke="#495057" stroke-width="1.2"/>')
    lines.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+ph}" stroke="#495057" stroke-width="1.2"/>')

    gw = pw / len(keys)
    bw = 38.0
    series = [("plain_cov", "Plain confU", "#64748b"), ("gauss_cov", "Delta-Gaussian", "#457b9d"), ("sconf_cov", "Sensitivity confU", "#0f766e")]
    for i, (k, lbl) in enumerate(zip(keys, labels)):
        cx = pad_l + gw * (i + 0.5)
        m = results[k]["mean"]
        for j, (mk, _, col) in enumerate(series):
            val = m[mk]
            bx = cx + (j - 1) * (bw + 6) - bw / 2
            ytop = sy(val)
            lines.append(f'<rect x="{bx:.1f}" y="{ytop:.1f}" width="{bw:.1f}" height="{pad_t+ph-ytop:.1f}" rx="3" fill="{col}"/>')
            lines.append(f'<text x="{bx+bw/2:.1f}" y="{ytop-5:.1f}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#1e293b">{val*100:.1f}%</text>')
        for li, part in enumerate(lbl.split("\n")):
            lines.append(f'<text x="{cx:.1f}" y="{h-pad_b+18+li*13}" text-anchor="middle" font-size="10" fill="#334155">{part}</text>')

    lx = 220
    for _, slbl, col in series:
        lines.append(f'<rect x="{lx}" y="{h-18}" width="13" height="10" rx="2" fill="{col}"/>')
        lines.append(f'<text x="{lx+18}" y="{h-9}" font-size="10.2" fill="#1e293b">{slbl}</text>')
        lx += 18 + len(slbl) * 6.2 + 28
    lines.append(f'<text x="16" y="{pad_t+ph/2:.1f}" text-anchor="middle" font-size="10.5" fill="#334155" transform="rotate(-90 16 {pad_t+ph/2:.1f})">Empirical Union Coverage</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    print("Running GhostSwap 10 — Sensitivity-Scaled Conformal Union Bands (40 runs, zero post-swap leakage)...")
    seeds = list(range(10))
    res = {
        "08_gentle": _eval_08(0.3, ["A", "B", "C"], seeds),
        "08_vigorous": _eval_08(2.0, ["A"], seeds),
        "09_horizontal": _eval_09(0.0, 1.5, True, seeds),
        "09_vertical": _eval_09(0.5, 2.0, False, seeds),
    }
    out = {"benchmark": "GhostSwap 10 (Sensitivity-scaled conformal union bands, 10 seeds/regime)", **res}
    out_path = ROOT / "results" / "10_sensitivity_conformal.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _write_svg(ROOT / "results" / "figures" / "12_sensitivity_conformal.svg", res)

    print("\n=== SENSITIVITY-SCALED CONFORMAL SUMMARY (10 seeds, mean +/- 95% CI, target 90%) ===")
    for k in ["08_gentle", "08_vigorous", "09_horizontal", "09_vertical"]:
        m, c = res[k]["mean"], res[k]["ci95"]
        print(
            f"{k:14s} | plain={m['plain_cov']:.1%}({m['plain_wid']:.3f}, S={m['plain_score']:.3f}) "
            f"| gauss={m['gauss_cov']:.1%}({m['gauss_wid']:.3f}, S={m['gauss_score']:.3f}) "
            f"| sens_confU={m['sconf_cov']:.1%}+/-{c['sconf_cov']:.1%}({m['sconf_wid']:.3f}, S={m['sconf_score']:.3f})"
        )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
