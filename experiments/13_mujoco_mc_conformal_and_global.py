"""GhostSwap 13 — Fixing Both MuJoCo Contact-Physics Limits (Controlled Ablation).

Directly targets the two honest failure modes exposed in `12_mujoco_contact_arm.py`
on the exact same 10 seeds/regime, splits, and real MuJoCo 4.2 rigid-body bumper arm:

  1. Limit 1 (finite-difference Jacobian spikes at contact):
     In `12`, linear `sens_confU` raised free-space coverage (72.7% -> 93.9%) but blew
     up merged union width to 0.957 rad (Winkler score 0.155 -> 0.971) because linear
     tangent extrapolation across a discontinuous bumper collision explodes.
     FIX — `mc_confU` (Monte Carlo covariance propagation through real MuJoCo):
       Draw M = 24 parameter particles theta^(m) ~ N(log theta_hat_k, Sigma_k) from
       the pre-swap Gauss-Newton covariance, roll them forward through MuJoCo (where
       the bumper physically clamps trajectories instead of extrapolating through steel),
       and calibrate normalized pre-swap residuals against sqrt(sigma_hat^2 + sigma_mc^2).

  2. Limit 2 (nonsmooth contact-timing local minima, R = 0.60 on `with_contact`):
     In `12`, local `least_squares` (`trf`) stalled on 4/10 contact-rich seeds.
     FIX — `coarse_polish`: derivative-free quasi-random screening (32 candidates
       evaluated on a fast 2-trajectory slice, zero gradients) selects the top 2 basins,
       then polishes both + the O(1) inertia-pair swap with `least_squares` on all 8
       training trajectories.

Zero post-swap target leakage; zero true parameters supplied to the learner.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ghostswap as gs


def _load_e12():
    spec = importlib.util.spec_from_file_location("e12", str(ROOT / "experiments" / "12_mujoco_contact_arm.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E12 = _load_e12()
M_PARTICLES = 24
N_COARSE = 32


def _mc_radii(
    params: tuple[float, float, float, float],
    u_tr: np.ndarray,
    tl_tr: np.ndarray,
    u_val: np.ndarray,
    tl_val: np.ndarray,
    u_pre: np.ndarray,
    u_post: np.ndarray,
    rng: np.random.Generator,
    m_particles: int = M_PARTICLES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (r_plain, r_lin_sens, r_mc_sens) each shape (T_post,)."""
    lp = np.log(np.asarray(params, dtype=np.float64))
    lb, ub = np.log(0.02), np.log(2.5)
    sim_pre = lambda x, ub_: E12.sim_batch_load(tuple(float(z) for z in np.exp(x)), ub_)
    sim_post = lambda x: E12._post_swap_rollout(tuple(float(z) for z in np.exp(x)), u_pre, u_post)[0]

    pv = sim_pre(lp, u_val)
    resid_val = np.abs(pv - tl_val)
    sigma_hat = float(np.sqrt(np.mean(resid_val ** 2)))
    flat = resid_val.ravel()
    q_lvl = min(1.0, np.ceil((len(flat) + 1) * 0.90) / len(flat))
    r_plain_s = float(np.quantile(flat, q_lvl))

    # Pre-swap Gauss-Newton covariance in log-parameter space.
    J_tr = E12._fd_jac(lambda x: (sim_pre(x, u_tr) - tl_tr).ravel(), lp)
    cov = (sigma_hat ** 2) * np.linalg.inv(J_tr.T @ J_tr + 1e-6 * np.eye(4))
    # Ensure strict PSD for sampling.
    eigvals, eigvecs = np.linalg.eigh(cov)
    cov_psd = (eigvecs * np.maximum(eigvals, 1e-10)) @ eigvecs.T

    # 1. Linear finite-difference sensitivity (baseline from 12).
    J_pre = E12._fd_jac(lambda x: sim_pre(x, u_val), lp)
    v_pre_lin = sigma_hat ** 2 + np.maximum(0.0, np.einsum("...i,ij,...j->...", J_pre, cov_psd, J_pre))
    c_lin = float(np.quantile((resid_val / np.sqrt(v_pre_lin)).ravel(), q_lvl))
    J_post = E12._fd_jac(sim_post, lp)
    v_post_lin = sigma_hat ** 2 + np.maximum(0.0, np.einsum("...i,ij,...j->...", J_post, cov_psd, J_post))
    r_lin = c_lin * np.sqrt(v_post_lin)

    # 2. Nonlinear Monte Carlo covariance propagation through real MuJoCo.
    samples = np.clip(rng.multivariate_normal(lp, cov_psd, size=m_particles), lb, ub)
    pre_ens = np.stack([sim_pre(sp, u_val) for sp in samples], axis=0)  # (M, B, T+1)
    post_ens = np.stack([sim_post(sp) for sp in samples], axis=0)       # (M, T+1)
    v_pre_mc = sigma_hat ** 2 + np.var(pre_ens, axis=0)
    c_mc = float(np.quantile((resid_val / np.sqrt(v_pre_mc)).ravel(), q_lvl))
    v_post_mc = sigma_hat ** 2 + np.var(post_ens, axis=0)
    r_mc = c_mc * np.sqrt(v_post_mc)

    r_plain = np.full(v_post_mc.shape, r_plain_s, dtype=np.float64)
    return r_plain, r_lin, r_mc


def _coarse_screen_then_polish(
    u_tr: np.ndarray,
    tl_tr: np.ndarray,
    u_val: np.ndarray,
    tl_val: np.ndarray,
    rng: np.random.Generator,
    n_coarse: int = N_COARSE,
) -> list[tuple[float, float, float, float]]:
    """Derivative-free coarse screening (log-uniform LHS) + polish + O(1) inertia swap."""
    # Stratified log-uniform sampling over [0.03, 1.5]^4 (no true params given!).
    lb, ub = np.log(0.03), np.log(1.5)
    grid = np.empty((n_coarse, 4), dtype=np.float64)
    for j in range(4):
        perm = rng.permutation(n_coarse)
        grid[:, j] = lb + ((perm + rng.random(n_coarse)) / n_coarse) * (ub - lb)
    cands_raw = [tuple(float(z) for z in np.exp(row)) for row in grid]

    # Fast derivative-free screen on first 2 training trajectories only.
    u_sub, tl_sub = u_tr[:2], tl_tr[:2]
    rmses = [float(np.sqrt(np.mean((E12.sim_batch_load(p, u_sub) - tl_sub) ** 2))) for p in cands_raw]
    top2 = [cands_raw[int(i)] for i in np.argsort(rmses)[:2]]

    polished = []
    val_rs = []
    for p0 in top2:
        pf = E12._fit_mj(u_tr, tl_tr, p0, max_nfev=65)
        polished.append(pf)
        val_rs.append(float(np.sqrt(np.mean((E12.sim_batch_load(pf, u_val) - tl_val) ** 2))))
    best_p = polished[int(np.argmin(val_rs))]
    sw_init = (best_p[2], best_p[3], best_p[0], best_p[1])
    p_swap = E12._fit_mj(u_tr, tl_tr, sw_init, max_nfev=65)
    return [best_p, p_swap]


def _mean_ci95(vals: list[float]) -> tuple[float, float]:
    a = np.asarray(vals, dtype=np.float64)
    return float(np.mean(a)), (float(1.96 * np.std(a, ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0)


def run_regime(name: str, amp_pre: float, amp_post: float, ambiguous: bool, seeds: list[int]) -> dict:
    rows = []
    for s in seeds:
        rng = np.random.default_rng(s + (0 if ambiguous else 700))
        u_tr = np.stack([E12.ou_torque(rng, 150, amp_pre) for _ in range(8)])
        u_val = np.stack([E12.ou_torque(rng, 150, amp_pre) for _ in range(5)])
        _ = np.stack([E12.ou_torque(rng, 150, amp_pre) for _ in range(5)])  # keep RNG aligned with 12
        u_pre = E12.ou_torque(rng, 180, amp_pre)
        u_post = E12.ou_torque(rng, 180, amp_post)

        tl_tr = E12.sim_batch_load(E12.WORLD_A, u_tr) + rng.normal(scale=E12.NOISE_SD, size=(8, 151))
        tl_val = E12.sim_batch_load(E12.WORLD_A, u_val) + rng.normal(scale=E12.NOISE_SD, size=(5, 151))
        _ = rng.normal(scale=E12.NOISE_SD, size=(5, 151))

        _, _, _, s_a = E12.sim_mujoco(E12.WORLD_A, u_pre)
        ya_post, _, _, _ = E12.sim_mujoco((E12.JM_NEW, E12.BM_NEW, E12.WORLD_A[2], E12.WORLD_A[3]), u_post, state0=s_a)
        if ambiguous:
            _, _, _, s_b = E12.sim_mujoco(E12.WORLD_B, u_pre)
            yb_post, _, _, _ = E12.sim_mujoco((E12.JM_NEW, E12.BM_NEW, E12.WORLD_B[2], E12.WORLD_B[3]), u_post, state0=s_b)
            true_modes = np.stack([ya_post, yb_post])
            y_obs_list = [ya_post + rng.normal(scale=E12.NOISE_SD, size=ya_post.shape), yb_post + rng.normal(scale=E12.NOISE_SD, size=yb_post.shape)]
        else:
            true_modes = ya_post[None, :]
            y_obs_list = [ya_post + rng.normal(scale=E12.NOISE_SD, size=ya_post.shape)]

        cands = _coarse_screen_then_polish(u_tr, tl_tr, u_val, tl_val, np.random.default_rng(1000 + s))
        kp, preds, n_raw = E12._eval_candidates(cands, u_val, tl_val, u_pre, u_post)

        rp_l, rl_l, rm_l = [], [], []
        for idx, p in enumerate(kp):
            rp, rl, rm = _mc_radii(p, u_tr, tl_tr, u_val, tl_val, u_pre, u_post, np.random.default_rng(2000 + 10 * s + idx))
            rp_l.append(rp); rl_l.append(rl); rm_l.append(rm)
        rp_m, rl_m, rm_m = np.stack(rp_l), np.stack(rl_l), np.stack(rm_l)

        reps = np.repeat(preds, 60, axis=0)
        crps = float(np.mean([gs.crps_from_samples(reps + rng.normal(scale=E12.NOISE_SD, size=reps.shape), y) for y in y_obs_list]))
        ro = np.repeat(true_modes, 60, axis=0)
        o_crps = float(np.mean([gs.crps_from_samples(ro + rng.normal(scale=E12.NOISE_SD, size=ro.shape), y) for y in y_obs_list]))
        mr = gs.mode_recall_and_precision(preds, true_modes, tol_rmse=E12.EVAL_TOL)

        row = {"seed": s, "n_kept": len(kp), "n_raw": n_raw, "crps": crps, "oracle_crps": o_crps, "recall": mr["recall"], "precision": mr["precision"], "max_gap": mr["max_true_mode_gap"]}
        for tag, rmat in [("plain", rp_m), ("lin", rl_m), ("mc", rm_m)]:
            cs, ws = zip(*[gs.union_interval_coverage_radii(preds, rmat, y) for y in y_obs_list])
            scs = [gs.union_interval_score(preds, rmat, y, alpha=0.10) for y in y_obs_list]
            row[f"{tag}_cov"] = float(np.mean(cs))
            row[f"{tag}_wid"] = float(np.mean(ws))
            row[f"{tag}_score"] = float(np.mean(scs))
        rows.append(row)
        print(
            f"  {name:12s} s={s} | kept={len(kp)} | CRPS={crps:.4f}(ora {o_crps:.4f}) R={mr['recall']:.2f} Gap={mr['max_true_mode_gap']:.4f} "
            f"| plain={row['plain_cov']:.1%}({row['plain_wid']:.3f},S={row['plain_score']:.3f}) "
            f"| lin={row['lin_cov']:.1%}({row['lin_wid']:.3f},S={row['lin_score']:.3f}) "
            f"| mc={row['mc_cov']:.1%}({row['mc_wid']:.3f},S={row['mc_score']:.3f})"
        )

    keys = [k for k in rows[0] if k != "seed"]
    mean_d, ci_d = {}, {}
    for k in keys:
        m, c = _mean_ci95([r[k] for r in rows])
        mean_d[k], ci_d[k] = m, c
    return {"n_seeds": len(seeds), "mean": mean_d, "ci95": ci_d, "runs": rows}


def _write_svg(path: Path, free: dict, contact: dict) -> None:
    w, h, pad_l, pad_r, pad_t, pad_b = 820, 355, 62, 26, 48, 66
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    gap = 46
    hw = (pw - gap) / 2.0
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="system-ui, -apple-system, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="24" text-anchor="middle" font-size="13.5" font-weight="600" fill="#1d2433">MuJoCo 4.2 Contact-Aware Calibration: Plain vs. Linear FD vs. MC Conformal (10 seeds)</text>',
    ]
    panels = [
        ("Union 90% Coverage (higher closer to 90%)", [("plain_cov", "#64748b"), ("lin_cov", "#e76f51"), ("mc_cov", "#0f766e")], 1.0, True),
        ("Union Winkler Score (lower is better)", [("plain_score", "#64748b"), ("lin_score", "#e76f51"), ("mc_score", "#0f766e")], None, False),
    ]
    regimes = [("Free-space", free["mean"]), ("With contact", contact["mean"])]
    for pi, (subtitle, series, ymax_fix, show_90) in enumerate(panels):
        ox = pad_l + pi * (hw + gap)
        ymax = ymax_fix if ymax_fix is not None else max(max(m[k] for k, _ in series) for _, m in regimes) * 1.18
        sy = lambda v, ymax=ymax: pad_t + ph - (v / ymax) * ph
        lines.append(f'<text x="{ox+hw/2:.1f}" y="{pad_t-8}" text-anchor="middle" font-size="10.8" font-weight="600" fill="#334155">{subtitle}</text>')
        for gi in range(5):
            gv = gi * ymax / 4.0
            py = sy(gv)
            lines.append(f'<line x1="{ox:.1f}" y1="{py:.1f}" x2="{ox+hw:.1f}" y2="{py:.1f}" stroke="#e9ecef" stroke-width="1"/>')
            lbl = f"{gv*100:.0f}%" if show_90 else f"{gv:.2f}"
            lines.append(f'<text x="{ox-6:.1f}" y="{py+3.5:.1f}" text-anchor="end" font-size="9" fill="#495057">{lbl}</text>')
        if show_90:
            py90 = sy(0.90)
            lines.append(f'<line x1="{ox:.1f}" y1="{py90:.1f}" x2="{ox+hw:.1f}" y2="{py90:.1f}" stroke="#1d2433" stroke-width="1.2" stroke-dasharray="5,4"/>')
        lines.append(f'<line x1="{ox:.1f}" y1="{pad_t+ph}" x2="{ox+hw:.1f}" y2="{pad_t+ph}" stroke="#495057" stroke-width="1.2"/>')
        lines.append(f'<line x1="{ox:.1f}" y1="{pad_t}" x2="{ox:.1f}" y2="{pad_t+ph}" stroke="#495057" stroke-width="1.2"/>')
        gw = hw / 2.0
        bw = 32.0
        for ri, (rlbl, m) in enumerate(regimes):
            cx = ox + gw * (ri + 0.5)
            for si, (mk, col) in enumerate(series):
                val = m[mk]
                bx = cx + (si - 1) * (bw + 5) - bw / 2
                yt = sy(val)
                lines.append(f'<rect x="{bx:.1f}" y="{yt:.1f}" width="{bw:.1f}" height="{pad_t+ph-yt:.1f}" rx="3" fill="{col}"/>')
                vtxt = f"{val*100:.0f}%" if show_90 else f"{val:.2f}"
                lines.append(f'<rect x="{bx+bw/2-13:.1f}" y="{yt-13.5:.1f}" width="26" height="11" rx="2" fill="#ffffff" fill-opacity="0.88"/>')
                lines.append(f'<text x="{bx+bw/2:.1f}" y="{yt-4.5:.1f}" text-anchor="middle" font-size="8.7" font-weight="600" fill="#1e293b">{vtxt}</text>')
            lines.append(f'<text x="{cx:.1f}" y="{h-pad_b+18}" text-anchor="middle" font-size="10" fill="#334155">{rlbl}</text>')

    lx = 215
    for lbl, col in [("Plain confU", "#64748b"), ("Linear FD sensU", "#e76f51"), ("MC MuJoCo confU (fix)", "#0f766e")]:
        lines.append(f'<rect x="{lx}" y="{h-18}" width="13" height="10" rx="2" fill="{col}"/>')
        lines.append(f'<text x="{lx+18}" y="{h-9}" font-size="10.2" fill="#1e293b">{lbl}</text>')
        lx += 18 + len(lbl) * 6.1 + 26
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    print(f"Running GhostSwap 13 — MuJoCo {mujoco.__version__} MC Conformal + Coarse-to-Fine Polish (10 seeds/regime)...")
    seeds = list(range(10))
    free = run_regime("no_contact", 0.35, 0.80, True, seeds)
    contact = run_regime("with_contact", 2.20, 0.80, False, seeds)
    out = {
        "benchmark": f"GhostSwap 13 (MuJoCo {mujoco.__version__} mc_confU + coarse-to-fine LHS polish)",
        "m_particles": M_PARTICLES,
        "n_coarse": N_COARSE,
        "no_contact": free,
        "with_contact": contact,
    }
    res_path = ROOT / "results" / "13_mujoco_mc_conformal_and_global.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _write_svg(ROOT / "results" / "figures" / "15_mujoco_mc_conformal.svg", free, contact)

    print("\n=== GHOSTSWAP 13 SUMMARY (10 seeds, mean +/- 95% CI) ===")
    for lbl, blk in [("Free-space (2 modes)", free), ("With contact (1 mode)", contact)]:
        m, c = blk["mean"], blk["ci95"]
        print(
            f"{lbl:22s} | kept={m['n_kept']:.2f} | R={m['recall']:.2f} P={m['precision']:.2f} Gap={m['max_gap']:.4f} "
            f"| CRPS={m['crps']:.4f} (ora {m['oracle_crps']:.4f}) "
            f"| plain={m['plain_cov']:.1%}(w={m['plain_wid']:.3f},S={m['plain_score']:.3f}) "
            f"| lin={m['lin_cov']:.1%}(w={m['lin_wid']:.3f},S={m['lin_score']:.3f}) "
            f"| mc={m['mc_cov']:.1%}+/-{c['mc_cov']:.1%}(w={m['mc_wid']:.3f},S={m['mc_score']:.3f})"
        )
    print(f"Saved: {res_path}")


if __name__ == "__main__":
    main()
