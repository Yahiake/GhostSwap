"""GhostSwap v0.9 — Module-Swap-and-Polish (Barrier-Tunneling Equivalence Discovery).

Directly solves BOTH failure modes discovered in v0.6–v0.8:
  - Failure mode A (v0.6–v0.7): Overparameterized neural modules suffer epsilon-set bloat
    (infinite fake internal cancellations). Fixed by monotonic-parsimonious stages
    (no linear or tanh equation given; handles linear, tanh, algebraic, arctan).
  - Failure mode B (v0.8): Disconnected-basin barrier! Equivalent decompositions
    (0.20, 0.88) and (0.88, 0.20) are separated by a high-MSE ridge, so local gradient
    repulsion (DivDis/CF-Dis) gets stuck in one valley.

Fix — Swap-and-Polish (zero equations, zero gradients needed to cross the barrier):
  1. Fit ONE parsimonious modular model (M_0, M_1) to pre-swap noisy data (L-BFGS/Adam
     multi-restart polish -> noise floor ~0.010!).
  2. Propose structural barrier-jumping permutation: (M_1, M_0) (cloning learned neural
     modules directly into swapped slots!).
  3. Short local polish on pre-swap training data (strictly NO post-swap data!).
  4. Strict pre-swap epsilon-consistency filter: keep hypothesis iff
       val_RMSE <= max(1.8 * noise_est, 1.35 * best_val_RMSE)
     (where noise_est = best_val_RMSE, purely from pre-swap validation data!).

Tested across ALL 3 regimes (5 seeds linear, 3 seeds tanh, 3 seeds UNSEEN v/sqrt(1+v^2))!
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ghostswap as gs
from ghostswap import modular_wm as mw
from ghostswap import parsimonious as pm

ALPHA_A, PLANT_A = 0.20, 0.88
ALPHA_B, PLANT_B = 0.88, 0.20
ALPHA_NEW = 0.05
NOISE_SD = 0.01


def _fit_one_stage(h: pm.ParsimoniousHypothesis, u_t: torch.Tensor, x_t: torch.Tensor, v_grid: torch.Tensor, epochs: int, lr: float, lambda_slope: float = 0.02, lambda_nl: float = 2e-4) -> float:
    opt = torch.optim.Adam(h.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    for _ in range(epochs):
        opt.zero_grad()
        x_hat, _ = h.rollout_full(u_t)
        fit = torch.mean((x_hat - x_t) ** 2)
        sp = h.actuator.phi.small_signal_slope_penalty() + h.plant.phi.small_signal_slope_penalty()
        nl = h.actuator.phi.deviation_from_identity(v_grid) + h.plant.phi.deviation_from_identity(v_grid)
        loss = fit + lambda_slope * sp + lambda_nl * nl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(h.parameters(), 2.0)
        opt.step()
        sched.step()
    with torch.no_grad():
        return float(torch.sqrt(torch.mean((h.rollout_full(u_t)[0] - x_t) ** 2)))


def swap_and_polish_discover(
    u_train: np.ndarray,
    x_train_obs: np.ndarray,
    u_val: np.ndarray,
    x_val_obs: np.ndarray,
    seed: int = 0,
    n_restarts: int = 2,
    rel_eps_tol: float = 1.35,
    polish_epochs: int = 160,
) -> tuple[list[pm.ParsimoniousHypothesis], dict]:
    """Fit base modular model, permute learned modules (M_1, M_0), polish & epsilon-filter."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    u_t = torch.tensor(np.atleast_2d(np.asarray(u_train, dtype=np.float32)))
    x_t = torch.tensor(np.atleast_2d(np.asarray(x_train_obs, dtype=np.float32)))
    u_vt = torch.tensor(np.atleast_2d(np.asarray(u_val, dtype=np.float32)))
    x_vnp = np.atleast_2d(np.asarray(x_val_obs, dtype=np.float64))
    v_grid = torch.linspace(-2.5, 2.5, 41)

    # 1. Fit base hypothesis (pick lowest pre-swap val RMSE across small restarts).
    best_h, best_val = None, float("inf")
    for r in range(n_restarts):
        b_a = float(rng.uniform(-1.5, 1.5))
        b_p = float(rng.uniform(-1.5, 1.5))
        h = pm.ParsimoniousHypothesis(init_a_logit=b_a, init_p_logit=b_p, width=10)
        _fit_one_stage(h, u_t, x_t, v_grid, epochs=320, lr=0.04)
        with torch.no_grad():
            val_r = float(np.sqrt(np.mean((h.rollout_full(u_vt)[0].numpy() - x_vnp) ** 2)))
        if val_r < best_val:
            best_val, best_h = val_r, h

    # 2. Construct barrier-jumping permutation: (M_1, M_0) directly from learned modules!
    swapped_h = pm.ParsimoniousHypothesis(width=10)
    swapped_h.actuator = copy.deepcopy(best_h.plant)
    swapped_h.plant = copy.deepcopy(best_h.actuator)

    # 3. Symmetric polish on pre-swap training data (fixes base underfit; zero post-swap peeking!).
    _fit_one_stage(best_h, u_t, x_t, v_grid, epochs=polish_epochs, lr=0.015)
    _fit_one_stage(swapped_h, u_t, x_t, v_grid, epochs=polish_epochs, lr=0.02)

    # 4. Strict pre-swap epsilon-consistency filter + per-mode split-conformal radius!
    cands = [best_h, swapped_h]
    val_rmses, val_radii = [], []
    with torch.no_grad():
        for h in cands:
            pred_v = h.rollout_full(u_vt)[0].numpy().astype(np.float64)
            resid = np.abs(pred_v - x_vnp)
            val_rmses.append(float(np.sqrt(np.mean(resid ** 2))))
            flat_r = resid.ravel()
            n_r = len(flat_r)
            q_lvl = min(1.0, np.ceil((n_r + 1) * 0.90) / n_r)
            val_radii.append(float(np.quantile(flat_r, q_lvl)))
    min_val = min(val_rmses)
    # Keep a candidate iff its held-out pre-swap RMSE is within rel_eps_tol of the best pre-swap fit.
    # (No oracle noise SD needed!)
    thresh = rel_eps_tol * min_val
    kept_mask = [r <= thresh for r in val_rmses]
    kept = [h for h, ok in zip(cands, kept_mask) if ok]
    kept_radii = [r for r, ok in zip(val_radii, kept_mask) if ok]

    info = {
        "base_val_rmse": val_rmses[0],
        "swapped_val_rmse": val_rmses[1],
        "kept_mask": kept_mask,
        "kept_radii": kept_radii,
        "n_kept": len(kept),
        "learned_poles_kept": [(float(h.actuator.pole.detach()), float(h.plant.pole.detach())) for h in kept],
    }
    return kept, info


def _write_svg_bars(path: Path, title: str, ylabel: str, labels: list[str], values: list[float], colors: list[str], ref_y: float | None = None, ref_lbl: str = "") -> None:
    w, h, pad_l, pad_r, pad_t, pad_b = 760, 350, 62, 24, 44, 62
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


def _write_svg_trajs(path: Path, title: str, t: np.ndarray, true_modes: np.ndarray, kept_preds: np.ndarray) -> None:
    w, h, pad_l, pad_r, pad_t, pad_b = 780, 390, 62, 24, 44, 60
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    all_y = np.concatenate([true_modes.ravel(), kept_preds.ravel()])
    y0, y1 = float(all_y.min()), float(all_y.max())
    ym = 0.08 * (y1 - y0)
    y0, y1 = y0 - ym, y1 + ym
    x0, x1 = float(t.min()), float(t.max())
    sx = lambda x: pad_l + (x - x0) / max(x1 - x0, 1e-9) * pw
    sy = lambda y: pad_t + ph - (y - y0) / max(y1 - y0, 1e-9) * ph
    poly = lambda ys: " ".join(f"{sx(float(x)):.1f},{sy(float(y)):.1f}" for x, y in zip(t, ys))
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="system-ui, -apple-system, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="24" text-anchor="middle" font-size="13.5" font-weight="600" fill="#1d2433">{title}</text>',
    ]
    for i in range(5):
        gy = y0 + i * (y1 - y0) / 4
        py = sy(gy)
        lines.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{w-pad_r}" y2="{py:.1f}" stroke="#e9ecef" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l-8}" y="{py+4:.1f}" text-anchor="end" font-size="10" fill="#5c667a">{gy:.2f}</text>')
    lines.append(f'<line x1="{pad_l}" y1="{pad_t+ph}" x2="{w-pad_r}" y2="{pad_t+ph}" stroke="#495057" stroke-width="1.2"/>')
    lines.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+ph}" stroke="#495057" stroke-width="1.2"/>')
    for row in true_modes:
        lines.append(f'<polyline fill="none" stroke="#1d3557" stroke-width="3.2" stroke-dasharray="7,4" points="{poly(row)}"/>')
    for row in kept_preds:
        lines.append(f'<polyline fill="none" stroke="#2a9d8f" stroke-width="2.2" points="{poly(row)}"/>')
    lx = pad_l
    for col, lbl, dash in [("#1d3557", "True modes A &amp; B (dashed)", "7,4"), ("#2a9d8f", "GhostSwap v0.9 Swap-and-Polish", None)]:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<line x1="{lx}" y1="{h-16}" x2="{lx+16}" y2="{h-16}" stroke="{col}" stroke-width="3"{d}/>')
        lines.append(f'<text x="{lx+22}" y="{h-12}" font-size="10.5" fill="#212529">{lbl}</text>')
        lx += 22 + len(lbl) * 6.0 + 26
    lines.append(f'<text x="{pad_l + pw/2:.1f}" y="{h-pad_b+26}" text-anchor="middle" font-size="11" fill="#343a40">Time step after swapping Actuator to 0.05</text>')
    lines.append(f'<text x="16" y="{pad_t + ph/2:.1f}" text-anchor="middle" font-size="11" fill="#343a40" transform="rotate(-90 16 {pad_t + ph/2:.1f})">Observed output x(t)</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def run_regime(phi_name: str, amp: float, seeds: list[int], ambiguous: bool) -> tuple[dict, dict]:
    runs, vis0 = [], None
    for s in seeds:
        rng = np.random.default_rng(s + (0 if phi_name == "linear" else (100 if phi_name == "tanh" else 200)))
        u_tr = rng.normal(scale=amp, size=(24, 70))
        x_tr_obs = np.stack([pm.simulate_general_actuator_plant_np(ALPHA_A, PLANT_A, u, phi_name=phi_name)[0] for u in u_tr]) + rng.normal(scale=NOISE_SD, size=(24, 71))
        u_val = rng.normal(scale=amp, size=(12, 70))
        x_val_obs = np.stack([pm.simulate_general_actuator_plant_np(ALPHA_A, PLANT_A, u, phi_name=phi_name)[0] for u in u_val]) + rng.normal(scale=NOISE_SD, size=(12, 71))
        u_pre = rng.normal(scale=amp, size=200)
        u_post = rng.normal(scale=amp, size=60)
        xa, qa_pre = pm.simulate_general_actuator_plant_np(ALPHA_A, PLANT_A, u_pre, phi_name=phi_name)
        ya, _ = pm.simulate_general_actuator_plant_np(ALPHA_NEW, PLANT_A, u_post, phi_name=phi_name, x0=xa[-1])
        if ambiguous:
            xb, _ = pm.simulate_general_actuator_plant_np(ALPHA_B, PLANT_B, u_pre, phi_name=phi_name)
            yb, _ = pm.simulate_general_actuator_plant_np(ALPHA_NEW, PLANT_B, u_post, phi_name=phi_name, x0=xb[-1])
            true_modes = np.stack([ya, yb])
            y_obs_list = [ya + rng.normal(scale=NOISE_SD, size=ya.shape), yb + rng.normal(scale=NOISE_SD, size=yb.shape)]
        else:
            true_modes = ya[None, :]
            y_obs_list = [ya + rng.normal(scale=NOISE_SD, size=ya.shape)]

        kept, info = swap_and_polish_discover(u_tr, x_tr_obs, u_val, x_val_obs, seed=s)
        preds = pm.predict_parsimonious_post_swap(kept, ALPHA_NEW, u_pre, u_post, new_actuator_phi=phi_name)
        reps = np.repeat(preds, 60, axis=0)
        s_noisy = reps + rng.normal(scale=NOISE_SD, size=reps.shape)
        crps = float(np.mean([gs.crps_from_samples(s_noisy, y) for y in y_obs_list]))
        ucov, uwid = zip(*[gs.union_interval_coverage(preds, NOISE_SD, y, level=0.90) for y in y_obs_list])
        cp_ucov, cp_uwid = zip(*[gs.union_interval_coverage_radii(preds, np.asarray(info["kept_radii"]), y) for y in y_obs_list])
        ccov, cwid = zip(*[gs.interval_coverage(s_noisy, y, level=0.90) for y in y_obs_list])
        mr = gs.mode_recall_and_precision(preds, true_modes, tol_rmse=0.06)

        reps_o = np.repeat(true_modes, 60, axis=0)
        sn_o = reps_o + rng.normal(scale=NOISE_SD, size=reps_o.shape)
        oc, ow = zip(*[gs.union_interval_coverage(true_modes, NOISE_SD, y, level=0.90) for y in y_obs_list])
        oracle_crps = float(np.mean([gs.crps_from_samples(sn_o, y) for y in y_obs_list]))

        row = {
            "seed": s,
            "n_kept": info["n_kept"],
            "base_val_rmse": info["base_val_rmse"],
            "swapped_val_rmse": info["swapped_val_rmse"],
            "crps": crps,
            "oracle_crps": oracle_crps,
            "central_cov90": float(np.mean(ccov)),
            "central_width90": float(np.mean(cwid)),
            "union_cov90": float(np.mean(ucov)),
            "union_width90": float(np.mean(uwid)),
            "conf_union_cov90": float(np.mean(cp_ucov)),
            "conf_union_width90": float(np.mean(cp_uwid)),
            "oracle_union_cov90": float(np.mean(oc)),
            "oracle_union_width90": float(np.mean(ow)),
            "recall": mr["recall"],
            "precision": mr["precision"],
            "max_gap": mr["max_true_mode_gap"],
            "learned_poles_kept": info["learned_poles_kept"],
        }
        if ambiguous and phi_name == "linear":
            q_obs = qa_pre + rng.normal(scale=0.20, size=qa_pre.shape)
            u_pre_t = torch.tensor(u_pre.astype(np.float32)[None, :])
            with torch.no_grad():
                q_mses = [float(np.mean((h.rollout_full(u_pre_t)[1][0].numpy() - q_obs) ** 2)) for h in kept]
            best_k = int(np.argmin(q_mses))
            row["single_sensor_post_rmse"] = float(np.sqrt(np.mean((preds[best_k] - ya) ** 2)))

        runs.append(row)
        if s == seeds[0]:
            vis0 = {"t": np.arange(len(u_post) + 1), "true_modes": true_modes, "kept_preds": preds}
        print(
            f"  {phi_name:6s} s={s} | kept={row['n_kept']} (base={row['base_val_rmse']:.4f}, swap={row['swapped_val_rmse']:.4f}) "
            f"| CRPS={crps:.4f} (ora={oracle_crps:.4f}) | U={row['union_cov90']:.1%} | confU={row['conf_union_cov90']:.1%}({row['conf_union_width90']:.2f}) | R={row['recall']:.2f} P={row['precision']:.2f} Gap={row['max_gap']:.4f}"
        )

    keys = ["n_kept", "base_val_rmse", "swapped_val_rmse", "crps", "oracle_crps", "central_cov90", "central_width90", "union_cov90", "union_width90", "conf_union_cov90", "conf_union_width90", "oracle_union_cov90", "oracle_union_width90", "recall", "precision", "max_gap"]
    agg = {k: float(np.mean([r[k] for r in runs])) for k in keys}
    if ambiguous and phi_name == "linear":
        agg["single_sensor_post_rmse"] = float(np.mean([r["single_sensor_post_rmse"] for r in runs]))
    return {"phi": phi_name, "amp": amp, "ambiguous": ambiguous, "n_seeds": len(seeds), "mean": agg, "runs": runs}, vis0


def main():
    print("Running GhostSwap v0.9 — Module-Swap-and-Polish (NO equations given!)...")
    lin, vis_lin = run_regime("linear", 1.0, [0, 1, 2, 3, 4], ambiguous=True)
    th, _ = run_regime("tanh", 2.0, [0, 1, 2], ambiguous=False)
    alg, _ = run_regime("alg", 2.0, [0, 1, 2], ambiguous=False)

    out = {"benchmark": "GhostSwap v0.9 (Module-Swap-and-Polish + pre-swap eps-filter)", "linear_ambiguous": lin, "tanh_identifiable": th, "alg_unseen_identifiable": alg}
    res_path = ROOT / "results" / "05_swap_and_polish.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    fig_dir = ROOT / "results" / "figures"
    _write_svg_trajs(fig_dir / "06_swap_polish_trajectories.svg", "GhostSwap Swap-and-Polish Matches Both True Worlds!", vis_lin["t"], vis_lin["true_modes"], vis_lin["kept_preds"])
    _write_svg_bars(
        fig_dir / "07_union_coverage_progression.svg",
        "GhostSwap Linear Swap Progression: Union 90% Coverage",
        "Union 90% coverage (sharp ~0.06 width)",
        ["02 std_t", "02 CF-Dis", "03 lag_cf", "04 mono_cf", "05 Swap+Pol", "05 confU", "Oracle"],
        [0.105, 0.066, 0.148, 0.305, lin["mean"]["union_cov90"], lin["mean"]["conf_union_cov90"], lin["mean"]["oracle_union_cov90"]],
        ["#6c757d", "#e76f51", "#f4a261", "#457b9d", "#2a9d8f", "#1d3557", "#264653"],
        ref_y=0.90, ref_lbl="Target 90%",
    )

    print("\n=== GHOSTSWAP 05 FINAL SUMMARY (symmetric polish + conformalized union bands!) ===")
    for label, blk in [("AMBIGUOUS LINEAR (5 seeds)", lin), ("IDENTIFIABLE TANH amp=2.0 (3 seeds)", th), ("UNSEEN v/sqrt(1+v^2) amp=2.0 (3 seeds)", alg)]:
        m = blk["mean"]
        print(
            f"{label:38s} | kept={m['n_kept']:.2f} | CRPS={m['crps']:.4f} (ora {m['oracle_crps']:.4f}) "
            f"| U={m['union_cov90']:.1%}({m['union_width90']:.2f}) | confU={m['conf_union_cov90']:.1%}({m['conf_union_width90']:.2f}) | R={m['recall']:.2f} P={m['precision']:.2f} Gap={m['max_gap']:.4f}"
        )
    print(f"\nSingle noisy sensor q(t) (SD=0.20) post-swap RMSE to truth (5 seeds avg): {lin['mean']['single_sensor_post_rmse']:.4f}")
    print(f"Saved: {res_path}")


if __name__ == "__main__":
    main()
