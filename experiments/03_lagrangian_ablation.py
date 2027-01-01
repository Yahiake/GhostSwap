"""GhostSwap v0.7 — Noise-Floor Stage 1 + Augmented-Lagrangian CF-Dis Experiment.

Tests two crucial scientific questions on a STRICT 4-way leak-free split (3 seeds):
  1. Ambiguous linear Actuator-Plant swap (0.20, 0.88) <-> (0.88, 0.20), swap A -> 0.05:
     Once Stage 1 actually hits the ~0.010 noise floor, does epsilon-constrained Lagrangian
     CF-Dis discover BOTH real physical modes cleanly (high recall, high precision, high
     UNION coverage) instead of reward-hacking like v0.6?
  2. Identifiable nonlinear tanh Actuator-Plant (amp=2.0, same swap):
     Does the epsilon-constraint STOP Lagrangian CF-Dis from hallucinating a fake 2nd mode?
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ghostswap as gs
from ghostswap import modular_wm as mw
from ghostswap.lagrangian import train_lagrangian_modular

ALPHA_A, PLANT_A = 0.20, 0.88
ALPHA_B, PLANT_B = 0.88, 0.20
ALPHA_NEW = 0.05
NOISE_SD = 0.01


def _write_svg_bars(path: Path, title: str, ylabel: str, labels: list[str], values: list[float], colors: list[str], ref_y: float | None = None, ref_lbl: str = "") -> None:
    w, h, pad_l, pad_r, pad_t, pad_b = 700, 340, 62, 24, 44, 62
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    ymax = max(max(values), ref_y or 0.0) * 1.18
    if ymax < 1e-9:
        ymax = 1.0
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
        lines.append(f'<text x="{cx:.1f}" y="{h-pad_b+18}" text-anchor="middle" font-size="10" fill="#343a40">{lbl}</text>')
    if ref_y is not None:
        ry = sy(ref_y)
        lines.append(f'<line x1="{pad_l}" y1="{ry:.1f}" x2="{w-pad_r}" y2="{ry:.1f}" stroke="#212529" stroke-dasharray="5,4" stroke-width="1.3"/>')
        lines.append(f'<text x="{w-pad_r-4}" y="{ry-5:.1f}" text-anchor="end" font-size="10" fill="#212529">{ref_lbl}</text>')
    lines.append(f'<text x="16" y="{pad_t + ph/2:.1f}" text-anchor="middle" font-size="11" fill="#343a40" transform="rotate(-90 16 {pad_t + ph/2:.1f})">{ylabel}</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_svg_trajs(path: Path, title: str, t: np.ndarray, true_modes: np.ndarray, std_preds: np.ndarray, lag_preds: np.ndarray) -> None:
    w, h, pad_l, pad_r, pad_t, pad_b = 780, 390, 62, 24, 44, 60
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    all_y = np.concatenate([true_modes.ravel(), std_preds.ravel(), lag_preds.ravel()])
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
        lines.append(f'<polyline fill="none" stroke="#1d3557" stroke-width="2.6" stroke-dasharray="6,4" points="{poly(row)}"/>')
    for row in std_preds:
        lines.append(f'<polyline fill="none" stroke="#e76f51" stroke-width="1.8" stroke-opacity="0.85" points="{poly(row)}"/>')
    for row in lag_preds:
        lines.append(f'<polyline fill="none" stroke="#2a9d8f" stroke-width="2.2" points="{poly(row)}"/>')
    items = [("#1d3557", "True modes A &amp; B (dashed)", "6,4"), ("#e76f51", "std_tight (noise-floor, λ=0)", None), ("#2a9d8f", "Lagrangian CF-Dis (v0.7)", None)]
    lx = pad_l
    for col, lbl, dash in items:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<line x1="{lx}" y1="{h-16}" x2="{lx+16}" y2="{h-16}" stroke="{col}" stroke-width="3"{d}/>')
        lines.append(f'<text x="{lx+22}" y="{h-12}" font-size="10.5" fill="#212529">{lbl}</text>')
        lx += 22 + len(lbl) * 6.0 + 22
    lines.append(f'<text x="{pad_l + pw/2:.1f}" y="{h-pad_b+26}" text-anchor="middle" font-size="11" fill="#343a40">Time step after swapping Actuator to 0.05</text>')
    lines.append(f'<text x="16" y="{pad_t + ph/2:.1f}" text-anchor="middle" font-size="11" fill="#343a40" transform="rotate(-90 16 {pad_t + ph/2:.1f})">Observed output x(t)</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def _eval_modes(preds: np.ndarray, true_modes: np.ndarray, y_obs_list: list[np.ndarray], rng: np.random.Generator, tol: float = 0.12) -> dict:
    reps = np.repeat(preds, 60, axis=0)
    s_noisy = reps + rng.normal(scale=NOISE_SD, size=reps.shape)
    crps = float(np.mean([gs.crps_from_samples(s_noisy, y) for y in y_obs_list]))
    ccov, cwid = zip(*[gs.interval_coverage(s_noisy, y, level=0.90) for y in y_obs_list])
    ucov, uwid = zip(*[gs.union_interval_coverage(preds, NOISE_SD, y, level=0.90) for y in y_obs_list])
    mr = gs.mode_recall_and_precision(preds, true_modes, tol_rmse=tol)
    return {
        "crps": crps,
        "central_cov90": float(np.mean(ccov)),
        "central_width90": float(np.mean(cwid)),
        "union_cov90": float(np.mean(ucov)),
        "union_width90": float(np.mean(uwid)),
        "recall": mr["recall"],
        "precision": mr["precision"],
        "max_gap": mr["max_true_mode_gap"],
        "pred_to_valid": mr["mean_pred_to_valid_dist"],
    }


def run_linear_seed(seed: int, dev: torch.device) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    u_tr = rng.normal(size=(24, 70))
    x_tr_obs = np.stack([mw.simulate_actuator_plant_np(ALPHA_A, PLANT_A, u)[0] for u in u_tr]) + rng.normal(scale=NOISE_SD, size=(24, 71))
    u_val = rng.normal(size=(12, 70))
    x_val_obs = np.stack([mw.simulate_actuator_plant_np(ALPHA_A, PLANT_A, u)[0] for u in u_val]) + rng.normal(scale=NOISE_SD, size=(12, 71))
    u_pre = rng.normal(size=200)
    u_post = rng.normal(size=60)
    xa, _ = mw.simulate_actuator_plant_np(ALPHA_A, PLANT_A, u_pre)
    xb, _ = mw.simulate_actuator_plant_np(ALPHA_B, PLANT_B, u_pre)
    ya, _ = mw.simulate_actuator_plant_np(ALPHA_NEW, PLANT_A, u_post, x0=xa[-1])
    yb, _ = mw.simulate_actuator_plant_np(ALPHA_NEW, PLANT_B, u_post, x0=xb[-1])
    true_modes = np.stack([ya, yb])
    y_obs_list = [ya + rng.normal(scale=NOISE_SD, size=ya.shape), yb + rng.normal(scale=NOISE_SD, size=yb.shape)]

    configs = [
        ("std_tight", "tight", False),
        ("std_wide", "wide", False),
        ("lag_cfdis_tight", "tight", True),
    ]
    models, vis = {}, {}
    for name, init_mode, use_lag in configs:
        hyps, info = train_lagrangian_modular(
            u_tr, x_tr_obs, alpha_new=ALPHA_NEW, n_hypotheses=2,
            init_mode=init_mode, use_lagrangian_dis=use_lag,
            slack_factor=1.40, dis_beta=0.002, dis_margin=0.65,
            epochs_stage1=350, epochs_stage2=200, seed=seed, device=dev,
        )
        kept, val_rmses, mask = mw.filter_consistent_hypotheses(hyps, u_val, x_val_obs, abs_rmse_cap=0.025, rel_factor=1.5)
        preds = mw.predict_modular_post_swap(kept, ALPHA_NEW, u_pre, u_post, carry_state=True)
        ev = _eval_modes(preds, true_modes, y_obs_list, rng, tol=0.12)
        ev["pre_val_rmse_max_all"] = float(max(val_rmses))
        ev["pre_val_rmse_max_kept"] = float(max(r for r, ok in zip(val_rmses, mask) if ok))
        ev["n_kept"] = len(kept)
        ev["final_swap_rms"] = info["final_swap_rms"]
        ev["final_dual_mu_max"] = float(max(info["final_dual_mu"]))
        models[name] = ev
        if name in ("std_tight", "lag_cfdis_tight"):
            vis[name] = preds

    oracle = _eval_modes(true_modes, true_modes, y_obs_list, rng, tol=0.12)
    return {"seed": seed, "true_sep": float(np.sqrt(np.mean((ya - yb) ** 2))), "models": models, "oracle": oracle}, {
        "t": np.arange(len(u_post) + 1), "true_modes": true_modes, "std_tight": vis["std_tight"], "lag": vis["lag_cfdis_tight"]
    }


def run_nonlinear_identifiable(seed: int, dev: torch.device) -> dict:
    """Identifiable control (tanh, amp=2.0): Lagrangian MUST NOT hallucinate a fake 2nd mode!"""
    rng = np.random.default_rng(seed + 100)
    u_tr = rng.normal(scale=2.0, size=(24, 70))
    x_tr_obs = np.stack([mw.simulate_actuator_plant_np(ALPHA_A, PLANT_A, u, nonlinear=True)[0] for u in u_tr]) + rng.normal(scale=NOISE_SD, size=(24, 71))
    u_val = rng.normal(scale=2.0, size=(12, 70))
    x_val_obs = np.stack([mw.simulate_actuator_plant_np(ALPHA_A, PLANT_A, u, nonlinear=True)[0] for u in u_val]) + rng.normal(scale=NOISE_SD, size=(12, 71))
    u_pre = rng.normal(scale=2.0, size=200)
    u_post = rng.normal(scale=2.0, size=60)
    xa, _ = mw.simulate_actuator_plant_np(ALPHA_A, PLANT_A, u_pre, nonlinear=True)
    ya, _ = mw.simulate_actuator_plant_np(ALPHA_NEW, PLANT_A, u_post, nonlinear=True, x0=xa[-1])
    true_single = ya[None, :]
    y_obs = [ya + rng.normal(scale=NOISE_SD, size=ya.shape)]

    res = {}
    for name, use_lag in [("std_tight", False), ("lag_cfdis_tight", True)]:
        hyps, info = train_lagrangian_modular(
            u_tr, x_tr_obs, alpha_new=ALPHA_NEW, n_hypotheses=2,
            init_mode="tight", use_lagrangian_dis=use_lag,
            slack_factor=1.40, dis_beta=0.002, dis_margin=0.65,
            epochs_stage1=350, epochs_stage2=200, nonlinear_new_actuator=True,
            seed=seed, device=dev,
        )
        kept, val_rmses, mask = mw.filter_consistent_hypotheses(hyps, u_val, x_val_obs, abs_rmse_cap=0.025, rel_factor=1.5)
        preds = mw.predict_modular_post_swap(kept, ALPHA_NEW, u_pre, u_post, carry_state=True, nonlinear_new_actuator=True)
        ev = _eval_modes(preds, true_single, y_obs, rng, tol=0.12)
        ev["pre_val_rmse_max_all"] = float(max(val_rmses))
        ev["n_kept"] = len(kept)
        ev["final_dual_mu_max"] = float(max(info["final_dual_mu"]))
        res[name] = ev
    return res


def main():
    dev = mw.get_default_device()
    seeds = [0, 1, 2]
    print(f"Running GhostSwap v0.7 (noise-floor Stage 1 + augmented-Lagrangian CF-Dis, {len(seeds)} seeds)...")
    lin_runs, vis0 = [], None
    for s in seeds:
        r, v = run_linear_seed(s, dev)
        lin_runs.append(r)
        if s == 0:
            vis0 = v
        st, sw, lg = r["models"]["std_tight"], r["models"]["std_wide"], r["models"]["lag_cfdis_tight"]
        print(
            f"  lin seed {s} | std_tight pre={st['pre_val_rmse_max_all']:.4f} R={st['recall']:.2f} U={st['union_cov90']:.1%} "
            f"| std_wide pre={sw['pre_val_rmse_max_all']:.4f} R={sw['recall']:.2f} U={sw['union_cov90']:.1%} "
            f"| lag_cfdis pre={lg['pre_val_rmse_max_all']:.4f} R={lg['recall']:.2f} P={lg['precision']:.2f} U={lg['union_cov90']:.1%} mu={lg['final_dual_mu_max']:.0f}"
        )

    nl_runs = []
    for s in seeds[:2]:
        nr = run_nonlinear_identifiable(s, dev)
        nl_runs.append(nr)
        print(
            f"  nl  seed {s} | std_tight pre={nr['std_tight']['pre_val_rmse_max_all']:.4f} P={nr['std_tight']['precision']:.2f} U={nr['std_tight']['union_cov90']:.1%} "
            f"| lag_cfdis pre={nr['lag_cfdis_tight']['pre_val_rmse_max_all']:.4f} P={nr['lag_cfdis_tight']['precision']:.2f} U={nr['lag_cfdis_tight']['union_cov90']:.1%} mu={nr['lag_cfdis_tight']['final_dual_mu_max']:.0f}"
        )

    names = ["std_tight", "std_wide", "lag_cfdis_tight"]
    agg_lin = {
        n: {
            k: float(np.mean([r["models"][n][k] for r in lin_runs]))
            for k in ["n_kept", "pre_val_rmse_max_all", "crps", "central_cov90", "central_width90", "union_cov90", "union_width90", "recall", "precision", "max_gap", "final_dual_mu_max"]
        }
        for n in names
    }
    agg_oracle = {
        k: float(np.mean([r["oracle"][k] for r in lin_runs]))
        for k in ["crps", "central_cov90", "central_width90", "union_cov90", "union_width90"]
    }
    agg_nl = {
        n: {
            k: float(np.mean([r[n][k] for r in nl_runs]))
            for k in ["n_kept", "pre_val_rmse_max_all", "crps", "union_cov90", "union_width90", "recall", "precision", "max_gap"]
        }
        for n in ["std_tight", "lag_cfdis_tight"]
    }

    out = {
        "benchmark": "GhostSwap v0.7 (noise-floor Stage 1 + augmented-Lagrangian CF-Dis)",
        "n_seeds_linear": len(lin_runs),
        "n_seeds_nonlinear": len(nl_runs),
        "linear_mean": agg_lin,
        "oracle_mean": agg_oracle,
        "nonlinear_identifiable_mean": agg_nl,
        "linear_runs": lin_runs,
        "nonlinear_runs": nl_runs,
    }
    res_path = ROOT / "results" / "03_lagrangian_ablation.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    fig_dir = ROOT / "results" / "figures"
    _write_svg_trajs(
        fig_dir / "v07_01_lagrangian_trajs.svg",
        "GhostSwap v0.7: Noise-Floor Stage 1 + Augmented-Lagrangian CF-Dis",
        vis0["t"], vis0["true_modes"], vis0["std_tight"], vis0["lag"],
    )
    _write_svg_bars(
        fig_dir / "v07_02_union_cov_and_recall.svg",
        "v0.7 Ambiguous Linear Swap: Union 90% Coverage &amp; Recall (3 seeds)",
        "Score (higher is better)",
        ["std_tight U", "std_wide U", "lag_cf U", "Oracle U", "std_tight R", "std_wide R", "lag_cf R"],
        [agg_lin["std_tight"]["union_cov90"], agg_lin["std_wide"]["union_cov90"], agg_lin["lag_cfdis_tight"]["union_cov90"], agg_oracle["union_cov90"],
         agg_lin["std_tight"]["recall"], agg_lin["std_wide"]["recall"], agg_lin["lag_cfdis_tight"]["recall"]],
        ["#e76f51", "#f4a261", "#2a9d8f", "#264653", "#e76f51", "#f4a261", "#2a9d8f"],
        ref_y=0.90, ref_lbl="Target 0.90",
    )

    print("\n=== GHOSTSWAP v0.7 SUMMARY (linear, 3 seeds) ===")
    print("model           | preRMSE | CRPS   | centCov(w)   | unionCov(w)  | Rec  | Prec | Gap")
    for n in names:
        m = agg_lin[n]
        print(f"{n:15s} | {m['pre_val_rmse_max_all']:.4f}  | {m['crps']:.4f} | {m['central_cov90']:.1%}({m['central_width90']:.2f}) | {m['union_cov90']:.1%}({m['union_width90']:.2f}) | {m['recall']:.2f} | {m['precision']:.2f} | {m['max_gap']:.3f}")
    print(f"{'oracle (2-mode)':15s} | 0.0100  | {agg_oracle['crps']:.4f} | {agg_oracle['central_cov90']:.1%}({agg_oracle['central_width90']:.2f}) | {agg_oracle['union_cov90']:.1%}({agg_oracle['union_width90']:.2f}) | 1.00 | 1.00 | 0.000")
    print("\n=== IDENTIFIABLE NONLINEAR CONTROL (amp=2.0, 2 seeds — must NOT hallucinate!) ===")
    for n in ["std_tight", "lag_cfdis_tight"]:
        m = agg_nl[n]
        print(f"{n:15s} | preRMSE={m['pre_val_rmse_max_all']:.4f} | unionCov={m['union_cov90']:.1%}({m['union_width90']:.2f}) | Rec={m['recall']:.2f} | Prec={m['precision']:.2f} | Gap={m['max_gap']:.3f}")
    print(f"\nSaved: {res_path}")


if __name__ == "__main__":
    main()
