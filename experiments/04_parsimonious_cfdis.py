"""GhostSwap v0.8 — The Hypothesis Test That Actually Matters.

Tests whether minimal, equation-free physical priors (monotonic 1D input map + phi'(0)=1
small-signal interface contract + Occam parsimony toward identity) shrink the neural
epsilon-optimal set F^eps back to the TRUE physical equivalence class — so Lagrangian
CF-Dis FINALLY succeeds where v0.6 and v0.7 failed!

Tested across 3 regimes (strict 4-way leak-free split, ZERO equations given to learners):
  1. Ambiguous LINEAR swap: (0.20, 0.88) <-> (0.88, 0.20), swap A -> 0.05  (5 seeds!)
     -> Should discover BOTH World A and World B (Recall=1.0, Prec=1.0, Union Cov~90%)!
  2. Identifiable NONLINEAR tanh swap (amp=2.0, 3 seeds):
     -> Must NOT hallucinate a fake 2nd mode (both hypotheses lock onto World A)!
  3. Identifiable UNSEEN algebraic saturation v/sqrt(1+v^2) (amp=2.0, 3 seeds):
     -> Proves the architecture did NOT cheat by hardcoding tanh!
  4. Active Single-Probe Value of Information (VOI):
     -> Once the 2 competing explanations are discovered, quantifies how much a
        single internal sensor on q(t) collapses post-swap uncertainty!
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
from ghostswap import parsimonious as pm

ALPHA_A, PLANT_A = 0.20, 0.88
ALPHA_B, PLANT_B = 0.88, 0.20
ALPHA_NEW = 0.05
NOISE_SD = 0.01


def _write_svg_trajs(path: Path, title: str, t: np.ndarray, true_modes: np.ndarray, std_preds: np.ndarray, cf_preds: np.ndarray) -> None:
    w, h, pad_l, pad_r, pad_t, pad_b = 780, 390, 62, 24, 44, 60
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    all_y = np.concatenate([true_modes.ravel(), std_preds.ravel(), cf_preds.ravel()])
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
        lines.append(f'<polyline fill="none" stroke="#1d3557" stroke-width="3.0" stroke-dasharray="7,4" points="{poly(row)}"/>')
    for row in std_preds:
        lines.append(f'<polyline fill="none" stroke="#e76f51" stroke-width="1.8" stroke-opacity="0.85" points="{poly(row)}"/>')
    for row in cf_preds:
        lines.append(f'<polyline fill="none" stroke="#2a9d8f" stroke-width="2.2" points="{poly(row)}"/>')
    items = [("#1d3557", "True modes A &amp; B (dashed)", "7,4"), ("#e76f51", "Parsimonious std_tight (λ=0)", None), ("#2a9d8f", "Parsimonious + Lag CF-Dis (v0.8)", None)]
    lx = pad_l
    for col, lbl, dash in items:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<line x1="{lx}" y1="{h-16}" x2="{lx+16}" y2="{h-16}" stroke="{col}" stroke-width="3"{d}/>')
        lines.append(f'<text x="{lx+22}" y="{h-12}" font-size="10.2" fill="#212529">{lbl}</text>')
        lx += 22 + len(lbl) * 5.8 + 16
    lines.append(f'<text x="{pad_l + pw/2:.1f}" y="{h-pad_b+26}" text-anchor="middle" font-size="11" fill="#343a40">Time step after swapping Actuator to 0.05</text>')
    lines.append(f'<text x="16" y="{pad_t + ph/2:.1f}" text-anchor="middle" font-size="11" fill="#343a40" transform="rotate(-90 16 {pad_t + ph/2:.1f})">Observed output x(t)</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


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


def eval_regime(phi_name: str, amp: float, seeds: list[int], ambiguous: bool, dev: torch.device) -> tuple[dict, dict | None]:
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

        cfgs = [("std_tight", "tight", False), ("std_wide", "wide", False), ("mono_lag_cfdis", "tight", True)]
        models, vis_m = {}, {}
        for name, init_mode, use_lag in cfgs:
            hyps, info = pm.train_parsimonious_ensemble(
                u_tr, x_tr_obs, alpha_new=ALPHA_NEW, n_hypotheses=2,
                init_mode=init_mode, use_lagrangian_dis=use_lag,
                epochs_stage1=300, epochs_stage2=200, new_actuator_phi=phi_name,
                seed=s, device=dev,
            )
            kept, rmses, mask = mw.filter_consistent_hypotheses(hyps, u_val, x_val_obs, abs_rmse_cap=0.025, rel_factor=1.5)
            preds = pm.predict_parsimonious_post_swap(kept, ALPHA_NEW, u_pre, u_post, new_actuator_phi=phi_name)
            reps = np.repeat(preds, 60, axis=0)
            s_noisy = reps + rng.normal(scale=NOISE_SD, size=reps.shape)
            crps = float(np.mean([gs.crps_from_samples(s_noisy, y) for y in y_obs_list]))
            ucov, uwid = zip(*[gs.union_interval_coverage(preds, NOISE_SD, y, level=0.90) for y in y_obs_list])
            ccov, cwid = zip(*[gs.interval_coverage(s_noisy, y, level=0.90) for y in y_obs_list])
            mr = gs.mode_recall_and_precision(preds, true_modes, tol_rmse=0.10)
            models[name] = {
                "n_kept": len(kept),
                "pre_val_rmse_max": float(max(rmses)),
                "crps": crps,
                "central_cov90": float(np.mean(ccov)),
                "central_width90": float(np.mean(cwid)),
                "union_cov90": float(np.mean(ucov)),
                "union_width90": float(np.mean(uwid)),
                "recall": mr["recall"],
                "precision": mr["precision"],
                "max_gap": mr["max_true_mode_gap"],
                "learned_poles": info["learned_poles"],
            }
            if name in ("std_tight", "mono_lag_cfdis"):
                vis_m[name] = preds

            # Active single-sensor VOI check on seed 0 of linear mono_lag_cfdis:
            # Measure noisy internal actuator state q(t) on 1 short pre-swap trace (sensor SD=0.20)
            # and score which discovered neural hypothesis matches q_obs!
            if ambiguous and phi_name == "linear" and s == 0 and name == "mono_lag_cfdis":
                q_obs_noisy = qa_pre + rng.normal(scale=0.20, size=qa_pre.shape)
                u_pre_t = torch.tensor(u_pre.astype(np.float32)[None, :], device=dev)
                with torch.no_grad():
                    q_mses = [float(np.mean((h.rollout_full(u_pre_t)[1][0].cpu().numpy() - q_obs_noisy) ** 2)) for h in kept]
                best_k = int(np.argmin(q_mses))
                disambig_err = float(np.sqrt(np.mean((preds[best_k] - ya) ** 2)))
                models[name]["single_sensor_selected_rmse_to_truth"] = disambig_err

        # Oracle reference
        reps_o = np.repeat(true_modes, 60, axis=0)
        sn_o = reps_o + rng.normal(scale=NOISE_SD, size=reps_o.shape)
        oc, ow = zip(*[gs.union_interval_coverage(true_modes, NOISE_SD, y, level=0.90) for y in y_obs_list])
        oracle = {
            "crps": float(np.mean([gs.crps_from_samples(sn_o, y) for y in y_obs_list])),
            "union_cov90": float(np.mean(oc)),
            "union_width90": float(np.mean(ow)),
        }
        runs.append({"seed": s, "models": models, "oracle": oracle})
        if s == seeds[0]:
            vis0 = {"t": np.arange(len(u_post) + 1), "true_modes": true_modes, "std_tight": vis_m["std_tight"], "cf": vis_m["mono_lag_cfdis"]}

    keys = ["n_kept", "pre_val_rmse_max", "crps", "central_cov90", "central_width90", "union_cov90", "union_width90", "recall", "precision", "max_gap"]
    agg = {n: {k: float(np.mean([r["models"][n][k] for r in runs])) for k in keys} for n in ["std_tight", "std_wide", "mono_lag_cfdis"]}
    agg_o = {k: float(np.mean([r["oracle"][k] for r in runs])) for k in ["crps", "union_cov90", "union_width90"]}
    return {"phi": phi_name, "amp": amp, "ambiguous": ambiguous, "n_seeds": len(seeds), "mean": agg, "oracle_mean": agg_o, "runs": runs}, vis0


def main():
    dev = mw.get_default_device()
    print("Running GhostSwap v0.8 (Monotonic-Parsimonious Stages + Lagrangian CF-Dis)...")
    lin, vis_lin = eval_regime("linear", 1.0, [0, 1, 2, 3, 4], ambiguous=True, dev=dev)
    th, vis_th = eval_regime("tanh", 2.0, [0, 1, 2], ambiguous=False, dev=dev)
    alg, vis_alg = eval_regime("alg", 2.0, [0, 1, 2], ambiguous=False, dev=dev)

    out = {"benchmark": "GhostSwap v0.8 (monotonic-parsimonious modular WM)", "linear_ambiguous": lin, "tanh_identifiable": th, "alg_unseen_identifiable": alg}
    res_path = ROOT / "results" / "04_parsimonious_cfdis.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    fig_dir = ROOT / "results" / "figures"
    _write_svg_trajs(fig_dir / "v08_01_linear_breakthrough.svg", "GhostSwap v0.8: Monotonic-Parsimonious + Lag CF-Dis (No Linear Eq.)", vis_lin["t"], vis_lin["true_modes"], vis_lin["std_tight"], vis_lin["cf"])
    _write_svg_bars(
        fig_dir / "v08_02_recall_precision_all_regimes.svg",
        "v0.8 Equivalence Recovery Across All 3 Regimes (No Handcoded Equations)",
        "Score (1.0 = exact)",
        ["Lin std_t R", "Lin std_w R", "Lin v0.8 R", "Lin v0.8 P", "tanh v0.8 R", "tanh v0.8 P", "alg v0.8 R", "alg v0.8 P"],
        [
            lin["mean"]["std_tight"]["recall"], lin["mean"]["std_wide"]["recall"],
            lin["mean"]["mono_lag_cfdis"]["recall"], lin["mean"]["mono_lag_cfdis"]["precision"],
            th["mean"]["mono_lag_cfdis"]["recall"], th["mean"]["mono_lag_cfdis"]["precision"],
            alg["mean"]["mono_lag_cfdis"]["recall"], alg["mean"]["mono_lag_cfdis"]["precision"],
        ],
        ["#e76f51", "#f4a261", "#2a9d8f", "#1d3557", "#2a9d8f", "#1d3557", "#2a9d8f", "#1d3557"],
        ref_y=1.0, ref_lbl="Perfect 1.0",
    )
    _write_svg_bars(
        fig_dir / "v08_03_union_coverage_evolution.svg",
        "Evolution of Union 90% Coverage (Linear Swap: v0.6 → v0.7 → v0.8)",
        "Union 90% coverage (sharp width ~0.06)",
        ["v0.6 std_t", "v0.6 CF-Dis", "v0.7 lag_cf", "v0.8 std_t", "v0.8 std_w", "v0.8 mono_cf", "Oracle"],
        [0.105, 0.066, 0.148, lin["mean"]["std_tight"]["union_cov90"], lin["mean"]["std_wide"]["union_cov90"], lin["mean"]["mono_lag_cfdis"]["union_cov90"], lin["oracle_mean"]["union_cov90"]],
        ["#6c757d", "#e76f51", "#f4a261", "#d67b60", "#457b9d", "#2a9d8f", "#264653"],
        ref_y=0.90, ref_lbl="Target 90%",
    )

    for label, blk in [("AMBIGUOUS LINEAR (5 seeds)", lin), ("IDENTIFIABLE TANH amp=2.0 (3 seeds)", th), ("UNSEEN ALGEBRAIC v/sqrt(1+v^2) amp=2.0 (3 seeds)", alg)]:
        print(f"\n=== {label} ===")
        print("model          | preRMSE | CRPS   | unionCov(w)  | Rec  | Prec | Gap")
        for n in ["std_tight", "std_wide", "mono_lag_cfdis"]:
            m = blk["mean"][n]
            print(f"{n:14s} | {m['pre_val_rmse_max']:.4f}  | {m['crps']:.4f} | {m['union_cov90']:.1%}({m['union_width90']:.2f}) | {m['recall']:.2f} | {m['precision']:.2f} | {m['max_gap']:.3f}")
        o = blk["oracle_mean"]
        print(f"{'oracle':14s} | 0.0100  | {o['crps']:.4f} | {o['union_cov90']:.1%}({o['union_width90']:.2f}) | 1.00 | 1.00 | 0.000")

    voi = lin["runs"][0]["models"]["mono_lag_cfdis"].get("single_sensor_selected_rmse_to_truth")
    if voi is not None:
        print(f"\nSingle noisy internal sensor q(t) (SD=0.20) selects hypothesis with post-swap RMSE to truth: {voi:.4f}")
    print(f"\nSaved: {res_path}")


if __name__ == "__main__":
    main()
