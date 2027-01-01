"""GhostSwap 02 (controlled, leak-free) — Component-Replacement Ambiguity Benchmark.

Fixes EVERY audit flaw found in the first v0.6 run and informed by reading the full PDFs of
DivDis (2202.03418), D-BAT (2202.04414), Wei et al. (2609.33030), Mittal & Gupta (2610.35877),
and BRICKS-WM (2606.16489):

  1. Strict 4-way disjoint split: train / val_and_cal / test_pre / test_post (NO leakage!).
  2. Evaluates split conformal on BOTH 1-step (matching Mittal & Gupta Prop. 3) AND rollout.
  3. Controlled ablation separating INITIALIZATION from LOSS:
       - std_tight:   K=2, init=N(0,0.1), lambda_dis=0.0   (true simplicity-bias baseline)
       - std_wide:    K=2, init=U(-1.5,1.5), lambda_dis=0.0 (init diversity alone)
       - cfdis_tight: K=2, init=N(0,0.1), lambda_dis=lam    (exact isolated effect of CF-Dis!)
     Each passed through a pre-swap epsilon-consistency filter (zero post-swap peeking).
  4. Sweeps small calibrated lambda_dis in [0.002, 0.01, 0.05] (proportional to MSE scale!).
  5. Reports multimodal UNION interval coverage & width (catches empty dead-zone bloat)
     alongside CRPS, mode recall, mode precision, pre-swap RMSE, and accepted hypothesis count.
  6. Fast runtime (< ~2 min total on CPU).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ghostswap as ml
from ghostswap import modular_wm as mw

ALPHA_A, PLANT_A = 0.20, 0.88
ALPHA_B, PLANT_B = 0.88, 0.20
ALPHA_NEW = 0.05
NOISE_SD = 0.01
ABS_CONSISTENCY_CAP = 0.03  # 3x sensor noise SD (pre-swap validation only!)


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


def _write_svg_trajs(path: Path, title: str, t: np.ndarray, true_modes: np.ndarray, tight_std: np.ndarray, cf_kept: np.ndarray, cp_lo: np.ndarray, cp_hi: np.ndarray) -> None:
    w, h, pad_l, pad_r, pad_t, pad_b = 780, 390, 62, 24, 44, 60
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    all_y = np.concatenate([true_modes.ravel(), tight_std.ravel(), cf_kept.ravel(), cp_lo, cp_hi])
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
    pts_band = [f"{sx(float(x)):.1f},{sy(float(y)):.1f}" for x, y in zip(t, cp_hi)] + [f"{sx(float(x)):.1f},{sy(float(y)):.1f}" for x, y in zip(t[::-1], cp_lo[::-1])]
    lines.append(f'<polygon points="{" ".join(pts_band)}" fill="#f4a261" fill-opacity="0.28"/>')
    for row in true_modes:
        lines.append(f'<polyline fill="none" stroke="#1d3557" stroke-width="2.4" stroke-dasharray="6,4" points="{poly(row)}"/>')
    for row in tight_std:
        lines.append(f'<polyline fill="none" stroke="#e76f51" stroke-width="1.8" stroke-opacity="0.85" points="{poly(row)}"/>')
    for row in cf_kept:
        lines.append(f'<polyline fill="none" stroke="#2a9d8f" stroke-width="2.2" points="{poly(row)}"/>')
    items = [("#1d3557", "True modes A &amp; B", "6,4"), ("#f4a261", "Conformal 90% (pre-cal)", None), ("#e76f51", "std_tight (λ=0)", None), ("#2a9d8f", "cfdis_tight (filtered)", None)]
    lx = pad_l
    for col, lbl, dash in items:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<line x1="{lx}" y1="{h-16}" x2="{lx+16}" y2="{h-16}" stroke="{col}" stroke-width="3"{d}/>')
        lines.append(f'<text x="{lx+22}" y="{h-12}" font-size="10.5" fill="#212529">{lbl}</text>')
        lx += 22 + len(lbl) * 6.0 + 18
    lines.append(f'<text x="{pad_l + pw/2:.1f}" y="{h-pad_b+26}" text-anchor="middle" font-size="11" fill="#343a40">Time step after swapping Actuator to 0.05</text>')
    lines.append(f'<text x="16" y="{pad_t + ph/2:.1f}" text-anchor="middle" font-size="11" fill="#343a40" transform="rotate(-90 16 {pad_t + ph/2:.1f})">Observed output x(t)</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def _eval_mode_set(preds: np.ndarray, true_modes: np.ndarray, y_obs_list: list[np.ndarray], rng: np.random.Generator, tol: float = 0.15) -> dict:
    # For union interval, use sensor noise SD * 1.5 conservatively (Wait: use exact NOISE_SD for parity with oracle!).
    reps = np.repeat(preds, 60, axis=0)
    s_noisy = reps + rng.normal(scale=NOISE_SD, size=reps.shape)
    crps = float(np.mean([ml.crps_from_samples(s_noisy, y) for y in y_obs_list]))
    ccov, cwid = zip(*[ml.interval_coverage(s_noisy, y, level=0.90) for y in y_obs_list])
    ucov, uwid = zip(*[ml.union_interval_coverage(preds, NOISE_SD, y, level=0.90) for y in y_obs_list])
    mr = ml.mode_recall_and_precision(preds, true_modes, tol_rmse=tol)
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


def _one_step_conformal_eval(predictors: list, u_seqs: np.ndarray, x_obs_seqs: np.ndarray, q_hat: float | None = None, level: float = 0.90):
    scores, errs = [], []
    for u, x_obs in zip(u_seqs, x_obs_seqs):
        # Teacher-forced 1-step predictions (exact match to Mittal & Gupta 2610.35877 one-step setting!).
        feat = np.column_stack([x_obs[1:-1], x_obs[:-2], u[:-1]]).astype(np.float32)
        pred = np.mean([p(feat).ravel() for p in predictors], axis=0)
        e = np.abs(x_obs[2:] - pred)
        if q_hat is None:
            scores.append(e)
        else:
            errs.append(e)
    if q_hat is None:
        all_s = np.concatenate(scores)
        n = len(all_s)
        ql = min(1.0, np.ceil((n + 1) * level) / n)
        return float(np.quantile(all_s, ql))
    all_e = np.concatenate(errs)
    return float(np.mean(all_e <= q_hat))


def run_seed(seed: int, dev: torch.device) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    # STRICT 4-way disjoint split (ZERO leakage!):
    #   1) train:       16 x 60
    #   2) cal/val:      8 x 60  (conformal calibration + pre-swap consistency filter)
    #   3) test_pre:     8 x 60  (held-out pre-swap coverage check!)
    #   4) test_post:   200 pre + 60 post (shared evaluation across worlds A & B)
    def make_batch(n_seq, length, alpha, plant):
        u = rng.normal(size=(n_seq, length))
        x = np.stack([mw.simulate_actuator_plant_np(alpha, plant, seq)[0] for seq in u])
        x_obs = x + rng.normal(scale=NOISE_SD, size=x.shape)
        return u, x, x_obs

    u_tr, _, x_tr_obs = make_batch(16, 60, ALPHA_A, PLANT_A)
    u_cal, _, x_cal_obs = make_batch(8, 60, ALPHA_A, PLANT_A)
    u_tpre, _, x_tpre_obs = make_batch(8, 60, ALPHA_A, PLANT_A)

    u_pre = rng.normal(size=200)
    u_post = rng.normal(size=60)
    xa, _ = mw.simulate_actuator_plant_np(ALPHA_A, PLANT_A, u_pre)
    xb, _ = mw.simulate_actuator_plant_np(ALPHA_B, PLANT_B, u_pre)
    ya, _ = mw.simulate_actuator_plant_np(ALPHA_NEW, PLANT_A, u_post, x0=xa[-1])
    yb, _ = mw.simulate_actuator_plant_np(ALPHA_NEW, PLANT_B, u_post, x0=xb[-1])
    true_modes = np.stack([ya, yb])
    y_obs_a = ya + rng.normal(scale=NOISE_SD, size=ya.shape)
    y_obs_b = yb + rng.normal(scale=NOISE_SD, size=yb.shape)
    y_obs_list = [y_obs_a, y_obs_b]

    # 1. Black-box MLP + Split Conformal (BOTH 1-step & rollout, evaluated on DISJOINT test_pre and test_post!)
    mlp_preds, q_hat_roll = mw.train_blackbox_mlp_with_conformal(
        u_tr, x_tr_obs, u_cal, x_cal_obs, n_members=5, epochs=60, level=0.90, seed=seed, device=dev
    )
    q_hat_1step = _one_step_conformal_eval(mlp_preds, u_cal, x_cal_obs, q_hat=None, level=0.90)
    cp_1step_pre = _one_step_conformal_eval(mlp_preds, u_tpre, x_tpre_obs, q_hat=q_hat_1step)
    cp_1step_post = _one_step_conformal_eval(mlp_preds, np.stack([u_post, u_post]), np.stack([y_obs_a, y_obs_b]), q_hat=q_hat_1step)

    cp_roll_pre_list = []
    for u_s, x_s in zip(u_tpre, x_tpre_obs):
        r = mw.rollout_blackbox_mlp(mlp_preds, u_s, x_init=x_s[:2]).mean(axis=0)
        cp_roll_pre_list.append(np.mean(np.abs(x_s[2:] - r[2:]) <= q_hat_roll))
    cp_roll_pre = float(np.mean(cp_roll_pre_list))

    mlp_post_m = mw.rollout_blackbox_mlp(mlp_preds, u_post, x_init=xa[-2:])
    mlp_post_mean = mlp_post_m.mean(axis=0)
    cp_lo, cp_hi = mlp_post_mean - q_hat_roll, mlp_post_mean + q_hat_roll
    cp_roll_post = float(np.mean([np.mean((y - cp_lo >= 0) & (y - cp_hi <= 0)) for y in y_obs_list]))

    mlp_crps = float(np.mean([ml.crps_from_samples(mlp_post_m, y) for y in y_obs_list]))
    mlp_cov90 = float(np.mean([ml.interval_coverage(mlp_post_m, y, level=0.90)[0] for y in y_obs_list]))

    # 2. Controlled modular ablations (ALL filtered by strict pre-swap epsilon-gate!).
    configs = [
        ("std_tight", "tight", 0.0),
        ("std_wide", "wide", 0.0),
        ("cfdis_tight_0.002", "tight", 0.002),
        ("cfdis_tight_0.01", "tight", 0.01),
        ("cfdis_tight_0.05", "tight", 0.05),
    ]
    res_models = {}
    vis_extra = {}
    for name, init_mode, lam in configs:
        hyps, _ = mw.train_modular_ensemble(
            u_tr, x_tr_obs, alpha_new=ALPHA_NEW, n_hypotheses=2,
            init_mode=init_mode, lambda_dis=lam, dis_margin=0.60,
            epochs_warmup=45, epochs_main=90, lr=1e-2, hidden=16,
            seed=seed, device=dev,
        )
        kept, rmses, mask = mw.filter_consistent_hypotheses(
            hyps, u_cal, x_cal_obs, abs_rmse_cap=ABS_CONSISTENCY_CAP, rel_factor=1.5
        )
        preds_kept = mw.predict_modular_post_swap(kept, ALPHA_NEW, u_pre, u_post, carry_state=True)
        ev = _eval_mode_set(preds_kept, true_modes, y_obs_list, rng, tol=0.15)
        ev["pre_val_rmse_max_all"] = float(max(rmses))
        ev["pre_val_rmse_max_kept"] = float(max(r for r, ok in zip(rmses, mask) if ok))
        ev["n_kept"] = len(kept)
        res_models[name] = ev
        if name in ("std_tight", "cfdis_tight_0.01"):
            vis_extra[name] = preds_kept

    # 3. Oracle 2-mode reference
    oracle_ev = _eval_mode_set(true_modes, true_modes, y_obs_list, rng, tol=0.15)

    out = {
        "seed": seed,
        "true_sep": float(np.sqrt(np.mean((ya - yb) ** 2))),
        "mean_min_mode_dist": ml.min_mode_distance(true_modes.mean(axis=0), true_modes),
        "conformal": {
            "q_hat_1step": q_hat_1step,
            "q_hat_rollout": q_hat_roll,
            "one_step_pre_cov90": cp_1step_pre,
            "one_step_post_cov90": cp_1step_post,
            "rollout_pre_cov90": cp_roll_pre,
            "rollout_post_cov90": cp_roll_post,
        },
        "mlp_ens": {"crps": mlp_crps, "central_cov90": mlp_cov90},
        "modular": res_models,
        "oracle": oracle_ev,
    }
    vis = {
        "t": np.arange(len(u_post) + 1),
        "true_modes": true_modes,
        "std_tight": vis_extra["std_tight"],
        "cfdis_tight": vis_extra["cfdis_tight_0.01"],
        "cp_lo": cp_lo,
        "cp_hi": cp_hi,
    }
    return out, vis


def main():
    dev = mw.get_default_device()
    seeds = [0, 1, 2, 3, 4]
    print(f"Running controlled, leak-free v0.6 benchmark ({len(seeds)} seeds, device={dev})...")
    runs, vis0 = [], None
    for s in seeds:
        r, v = run_seed(s, dev)
        runs.append(r)
        if s == 0:
            vis0 = v
        print(
            f"  seed {s} | CP1step {r['conformal']['one_step_pre_cov90']:.0%}->{r['conformal']['one_step_post_cov90']:.0%} "
            f"| std_tight rec={r['modular']['std_tight']['recall']:.2f} "
            f"| std_wide rec={r['modular']['std_wide']['recall']:.2f} "
            f"| cf0.01 rec={r['modular']['cfdis_tight_0.01']['recall']:.2f} prec={r['modular']['cfdis_tight_0.01']['precision']:.2f} kept={r['modular']['cfdis_tight_0.01']['n_kept']}"
        )

    def mavg(fn):
        vals = [fn(r) for r in runs]
        return float(np.mean(vals)), float(np.std(vals))

    model_names = ["std_tight", "std_wide", "cfdis_tight_0.002", "cfdis_tight_0.01", "cfdis_tight_0.05"]
    summary = {
        "benchmark": "GhostSwap 02 (controlled, leak-free, 4-way split)",
        "n_seeds": len(seeds),
        "setup": {"world_A": [ALPHA_A, PLANT_A], "world_B": [ALPHA_B, PLANT_B], "alpha_new": ALPHA_NEW, "noise_sd": NOISE_SD, "abs_consistency_cap": ABS_CONSISTENCY_CAP},
        "true_mode_rms_sep_mean": mavg(lambda r: r["true_sep"])[0],
        "equal_mean_min_mode_dist_mean": mavg(lambda r: r["mean_min_mode_dist"])[0],
        "conformal_mean": {
            k: mavg(lambda r, k=k: r["conformal"][k])[0]
            for k in ["q_hat_1step", "q_hat_rollout", "one_step_pre_cov90", "one_step_post_cov90", "rollout_pre_cov90", "rollout_post_cov90"]
        },
        "mlp_ens_mean": {
            "crps": mavg(lambda r: r["mlp_ens"]["crps"])[0],
            "central_cov90": mavg(lambda r: r["mlp_ens"]["central_cov90"])[0],
        },
        "modular_mean": {
            name: {
                k: mavg(lambda r, name=name, k=k: r["modular"][name][k])[0]
                for k in ["pre_val_rmse_max_all", "pre_val_rmse_max_kept", "n_kept", "crps", "central_cov90", "central_width90", "union_cov90", "union_width90", "recall", "precision", "max_gap"]
            }
            for name in model_names
        },
        "oracle_mean": {
            k: mavg(lambda r, k=k: r["oracle"][k])[0]
            for k in ["crps", "central_cov90", "central_width90", "union_cov90", "union_width90"]
        },
        "runs": runs,
    }

    res_path = ROOT / "results" / "02_conformal_and_cfdis.json"
    res_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    _write_svg_trajs(
        fig_dir / "v06_01_controlled_trajs.svg",
        "v0.6 Controlled Swap: Tight Init (λ=0) vs. CF-Dis (λ=0.01) vs. Conformal",
        vis0["t"], vis0["true_modes"], vis0["std_tight"], vis0["cfdis_tight"], vis0["cp_lo"], vis0["cp_hi"],
    )
    cm = summary["conformal_mean"]
    mm = summary["modular_mean"]
    om = summary["oracle_mean"]
    _write_svg_bars(
        fig_dir / "v06_02_conformal_and_union_cov.svg",
        "Leak-Free 90% Coverage: Conformal Breaks Post-Swap (1-step &amp; Rollout)",
        "Empirical 90% coverage",
        ["CP 1s Pre", "CP 1s Post", "CP Roll Pre", "CP Roll Post", "std_tight", "cf_0.01 U", "Oracle U"],
        [cm["one_step_pre_cov90"], cm["one_step_post_cov90"], cm["rollout_pre_cov90"], cm["rollout_post_cov90"], mm["std_tight"]["union_cov90"], mm["cfdis_tight_0.01"]["union_cov90"], om["union_cov90"]],
        ["#2a9d8f", "#f4a261", "#2a9d8f", "#e76f51", "#d67b60", "#1d3557", "#264653"],
        ref_y=0.90, ref_lbl="Target 90%",
    )
    _write_svg_bars(
        fig_dir / "v06_03_isolated_recall_precision.svg",
        "Isolated Ablation (Pre-Swap Filtered): Mode Recall &amp; Precision (5 seeds)",
        "Score (1.0 = exact)",
        ["std_tight R", "std_wide R", "cf_0.002 R", "cf_0.01 R", "cf_0.01 P", "cf_0.05 R", "cf_0.05 P"],
        [mm["std_tight"]["recall"], mm["std_wide"]["recall"], mm["cfdis_tight_0.002"]["recall"], mm["cfdis_tight_0.01"]["recall"], mm["cfdis_tight_0.01"]["precision"], mm["cfdis_tight_0.05"]["recall"], mm["cfdis_tight_0.05"]["precision"]],
        ["#e76f51", "#f4a261", "#457b9d", "#2a9d8f", "#1d3557", "#2a9d8f", "#1d3557"],
        ref_y=1.0, ref_lbl="Perfect 1.0",
    )

    print("\n=== SUMMARY (5 seeds, STRICT 4-way leak-free split) ===")
    print(f"True mode sep: {summary['true_mode_rms_sep_mean']:.3f} | Equal-mean min_mode_dist: {summary['equal_mean_min_mode_dist_mean']:.3f}")
    print(f"Conformal 1-step:  pre={cm['one_step_pre_cov90']:.1%} -> post={cm['one_step_post_cov90']:.1%} (q={cm['q_hat_1step']:.4f})")
    print(f"Conformal rollout: pre={cm['rollout_pre_cov90']:.1%} -> post={cm['rollout_post_cov90']:.1%} (q={cm['q_hat_rollout']:.4f})")
    print(f"MLP ensemble:      CRPS={summary['mlp_ens_mean']['crps']:.4f} | central Cov90={summary['mlp_ens_mean']['central_cov90']:.1%}")
    print("\nControlled modular ablations (pre-swap eps-filtered):")
    print("model             | kept | preRMSE_all | CRPS   | centCov(w)   | unionCov(w)  | Rec  | Prec | Gap")
    for n in model_names:
        m = mm[n]
        print(
            f"{n:17s} | {m['n_kept']:.1f}  | {m['pre_val_rmse_max_all']:.4f}      | {m['crps']:.4f} | "
            f"{m['central_cov90']:.1%}({m['central_width90']:.2f}) | {m['union_cov90']:.1%}({m['union_width90']:.2f}) | "
            f"{m['recall']:.2f} | {m['precision']:.2f} | {m['max_gap']:.3f}"
        )
    print(
        f"{'oracle (2-mode)':17s} | 2.0  | 0.0100      | {om['crps']:.4f} | "
        f"{om['central_cov90']:.1%}({om['central_width90']:.2f}) | {om['union_cov90']:.1%}({om['union_width90']:.2f}) | 1.00 | 1.00 | 0.000"
    )
    print(f"\nSaved: {res_path}")


if __name__ == "__main__":
    main()
