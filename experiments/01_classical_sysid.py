"""GhostSwap 01 — non-oracle finite-data classical sys-ID vs baselines & oracle.

Fixes every audit issue from v0.4:
- DC-gain normalized cascades (unit gain = 1.0) so errors are naturally scaled.
- Consistent carry_state=True replacement semantics across methods.
- Same noisy training sequence shared fairly across OE sys-ID, ARX, and MLP ensemble.
- NO hardcoded input gain and NO oracle pole values handed to the learners.
- Proper scoring rules (CRPS), NRMSE, RMSE vs SD (matching units!), 90% coverage,
  and min_mode_distance to penalize impossible averages.
- Generates reproducible JSON results and clean figures for README & notebooks.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ghostswap as ml


def run_linear_swap_benchmark(noise_sd: float = 0.01, seed: int = 42) -> tuple[dict, dict]:
    """Compare ARX, MLP ensemble, non-oracle OE Bayesian mixture, and oracle mixture."""
    rng = np.random.default_rng(seed)
    order = len(ml.DEFAULT_POLES)
    u_train = rng.normal(size=2000)
    u_post = rng.normal(size=250)

    # All 4 possible poles assigned to stage 0 (true one is hidden from all learners).
    true_stage0_idx = 2  # pole 0.58 at stage 0
    actual_pre = (0.58, 0.12, 0.81, 0.33)
    y_train_true, _ = ml.simulate_linear_cascade(actual_pre, u_train)
    y_train_obs = y_train_true + rng.normal(scale=noise_sd, size=y_train_true.shape)

    # Precompute the 4 true physically valid post-swap modes (for evaluation/oracle ONLY).
    valid_modes = []
    for p0 in sorted(ml.DEFAULT_POLES):
        rest = [p for p in ml.DEFAULT_POLES if p != p0]
        pre_perm = (p0,) + tuple(rest)
        y_mode, _, _ = ml.replace_stage_and_simulate(
            pre_perm, 0, ml.DEFAULT_REPLACEMENT_POLE, u_train, u_post, carry_state=True
        )
        valid_modes.append(y_mode)
    valid_modes = np.asarray(valid_modes, dtype=np.float64)

    # Evaluate across ALL 4 possible true stage-0 identities (4-way fair average!).
    # 1. Fit ALL learners ONCE on the same noisy pre-swap dataset.
    arx_beta = ml.fit_arx_point(u_train, y_train_obs, order=order)
    X_tr, y_tr = ml.build_lag_features(y_train_obs, u_train, order=order)
    mlp_ens = ml.train_mlp_ensemble(X_tr, y_tr, n_members=5, epochs=60, seed=100)
    oe_fit = ml.fit_output_error_linear(u_train, y_train_obs, order=order, n_restarts=5, seed=seed, estimate_gain=True)
    oe_post = ml.infer_linear_replacement_posterior(
        oe_fit, 0, ml.DEFAULT_REPLACEMENT_POLE, u_train, u_post,
        n_param_samples=80, carry_state=True, seed=seed
    )

    # Evaluate pre-swap fit quality on held-out noisy data.
    u_val = rng.normal(size=500)
    y_val_true, _ = ml.simulate_linear_cascade(actual_pre, u_val)
    y_val_obs = y_val_true + rng.normal(scale=noise_sd, size=y_val_true.shape)
    arx_val = ml.rollout_arx_point(arx_beta, u_val, order=order)
    mlp_val = ml.rollout_mlp_ensemble(mlp_ens, u_val, order=order)
    oe_val_true, _ = ml.simulate_linear_cascade(oe_fit["poles"], u_val, input_gain=oe_fit["gain"])

    # Pre-compute model predictions post-swap (identical across hidden truth choices!).
    y_init_obs = y_train_obs[-order:]
    arx_post = ml.rollout_arx_point(arx_beta, u_post, order=order, y_init=y_init_obs)
    mlp_post_members = ml.rollout_mlp_ensemble(mlp_ens, u_post, order=order, y_init=y_init_obs)
    mlp_post_mean = mlp_post_members.mean(axis=0)
    mlp_post_sd = float(mlp_post_members.std(axis=0).mean())

    oe_samples = oe_post["predictive_samples"]
    oe_mean = oe_post["mean_free_samples"].mean(axis=0)
    oracle_noise = rng.normal(scale=noise_sd, size=(400, len(u_post) + 1))
    oracle_idx = np.arange(400) % 4
    oracle_samples = valid_modes[oracle_idx] + oracle_noise
    oracle_mean = valid_modes.mean(axis=0)

    # Evaluate each method across all 4 equally-possible true worlds.
    per_mode = []
    for k, p0 in enumerate(sorted(ml.DEFAULT_POLES)):
        y_actual_obs = valid_modes[k] + rng.normal(scale=noise_sd, size=valid_modes[k].shape)
        cov_mlp, w_mlp = ml.interval_coverage(mlp_post_members, y_actual_obs, level=0.90)
        cov_oe, w_oe = ml.interval_coverage(oe_samples, y_actual_obs, level=0.90)
        cov_ora, w_ora = ml.interval_coverage(oracle_samples, y_actual_obs, level=0.90)
        per_mode.append({
            "true_stage0_pole": float(p0),
            "arx_rmse": ml.rmse(arx_post, y_actual_obs),
            "arx_nrmse": ml.nrmse(arx_post, y_actual_obs),
            "mlp_rmse": ml.rmse(mlp_post_mean, y_actual_obs),
            "mlp_nrmse": ml.nrmse(mlp_post_mean, y_actual_obs),
            "mlp_crps": ml.crps_from_samples(mlp_post_members, y_actual_obs),
            "mlp_cov90": cov_mlp,
            "mlp_width90": w_mlp,
            "oe_mean_rmse": ml.rmse(oe_mean, y_actual_obs),
            "oe_mean_nrmse": ml.nrmse(oe_mean, y_actual_obs),
            "oe_crps": ml.crps_from_samples(oe_samples, y_actual_obs),
            "oe_cov90": cov_oe,
            "oe_width90": w_oe,
            "oracle_mean_rmse": ml.rmse(oracle_mean, y_actual_obs),
            "oracle_crps": ml.crps_from_samples(oracle_samples, y_actual_obs),
            "oracle_cov90": cov_ora,
            "oracle_width90": w_ora,
        })

    def avg(key: str) -> float:
        return float(np.mean([r[key] for r in per_mode]))

    summary = {
        "noise_sd": noise_sd,
        "train_length": len(u_train),
        "post_horizon": len(u_post),
        "carry_state": True,
        "true_sorted_poles": list(sorted(ml.DEFAULT_POLES)),
        "oe_estimated_poles": [round(float(x), 6) for x in oe_fit["poles"]],
        "oe_pole_mae": float(np.mean(np.abs(oe_fit["poles"] - np.sort(ml.DEFAULT_POLES)))),
        "oe_estimated_noise_sd": round(float(oe_fit["noise_sd_est"]), 6),
        "pre_swap_val_rmse": {
            "arx": ml.rmse(arx_val, y_val_obs),
            "mlp_ensemble": ml.rmse(mlp_val.mean(axis=0), y_val_obs),
            "oe_sysid": ml.rmse(oe_val_true, y_val_obs),
        },
        "mlp_post_mean_member_sd": mlp_post_sd,
        "post_swap_avg_over_4_true_worlds": {
            "arx_rmse": avg("arx_rmse"),
            "arx_nrmse": avg("arx_nrmse"),
            "mlp_rmse": avg("mlp_rmse"),
            "mlp_nrmse": avg("mlp_nrmse"),
            "mlp_crps": avg("mlp_crps"),
            "mlp_cov90": avg("mlp_cov90"),
            "mlp_width90": avg("mlp_width90"),
            "oe_mean_rmse": avg("oe_mean_rmse"),
            "oe_mean_nrmse": avg("oe_mean_nrmse"),
            "oe_crps": avg("oe_crps"),
            "oe_cov90": avg("oe_cov90"),
            "oe_width90": avg("oe_width90"),
            "oracle_mean_rmse": avg("oracle_mean_rmse"),
            "oracle_crps": avg("oracle_crps"),
            "oracle_cov90": avg("oracle_cov90"),
            "oracle_width90": avg("oracle_width90"),
        },
        "physical_validity_min_mode_distance": {
            "arx_post": ml.min_mode_distance(arx_post, valid_modes),
            "mlp_post_mean": ml.min_mode_distance(mlp_post_mean, valid_modes),
            "oe_mean_trajectory": ml.min_mode_distance(oe_mean, valid_modes),
            "oracle_mean_trajectory": ml.min_mode_distance(oracle_mean, valid_modes),
            "single_true_mode": 0.0,
        },
        "per_mode": per_mode,
    }

    plot_data = {
        "valid_modes": valid_modes,
        "arx_post": arx_post,
        "mlp_post_members": mlp_post_members,
        "mlp_post_mean": mlp_post_mean,
        "oe_samples": oe_samples,
        "oe_mean": oe_mean,
        "oracle_mean": oracle_mean,
        "true_idx": true_stage0_idx,
        "poles": sorted(ml.DEFAULT_POLES),
    }
    return summary, plot_data


def run_nonlinear_collapse_sweep(seed: int = 123) -> dict:
    """Non-oracle Bayesian inference over 24 orderings across input amplitudes (no known poles!)."""
    amplitudes = [0.05, 0.25, 0.6, 1.0, 2.0]
    noise_sd = 0.002
    n_trials = 6
    rng = np.random.default_rng(seed)
    true_order = (0.58, 0.12, 0.81, 0.33)
    from itertools import permutations
    perm_orders = list(permutations(sorted(ml.DEFAULT_POLES)))
    # Identify permutation index matching true_order by closest L2 distance after fitting.
    results = []
    for amp in amplitudes:
        entropies = []
        stage0_pole_errs = []
        true_mode_probs = []
        for _ in range(n_trials):
            u = rng.normal(scale=amp, size=220)
            y_true, _ = ml.simulate_nonlinear_cascade(true_order, u)
            y_obs = y_true + rng.normal(scale=noise_sd, size=y_true.shape)
            post = ml.infer_nonlinear_posterior(u, y_obs, n_stages=4, max_nfev=180)
            probs = post["posterior_probs"]
            fitted = post["fitted_poles"]
            entropies.append(ml.posterior_entropy_bits(probs))
            # Posterior-weighted expected absolute error on stage 0's pole (what matters for swap!).
            stage0_pole_errs.append(float(np.sum(probs * np.abs(fitted[:, 0] - true_order[0]))))
            # Probability mass assigned to modes whose fitted vector is closest to true_order.
            dists = np.linalg.norm(fitted - np.asarray(true_order)[None, :], axis=1)
            true_mode_probs.append(float(probs[int(np.argmin(dists))]))
        results.append({
            "amplitude": amp,
            "entropy_bits_mean": float(np.mean(entropies)),
            "entropy_bits_std": float(np.std(entropies)),
            "max_entropy_bits": float(np.log2(24)),
            "expected_stage0_pole_err": float(np.mean(stage0_pole_errs)),
            "closest_mode_posterior_prob": float(np.mean(true_mode_probs)),
        })
    return {"noise_sd": noise_sd, "trials_per_amp": n_trials, "true_order": list(true_order), "sweep": results}


def _write_svg_line_and_band(fig_path: Path, title: str, xlabel: str, ylabel: str, series: list[dict], band: dict | None = None) -> None:
    """Minimal dependency-free SVG chart generator (fallback when matplotlib is unavailable)."""
    w, h, pad_l, pad_r, pad_t, pad_b = 760, 380, 62, 24, 42, 54
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    xs_all = np.concatenate([np.asarray(s["x"], float) for s in series])
    ys_parts = [np.asarray(s["y"], float) for s in series]
    if band is not None:
        ys_parts.extend([np.asarray(band["lo"], float), np.asarray(band["hi"], float)])
    ys_all = np.concatenate(ys_parts)
    x0, x1 = float(xs_all.min()), float(xs_all.max())
    y0, y1 = float(ys_all.min()), float(ys_all.max())
    if abs(x1 - x0) < 1e-12:
        x1 = x0 + 1.0
    if abs(y1 - y0) < 1e-12:
        y1 = y0 + 1.0
    ym = 0.08 * (y1 - y0)
    y0, y1 = y0 - ym, y1 + ym

    def sx(x: float) -> float:
        return pad_l + (x - x0) / (x1 - x0) * pw

    def sy(y: float) -> float:
        return pad_t + ph - (y - y0) / (y1 - y0) * ph

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="system-ui, -apple-system, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="24" text-anchor="middle" font-size="14" font-weight="600" fill="#1d2433">{title}</text>',
    ]
    for i in range(5):
        gy = y0 + i * (y1 - y0) / 4
        py = sy(gy)
        lines.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{w-pad_r}" y2="{py:.1f}" stroke="#e9ecef" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l-8}" y="{py+4:.1f}" text-anchor="end" font-size="10" fill="#5c667a">{gy:.2f}</text>')
    for i in range(5):
        gx = x0 + i * (x1 - x0) / 4
        px = sx(gx)
        lines.append(f'<text x="{px:.1f}" y="{h-pad_b+16}" text-anchor="middle" font-size="10" fill="#5c667a">{gx:.2g}</text>')
    lines.append(f'<line x1="{pad_l}" y1="{pad_t+ph}" x2="{w-pad_r}" y2="{pad_t+ph}" stroke="#495057" stroke-width="1.2"/>')
    lines.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+ph}" stroke="#495057" stroke-width="1.2"/>')
    if band is not None:
        bx = np.asarray(band["x"], float)
        blo = np.asarray(band["lo"], float)
        bhi = np.asarray(band["hi"], float)
        pts = [f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(bx, bhi)] + [f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(bx[::-1], blo[::-1])]
        lines.append(f'<polygon points="{" ".join(pts)}" fill="{band["color"]}" fill-opacity="0.22"/>')
    for s in series:
        pts = " ".join(f"{sx(float(x)):.1f},{sy(float(y)):.1f}" for x, y in zip(s["x"], s["y"]))
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        lines.append(f'<polyline fill="none" stroke="{s["color"]}" stroke-width="{s.get("lw", 2)}"{dash} points="{pts}"/>')
    # Legend row at bottom
    lx = pad_l
    if band is not None:
        lines.append(f'<rect x="{lx}" y="{h-20}" width="12" height="8" fill="{band["color"]}" fill-opacity="0.35"/>')
        lines.append(f'<text x="{lx+16}" y="{h-12}" font-size="10" fill="#343a40">{band["label"]}</text>')
        lx += 16 + len(band["label"]) * 6.0 + 14
    for s in series:
        lines.append(f'<line x1="{lx}" y1="{h-16}" x2="{lx+14}" y2="{h-16}" stroke="{s["color"]}" stroke-width="2.2"/>')
        lines.append(f'<text x="{lx+18}" y="{h-12}" font-size="10" fill="#343a40">{s["label"]}</text>')
        lx += 18 + len(s["label"]) * 5.8 + 14
    lines.append(f'<text x="{pad_l + pw/2:.1f}" y="{h-pad_b+32}" text-anchor="middle" font-size="11" fill="#343a40">{xlabel}</text>')
    lines.append(f'<text x="16" y="{pad_t + ph/2:.1f}" text-anchor="middle" font-size="11" fill="#343a40" transform="rotate(-90 16 {pad_t + ph/2:.1f})">{ylabel}</text>')
    lines.append("</svg>")
    fig_path.write_text("\n".join(lines), encoding="utf-8")


def _write_svg_bar(fig_path: Path, title: str, ylabel: str, labels: list[str], values: list[float], colors: list[str], ref_y: float | None = None, ref_label: str = "") -> None:
    w, h, pad_l, pad_r, pad_t, pad_b = 560, 340, 62, 24, 44, 52
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    ymax = max(max(values), ref_y or 0.0) * 1.18
    if ymax < 1e-9:
        ymax = 1.0

    def sy(v: float) -> float:
        return pad_t + ph - (v / ymax) * ph

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="system-ui, -apple-system, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="24" text-anchor="middle" font-size="14" font-weight="600" fill="#1d2433">{title}</text>',
        f'<line x1="{pad_l}" y1="{pad_t+ph}" x2="{w-pad_r}" y2="{pad_t+ph}" stroke="#495057" stroke-width="1.2"/>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+ph}" stroke="#495057" stroke-width="1.2"/>',
    ]
    bw = pw / (len(values) * 1.8)
    step = pw / len(values)
    for i, (lbl, val, col) in enumerate(zip(labels, values, colors)):
        cx = pad_l + step * (i + 0.5)
        ytop = sy(val)
        lines.append(f'<rect x="{cx-bw/2:.1f}" y="{ytop:.1f}" width="{bw:.1f}" height="{pad_t+ph-ytop:.1f}" rx="3" fill="{col}"/>')
        lines.append(f'<text x="{cx:.1f}" y="{ytop-6:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="#212529">{val:.3f}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{h-pad_b+18}" text-anchor="middle" font-size="11" fill="#343a40">{lbl}</text>')
    if ref_y is not None:
        ry = sy(ref_y)
        lines.append(f'<line x1="{pad_l}" y1="{ry:.1f}" x2="{w-pad_r}" y2="{ry:.1f}" stroke="#212529" stroke-dasharray="5,4" stroke-width="1.3"/>')
        lines.append(f'<text x="{w-pad_r-4}" y="{ry-5:.1f}" text-anchor="end" font-size="10" fill="#212529">{ref_label}</text>')
    lines.append(f'<text x="16" y="{pad_t + ph/2:.1f}" text-anchor="middle" font-size="11" fill="#343a40" transform="rotate(-90 16 {pad_t + ph/2:.1f})">{ylabel}</text>')
    lines.append("</svg>")
    fig_path.write_text("\n".join(lines), encoding="utf-8")


def make_figures(linear_summary: dict, plot_data: dict, nl_summary: dict, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    # Always write crisp dependency-free SVGs so GitHub renders charts reliably.
    t = np.arange(61)
    valid = plot_data["valid_modes"][:, :61]
    oe_s = plot_data["oe_samples"][:, :61]
    lo, hi = np.quantile(oe_s, 0.05, axis=0), np.quantile(oe_s, 0.95, axis=0)
    avg = linear_summary["post_swap_avg_over_4_true_worlds"]
    pv = linear_summary["physical_validity_min_mode_distance"]
    sw = nl_summary["sweep"]

    _write_svg_line_and_band(
        fig_dir / "01_linear_swap_multimodal.svg",
        "Post-Swap Futures: Non-Oracle 90% Band vs. Overconfident MLP",
        "Time step after replacing stage 0",
        "Output y(t)",
        [
            {"x": t, "y": plot_data["mlp_post_mean"][:61], "color": "#e76f51", "label": "MLP mean", "lw": 2.0},
            {"x": t, "y": valid[0], "color": "#8d99ae", "label": "Alt mode 0.12", "lw": 1.3},
            {"x": t, "y": valid[3], "color": "#457b9d", "label": "Alt mode 0.81", "lw": 1.3},
            {"x": t, "y": valid[plot_data["true_idx"]], "color": "#1d3557", "label": "Actual (0.58)", "lw": 2.1, "dash": "4,3"},
        ],
        band={"x": t, "lo": lo, "hi": hi, "color": "#2a9d8f", "label": "OE 90% band"},
    )
    _write_svg_bar(
        fig_dir / "02_crps_comparison.svg",
        "Post-Swap CRPS (Lower Is Better, Same Units as y)",
        "CRPS",
        ["MLP Ensemble", "Non-Oracle OE Mix", "Oracle 4-Mode Mix"],
        [avg["mlp_crps"], avg["oe_crps"], avg["oracle_crps"]],
        ["#e76f51", "#2a9d8f", "#264653"],
    )
    _write_svg_bar(
        fig_dir / "03_coverage_90.svg",
        "Post-Swap 90% Interval Coverage (Target = 0.90)",
        "Empirical coverage",
        ["MLP Ensemble", "Non-Oracle OE Mix", "Oracle 4-Mode Mix"],
        [avg["mlp_cov90"], avg["oe_cov90"], avg["oracle_cov90"]],
        ["#e76f51", "#2a9d8f", "#264653"],
        ref_y=0.90,
        ref_label="Target 90%",
    )
    _write_svg_bar(
        fig_dir / "04_physical_validity.svg",
        "Distance to Nearest Valid Mode (Flags Impossible Averages)",
        "Min RMSE to valid future",
        ["ARX", "MLP Mean", "OE Mean", "True Mode"],
        [pv["arx_post"], pv["mlp_post_mean"], pv["oe_mean_trajectory"], pv["single_true_mode"]],
        ["#6c757d", "#e76f51", "#457b9d", "#2a9d8f"],
    )
    amps = [r["amplitude"] for r in sw]
    ents = [r["entropy_bits_mean"] for r in sw]
    _write_svg_line_and_band(
        fig_dir / "05_nonlinear_entropy_collapse.svg",
        "Non-Oracle Ordering Uncertainty vs. Input Excitation (No Known Poles)",
        "Input amplitude (sigma)",
        "Posterior entropy (bits)",
        [
            {"x": amps, "y": ents, "color": "#1d3557", "label": "Inferred entropy", "lw": 2.4},
            {"x": amps, "y": [np.log2(24)] * len(amps), "color": "#8d99ae", "label": "Max ambiguity (4.58 bits)", "lw": 1.4, "dash": "5,4"},
        ],
    )

    if not HAS_MPL:
        print("Note: matplotlib failed to import (NumPy 2.x mismatch); generated SVG figures directly.")
        return

    plt.rcParams.update({"figure.dpi": 140, "axes.spines.top": False, "axes.spines.right": False})

    # Figure 1: Post-replacement diverging trajectories (first 60 steps).
    t = np.arange(61)
    valid = plot_data["valid_modes"][:, :61]
    oe_s = plot_data["oe_samples"][:, :61]
    lo, hi = np.quantile(oe_s, 0.05, axis=0), np.quantile(oe_s, 0.95, axis=0)
    mlp_m = plot_data["mlp_post_mean"][:61]
    mlp_lo, mlp_hi = np.quantile(plot_data["mlp_post_members"][:, :61], 0.05, axis=0), np.quantile(plot_data["mlp_post_members"][:, :61], 0.95, axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    ax = axes[0]
    for k, p0 in enumerate(plot_data["poles"]):
        ax.plot(t, valid[k], lw=1.6, alpha=0.85, label=f"True if stage 0 was {p0:.2f}")
    ax.plot(t, plot_data["oracle_mean"][:61], "k--", lw=1.4, label="Equal mean (impossible trajectory)")
    ax.set_title("4 Distinct Real Futures After Swapping Stage 0")
    ax.set_xlabel("Time step after replacement")
    ax.set_ylabel("Observed output y(t)")
    ax.legend(fontsize=7.5, loc="upper right")

    ax = axes[1]
    ax.fill_between(t, lo, hi, color="#2a9d8f", alpha=0.22, label="Non-oracle OE posterior 90% band")
    ax.fill_between(t, mlp_lo, mlp_hi, color="#e76f51", alpha=0.35, label="MLP ensemble 90% band")
    ax.plot(t, mlp_m, color="#e76f51", lw=1.8, label="MLP ensemble mean")
    ax.plot(t, valid[plot_data["true_idx"]], color="#1d3557", lw=2.0, ls=":", label="One actual world (0.58)")
    ax.set_title("Non-Oracle Posterior vs. Overconfident MLP")
    ax.set_xlabel("Time step after replacement")
    ax.legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(fig_dir / "01_linear_swap_multimodal.png")
    plt.close(fig)

    # Figure 2: Proper scoring rule (CRPS), Coverage, and Physical Validity.
    avg = linear_summary["post_swap_avg_over_4_true_worlds"]
    pv = linear_summary["physical_validity_min_mode_distance"]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))

    labels = ["MLP\nEnsemble", "Non-Oracle\nOE Mixture", "Oracle\nMixture"]
    crps_vals = [avg["mlp_crps"], avg["oe_crps"], avg["oracle_crps"]]
    colors = ["#e76f51", "#2a9d8f", "#264653"]
    axes[0].bar(labels, crps_vals, color=colors)
    axes[0].set_title("Post-Swap CRPS (↓ better)")
    axes[0].set_ylabel("CRPS (units of y)")
    for i, v in enumerate(crps_vals):
        axes[0].text(i, v + 0.002, f"{v:.3f}", ha="center", fontsize=8.5)

    cov_vals = [avg["mlp_cov90"], avg["oe_cov90"], avg["oracle_cov90"]]
    axes[1].bar(labels, cov_vals, color=colors)
    axes[1].axhline(0.90, color="k", ls="--", lw=1.2, label="Target 90%")
    axes[1].set_ylim(0, 1.08)
    axes[1].set_title("90% Interval Coverage")
    axes[1].set_ylabel("Empirical coverage")
    axes[1].legend(fontsize=8)
    for i, v in enumerate(cov_vals):
        axes[1].text(i, v + 0.025, f"{v:.1%}", ha="center", fontsize=8.5)

    pv_labels = ["ARX", "MLP\nMean", "OE\nMean", "True\nMode"]
    pv_vals = [pv["arx_post"], pv["mlp_post_mean"], pv["oe_mean_trajectory"], pv["single_true_mode"]]
    axes[2].bar(pv_labels, pv_vals, color=["#6c757d", "#e76f51", "#457b9d", "#2a9d8f"])
    axes[2].set_title("Distance to Nearest Valid Mode (↓)")
    axes[2].set_ylabel("RMSE to valid trajectory")
    for i, v in enumerate(pv_vals):
        axes[2].text(i, v + 0.002, f"{v:.3f}", ha="center", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(fig_dir / "02_crps_vs_rmse_comparison.png")
    plt.close(fig)

    # Figure 3: Non-oracle nonlinear tanh cascade posterior entropy collapse.
    sw = nl_summary["sweep"]
    amps = [r["amplitude"] for r in sw]
    ents = [r["entropy_bits_mean"] for r in sw]
    ent_sd = [r["entropy_bits_std"] for r in sw]
    errs = [r["expected_stage0_pole_err"] for r in sw]

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9))
    axes[0].errorbar(amps, ents, yerr=ent_sd, marker="o", lw=2, capsize=4, color="#1d3557")
    axes[0].axhline(np.log2(24), color="gray", ls="--", lw=1.1, label="Max ambiguity (log₂24 = 4.58 bits)")
    axes[0].set_xlabel("Input excitation amplitude")
    axes[0].set_ylabel("Posterior entropy (bits)")
    axes[0].set_title("Non-Oracle Ordering Uncertainty vs. Excitation")
    axes[0].legend(fontsize=8)

    axes[1].plot(amps, errs, marker="s", lw=2, color="#2a9d8f")
    axes[1].set_xlabel("Input excitation amplitude")
    axes[1].set_ylabel("Expected |p̂₀ − p₀|")
    axes[1].set_title("Named Stage-0 Pole Error (No Known Poles)")
    fig.tight_layout()
    fig.savefig(fig_dir / "03_nonlinear_posterior_collapse.png")
    plt.close(fig)


def main():
    print("Running GhostSwap 01 — non-oracle noisy classical sys-ID benchmark...")
    linear_summary, plot_data = run_linear_swap_benchmark(noise_sd=0.01, seed=42)
    nl_summary = run_nonlinear_collapse_sweep(seed=123)

    out = {
        "benchmark": "GhostSwap 01 (non-oracle finite-data classical sys-ID)",
        "linear_swap": linear_summary,
        "nonlinear_collapse": nl_summary,
        "notes": [
            "Non-oracle OE sys-ID estimates unordered poles and input gain directly from noisy I/O data.",
            "Non-oracle nonlinear learner fits continuous poles for all 24 orderings from a generic template [0.2, 0.4, 0.6, 0.8] (never sees true poles).",
            "It still knows the parametric family (4-stage cascade); removing that assumption is the next research frontier.",
        ],
    }

    res_path = ROOT / "results" / "01_classical_sysid.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    make_figures(linear_summary, plot_data, nl_summary, ROOT / "results" / "figures")

    avg = linear_summary["post_swap_avg_over_4_true_worlds"]
    pv = linear_summary["physical_validity_min_mode_distance"]
    print("\n=== LINEAR 4-STAGE SWAP (noise=0.01, DC-normalized, carry_state=True) ===")
    print(f"True sorted poles:      {linear_summary['true_sorted_poles']}")
    print(f"Non-oracle OE poles:    {linear_summary['oe_estimated_poles']} (MAE={linear_summary['oe_pole_mae']:.4f})")
    print(f"Est. sensor noise SD:   {linear_summary['oe_estimated_noise_sd']:.5f}")
    print(f"Pre-swap val RMSE:      ARX={linear_summary['pre_swap_val_rmse']['arx']:.4f} | MLP={linear_summary['pre_swap_val_rmse']['mlp_ensemble']:.4f} | OE={linear_summary['pre_swap_val_rmse']['oe_sysid']:.4f}")
    print("\nPost-swap averaged over all 4 equally-valid true worlds:")
    print(f"  ARX point:            RMSE={avg['arx_rmse']:.4f} (NRMSE={avg['arx_nrmse']:.2f})")
    print(f"  MLP ensemble:         RMSE={avg['mlp_rmse']:.4f} (NRMSE={avg['mlp_nrmse']:.2f}) | member SD={linear_summary['mlp_post_mean_member_sd']:.4f} | CRPS={avg['mlp_crps']:.4f} | Cov90={avg['mlp_cov90']:.1%}")
    print(f"  Non-oracle OE mix:    Mean RMSE={avg['oe_mean_rmse']:.4f} (NRMSE={avg['oe_mean_nrmse']:.2f}) | CRPS={avg['oe_crps']:.4f} | Cov90={avg['oe_cov90']:.1%} (width={avg['oe_width90']:.3f})")
    print(f"  Oracle 4-mode mix:    Mean RMSE={avg['oracle_mean_rmse']:.4f} | CRPS={avg['oracle_crps']:.4f} | Cov90={avg['oracle_cov90']:.1%} (width={avg['oracle_width90']:.3f})")
    print("\nPhysical validity (RMSE to NEAREST real candidate mode):")
    print(f"  ARX={pv['arx_post']:.4f} | MLP mean={pv['mlp_post_mean']:.4f} | OE mean={pv['oe_mean_trajectory']:.4f} | Oracle mean={pv['oracle_mean_trajectory']:.4f}")

    print("\n=== NONLINEAR TANH CASCADE (NO known poles, 6 trials/amp, noise=0.002) ===")
    for r in nl_summary["sweep"]:
        print(
            f"  amp={r['amplitude']:4.2f} | entropy={r['entropy_bits_mean']:.2f}±{r['entropy_bits_std']:.2f} bits "
            f"| E[|p0_hat - p0|]={r['expected_stage0_pole_err']:.3f} | closest-mode prob={r['closest_mode_posterior_prob']:.2f}"
        )

    print(f"\nSaved JSON: {res_path}")
    print(f"Saved figures to: {ROOT / 'results' / 'figures'}")


if __name__ == "__main__":
    main()
