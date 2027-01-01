"""GhostSwap 11 — O(n) Swap-and-Polish vs. Random Multi-Start Scaling (n = 2..5).

Tests the concrete scaling claim: when replacing stage 0 of an n-stage linear cascade
(n! total permutations, n distinct post-swap outputs), how does O(n) Swap-and-Polish
compare against equal-budget (n starts) and 5x-budget (5n starts) random multi-start
without barrier-jumping proposals?

5 seeds per stage count n in {2, 3, 4, 5}, noisy pre-swap I/O (SD = 0.005), strict
disjoint train/val/test splits, no true poles supplied to the learner.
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

NOISE_SD = 0.005
NEW_POLE = 0.05
EVAL_TOL = 0.06
DEDUPE_TOL = 0.02
POLES_BY_N = {
    2: [0.20, 0.88],
    3: [0.16, 0.52, 0.84],
    4: [0.12, 0.33, 0.58, 0.81],
    5: [0.10, 0.28, 0.48, 0.68, 0.85],
}


def sim_cascade_batch(poles: np.ndarray, u_batch: np.ndarray, init_states: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Simulate DC-normalized n-stage scalar LTI cascade."""
    poles = np.asarray(poles, dtype=np.float64)
    u_b = np.atleast_2d(np.asarray(u_batch, dtype=np.float64))
    B, T = u_b.shape
    n = len(poles)
    s = np.zeros((B, n), dtype=np.float64) if init_states is None else init_states.copy()
    ys = np.empty((B, T + 1), dtype=np.float64)
    ys[:, 0] = s[:, -1]
    for t in range(T):
        s_new = np.empty_like(s)
        s_new[:, 0] = poles[0] * s[:, 0] + (1.0 - poles[0]) * u_b[:, t]
        for j in range(1, n):
            s_new[:, j] = poles[j] * s[:, j] + (1.0 - poles[j]) * s[:, j - 1]
        s = s_new
        ys[:, t + 1] = s[:, -1]
    return ys, s


def fit_cascade(u_tr: np.ndarray, y_tr: np.ndarray, init_poles: np.ndarray, max_nfev: int = 80) -> np.ndarray:
    n = len(init_poles)
    x0 = np.clip(np.asarray(init_poles, dtype=np.float64), 0.04, 0.94)

    def resid(p: np.ndarray) -> np.ndarray:
        return (sim_cascade_batch(p, u_tr)[0] - y_tr).ravel()

    res = least_squares(resid, x0, method="trf", bounds=(np.full(n, 0.02), np.full(n, 0.96)), max_nfev=max_nfev)
    return res.x.astype(np.float64)


def post_swap_rollout(poles: np.ndarray, u_pre: np.ndarray, u_post: np.ndarray) -> np.ndarray:
    _, s_end = sim_cascade_batch(poles, u_pre[None, :])
    swapped = poles.copy()
    swapped[0] = NEW_POLE
    y_post, _ = sim_cascade_batch(swapped, u_post[None, :], init_states=s_end)
    return y_post[0]


def filter_and_dedupe(cands: list[np.ndarray], u_val: np.ndarray, y_val: np.ndarray, u_pre: np.ndarray, u_post: np.ndarray, rel_tol: float = 1.35) -> np.ndarray:
    vrmses = [float(np.sqrt(np.mean((sim_cascade_batch(p, u_val)[0] - y_val) ** 2))) for p in cands]
    thresh = rel_tol * min(vrmses)
    order = np.argsort(vrmses)
    preds: list[np.ndarray] = []
    for idx in order:
        if vrmses[int(idx)] > thresh:
            continue
        pr = post_swap_rollout(cands[int(idx)], u_pre, u_post)
        if not any(float(np.sqrt(np.mean((pr - kp) ** 2))) < DEDUPE_TOL for kp in preds):
            preds.append(pr)
    return np.stack(preds)


def eval_method(preds: np.ndarray, true_modes: np.ndarray, y_obs_list: list[np.ndarray], rng: np.random.Generator) -> dict[str, float]:
    mr = gs.mode_recall_and_precision(preds, true_modes, tol_rmse=EVAL_TOL)
    reps = np.repeat(preds, 40, axis=0)
    sn = reps + rng.normal(scale=NOISE_SD, size=reps.shape)
    crps = float(np.mean([gs.crps_from_samples(sn, y) for y in y_obs_list]))
    return {"kept": float(len(preds)), "recall": mr["recall"], "precision": mr["precision"], "gap": mr["max_true_mode_gap"], "crps": crps}


def _write_svg(path: Path, summary: dict[str, dict]) -> None:
    ns = [2, 3, 4, 5]
    w, h, pad_l, pad_r, pad_t, pad_b = 760, 350, 62, 26, 48, 62
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    sx = lambda n: pad_l + (n - 2) / 3.0 * pw
    sy = lambda v: pad_t + ph - v * ph
    poly = lambda vals: " ".join(f"{sx(n):.1f},{sy(v):.1f}" for n, v in zip(ns, vals))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="system-ui, -apple-system, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="24" text-anchor="middle" font-size="13.5" font-weight="600" fill="#1d2433">Mode Recall Scaling: O(n) Swap-and-Polish vs. Random Multi-Start (5 seeds each)</text>',
    ]
    for g in [0.0, 0.25, 0.50, 0.75, 1.0]:
        py = sy(g)
        lines.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{w-pad_r}" y2="{py:.1f}" stroke="#e9ecef" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l-8}" y="{py+3.5:.1f}" text-anchor="end" font-size="9.5" fill="#495057">{g:.2f}</text>')
    for n in ns:
        px = sx(n)
        lines.append(f'<text x="{px:.1f}" y="{pad_t+ph+18}" text-anchor="middle" font-size="10.5" fill="#334155">n={n} ({n}!={int(np.math.factorial(n)) if hasattr(np, "math") else __import__("math").factorial(n)})</text>')
    lines.append(f'<line x1="{pad_l}" y1="{pad_t+ph}" x2="{w-pad_r}" y2="{pad_t+ph}" stroke="#495057" stroke-width="1.2"/>')
    lines.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+ph}" stroke="#495057" stroke-width="1.2"/>')

    series = [
        ("ghostswap", "GhostSwap O(n)", "#0f766e", None),
        ("ms_5n", "Multi-start (5n)", "#457b9d", "6,4"),
        ("ms_n", "Multi-start (n)", "#e76f51", "3,3"),
    ]
    for key, lbl, col, dash in series:
        vals = [summary[str(n)][key]["recall_mean"] for n in ns]
        d = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.6"{d} points="{poly(vals)}"/>')
        for n, v in zip(ns, vals):
            lines.append(f'<circle cx="{sx(n):.1f}" cy="{sy(v):.1f}" r="4.2" fill="{col}" stroke="#fff" stroke-width="1"/>')

    lx = 185
    for _, lbl, col, dash in series:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<line x1="{lx}" y1="{h-15}" x2="{lx+22}" y2="{h-15}" stroke="{col}" stroke-width="2.6"{d}/>')
        lines.append(f'<text x="{lx+28}" y="{h-11}" font-size="10.2" fill="#1e293b">{lbl}</text>')
        lx += 28 + len(lbl) * 6.2 + 30
    lines.append(f'<text x="{pad_l+pw/2:.1f}" y="{h-pad_b+33}" text-anchor="middle" font-size="10.5" fill="#334155">Number of cascade stages n (total permutations n!)</text>')
    lines.append(f'<text x="16" y="{pad_t+ph/2:.1f}" text-anchor="middle" font-size="10.5" fill="#334155" transform="rotate(-90 16 {pad_t+ph/2:.1f})">Post-Swap Mode Recall</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    print("Running GhostSwap 11 — O(n) Swap-and-Polish vs. Random Multi-Start Scaling (n=2..5, 5 seeds each)...")
    summary: dict[str, dict] = {}
    for n in [2, 3, 4, 5]:
        true_p = np.asarray(POLES_BY_N[n], dtype=np.float64)
        rows = {"ghostswap": [], "ms_n": [], "ms_5n": [], "oracle_crps": []}
        for s in range(5):
            rng = np.random.default_rng(100 * n + s)
            u_tr = rng.normal(scale=1.0, size=(16, 120))
            u_val = rng.normal(scale=1.0, size=(8, 120))
            y_tr = sim_cascade_batch(true_p, u_tr)[0] + rng.normal(scale=NOISE_SD, size=(16, 121))
            y_val = sim_cascade_batch(true_p, u_val)[0] + rng.normal(scale=NOISE_SD, size=(8, 121))
            u_pre = rng.normal(scale=1.0, size=200)
            u_post = rng.normal(scale=1.0, size=80)

            # All n distinct true post-swap modes (placing each true pole in slot 0).
            t_modes = []
            for j in range(n):
                perm = np.concatenate([[true_p[j]], np.delete(true_p, j)])
                t_modes.append(post_swap_rollout(perm, u_pre, u_post))
            true_mat = np.stack(t_modes)
            y_obs_list = [m + rng.normal(scale=NOISE_SD, size=m.shape) for m in true_mat]

            ro = np.repeat(true_mat, 40, axis=0)
            ora_crps = float(np.mean([gs.crps_from_samples(ro + rng.normal(scale=NOISE_SD, size=ro.shape), y) for y in y_obs_list]))
            rows["oracle_crps"].append(ora_crps)

            # 1. GhostSwap: 1 fit -> n structural slot-0 swaps -> polish each.
            base = fit_cascade(u_tr, y_tr, rng.uniform(0.08, 0.90, size=n))
            sw_cands = []
            for j in range(n):
                perm = np.concatenate([[base[j]], np.delete(base, j)])
                sw_cands.append(fit_cascade(u_tr, y_tr, perm, max_nfev=40))
            g_preds = filter_and_dedupe(sw_cands, u_val, y_val, u_pre, u_post)
            rows["ghostswap"].append(eval_method(g_preds, true_mat, y_obs_list, rng))

            # 2. Random multi-start (equal budget n starts).
            ms_n_cands = [fit_cascade(u_tr, y_tr, rng.uniform(0.06, 0.92, size=n)) for _ in range(n)]
            ms_n_preds = filter_and_dedupe(ms_n_cands, u_val, y_val, u_pre, u_post)
            rows["ms_n"].append(eval_method(ms_n_preds, true_mat, y_obs_list, rng))

            # 3. Random multi-start (5x budget = 5n starts).
            ms_5n_cands = ms_n_cands + [fit_cascade(u_tr, y_tr, rng.uniform(0.06, 0.92, size=n)) for _ in range(4 * n)]
            ms_5n_preds = filter_and_dedupe(ms_5n_cands, u_val, y_val, u_pre, u_post)
            rows["ms_5n"].append(eval_method(ms_5n_preds, true_mat, y_obs_list, rng))

        blk = {"n": n, "oracle_crps": float(np.mean(rows["oracle_crps"]))}
        for mname in ["ghostswap", "ms_n", "ms_5n"]:
            d = {}
            for k in ["kept", "recall", "precision", "gap", "crps"]:
                vals = [r[k] for r in rows[mname]]
                d[f"{k}_mean"] = float(np.mean(vals))
                d[f"{k}_ci95"] = float(1.96 * np.std(vals, ddof=1) / np.sqrt(len(vals)))
            blk[mname] = d
        summary[str(n)] = blk
        print(
            f"  n={n} (ora CRPS={blk['oracle_crps']:.4f}) | "
            f"GS R={blk['ghostswap']['recall_mean']:.2f} P={blk['ghostswap']['precision_mean']:.2f} CRPS={blk['ghostswap']['crps_mean']:.4f} | "
            f"ms({n}) R={blk['ms_n']['recall_mean']:.2f} CRPS={blk['ms_n']['crps_mean']:.4f} | "
            f"ms({5*n}) R={blk['ms_5n']['recall_mean']:.2f} CRPS={blk['ms_5n']['crps_mean']:.4f}"
        )

    out_path = ROOT / "results" / "11_scaling_swap_vs_multistart.json"
    out_path.write_text(json.dumps({"benchmark": "GhostSwap 11 (O(n) Swap-and-Polish vs multi-start scaling)", "summary": summary}, indent=2), encoding="utf-8")
    _write_svg(ROOT / "results" / "figures" / "13_scaling_swap_vs_multistart.svg", summary)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
