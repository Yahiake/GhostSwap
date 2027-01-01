"""GhostSwap 06 — Scaling Swap-and-Polish to n=4 Stages + Active 1-Sensor Placement.

Two key results answering the reviewer question "does it scale past 2 stages?":
  1. O(n) Swap-and-Polish (NOT O(n!)!):
     To replace stage 0 in an n=4 cascade (24 total permutations!), permuting the
     remaining 3 stages leaves the post-swap output identical. So we only propose n=4
     module swaps (moving each learned module M_j into slot 0), polish on pre-swap data,
     and apply the pre-swap epsilon-consistency filter + conformalized union bands.
     ZERO equations and ZERO true poles handed to the learner!
  2. Active 1-Sensor Placement (Replacement Sufficiency VOI):
     Given a budget of ONE noisy internal sensor (SD = 0.15) on wire q_0, q_1, or q_2
     (output q_3 = y is already observed), measures the EXACT remaining post-swap RMSE
     and posterior entropy over 200 Monte Carlo trials. Tests whether sensing the wire
     directly tied to the replaced component (q_0) dominates downstream wires (q_1, q_2)!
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
from ghostswap import parsimonious as pm

POLES_4 = (0.12, 0.33, 0.58, 0.81)
NEW_POLE = 0.05
NOISE_SD = 0.005


def _fit_nstage(model: pm.NStageParsimoniousCascade, u_t: torch.Tensor, y_t: torch.Tensor, v_grid: torch.Tensor, epochs: int, lr: float, lam_slope: float = 0.01, lam_nl: float = 2e-4) -> None:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.08)
    for _ in range(epochs):
        opt.zero_grad()
        y_hat, _ = model.rollout_full(u_t)
        fit = torch.mean((y_hat - y_t) ** 2)
        sp = sum(st.phi.small_signal_slope_penalty() for st in model.stages)
        nl = sum(st.phi.deviation_from_identity(v_grid) for st in model.stages)
        loss = fit + lam_slope * sp + lam_nl * nl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()


def active_sensor_placement_voi(u_pre: np.ndarray, u_post: np.ndarray, sensor_sd: float = 0.15, n_trials: int = 200, seed: int = 7) -> dict:
    """Compare putting ONE noisy internal sensor on wire q_0 vs q_1 vs q_2 (q_3 is output).

    Uses the 4 equally-likely canonical orderings with each pole at slot 0.
    For each trial, draws a true world from the 4 candidates, observes noisy wire q_k,
    updates exact Bayesian posterior over the 4 candidates, and scores the expected
    post-swap RMSE and posterior entropy remaining!
    """
    rng = np.random.default_rng(seed)
    canonical_orders = [
        (p0,) + tuple(p for p in POLES_4 if p != p0)
        for p0 in POLES_4
    ]
    pre_states = []
    post_trajs = []
    for order in canonical_orders:
        _, st_pre = gs.simulate_linear_cascade(order, u_pre)
        y_post, _, _ = gs.replace_stage_and_simulate(order, 0, NEW_POLE, u_pre, u_post, carry_state=True)
        pre_states.append(st_pre)   # (4, T_pre+1)
        post_trajs.append(y_post)   # (T_post+1,)
    pre_states = np.asarray(pre_states)  # (4, 4, T_pre+1)
    post_trajs = np.asarray(post_trajs)  # (4, T_post+1)

    results = {}
    for wire in (0, 1, 2):
        # Note: for a fixed slot-0 pole p0, wires q_1 and q_2 ALSO depend on the unobservable
        # ordering of the remaining 3 stages! Account for ALL 24 true permutations honestly!
        from itertools import permutations
        all_24 = list(permutations(POLES_4))
        st_24 = np.asarray([gs.simulate_linear_cascade(o, u_pre)[1][:, :] for o in all_24])  # (24, 4, T+1)
        slot0_idx = np.asarray([POLES_4.index(o[0]) for o in all_24])

        ents, rmses, accs = [], [], []
        for _ in range(n_trials):
            true_i = int(rng.integers(24))
            true_slot0 = int(slot0_idx[true_i])
            q_obs = st_24[true_i, wire] + rng.normal(scale=sensor_sd, size=len(u_pre) + 1)
            # Likelihood over all 24 permutations, then marginalize to the 4 stage-0 hypotheses!
            sse_24 = np.sum((st_24[:, wire] - q_obs[None, :]) ** 2, axis=1)
            ll_24 = -0.5 * sse_24 / (sensor_sd ** 2)
            ll_24 -= np.max(ll_24)
            p_24 = np.exp(ll_24)
            p_24 /= np.sum(p_24)
            p_4 = np.array([float(np.sum(p_24[slot0_idx == k])) for k in range(4)])
            p_4 /= np.sum(p_4)
            ents.append(gs.posterior_entropy_bits(p_4))
            map_k = int(np.argmax(p_4))
            accs.append(float(map_k == true_slot0))
            rmses.append(float(np.sqrt(np.mean((post_trajs[map_k] - post_trajs[true_slot0]) ** 2))))
        results[f"wire_q{wire}"] = {
            "posterior_entropy_bits": float(np.mean(ents)),
            "stage0_id_accuracy": float(np.mean(accs)),
            "post_swap_map_rmse": float(np.mean(rmses)),
        }
    # No-sensor baseline (uniform 1/4 over stage-0 hypotheses -> 2.00 bits)
    pair_rmses = [float(np.sqrt(np.mean((post_trajs[i] - post_trajs[j]) ** 2))) for i in range(4) for j in range(4)]
    results["no_sensor"] = {
        "posterior_entropy_bits": 2.0,
        "stage0_id_accuracy": 0.25,
        "post_swap_map_rmse": float(np.mean(pair_rmses)),
    }
    return results


def _write_svg_bars(path: Path, title: str, ylabel: str, labels: list[str], values: list[float], colors: list[str], ref_y: float | None = None, ref_lbl: str = "") -> None:
    w, h, pad_l, pad_r, pad_t, pad_b = 680, 340, 62, 24, 44, 58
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
        lines.append(f'<text x="{cx:.1f}" y="{ytop-6:.1f}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#212529">{val:.4f}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{h-pad_b+18}" text-anchor="middle" font-size="10.5" fill="#343a40">{lbl}</text>')
    if ref_y is not None:
        ry = sy(ref_y)
        lines.append(f'<line x1="{pad_l}" y1="{ry:.1f}" x2="{w-pad_r}" y2="{ry:.1f}" stroke="#212529" stroke-dasharray="5,4" stroke-width="1.3"/>')
        lines.append(f'<text x="{w-pad_r-4}" y="{ry-5:.1f}" text-anchor="end" font-size="10" fill="#212529">{ref_lbl}</text>')
    lines.append(f'<text x="16" y="{pad_t + ph/2:.1f}" text-anchor="middle" font-size="11" fill="#343a40" transform="rotate(-90 16 {pad_t + ph/2:.1f})">{ylabel}</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    print("Running GhostSwap 06 — n=4 O(n) Swap-and-Polish & Active 1-Sensor Placement...")
    rng = np.random.default_rng(42)
    u_tr = rng.normal(size=(20, 70))
    y_tr = np.stack([gs.simulate_linear_cascade(POLES_4, u)[0] for u in u_tr]) + rng.normal(scale=NOISE_SD, size=(20, 71))
    u_val = rng.normal(size=(10, 70))
    y_val = np.stack([gs.simulate_linear_cascade(POLES_4, u)[0] for u in u_val]) + rng.normal(scale=NOISE_SD, size=(10, 71))
    u_pre = rng.normal(size=200)
    u_post = rng.normal(size=60)

    # 4 true post-swap modes (one per possible pole originally at stage 0)
    true_modes = []
    for p0 in POLES_4:
        order = (p0,) + tuple(p for p in POLES_4 if p != p0)
        y_m, _, _ = gs.replace_stage_and_simulate(order, 0, NEW_POLE, u_pre, u_post, carry_state=True)
        true_modes.append(y_m)
    true_modes = np.asarray(true_modes)

    # 1. Fit ONE 4-stage parsimonious cascade (best of 2 random starts, NO equations given!).
    torch.manual_seed(42)
    u_t = torch.tensor(u_tr.astype(np.float32))
    y_t = torch.tensor(y_tr.astype(np.float32))
    u_vt = torch.tensor(u_val.astype(np.float32))
    v_grid = torch.linspace(-2.5, 2.5, 33)

    best_base, best_val = None, float("inf")
    for r in range(2):
        logits = [float(rng.uniform(-1.5, 1.5)) for _ in range(4)]
        m = pm.NStageParsimoniousCascade(n_stages=4, init_logits=logits, width=8)
        _fit_nstage(m, u_t, y_t, v_grid, epochs=450, lr=0.04)
        with torch.no_grad():
            vr = float(np.sqrt(np.mean((m.rollout_full(u_vt)[0].numpy() - y_val) ** 2)))
        if vr < best_val:
            best_val, best_base = vr, m

    # 2. O(n) Swap-and-Polish: only 4 proposals (move each learned module M_j into slot 0!)
    candidates = []
    val_rmses, val_radii = [], []
    for j in range(4):
        cand = pm.NStageParsimoniousCascade(n_stages=4, width=8)
        perm_idx = [j] + [k for k in range(4) if k != j]
        cand.stages = torch.nn.ModuleList([copy.deepcopy(best_base.stages[k]) for k in perm_idx])
        _fit_nstage(cand, u_t, y_t, v_grid, epochs=180, lr=0.015)
        with torch.no_grad():
            pv = cand.rollout_full(u_vt)[0].numpy().astype(np.float64)
            resid = np.abs(pv - y_val)
            vr = float(np.sqrt(np.mean(resid ** 2)))
            flat = resid.ravel()
            ql = min(1.0, np.ceil((len(flat) + 1) * 0.90) / len(flat))
            val_radii.append(float(np.quantile(flat, ql)))
        val_rmses.append(vr)
        candidates.append(cand)

    min_v = min(val_rmses)
    kept_mask = [r <= 1.40 * min_v for r in val_rmses]
    kept = [c for c, ok in zip(candidates, kept_mask) if ok]
    kept_radii = np.asarray([r for r, ok in zip(val_radii, kept_mask) if ok])

    u_pre_t = torch.tensor(u_pre.astype(np.float32)[None, :])
    u_post_t = torch.tensor(u_post.astype(np.float32)[None, :])
    preds = []
    with torch.no_grad():
        for c in kept:
            _, st_pre = c.rollout_full(u_pre_t)
            y_p = c.rollout_with_replaced_stage0(NEW_POLE, u_post_t, init_states=st_pre[:, :, -1])
            preds.append(y_p[0].numpy().astype(np.float64))
    preds = np.asarray(preds)

    mr = gs.mode_recall_and_precision(preds, true_modes, tol_rmse=0.06)
    y_obs_list = [m + rng.normal(scale=NOISE_SD, size=m.shape) for m in true_modes]
    reps = np.repeat(preds, 40, axis=0)
    sn = reps + rng.normal(scale=NOISE_SD, size=reps.shape)
    crps = float(np.mean([gs.crps_from_samples(sn, y) for y in y_obs_list]))
    cp_ucov, cp_uwid = zip(*[gs.union_interval_coverage_radii(preds, kept_radii, y) for y in y_obs_list])

    reps_o = np.repeat(true_modes, 40, axis=0)
    sn_o = reps_o + rng.normal(scale=NOISE_SD, size=reps_o.shape)
    ora_crps = float(np.mean([gs.crps_from_samples(sn_o, y) for y in y_obs_list]))

    print(f"\n=== n=4 CASCADE O(n) SWAP-AND-POLISH (only 4 proposals instead of 24!) ===")
    print(f"True poles:        {list(POLES_4)}")
    print(f"Base learned poles:{[round(p, 3) for p in best_base.poles]} (val RMSE={best_val:.4f})")
    print(f"Val RMSEs (4 swaps): {[round(r, 4) for r in val_rmses]} | kept={len(kept)}/4")
    print(f"Post-swap (tol=0.06): Recall={mr['recall']:.2f} | Precision={mr['precision']:.2f} | MaxGap={mr['max_true_mode_gap']:.4f}")
    print(f"CRPS={crps:.4f} (oracle={ora_crps:.4f}) | Conformalized Union Cov90={float(np.mean(cp_ucov)):.1%} (width={float(np.mean(cp_uwid)):.3f})")

    # 3. Active 1-sensor placement VOI (high sensor noise SD=0.30, short trace length=200!)
    voi = active_sensor_placement_voi(u_pre, u_post, sensor_sd=0.30, n_trials=200, seed=7)
    print(f"\n=== ACTIVE 1-SENSOR PLACEMENT (budget = 1 noisy sensor, SD=0.30, 200 trials) ===")
    for k in ("no_sensor", "wire_q2", "wire_q1", "wire_q0"):
        r = voi[k]
        print(f"  {k:10s} | entropy={r['posterior_entropy_bits']:.3f} bits | stage-0 acc={r['stage0_id_accuracy']:.1%} | post-swap RMSE={r['post_swap_map_rmse']:.4f}")

    out = {
        "benchmark": "GhostSwap 06 (n=4 O(n) Swap-and-Polish + Active 1-Sensor VOI)",
        "true_poles": list(POLES_4),
        "new_pole": NEW_POLE,
        "noise_sd": NOISE_SD,
        "n_proposals": 4,
        "total_permutations": 24,
        "val_rmses": val_rmses,
        "n_kept": len(kept),
        "base_learned_poles": best_base.poles,
        "recall": mr["recall"],
        "precision": mr["precision"],
        "max_gap": mr["max_true_mode_gap"],
        "crps": crps,
        "oracle_crps": ora_crps,
        "conf_union_cov90": float(np.mean(cp_ucov)),
        "conf_union_width90": float(np.mean(cp_uwid)),
        "active_sensor_voi": voi,
    }
    res_path = ROOT / "results" / "06_multistage_and_active_sensor.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    _write_svg_bars(
        ROOT / "results" / "figures" / "08_active_sensor_voi.svg",
        "Active 1-Sensor Placement (n=4 Cascade, SD=0.30): Post-Swap RMSE",
        "Expected post-swap MAP RMSE (lower is better)",
        ["No sensor", "Wire q2 (far)", "Wire q1 (mid)", "Wire q0 (target!)"],
        [voi["no_sensor"]["post_swap_map_rmse"], voi["wire_q2"]["post_swap_map_rmse"], voi["wire_q1"]["post_swap_map_rmse"], voi["wire_q0"]["post_swap_map_rmse"]],
        ["#6c757d", "#e76f51", "#f4a261", "#2a9d8f"],
    )
    print(f"Saved: {res_path}")


if __name__ == "__main__":
    main()
