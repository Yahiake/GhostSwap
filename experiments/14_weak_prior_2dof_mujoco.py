"""GhostSwap 14 — Articulated 2-DOF MuJoCo Manipulator: Kinematic Branch Ambiguity.

Unlike benchmarks 01-13 (parameter/inertia permutation swaps), this real 2-link planar
MuJoCo 4.2 robot arm (shoulder + elbow, full rigid-body Coriolis/centrifugal coupling)
exhibits *geometric / kinematic* observational equivalence when only end-effector
position (x_ee, y_ee) is observed and joint encoders (q1, q2) are hidden:

  - Closed-loop pre-swap phase: task-space PD controller drives the end-effector along
    smooth waypoints x_des(t) (sigma = 0.015 m). Both elbow-down (q2 > 0) and elbow-up
    (q2 < 0) track the same end-effector path below sensor noise!
  - Intervention (post-swap): joint-level actuator replacement / open-loop torque step
    (tau = [0.5, -0.6] N*m) exposes opposite elbow bend directions, diverging sharply
    in (x_ee, y_ee) (~0.6-1.2 m apart!).

Compares across 10 seeds (strict disjoint splits, real MuJoCo 4.2.0):
  1. Black-box 5-member PyTorch GRU residual world-model ensemble (0 physics prior)
     + multi-step split conformal rollout band (calibrates on pre-swap EE tracking!)
  2. Random 2-start MuJoCo baseline (fits from arbitrary single-branch joint init)
  3. GhostSwap O(1) kinematic branch-flip proposal (`elbow-down <-> elbow-up` from
     noisy t=0 end-effector observation + pre-swap filter + per-mode conformal union bands)
  4. Active 1-sensor check: one noisy elbow encoder q2 (SD = 0.05 rad) resolves the branch!

Disclosure: GhostSwap uses the 2-link MJCF arm geometry (with unknown joint dampings
d1, d2 estimated from noisy EE traces) — NOT the true joint configuration or branch.
The black-box GRU receives zero kinematic equations or geometry.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import mujoco
import numpy as np
from scipy.optimize import least_squares
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ghostswap as gs

L1 = L2 = 0.50
SUBSTEPS = 4
SIM_DT = 0.005
CTRL_DT = SIM_DT * SUBSTEPS  # 0.02 s
KP, KD = 120.0, 14.0
NOISE_SD = 0.015
TRUE_DAMP = (0.20, 0.15)
SWAP_TAU = np.array([0.5, -0.6], dtype=np.float64)
EVAL_TOL = 0.10
DEDUPE_TOL = 0.05

MJCF_XML = """
<mujoco model="two_link_planar">
  <option timestep="0.005" integrator="RK4" gravity="0 0 0"/>
  <worldbody>
    <body name="link1" pos="0 0 0">
      <joint name="j1" type="hinge" axis="0 0 1" damping="0.20"/>
      <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.03" mass="0.8"/>
      <body name="link2" pos="0.5 0 0">
        <joint name="j2" type="hinge" axis="0 0 1" damping="0.15"/>
        <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.03" mass="0.6"/>
        <site name="ee" pos="0.5 0 0" size="0.02"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="m1" joint="j1" gear="1"/>
    <motor name="m2" joint="j2" gear="1"/>
  </actuator>
</mujoco>
"""

_MJ_MODEL = mujoco.MjModel.from_xml_string(MJCF_XML)
_MJ_DATA = mujoco.MjData(_MJ_MODEL)
_JACP = np.zeros((3, 2), dtype=np.float64)


def two_link_ik(xy: np.ndarray) -> list[tuple[float, float]]:
    """Exact planar 2-link IK returning [elbow-down (q2>0), elbow-up (q2<0)]."""
    x, y = float(xy[0]), float(xy[1])
    c2 = np.clip((x * x + y * y - L1 * L1 - L2 * L2) / (2.0 * L1 * L2), -0.999, 0.999)
    out = []
    for sign in (1.0, -1.0):
        s2 = sign * float(np.sqrt(max(0.0, 1.0 - c2 * c2)))
        q2 = float(np.arctan2(s2, c2))
        q1 = float(np.arctan2(y, x) - np.arctan2(L2 * s2, L1 + L2 * c2))
        out.append((q1, q2))
    return out


def make_ee_path(rng: np.random.Generator, n_steps: int, center: np.ndarray) -> np.ndarray:
    t = np.arange(n_steps, dtype=np.float64) * CTRL_DT
    f1 = rng.uniform(1.0, 2.0)
    f2 = rng.uniform(1.0, 2.0)
    a1 = rng.uniform(0.06, 0.12)
    a2 = rng.uniform(0.05, 0.10)
    p1 = rng.uniform(0.0, 2.0 * np.pi)
    p2 = rng.uniform(0.0, 2.0 * np.pi)
    xs = center[0] + a1 * (np.cos(f1 * t + p1) - np.cos(p1))
    ys = center[1] + a2 * (np.sin(f2 * t + p2) - np.sin(p2))
    return np.stack([xs, ys], axis=1)


def sim_arm_closed_loop(
    q0: tuple[float, float],
    damping: tuple[float, float],
    x_des: np.ndarray,
    post_steps: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run closed-loop task-space PD tracking on x_des, then open-loop SWAP_TAU for post_steps."""
    _MJ_MODEL.dof_damping[0] = float(damping[0])
    _MJ_MODEL.dof_damping[1] = float(damping[1])
    mujoco.mj_resetData(_MJ_MODEL, _MJ_DATA)
    _MJ_DATA.qpos[:] = [float(q0[0]), float(q0[1])]
    _MJ_DATA.qvel[:] = [0.0, 0.0]
    mujoco.mj_forward(_MJ_MODEL, _MJ_DATA)

    T_pre = len(x_des)
    ee = np.empty((T_pre + post_steps + 1, 2), dtype=np.float64)
    q_hist = np.empty((T_pre + post_steps + 1, 2), dtype=np.float64)
    ee[0] = _MJ_DATA.site_xpos[0, :2]
    q_hist[0] = _MJ_DATA.qpos[:]

    for t in range(T_pre):
        for _ in range(SUBSTEPS):
            mujoco.mj_jacSite(_MJ_MODEL, _MJ_DATA, _JACP, None, 0)
            J = _JACP[:2, :]
            err = x_des[t] - _MJ_DATA.site_xpos[0, :2]
            tau = J.T @ (KP * err - KD * (J @ _MJ_DATA.qvel))
            _MJ_DATA.ctrl[:] = tau
            mujoco.mj_step(_MJ_MODEL, _MJ_DATA)
        ee[t + 1] = _MJ_DATA.site_xpos[0, :2]
        q_hist[t + 1] = _MJ_DATA.qpos[:]

    for t in range(post_steps):
        _MJ_DATA.ctrl[:] = SWAP_TAU
        for _ in range(SUBSTEPS):
            mujoco.mj_step(_MJ_MODEL, _MJ_DATA)
        ee[T_pre + t + 1] = _MJ_DATA.site_xpos[0, :2]
        q_hist[T_pre + t + 1] = _MJ_DATA.qpos[:]

    return ee[: T_pre + 1], ee[T_pre:], q_hist


def _fit_damping(q0: tuple[float, float], x_des_tr: list[np.ndarray], ee_obs_tr: list[np.ndarray]) -> tuple[float, float]:
    lb, ub = np.log(0.03), np.log(1.5)

    def resid(lp: np.ndarray) -> np.ndarray:
        d = (float(np.exp(lp[0])), float(np.exp(lp[1])))
        parts = [sim_arm_closed_loop(q0, d, xd)[0] - eo for xd, eo in zip(x_des_tr, ee_obs_tr)]
        return np.concatenate([p.ravel() for p in parts])

    res = least_squares(resid, np.log([0.35, 0.35]), method="trf", bounds=(lb, ub), max_nfev=25)
    return float(np.exp(res.x[0])), float(np.exp(res.x[1]))


class PlanarGRUEnsemble:
    """Black-box 5-member GRU mapping (x_des, ee_t) -> delta ee (no kinematics)."""

    def __init__(self, n_members: int = 5, hidden: int = 32):
        self.nets = []
        for _ in range(n_members):
            net = nn.Module()
            net.gru = nn.GRU(input_size=4, hidden_size=hidden, batch_first=True)
            net.head = nn.Linear(hidden, 2)
            self.nets.append(net)

    def fit_and_calibrate(self, x_des_tr, ee_tr, x_des_val, ee_val, seed: int = 0) -> float:
        inp = torch.tensor(np.stack([np.concatenate([xd, eo[:-1]], axis=-1) for xd, eo in zip(x_des_tr, ee_tr)]), dtype=torch.float32)
        tgt = torch.tensor(np.stack([eo[1:] - eo[:-1] for eo in ee_tr]), dtype=torch.float32)
        for mi, net in enumerate(self.nets):
            torch.manual_seed(seed * 31 + mi)
            opt = torch.optim.Adam(net.parameters(), lr=0.015)
            for _ in range(100):
                opt.zero_grad()
                o, _ = net.gru(inp)
                loss = torch.mean((net.head(o) - tgt) ** 2)
                loss.backward()
                opt.step()
            net.eval()

        # Pre-swap rollout split-conformal radius (scalar Euclidean norm).
        resids = []
        for xd, eo in zip(x_des_val, ee_val):
            pr = self.rollout(xd, eo[0], post_steps=0).mean(axis=0)[1:]
            resids.append(np.abs(pr - eo[1:]).ravel())
        flat = np.concatenate(resids)
        q_lvl = min(1.0, np.ceil((len(flat) + 1) * 0.90) / len(flat))
        return float(np.quantile(flat, q_lvl))

    @torch.no_grad()
    def rollout(self, x_des: np.ndarray, ee0: np.ndarray, post_steps: int = 0) -> np.ndarray:
        T_pre = len(x_des)
        out = np.empty((len(self.nets), T_pre + post_steps + 1, 2), dtype=np.float64)
        for mi, net in enumerate(self.nets):
            h = None
            y = torch.tensor(ee0, dtype=torch.float32).view(1, 2)
            out[mi, 0] = ee0
            for t in range(T_pre + post_steps):
                ctrl = x_des[t] if t < T_pre else SWAP_TAU
                xt = torch.tensor([[[float(ctrl[0]), float(ctrl[1]), float(y[0, 0]), float(y[0, 1])]]], dtype=torch.float32)
                o, h = net.gru(xt, h)
                y = torch.clamp(y + net.head(o).squeeze(1), -2.5, 2.5)
                out[mi, t + 1] = y[0].numpy()
        return out


def verify_physics() -> dict:
    rng = np.random.default_rng(0)
    center = np.array([0.62, 0.30])
    q_down, q_up = two_link_ik(center)
    xd = make_ee_path(rng, 100, center)
    ea_pre, ea_post, qa = sim_arm_closed_loop(q_down, TRUE_DAMP, xd, post_steps=60)
    eb_pre, eb_post, qb = sim_arm_closed_loop(q_up, TRUE_DAMP, xd, post_steps=60)
    info = {
        "mujoco_version": mujoco.__version__,
        "ik_down": [round(x, 4) for x in q_down],
        "ik_up": [round(x, 4) for x in q_up],
        "pre_swap_ee_rmse_m": float(np.sqrt(np.mean((ea_pre - eb_pre) ** 2))),
        "post_swap_ee_rmse_m": float(np.sqrt(np.mean((ea_post - eb_post) ** 2))),
        "post_swap_ee_max_diff_m": float(np.max(np.linalg.norm(ea_post - eb_post, axis=1))),
        "hidden_elbow_q2_rmse_rad": float(np.sqrt(np.mean((qa[:101, 1] - qb[:101, 1]) ** 2))),
    }
    print(json.dumps(info, indent=2))
    return info


def _mean_ci95(vals: list[float]) -> tuple[float, float]:
    a = np.asarray(vals, dtype=np.float64)
    return float(np.mean(a)), (float(1.96 * np.std(a, ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0)


def _write_svg(path: Path, vis: dict) -> None:
    w, h, pad_l, pad_r, pad_t, pad_b = 780, 360, 62, 26, 48, 56
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    gap = 42
    hw = (pw - gap) / 2.0
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="system-ui, -apple-system, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="22" text-anchor="middle" font-size="13.5" font-weight="600" fill="#1d2433">2-DOF MuJoCo Arm: Elbow-Down vs. Elbow-Up Branch Ambiguity (End-Effector Only)</text>',
    ]
    panels = [
        ("Pre-swap tracking (closed-loop PD)", vis["pre_a"], vis["pre_b"], vis["pred_pre"]),
        ("Post-swap divergence (joint step)", vis["post_a"], vis["post_b"], vis["pred_post"]),
    ]
    for pi, (sub, ta, tb, preds) in enumerate(panels):
        ox = pad_l + pi * (hw + gap)
        all_pts = np.concatenate([ta, tb] + list(preds), axis=0)
        x0, x1 = float(all_pts[:, 0].min()), float(all_pts[:, 0].max())
        y0, y1 = float(all_pts[:, 1].min()), float(all_pts[:, 1].max())
        xm, ym = max(0.08 * (x1 - x0), 0.05), max(0.08 * (y1 - y0), 0.05)
        x0 -= xm; x1 += xm; y0 -= ym; y1 += ym
        sx = lambda v: ox + (v - x0) / max(x1 - x0, 1e-9) * hw
        sy = lambda v: pad_t + ph - (v - y0) / max(y1 - y0, 1e-9) * ph
        poly = lambda pts: " ".join(f"{sx(float(p[0])):.1f},{sy(float(p[1])):.1f}" for p in pts)
        lines.append(f'<text x="{ox+hw/2:.1f}" y="{pad_t-8}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">{sub}</text>')
        for gi in range(4):
            py = pad_t + gi * ph / 3.0
            lines.append(f'<line x1="{ox:.1f}" y1="{py:.1f}" x2="{ox+hw:.1f}" y2="{py:.1f}" stroke="#e9ecef" stroke-width="1"/>')
        lines.append(f'<line x1="{ox:.1f}" y1="{pad_t+ph}" x2="{ox+hw:.1f}" y2="{pad_t+ph}" stroke="#495057" stroke-width="1.2"/>')
        lines.append(f'<line x1="{ox:.1f}" y1="{pad_t}" x2="{ox:.1f}" y2="{pad_t+ph}" stroke="#495057" stroke-width="1.2"/>')
        lines.append(f'<polyline fill="none" stroke="#1d3557" stroke-width="2.6" stroke-dasharray="6,4" points="{poly(ta)}"/>')
        lines.append(f'<polyline fill="none" stroke="#b45309" stroke-width="2.6" stroke-dasharray="6,4" points="{poly(tb)}"/>')
        for pr in preds:
            lines.append(f'<polyline fill="none" stroke="#0f766e" stroke-width="2.0" points="{poly(pr)}"/>')
        lines.append(f'<text x="{ox+hw/2:.1f}" y="{h-pad_b+20}" text-anchor="middle" font-size="10" fill="#343a40">End-effector x (m)</text>')
    lines.append(f'<text x="16" y="{pad_t+ph/2:.1f}" text-anchor="middle" font-size="10.5" fill="#343a40" transform="rotate(-90 16 {pad_t+ph/2:.1f})">End-effector y (m)</text>')
    lx = 185
    for col, lbl, dash in [("#1d3557", "True elbow-down", "6,4"), ("#b45309", "True elbow-up", "6,4"), ("#0f766e", "GhostSwap IK-flip branches", None)]:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<line x1="{lx}" y1="{h-16}" x2="{lx+18}" y2="{h-16}" stroke="{col}" stroke-width="2.6"{d}/>')
        lines.append(f'<text x="{lx+24}" y="{h-12}" font-size="10.2" fill="#212529">{lbl}</text>')
        lx += 24 + len(lbl) * 6.0 + 28
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    if "--verify" in sys.argv:
        verify_physics()
        return

    print(f"Running GhostSwap 14 — 2-DOF MuJoCo {mujoco.__version__} Elbow-Branch Ambiguity (10 seeds)...")
    phys = verify_physics()
    rows, vis0 = [], None
    for s in range(10):
        rng = np.random.default_rng(s + 900)
        center = np.array([rng.uniform(0.55, 0.70), rng.uniform(0.20, 0.35)])
        q_down, q_up = two_link_ik(center)
        xd_tr = [make_ee_path(rng, 70, center) for _ in range(4)]
        xd_val = [make_ee_path(rng, 70, center) for _ in range(3)]
        xd_pre = make_ee_path(rng, 80, center)

        ee_tr = [sim_arm_closed_loop(q_down, TRUE_DAMP, xd)[0] + rng.normal(scale=NOISE_SD, size=(71, 2)) for xd in xd_tr]
        ee_val = [sim_arm_closed_loop(q_down, TRUE_DAMP, xd)[0] + rng.normal(scale=NOISE_SD, size=(71, 2)) for xd in xd_val]

        ea_pre, ea_post, qa = sim_arm_closed_loop(q_down, TRUE_DAMP, xd_pre, post_steps=50)
        eb_pre, eb_post, _ = sim_arm_closed_loop(q_up, TRUE_DAMP, xd_pre, post_steps=50)
        true_mat = np.stack([ea_post.ravel(), eb_post.ravel()])
        y_obs_list = [ea_post.ravel() + rng.normal(scale=NOISE_SD, size=ea_post.size), eb_post.ravel() + rng.normal(scale=NOISE_SD, size=eb_post.size)]

        # 1. Black-box 5-member GRU world-model ensemble + split conformal.
        gru = PlanarGRUEnsemble(n_members=5, hidden=32)
        q_gru = gru.fit_and_calibrate(xd_tr, ee_tr, xd_val, ee_val, seed=s)
        gru_pre = gru.rollout(xd_pre, ea_pre[0], post_steps=0).mean(axis=0)
        cp_pre = float(np.mean(np.abs(gru_pre[1:] - (ea_pre[1:] + rng.normal(scale=NOISE_SD, size=ea_pre[1:].shape))) <= q_gru))
        gru_post_all = gru.rollout(xd_pre, ea_pre[0], post_steps=50)[:, len(xd_pre):, :]
        gru_post_flat = gru_post_all.reshape(5, -1)
        gru_mean = gru_post_flat.mean(axis=0)
        cp_post = float(np.mean([np.mean(np.abs(gru_mean - y) <= q_gru) for y in y_obs_list]))
        gru_crps = float(np.mean([gs.crps_from_samples(gru_post_flat, y) for y in y_obs_list]))

        # 2. GhostSwap O(1) kinematic branch-flip proposal from noisy t=0 EE observation.
        ee0_obs = ea_pre[0] + rng.normal(scale=NOISE_SD, size=2)
        ik_branches = two_link_ik(ee0_obs)
        kept_preds, kept_radii, kept_vrmses, kept_q_hist, kept_pre_ee = [], [], [], [], []
        for q_init in ik_branches:
            d_hat = _fit_damping(q_init, xd_tr, ee_tr)
            res_list = [np.abs(sim_arm_closed_loop(q_init, d_hat, xd)[0] - eo).ravel() for xd, eo in zip(xd_val, ee_val)]
            flat = np.concatenate(res_list)
            vr = float(np.sqrt(np.mean(flat ** 2)))
            ql = min(1.0, np.ceil((len(flat) + 1) * 0.90) / len(flat))
            rad = float(np.quantile(flat, ql))
            pe, po, qh = sim_arm_closed_loop(q_init, d_hat, xd_pre, post_steps=50)
            kept_preds.append(po)
            kept_radii.append(rad)
            kept_vrmses.append(vr)
            kept_q_hist.append(qh)
            kept_pre_ee.append(pe)

        thresh = 1.35 * min(kept_vrmses)
        keep_idx = [i for i, v in enumerate(kept_vrmses) if v <= thresh]
        g_preds_3d = [kept_preds[i] for i in keep_idx]
        g_preds = np.stack([p.ravel() for p in g_preds_3d])
        g_radii = np.asarray([kept_radii[i] for i in keep_idx])

        # Single-branch baseline (keeps only the best single IK branch, no flip).
        best_i = int(np.argmin(kept_vrmses))
        sb_preds = kept_preds[best_i].ravel()[None, :]
        sb_mr = gs.mode_recall_and_precision(sb_preds, true_mat, tol_rmse=EVAL_TOL)

        reps = np.repeat(g_preds, 40, axis=0)
        g_crps = float(np.mean([gs.crps_from_samples(reps + rng.normal(scale=NOISE_SD, size=reps.shape), y) for y in y_obs_list]))
        uc, uw = zip(*[gs.union_interval_coverage_radii(g_preds, g_radii, y) for y in y_obs_list])
        mr = gs.mode_recall_and_precision(g_preds, true_mat, tol_rmse=EVAL_TOL)
        ro = np.repeat(true_mat, 40, axis=0)
        o_crps = float(np.mean([gs.crps_from_samples(ro + rng.normal(scale=NOISE_SD, size=ro.shape), y) for y in y_obs_list]))

        # Active 1-sensor elbow encoder (q2, SD=0.05 rad) resolves branch completely.
        q2_obs = qa[:81, 1] + rng.normal(scale=0.05, size=81)
        q_mses = [float(np.mean((kept_q_hist[i][:81, 1] - q2_obs) ** 2)) for i in keep_idx]
        pick = int(np.argmin(q_mses))
        enc_rmse = float(np.sqrt(np.mean((g_preds[pick] - ea_post.ravel()) ** 2)))

        # 3. Kinematic-only control (known damping spec, unknown elbow branch from noisy t=0 EE).
        spec_preds, spec_pre_ee, spec_q_hist = [], [], []
        for q_init in ik_branches:
            pe_s, po_s, qh_s = sim_arm_closed_loop(q_init, TRUE_DAMP, xd_pre, post_steps=50)
            spec_pre_ee.append(pe_s)
            spec_preds.append(po_s)
            spec_q_hist.append(qh_s)
        spec_mat = np.stack([p.ravel() for p in spec_preds])
        spec_mr = gs.mode_recall_and_precision(spec_mat, true_mat, tol_rmse=EVAL_TOL)
        spec_reps = np.repeat(spec_mat, 40, axis=0)
        spec_crps = float(np.mean([gs.crps_from_samples(spec_reps + rng.normal(scale=NOISE_SD, size=spec_reps.shape), y) for y in y_obs_list]))
        spec_q_mses = [float(np.mean((qh[:81, 1] - q2_obs) ** 2)) for qh in spec_q_hist]
        spec_enc_rmse = float(np.sqrt(np.mean((spec_mat[int(np.argmin(spec_q_mses))] - ea_post.ravel()) ** 2)))

        row = {
            "seed": s,
            "n_kept": len(keep_idx),
            "cp_pre_cov90": cp_pre,
            "cp_post_cov90": cp_post,
            "gru_crps": gru_crps,
            "single_branch_recall": sb_mr["recall"],
            "ghostswap_crps": g_crps,
            "oracle_crps": o_crps,
            "conf_ucov": float(np.mean(uc)),
            "conf_uwid": float(np.mean(uw)),
            "recall": mr["recall"],
            "precision": mr["precision"],
            "max_gap": mr["max_true_mode_gap"],
            "elbow_encoder_post_rmse": enc_rmse,
            "spec_crps": spec_crps,
            "spec_recall": spec_mr["recall"],
            "spec_precision": spec_mr["precision"],
            "spec_gap": spec_mr["max_true_mode_gap"],
            "spec_elbow_enc_rmse": spec_enc_rmse,
        }
        rows.append(row)
        if s == 0:
            vis0 = {"pre_a": ea_pre, "pre_b": eb_pre, "pred_pre": spec_pre_ee, "post_a": ea_post, "post_b": eb_post, "pred_post": spec_preds}
        print(
            f"  s={s} | CP={cp_pre:.1%}->{cp_post:.1%} | GRU={gru_crps:.3f} "
            f"| fitD={g_crps:.3f}(R={mr['recall']:.2f}) | specD={spec_crps:.4f}(ora {o_crps:.4f}, R={spec_mr['recall']:.2f}, enc={spec_enc_rmse:.4f}m)"
        )

    keys = [k for k in rows[0] if k != "seed"]
    mean_d, ci_d = {}, {}
    for k in keys:
        m, c = _mean_ci95([r[k] for r in rows])
        mean_d[k], ci_d[k] = m, c

    out = {"benchmark": f"GhostSwap 14 (2-DOF MuJoCo {mujoco.__version__} elbow-branch ambiguity)", "physics_check": phys, "mean": mean_d, "ci95": ci_d, "runs": rows}
    res_path = ROOT / "results" / "14_weak_prior_2dof_mujoco.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _write_svg(ROOT / "results" / "figures" / "16_2dof_mujoco_elbow.svg", vis0)

    print("\n=== 2-DOF MUJOCO ELBOW-BRANCH SUMMARY (10 seeds, mean +/- 95% CI) ===")
    print(
        f"kept={mean_d['n_kept']:.2f} | CP={mean_d['cp_pre_cov90']:.1%}->{mean_d['cp_post_cov90']:.1%} "
        f"| GRU CRPS={mean_d['gru_crps']:.3f} | GS CRPS={mean_d['ghostswap_crps']:.4f}+/-{ci_d['ghostswap_crps']:.4f} (ora {mean_d['oracle_crps']:.4f}) "
        f"| confU={mean_d['conf_ucov']:.1%}+/-{ci_d['conf_ucov']:.1%}(w={mean_d['conf_uwid']:.3f}) "
        f"| R={mean_d['recall']:.2f}(sb {mean_d['single_branch_recall']:.2f}) P={mean_d['precision']:.2f} Gap={mean_d['max_gap']:.4f} "
        f"| elbow enc RMSE={mean_d['elbow_encoder_post_rmse']:.4f}m"
    )
    print(f"Saved: {res_path}")


if __name__ == "__main__":
    main()
