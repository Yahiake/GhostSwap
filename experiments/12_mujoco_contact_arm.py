"""GhostSwap 12 — Real MuJoCo Contact-Rich Benchmark: Flexible-Joint Arm + Bumper Collision.

A real MuJoCo 4.x rigid-body simulation of a 2-inertia harmonic-drive robot arm:
  - Motor rotor (`j_m`, hinge about z, armature=J_m, damping=b_m, enclosed / no contact)
  - Arm link    (`j_L`, hinge about z, armature=J_L, damping=b_L, collides with physical bumpers)
  - Compliant shaft: MuJoCo `<tendon><fixed>` spring-damper (k_s=6.0, d_s=0.40)
  - Physical obstacles: two box bumpers at +/- ~0.58 rad (MuJoCo contact solver, friction,
    compliant restitution via `solref="0.015 0.6"`, `timestep=0.005 s`, RK4, 4 substeps -> dt=0.02 s)

Why contact matters scientifically:
  - Free-space regime (no bumper contact): swapping (J_m, b_m) <-> (J_L, b_L) produces
    indistinguishable arm trajectories theta_L(t) inside MuJoCo (~1e-13 rad!), while
    hidden motor angles diverge sharply.
  - Contact-rich regime (physical collisions with the bumpers): contact impulse acts
    only on the arm link J_L, NOT the motor J_m, shattering observational equivalence
    through rigid-body collision!

Baselines evaluated (10 seeds/regime, strict disjoint train/val-cal/pre-test/post-test splits):
  1. 5-member PyTorch GRU residual world-model ensemble (temporal black-box baseline, no physics prior)
  2. Split conformal rollout band on the GRU ensemble
  3. 9-start random multi-start (`ms9`, no inertia-pair swap jump)
  4. GhostSwap O(1) inertia-pair swap + polish + dedupe + BOTH plain `confU` and
     pre-swap Gauss-Newton sensitivity-scaled conformal union bands (`sens_confU`)

Also logs active single-sensor placement: one noisy motor-side encoder theta_m (SD=0.05 rad)
in the free-space regime.

Disclosure: learner queries MuJoCo with the flexible-joint MJCF structure, coupling
datasheet (k_s, d_s), and bumper geometry — NOT the true inertias, dampings, or world.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from statistics import NormalDist
import mujoco
import numpy as np
from scipy.optimize import least_squares
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ghostswap as gs

SUBSTEPS = 4
SIM_DT = 0.005
CTRL_DT = SIM_DT * SUBSTEPS  # 0.02 s
NOISE_SD = 0.008
KS_TRUE, DS_TRUE = 6.0, 0.40
WORLD_A = (0.10, 0.15, 0.80, 0.60)  # (Jm, bm, JL, bL)
WORLD_B = (0.80, 0.60, 0.10, 0.15)
JM_NEW, BM_NEW = 0.03, 0.08
DEDUPE_TOL = 0.05
EVAL_TOL = 0.15
Z90 = NormalDist().inv_cdf(0.95)

MJCF_XML = """
<mujoco model="flex_joint_bumper">
  <option timestep="0.005" integrator="RK4" gravity="0 0 0"/>
  <default>
    <geom solref="0.015 0.6" solimp="0.9 0.95 0.001" friction="0.2 0.005 0.0001"/>
  </default>
  <worldbody>
    <body name="motor" pos="0 0 0">
      <joint name="j_m" type="hinge" axis="0 0 1" armature="0.10" damping="0.15"/>
      <geom type="cylinder" size="0.08 0.05" mass="1e-6" contype="0" conaffinity="0"/>
    </body>
    <body name="arm" pos="0 0 0">
      <joint name="j_L" type="hinge" axis="0 0 1" armature="0.80" damping="0.60"/>
      <geom name="arm_bar" type="capsule" fromto="0 0 0 0.50 0 0" size="0.03" mass="1e-6" contype="1" conaffinity="1"/>
    </body>
    <geom name="bumper_pos" type="box" pos="0.40 0.36 0" size="0.06 0.06 0.08" contype="1" conaffinity="1"/>
    <geom name="bumper_neg" type="box" pos="0.40 -0.36 0" size="0.06 0.06 0.08" contype="1" conaffinity="1"/>
  </worldbody>
  <tendon>
    <fixed name="flex_shaft" stiffness="6.0" damping="0.40" springlength="0">
      <joint joint="j_m" coef="1"/>
      <joint joint="j_L" coef="-1"/>
    </fixed>
  </tendon>
  <actuator>
    <motor name="servo_torque" joint="j_m" gear="1"/>
  </actuator>
</mujoco>
"""

# Reuse one compiled model + data pair per call pattern for fast MuJoCo-in-the-loop optimization.
_MJ_MODEL = mujoco.MjModel.from_xml_string(MJCF_XML)
_MJ_DATA = mujoco.MjData(_MJ_MODEL)


def ou_torque(rng: np.random.Generator, length: int, scale: float, rho: float = 0.92) -> np.ndarray:
    u = np.zeros(length, dtype=np.float64)
    s = np.sqrt(1.0 - rho * rho)
    for t in range(1, length):
        u[t] = rho * u[t - 1] + s * rng.normal()
    return u * scale


def sim_mujoco(
    params: tuple[float, float, float, float],
    u: np.ndarray,
    state0: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, int, tuple[np.ndarray, np.ndarray]]:
    """Step the compiled MuJoCo model with mutated inertias/dampings."""
    Jm, bm, JL, bL = params
    _MJ_MODEL.dof_armature[0] = Jm
    _MJ_MODEL.dof_armature[1] = JL
    _MJ_MODEL.dof_damping[0] = bm
    _MJ_MODEL.dof_damping[1] = bL
    mujoco.mj_resetData(_MJ_MODEL, _MJ_DATA)
    mujoco.mj_setConst(_MJ_MODEL, _MJ_DATA)
    if state0 is not None:
        _MJ_DATA.qpos[:] = state0[0]
        _MJ_DATA.qvel[:] = state0[1]
    mujoco.mj_forward(_MJ_MODEL, _MJ_DATA)

    T = len(u)
    tl = np.empty(T + 1, dtype=np.float64)
    tm = np.empty(T + 1, dtype=np.float64)
    tm[0] = _MJ_DATA.qpos[0]
    tl[0] = _MJ_DATA.qpos[1]
    ncon = 0
    for t in range(T):
        _MJ_DATA.ctrl[0] = float(u[t])
        for _ in range(SUBSTEPS):
            mujoco.mj_step(_MJ_MODEL, _MJ_DATA)
            ncon += int(_MJ_DATA.ncon)
        tm[t + 1] = _MJ_DATA.qpos[0]
        tl[t + 1] = _MJ_DATA.qpos[1]
    return tl, tm, ncon, (_MJ_DATA.qpos.copy(), _MJ_DATA.qvel.copy())


def sim_batch_load(params: tuple[float, float, float, float], u_batch: np.ndarray) -> np.ndarray:
    return np.stack([sim_mujoco(params, u)[0] for u in u_batch])


def _post_swap_rollout(params: tuple[float, float, float, float], u_pre: np.ndarray, u_post: np.ndarray) -> tuple[np.ndarray, int]:
    _, _, _, s_end = sim_mujoco(params, u_pre)
    sw = (JM_NEW, BM_NEW, params[2], params[3])
    tl_post, _, ncon, _ = sim_mujoco(sw, u_post, state0=s_end)
    return tl_post, ncon


def _fit_mj(u_tr: np.ndarray, tl_tr: np.ndarray, init: tuple[float, float, float, float], max_nfev: int = 55) -> tuple[float, float, float, float]:
    lb = np.log(np.array([0.02, 0.02, 0.02, 0.02]))
    ub = np.log(np.array([2.5, 2.5, 2.5, 2.5]))

    def resid(lp: np.ndarray) -> np.ndarray:
        v = np.exp(np.clip(lp, lb, ub))
        p = (float(v[0]), float(v[1]), float(v[2]), float(v[3]))
        preds = sim_batch_load(p, u_tr)
        if not np.all(np.isfinite(preds)) or np.max(np.abs(preds)) > 40.0:
            return np.full(tl_tr.size, 10.0)
        return (preds - tl_tr).ravel()

    x0 = np.clip(np.log(np.asarray(init, dtype=np.float64)), lb + 1e-4, ub - 1e-4)
    res = least_squares(resid, x0, method="trf", bounds=(lb, ub), max_nfev=max_nfev)
    v = np.exp(res.x)
    return (float(v[0]), float(v[1]), float(v[2]), float(v[3]))


def _dedupe(params_list, val_rmses, u_pre, u_post):
    order = np.argsort(val_rmses)
    kept_p, kept_preds = [], []
    for idx in order:
        p = params_list[int(idx)]
        pr, _ = _post_swap_rollout(p, u_pre, u_post)
        if not any(float(np.sqrt(np.mean((pr - kp) ** 2))) < DEDUPE_TOL for kp in kept_preds):
            kept_p.append(p)
            kept_preds.append(pr)
    return kept_p, np.stack(kept_preds)


def _eval_candidates(cands, u_val, tl_val, u_pre, u_post, rel_eps_tol: float = 1.30):
    vrmses = [float(np.sqrt(np.mean((sim_batch_load(p, u_val) - tl_val) ** 2))) for p in cands]
    thresh = rel_eps_tol * min(vrmses)
    ok_p = [cands[i] for i, v in enumerate(vrmses) if v <= thresh]
    ok_v = [v for v in vrmses if v <= thresh]
    kp, preds = _dedupe(ok_p, ok_v, u_pre, u_post)
    return kp, preds, len(ok_p)


def _fd_jac(fn, lp: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    y0 = fn(lp)
    d = len(lp)
    J = np.empty((*y0.shape, d), dtype=np.float64)
    for j in range(d):
        st = np.zeros(d, dtype=np.float64)
        st[j] = eps
        J[..., j] = (fn(lp + st) - fn(lp - st)) / (2.0 * eps)
    return J


def _radii_plain_and_sens(
    params: tuple[float, float, float, float],
    u_tr: np.ndarray,
    tl_tr: np.ndarray,
    u_val: np.ndarray,
    tl_val: np.ndarray,
    u_pre: np.ndarray,
    u_post: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    lp = np.log(np.asarray(params, dtype=np.float64))
    sim_pre = lambda x, ub: sim_batch_load(tuple(float(z) for z in np.exp(x)), ub)
    sim_post = lambda x: _post_swap_rollout(tuple(float(z) for z in np.exp(x)), u_pre, u_post)[0]

    pv = sim_pre(lp, u_val)
    resid_val = np.abs(pv - tl_val)
    sigma_hat = float(np.sqrt(np.mean(resid_val ** 2)))
    flat = resid_val.ravel()
    q_lvl = min(1.0, np.ceil((len(flat) + 1) * 0.90) / len(flat))
    r_plain_s = float(np.quantile(flat, q_lvl))

    J_tr = _fd_jac(lambda x: (sim_pre(x, u_tr) - tl_tr).ravel(), lp)
    cov = (sigma_hat ** 2) * np.linalg.inv(J_tr.T @ J_tr + 1e-6 * np.eye(4))
    J_pre = _fd_jac(lambda x: sim_pre(x, u_val), lp)
    v_pre = sigma_hat ** 2 + np.maximum(0.0, np.einsum("...i,ij,...j->...", J_pre, cov, J_pre))
    c_k = float(np.quantile((resid_val / np.sqrt(v_pre)).ravel(), q_lvl))

    J_post = _fd_jac(sim_post, lp)
    v_post = sigma_hat ** 2 + np.maximum(0.0, np.einsum("...i,ij,...j->...", J_post, cov, J_post))
    r_plain = np.full(v_post.shape, r_plain_s, dtype=np.float64)
    r_sens = c_k * np.sqrt(v_post)
    return r_plain, r_sens


class ResidualGRUWorldModel(nn.Module):
    """Black-box temporal residual GRU world model (no physics equations)."""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.gru = nn.GRU(input_size=2, hidden_size=hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(x_seq)
        return self.head(h).squeeze(-1)


def _train_gru_ensemble_with_conformal(
    u_tr: np.ndarray,
    tl_tr: np.ndarray,
    u_val: np.ndarray,
    tl_val: np.ndarray,
    n_members: int = 5,
    epochs: int = 120,
    seed: int = 0,
) -> tuple[list[ResidualGRUWorldModel], float]:
    torch.manual_seed(seed)
    inp_tr = torch.tensor(np.stack([u_tr, tl_tr[:, :-1]], axis=-1), dtype=torch.float32)
    tgt_tr = torch.tensor(tl_tr[:, 1:] - tl_tr[:, :-1], dtype=torch.float32)
    models = []
    for m in range(n_members):
        torch.manual_seed(seed * 17 + m)
        net = ResidualGRUWorldModel(hidden=32)
        opt = torch.optim.Adam(net.parameters(), lr=0.015)
        for _ in range(epochs):
            opt.zero_grad()
            loss = torch.mean((net(inp_tr) - tgt_tr) ** 2)
            loss.backward()
            opt.step()
        net.eval()
        models.append(net)

    # Multi-step rollout split-conformal radius on held-out pre-swap validation.
    resids = []
    for u, y in zip(u_val, tl_val):
        preds = _rollout_gru_ensemble(models, u, y0=float(y[0]))
        resids.append(np.abs(preds.mean(axis=0)[1:] - y[1:]))
    flat = np.concatenate(resids)
    q_lvl = min(1.0, np.ceil((len(flat) + 1) * 0.90) / len(flat))
    return models, float(np.quantile(flat, q_lvl))


@torch.no_grad()
def _rollout_gru_ensemble(models: list[ResidualGRUWorldModel], u: np.ndarray, y0: float) -> np.ndarray:
    T = len(u)
    out = np.empty((len(models), T + 1), dtype=np.float64)
    for mi, net in enumerate(models):
        h = None
        y = torch.tensor([[y0]], dtype=torch.float32)
        out[mi, 0] = y0
        for t in range(T):
            xt = torch.tensor([[[float(u[t]), float(y.item())]]], dtype=torch.float32)
            o, h = net.gru(xt, h)
            dy = net.head(o).squeeze(-1)
            y = torch.clamp(y + dy, -30.0, 30.0)
            out[mi, t + 1] = float(y.item())
    return out


def _mean_ci95(vals: list[float]) -> tuple[float, float]:
    a = np.asarray(vals, dtype=np.float64)
    return float(np.mean(a)), (float(1.96 * np.std(a, ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0)


def verify_physics() -> dict:
    rng = np.random.default_rng(0)
    u_free = ou_torque(rng, 200, 0.35)
    u_hit = ou_torque(rng, 200, 2.20)
    la, ma, nc_a, sa = sim_mujoco(WORLD_A, u_free)
    lb, mb, nc_b, sb = sim_mujoco(WORLD_B, u_free)
    la_h, _, nc_ha, _ = sim_mujoco(WORLD_A, u_hit)
    lb_h, _, nc_hb, _ = sim_mujoco(WORLD_B, u_hit)
    u_post = ou_torque(rng, 180, 0.80)
    ya_s, _, _, _ = sim_mujoco((JM_NEW, BM_NEW, WORLD_A[2], WORLD_A[3]), u_post, state0=sa)
    yb_s, _, _, _ = sim_mujoco((JM_NEW, BM_NEW, WORLD_B[2], WORLD_B[3]), u_post, state0=sb)
    info = {
        "mujoco_version": mujoco.__version__,
        "free_contacts_A": nc_a,
        "free_contacts_B": nc_b,
        "free_max_abs_theta_L": float(np.max(np.abs(la))),
        "free_alias_max_diff": float(np.max(np.abs(la - lb))),
        "free_hidden_motor_rmse": float(np.sqrt(np.mean((ma - mb) ** 2))),
        "free_post_swap_sep_rmse": float(np.sqrt(np.mean((ya_s - yb_s) ** 2))),
        "contact_contacts_A": nc_ha,
        "contact_contacts_B": nc_hb,
        "contact_pre_swap_ab_rmse": float(np.sqrt(np.mean((la_h - lb_h) ** 2))),
    }
    print(json.dumps(info, indent=2))
    return info


def run_regime(name: str, amp_pre: float, amp_post: float, ambiguous: bool, seeds: list[int]) -> tuple[dict, dict]:
    rows, vis0 = [], None
    for s in seeds:
        rng = np.random.default_rng(s + (0 if ambiguous else 700))
        u_tr = np.stack([ou_torque(rng, 150, amp_pre) for _ in range(8)])
        u_val = np.stack([ou_torque(rng, 150, amp_pre) for _ in range(5)])
        u_tpre = np.stack([ou_torque(rng, 150, amp_pre) for _ in range(5)])
        u_pre = ou_torque(rng, 180, amp_pre)
        u_post = ou_torque(rng, 180, amp_post)

        tr_sims = [sim_mujoco(WORLD_A, u) for u in u_tr]
        tr_contacts = int(sum(x[2] for x in tr_sims))
        tl_tr = np.stack([x[0] for x in tr_sims]) + rng.normal(scale=NOISE_SD, size=(8, 151))
        tl_val = sim_batch_load(WORLD_A, u_val) + rng.normal(scale=NOISE_SD, size=(5, 151))
        tl_tpre = sim_batch_load(WORLD_A, u_tpre) + rng.normal(scale=NOISE_SD, size=(5, 151))

        ya_pre, tm_a_pre, _, s_a = sim_mujoco(WORLD_A, u_pre)
        ya_post, _, nc_post_a, _ = sim_mujoco((JM_NEW, BM_NEW, WORLD_A[2], WORLD_A[3]), u_post, state0=s_a)
        if ambiguous:
            _, _, _, s_b = sim_mujoco(WORLD_B, u_pre)
            yb_post, _, nc_post_b, _ = sim_mujoco((JM_NEW, BM_NEW, WORLD_B[2], WORLD_B[3]), u_post, state0=s_b)
            true_modes = np.stack([ya_post, yb_post])
            y_obs_list = [ya_post + rng.normal(scale=NOISE_SD, size=ya_post.shape), yb_post + rng.normal(scale=NOISE_SD, size=yb_post.shape)]
        else:
            true_modes = ya_post[None, :]
            y_obs_list = [ya_post + rng.normal(scale=NOISE_SD, size=ya_post.shape)]

        # 1. Black-box GRU residual world-model ensemble + split conformal.
        gru_models, q_gru = _train_gru_ensemble_with_conformal(u_tr, tl_tr, u_val, tl_val, n_members=5, epochs=120, seed=s)
        cp_pre = float(np.mean([np.mean(np.abs(_rollout_gru_ensemble(gru_models, u, float(y[0])).mean(0)[1:] - y[1:]) <= q_gru) for u, y in zip(u_tpre, tl_tpre)]))
        gru_post = _rollout_gru_ensemble(gru_models, u_post, float(ya_pre[-1]))
        gm = gru_post.mean(0)
        cp_post = float(np.mean([np.mean(np.abs(gm - y) <= q_gru) for y in y_obs_list]))
        gru_crps = float(np.mean([gs.crps_from_samples(gru_post, y) for y in y_obs_list]))

        # 2. GhostSwap: 2 starts -> best base -> O(1) inertia-pair swap -> polish -> dedupe.
        best_p, best_v = None, float("inf")
        for _ in range(2):
            init = (float(rng.uniform(0.05, 1.1)), float(rng.uniform(0.05, 0.8)), float(rng.uniform(0.05, 1.1)), float(rng.uniform(0.05, 0.8)))
            pf = _fit_mj(u_tr, tl_tr, init, max_nfev=55)
            vr = float(np.sqrt(np.mean((sim_batch_load(pf, u_val) - tl_val) ** 2)))
            if vr < best_v:
                best_v, best_p = vr, pf
        sw_init = (best_p[2], best_p[3], best_p[0], best_p[1])
        p_base = _fit_mj(u_tr, tl_tr, best_p, max_nfev=45)
        p_swap = _fit_mj(u_tr, tl_tr, sw_init, max_nfev=45)
        kp, g_preds, n_raw = _eval_candidates([p_base, p_swap], u_val, tl_val, u_pre, u_post)

        # Both plain and sensitivity-scaled conformal union bands (zero post-swap target leakage!).
        rp_l, rs_l = [], []
        for p in kp:
            rp, rs = _radii_plain_and_sens(p, u_tr, tl_tr, u_val, tl_val, u_pre, u_post)
            rp_l.append(rp); rs_l.append(rs)
        rp_mat, rs_mat = np.stack(rp_l), np.stack(rs_l)

        reps = np.repeat(g_preds, 60, axis=0)
        g_crps = float(np.mean([gs.crps_from_samples(reps + rng.normal(scale=NOISE_SD, size=reps.shape), y) for y in y_obs_list]))
        pc, pw = zip(*[gs.union_interval_coverage_radii(g_preds, rp_mat, y) for y in y_obs_list])
        ps = [gs.union_interval_score(g_preds, rp_mat, y, alpha=0.10) for y in y_obs_list]
        sc, sw = zip(*[gs.union_interval_coverage_radii(g_preds, rs_mat, y) for y in y_obs_list])
        ss = [gs.union_interval_score(g_preds, rs_mat, y, alpha=0.10) for y in y_obs_list]
        mr = gs.mode_recall_and_precision(g_preds, true_modes, tol_rmse=EVAL_TOL)

        # 3. 9-start brute-force random multi-start (no inertia-pair swap jump).
        ms_cands = [_fit_mj(u_tr, tl_tr, (float(rng.uniform(0.04, 1.4)), float(rng.uniform(0.04, 1.0)), float(rng.uniform(0.04, 1.4)), float(rng.uniform(0.04, 1.0))), max_nfev=55) for _ in range(9)]
        _, ms_preds, _ = _eval_candidates(ms_cands, u_val, tl_val, u_pre, u_post)
        mr_reps = np.repeat(ms_preds, 60, axis=0)
        ms_crps = float(np.mean([gs.crps_from_samples(mr_reps + rng.normal(scale=NOISE_SD, size=mr_reps.shape), y) for y in y_obs_list]))
        ms_mr = gs.mode_recall_and_precision(ms_preds, true_modes, tol_rmse=EVAL_TOL)

        # Oracle reference.
        ro = np.repeat(true_modes, 60, axis=0)
        o_crps = float(np.mean([gs.crps_from_samples(ro + rng.normal(scale=NOISE_SD, size=ro.shape), y) for y in y_obs_list]))

        row = {
            "seed": s,
            "train_contacts": tr_contacts,
            "n_kept_raw": n_raw,
            "n_kept": len(kp),
            "cp_pre_cov90": cp_pre,
            "cp_post_cov90": cp_post,
            "gru_crps": gru_crps,
            "ms9_crps": ms_crps,
            "ms9_recall": ms_mr["recall"],
            "ghostswap_crps": g_crps,
            "oracle_crps": o_crps,
            "plain_ucov": float(np.mean(pc)),
            "plain_uwid": float(np.mean(pw)),
            "plain_score": float(np.mean(ps)),
            "sens_ucov": float(np.mean(sc)),
            "sens_uwid": float(np.mean(sw)),
            "sens_score": float(np.mean(ss)),
            "recall": mr["recall"],
            "precision": mr["precision"],
            "max_gap": mr["max_true_mode_gap"],
        }
        if ambiguous:
            tm_obs = tm_a_pre + rng.normal(scale=0.05, size=tm_a_pre.shape)
            m_mses = [float(np.mean((sim_mujoco(p, u_pre)[1] - tm_obs) ** 2)) for p in kp]
            row["motor_sensor_post_rmse"] = float(np.sqrt(np.mean((g_preds[int(np.argmin(m_mses))] - ya_post) ** 2)))
        rows.append(row)
        if s == seeds[0]:
            vis0 = {"t": np.arange(len(u_post) + 1) * CTRL_DT, "true_modes": true_modes, "kept_preds": g_preds}
        print(
            f"  {name:14s} s={s} | con={tr_contacts:4d} | kept={len(kp)}(raw {n_raw}) | CP={cp_pre:.1%}->{cp_post:.1%} "
            f"| GRU={gru_crps:.3f} | GS={g_crps:.4f}(ora {o_crps:.4f}, ms9 {ms_crps:.4f}) "
            f"| plain={row['plain_ucov']:.1%} sens={row['sens_ucov']:.1%}({row['sens_uwid']:.3f}) | R={mr['recall']:.2f} P={mr['precision']:.2f}"
        )

    keys = [k for k in rows[0] if k != "seed"]
    mean_d, ci_d = {}, {}
    for k in keys:
        m, c = _mean_ci95([r[k] for r in rows])
        mean_d[k], ci_d[k] = m, c
    return {"amp_pre": amp_pre, "amp_post": amp_post, "n_seeds": len(seeds), "mean": mean_d, "ci95": ci_d, "runs": rows}, vis0


def _write_svg_dual(path: Path, vis_f: dict, vis_c: dict) -> None:
    w, h = 840, 345
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="system-ui, -apple-system, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="22" text-anchor="middle" font-size="13.5" font-weight="600" fill="#1d2433">MuJoCo 4.2 Flexible-Joint Arm with Physical Bumper Contact (Motor Swap)</text>',
    ]
    panels = [
        (vis_f, 58, "Contact-free training: 2 aliased modes"),
        (vis_c, 456, "Contact-rich training: collision isolates World A"),
    ]
    pw, ph, pad_t = 350, 215, 58
    for vis, pad_l, title in panels:
        t, tm, kp = vis["t"], vis["true_modes"], vis["kept_preds"]
        all_y = np.concatenate([tm.ravel(), kp.ravel()])
        y0, y1 = float(all_y.min()), float(all_y.max())
        ym = max(0.08 * (y1 - y0), 0.08)
        y0, y1 = y0 - ym, y1 + ym
        x0, x1 = float(t.min()), float(t.max())
        sx = lambda x: pad_l + (x - x0) / max(x1 - x0, 1e-9) * pw
        sy = lambda y: pad_t + ph - (y - y0) / max(y1 - y0, 1e-9) * ph
        poly = lambda ys: " ".join(f"{sx(float(x)):.1f},{sy(float(y)):.1f}" for x, y in zip(t, ys))
        lines.append(f'<text x="{pad_l + pw/2:.1f}" y="44" text-anchor="middle" font-size="11.2" font-weight="600" fill="#343a40">{title}</text>')
        for i in range(5):
            gy = y0 + i * (y1 - y0) / 4
            py = sy(gy)
            lines.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l+pw}" y2="{py:.1f}" stroke="#e9ecef" stroke-width="1"/>')
            lines.append(f'<text x="{pad_l-6}" y="{py+3.5:.1f}" text-anchor="end" font-size="9.5" fill="#5c667a">{gy:.2f}</text>')
        lines.append(f'<line x1="{pad_l}" y1="{pad_t+ph}" x2="{pad_l+pw}" y2="{pad_t+ph}" stroke="#495057" stroke-width="1.2"/>')
        lines.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+ph}" stroke="#495057" stroke-width="1.2"/>')
        for row in tm:
            lines.append(f'<polyline fill="none" stroke="#1d3557" stroke-width="2.8" stroke-dasharray="6,4" points="{poly(row)}"/>')
        for row in kp:
            lines.append(f'<polyline fill="none" stroke="#0f766e" stroke-width="2.0" points="{poly(row)}"/>')
        lines.append(f'<text x="{pad_l + pw/2:.1f}" y="{pad_t+ph+24}" text-anchor="middle" font-size="10.2" fill="#343a40">Time after motor swap (s)</text>')
    lines.append(f'<text x="16" y="{pad_t+ph/2:.1f}" text-anchor="middle" font-size="10.5" fill="#343a40" transform="rotate(-90 16 {pad_t+ph/2:.1f})">Arm angle (rad)</text>')
    lx = 225
    for col, lbl, dash in [("#1d3557", "True MuJoCo modes (dashed)", "6,4"), ("#0f766e", "GhostSwap O(1) swap-and-polish", None)]:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<line x1="{lx}" y1="{h-16}" x2="{lx+18}" y2="{h-16}" stroke="{col}" stroke-width="2.8"{d}/>')
        lines.append(f'<text x="{lx+24}" y="{h-12}" font-size="10.5" fill="#212529">{lbl}</text>')
        lx += 24 + len(lbl) * 6.0 + 34
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    if "--verify" in sys.argv:
        verify_physics()
        return

    print(f"Running GhostSwap 12 — Real MuJoCo {mujoco.__version__} Contact-Rich Arm (10 seeds/regime)...")
    phys = verify_physics()
    seeds = list(range(10))
    free, vis_f = run_regime("no_contact", amp_pre=0.35, amp_post=0.80, ambiguous=True, seeds=seeds)
    contact, vis_c = run_regime("with_contact", amp_pre=2.20, amp_post=0.80, ambiguous=False, seeds=seeds)

    out = {
        "benchmark": f"GhostSwap 12 (MuJoCo {mujoco.__version__} flexible-joint arm with rigid-body bumper contact)",
        "physics_check": phys,
        "no_contact": free,
        "with_contact": contact,
    }
    res_path = ROOT / "results" / "12_mujoco_contact_arm.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _write_svg_dual(ROOT / "results" / "figures" / "14_mujoco_contact_arm.svg", vis_f, vis_c)

    print("\n=== MUJOCO CONTACT ARM SUMMARY (10 seeds, mean +/- 95% CI) ===")
    for lbl, blk in [("Free-space (2 modes)", free), ("With contact (1 mode)", contact)]:
        m, c = blk["mean"], blk["ci95"]
        print(
            f"{lbl:22s} | con={m['train_contacts']:.0f} | uniq={m['n_kept']:.2f}+/-{c['n_kept']:.2f} "
            f"| CP={m['cp_pre_cov90']:.1%}->{m['cp_post_cov90']:.1%} "
            f"| GRU={m['gru_crps']:.3f} | ms9={m['ms9_crps']:.4f}(R={m['ms9_recall']:.2f}) "
            f"| GS={m['ghostswap_crps']:.4f}+/-{c['ghostswap_crps']:.4f} (ora {m['oracle_crps']:.4f}) "
            f"| plainU={m['plain_ucov']:.1%}(S={m['plain_score']:.3f}) "
            f"| sensU={m['sens_ucov']:.1%}+/-{c['sens_ucov']:.1%}(w={m['sens_uwid']:.3f}, S={m['sens_score']:.3f}) "
            f"| R={m['recall']:.2f} P={m['precision']:.2f} Gap={m['max_gap']:.4f}"
        )
    print(f"Motor-side encoder (SD=0.05 rad) post-swap RMSE (free-space): {free['mean']['motor_sensor_post_rmse']:.4f} rad")
    print(f"Saved: {res_path}")


if __name__ == "__main__":
    main()
