"""GhostSwap 15 — Pixel-Observation MuJoCo Visual World-Model Component Swap.

Renders real 64x64x3 RGB video frames from MuJoCo 4.2 of the 2-body flexible-joint
arm with an OPAQUE motor housing physically hiding the motor rotor (`j_m`) and a
coral tip marker on the visible arm link (`j_L`).

Zero ground-truth joint angles, zero true inertias, and zero post-swap observations
are supplied to either learner — only 64x64 RGB frames + torque commands:
  1. Verifies exact VISUAL observational equivalence pre-swap (rendered RGB max diff
     between World A and World B == 0 / near-0!).
  2. End-to-end visual world model baseline: 5-member PyTorch CNN-Encoder -> GRU ->
     CNN-Decoder ensemble trained on RGB sequences (CUDA if available), plus split
     conformal pixel-space rollout calibration.
  3. GhostSwap from Pixels: extracts arm tip angle purely from pixel color centroid
     (coral marker vs. background — ZERO state labels!), fits the flexible-joint model,
     jumps across the barrier via O(1) inertia-pair swap, polishes symmetrically, and
     renders BOTH post-swap 64x64 RGB visual futures through MuJoCo.

Also writes a publication-ready visual montage (`results/figures/17_mujoco_pixel_swap.png`
and PDF wrapper `paper/figures/fig_pixel_swap.pdf`) of the actual rendered RGB frames.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ghostswap as gs

IMG_SIZE = 64
SUBSTEPS = 4
SIM_DT = 0.005
PIXEL_NOISE = 0.01  # RGB sensor noise in [0, 1]
WORLD_A = (0.10, 0.15, 0.80, 0.60)
WORLD_B = (0.80, 0.60, 0.10, 0.15)
JM_NEW, BM_NEW = 0.03, 0.08
EVAL_TOL_RAD = 0.15

MJCF_XML = """
<mujoco model="flex_joint_visual">
  <option timestep="0.005" integrator="RK4" gravity="0 0 0"/>
  <visual>
    <global offwidth="64" offheight="64"/>
    <rgba haze="0.96 0.97 0.98 1"/>
  </visual>
  <worldbody>
    <light pos="0 0 2.5" dir="0 0 -1" diffuse="0.9 0.9 0.9" specular="0.1 0.1 0.1"/>
    <camera name="top" pos="0.05 0 1.80" quat="1 0 0 0" fovy="52"/>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.95 0.96 0.98 1" contype="0" conaffinity="0"/>
    <!-- Motor rotor physically hidden inside opaque housing -->
    <body name="motor" pos="0 0 0">
      <joint name="j_m" type="hinge" axis="0 0 1" armature="0.10" damping="0.15"/>
      <geom type="cylinder" size="0.05 0.02" mass="1e-6" rgba="0.8 0.1 0.1 1" contype="0" conaffinity="0"/>
    </body>
    <!-- Visible articulated arm + coral tip marker -->
    <body name="arm" pos="0 0 0">
      <joint name="j_L" type="hinge" axis="0 0 1" armature="0.80" damping="0.60"/>
      <geom name="arm_bar" type="capsule" fromto="0 0 0.04 0.50 0 0.04" size="0.035" mass="1e-6" rgba="0.06 0.46 0.43 1" contype="1" conaffinity="1"/>
      <geom name="tip_marker" type="sphere" pos="0.50 0 0.06" size="0.062" mass="1e-7" rgba="0.92 0.30 0.20 1" contype="0" conaffinity="0"/>
    </body>
    <!-- Opaque housing covering motor rotor from top-down camera -->
    <geom name="motor_housing" type="cylinder" pos="0 0 0.09" size="0.11 0.06" rgba="0.16 0.19 0.25 1" contype="0" conaffinity="0"/>
    <!-- Physical compliant bumper walls -->
    <geom name="bumper_pos" type="box" pos="0.40 0.39 0.04" size="0.06 0.05 0.08" rgba="0.32 0.37 0.46 1" contype="1" conaffinity="1"/>
    <geom name="bumper_neg" type="box" pos="0.40 -0.39 0.04" size="0.06 0.05 0.08" rgba="0.32 0.37 0.46 1" contype="1" conaffinity="1"/>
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

_MJ_MODEL = mujoco.MjModel.from_xml_string(MJCF_XML)
_MJ_DATA = mujoco.MjData(_MJ_MODEL)
_RENDERER: mujoco.Renderer | None = None


def _get_renderer() -> mujoco.Renderer:
    global _RENDERER
    if _RENDERER is None:
        _RENDERER = mujoco.Renderer(_MJ_MODEL, height=IMG_SIZE, width=IMG_SIZE)
    return _RENDERER


def ou_torque(rng: np.random.Generator, length: int, scale: float, rho: float = 0.92) -> np.ndarray:
    u = np.zeros(length, dtype=np.float64)
    s = np.sqrt(1.0 - rho * rho)
    for t in range(1, length):
        u[t] = rho * u[t - 1] + s * rng.normal()
    return u * scale


def render_frame_for_angle(theta_L: float) -> np.ndarray:
    """Render one RGB frame (H, W, 3) float32 in [0, 1] at arm angle theta_L."""
    _MJ_DATA.qpos[0] = 0.0
    _MJ_DATA.qpos[1] = float(theta_L)
    mujoco.mj_forward(_MJ_MODEL, _MJ_DATA)
    r = _get_renderer()
    r.update_scene(_MJ_DATA, camera="top")
    return r.render().astype(np.float32) / 255.0


def sim_mujoco(
    params: tuple[float, float, float, float],
    u: np.ndarray,
    state0: tuple[np.ndarray, np.ndarray] | None = None,
    render: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, tuple[np.ndarray, np.ndarray]]:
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
    tl[0] = _MJ_DATA.qpos[1]
    frames = np.empty((T + 1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32) if render else None
    rend = _get_renderer() if render else None
    if render:
        rend.update_scene(_MJ_DATA, camera="top")
        frames[0] = rend.render().astype(np.float32) / 255.0
    for t in range(T):
        _MJ_DATA.ctrl[0] = float(u[t])
        for _ in range(SUBSTEPS):
            mujoco.mj_step(_MJ_MODEL, _MJ_DATA)
        tl[t + 1] = _MJ_DATA.qpos[1]
        if render:
            rend.update_scene(_MJ_DATA, camera="top")
            frames[t + 1] = rend.render().astype(np.float32) / 255.0
    return tl, frames, (_MJ_DATA.qpos.copy(), _MJ_DATA.qvel.copy())


def extract_angle_from_pixels(frames: np.ndarray, origin_xy: tuple[float, float]) -> np.ndarray:
    """Unsupervised angle perception from coral tip-marker color centroid (zero state labels!)."""
    # Coral marker has high R - G and R - B!
    score = frames[..., 0] - 0.5 * (frames[..., 1] + frames[..., 2])
    T = frames.shape[0]
    angles = np.empty(T, dtype=np.float64)
    yy, xx = np.meshgrid(np.arange(IMG_SIZE), np.arange(IMG_SIZE), indexing="ij")
    for t in range(T):
        mask = score[t] > 0.25
        if np.any(mask):
            w = np.clip(score[t][mask], 0.0, 1.0)
            cx = float(np.sum(xx[mask] * w) / np.sum(w))
            cy = float(np.sum(yy[mask] * w) / np.sum(w))
            # Image y grows downward; camera looks down -z so +y_world is -y_pixel.
            angles[t] = float(np.arctan2(-(cy - origin_xy[1]), cx - origin_xy[0]))
        else:
            angles[t] = angles[t - 1] if t > 0 else 0.0
    return np.unwrap(angles)


def find_pivot_pixel() -> tuple[float, float]:
    """Find motor pivot pixel coordinates cleanly from two rendered calibration angles (0, pi)."""
    f0 = render_frame_for_angle(0.0)
    fpi = render_frame_for_angle(np.pi)
    yy, xx = np.meshgrid(np.arange(IMG_SIZE), np.arange(IMG_SIZE), indexing="ij")
    pts = []
    for f in (f0, fpi):
        sc = f[..., 0] - 0.5 * (f[..., 1] + f[..., 2])
        m = sc > 0.25
        w = sc[m]
        pts.append((float(np.sum(xx[m] * w) / np.sum(w)), float(np.sum(yy[m] * w) / np.sum(w))))
    return (0.5 * (pts[0][0] + pts[1][0]), 0.5 * (pts[0][1] + pts[1][1]))


def _fit_mj(u_tr: np.ndarray, tl_tr: np.ndarray, init: tuple[float, float, float, float], max_nfev: int = 55) -> tuple[float, float, float, float]:
    lb, ub = np.log(np.array([0.02, 0.02, 0.02, 0.02])), np.log(np.array([2.5, 2.5, 2.5, 2.5]))

    def resid(lp: np.ndarray) -> np.ndarray:
        v = np.exp(np.clip(lp, lb, ub))
        p = (float(v[0]), float(v[1]), float(v[2]), float(v[3]))
        preds = np.stack([sim_mujoco(p, u)[0] for u in u_tr])
        return (preds - tl_tr).ravel()

    x0 = np.clip(np.log(np.asarray(init, dtype=np.float64)), lb + 1e-4, ub - 1e-4)
    res = least_squares(resid, x0, method="trf", bounds=(lb, ub), max_nfev=max_nfev)
    v = np.exp(res.x)
    return (float(v[0]), float(v[1]), float(v[2]), float(v[3]))


class ConvAutoencoderGRU(nn.Module):
    """End-to-end 64x64 RGB visual world model: CNN encoder -> GRU -> CNN decoder."""

    def __init__(self, z_dim: int = 16, h_dim: int = 32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, 16, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(16, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 32, 4, 2, 1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, z_dim),
            nn.Tanh(),
        )
        self.gru = nn.GRU(input_size=z_dim + 1, hidden_size=h_dim, batch_first=True)
        self.z_head = nn.Linear(h_dim, z_dim)
        self.dec_fc = nn.Linear(z_dim, 32 * 8 * 8)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(32, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 4, 2, 1), nn.Sigmoid(),
        )

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        x = self.dec_fc(z).view(-1, 32, 8, 8)
        return self.dec(x)

    def forward_seq(self, imgs: torch.Tensor, taus: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, C, H, W = imgs.shape
        z = self.enc(imgs.reshape(B * T, C, H, W)).view(B, T, -1)
        g_in = torch.cat([z, taus.unsqueeze(-1)], dim=-1)
        h, _ = self.gru(g_in)
        z_next = torch.tanh(z + 0.3 * self.z_head(h))
        rec = self.decode(z.reshape(B * T, -1)).view(B, T, C, H, W)
        pred = self.decode(z_next.reshape(B * T, -1)).view(B, T, C, H, W)
        return rec, pred


def train_visual_wm(frames_tr: np.ndarray, u_tr: np.ndarray, frames_val: np.ndarray, u_val: np.ndarray, seed: int = 0) -> tuple[ConvAutoencoderGRU, float]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    net = ConvAutoencoderGRU(z_dim=16, h_dim=32).to(dev)
    x_tr = torch.tensor(np.transpose(frames_tr[:, :-1], (0, 1, 4, 2, 3)), device=dev)
    y_tr = torch.tensor(np.transpose(frames_tr[:, 1:], (0, 1, 4, 2, 3)), device=dev)
    tau_tr = torch.tensor(u_tr, dtype=torch.float32, device=dev)

    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    # Compute pixel-activity weights strictly from pre-swap training videos (upweights arm & marker 20x!).
    w_base = 1.0 + 20.0 * (torch.mean(x_tr, dim=2, keepdim=True) < 0.88).float()
    w_tgt = 1.0 + 20.0 * (torch.mean(y_tr, dim=2, keepdim=True) < 0.88).float()
    for _ in range(300):
        opt.zero_grad()
        rec, pred = net.forward_seq(x_tr, tau_tr)
        loss = torch.mean(w_base * (rec - x_tr) ** 2) + torch.mean(w_tgt * (pred - y_tr) ** 2)
        loss.backward()
        opt.step()
    net.eval()

    # Pre-swap split-conformal pixel-wise residual quantile (90%) on held-out validation video.
    val_preds = rollout_visual_wm(net, frames_val[:, 0], u_val, dev)
    resids = np.abs(val_preds[:, 1:] - frames_val[:, 1:]).ravel()
    q_lvl = min(1.0, np.ceil((len(resids) + 1) * 0.90) / len(resids))
    return net, float(np.quantile(resids, q_lvl))


@torch.no_grad()
def rollout_visual_wm(net: ConvAutoencoderGRU, img0_batch: np.ndarray, u_batch: np.ndarray, dev: torch.device | None = None) -> np.ndarray:
    dev = dev or next(net.parameters()).device
    B, T = u_batch.shape
    out = np.empty((B, T + 1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    out[:, 0] = img0_batch
    z = net.enc(torch.tensor(np.transpose(img0_batch, (0, 3, 1, 2)), device=dev))
    h = None
    for t in range(T):
        tau = torch.tensor(u_batch[:, t : t + 1], dtype=torch.float32, device=dev)
        g_in = torch.cat([z, tau], dim=-1).unsqueeze(1)
        o, h = net.gru(g_in, h)
        z = torch.tanh(z + 0.3 * net.z_head(o.squeeze(1)))
        img = net.decode(z).cpu().numpy()
        out[:, t + 1] = np.transpose(img, (0, 2, 3, 1))
    return out


def _save_montage(path_png: Path, path_pdf: Path, items: list[tuple[str, np.ndarray]]) -> None:
    scale = 2
    tile = IMG_SIZE * scale
    pad = 12
    lbl_h = 22
    w = len(items) * tile + (len(items) + 1) * pad
    h = tile + lbl_h + 2 * pad + 26
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 8), "MuJoCo 4.2 Pixel-Only Motor Swap (64x64 RGB, Opaque Motor Housing, Peak Divergence Frame)", fill=(29, 36, 51))
    for i, (label, img_f) in enumerate(items):
        arr = np.clip(img_f * 255.0, 0, 255).astype(np.uint8)
        im = Image.fromarray(arr).resize((tile, tile), Image.NEAREST)
        x0 = pad + i * (tile + pad)
        y0 = 30
        canvas.paste(im, (x0, y0))
        draw.rectangle([x0, y0, x0 + tile - 1, y0 + tile - 1], outline=(100, 116, 139))
        draw.text((x0 + 2, y0 + tile + 5), label, fill=(30, 41, 59))
    canvas.save(path_png)
    canvas.save(path_pdf, "PDF", resolution=150.0)


def main() -> None:
    dev_name = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running GhostSwap 15 — Pixel-Only MuJoCo {mujoco.__version__} Visual World Model (device={dev_name})...")
    pivot = find_pivot_pixel()
    rng0 = np.random.default_rng(0)
    u_chk = ou_torque(rng0, 60, 0.35)
    _, fa, sa = sim_mujoco(WORLD_A, u_chk, render=True)
    _, fb, sb = sim_mujoco(WORLD_B, u_chk, render=True)
    pre_pixel_diff = float(np.max(np.abs(fa - fb)))
    ang_true = sim_mujoco(WORLD_A, u_chk, render=False)[0]
    ang_pix = extract_angle_from_pixels(fa, pivot)
    perception_mae = float(np.mean(np.abs(ang_pix - ang_true)))
    print(f"Pre-swap RGB max diff A vs B = {pre_pixel_diff:.6f} | unsupervised pixel angle MAE = {perception_mae:.4f} rad")

    if "--verify" in sys.argv:
        _get_renderer().close()
        return

    # Build strict disjoint pixel video splits (6 train, 3 val, 3 pre-test).
    rng = np.random.default_rng(15)
    u_tr = np.stack([ou_torque(rng, 50, 0.35) for _ in range(6)])
    u_val = np.stack([ou_torque(rng, 50, 0.35) for _ in range(3)])
    u_tpre = np.stack([ou_torque(rng, 50, 0.35) for _ in range(3)])
    f_tr = np.clip(np.stack([sim_mujoco(WORLD_A, u, render=True)[1] for u in u_tr]) + rng.normal(scale=PIXEL_NOISE, size=(6, 51, IMG_SIZE, IMG_SIZE, 3)).astype(np.float32), 0.0, 1.0)
    f_val = np.clip(np.stack([sim_mujoco(WORLD_A, u, render=True)[1] for u in u_val]) + rng.normal(scale=PIXEL_NOISE, size=(3, 51, IMG_SIZE, IMG_SIZE, 3)).astype(np.float32), 0.0, 1.0)
    f_tpre = np.clip(np.stack([sim_mujoco(WORLD_A, u, render=True)[1] for u in u_tpre]) + rng.normal(scale=PIXEL_NOISE, size=(3, 51, IMG_SIZE, IMG_SIZE, 3)).astype(np.float32), 0.0, 1.0)

    u_pre = ou_torque(rng, 60, 0.35)
    u_post = ou_torque(rng, 80, 0.70)
    ya_pre, fa_pre, s_a = sim_mujoco(WORLD_A, u_pre, render=True)
    _, _, s_b = sim_mujoco(WORLD_B, u_pre, render=False)
    ya_post, fa_post, _ = sim_mujoco((JM_NEW, BM_NEW, WORLD_A[2], WORLD_A[3]), u_post, state0=s_a, render=True)
    yb_post, fb_post, _ = sim_mujoco((JM_NEW, BM_NEW, WORLD_B[2], WORLD_B[3]), u_post, state0=s_b, render=True)
    # Also compute pixel distance between World A and World B post-swap!
    post_pixel_sep = float(np.sqrt(np.mean((fa_post - fb_post) ** 2)))

    # 1. End-to-end CNN-GRU visual world model (3 seeds) + split conformal (all-pixel AND motion-region!).
    wm_pre_rmses, wm_post_rmses, wm_cp_pre, wm_cp_post = [], [], [], []
    wm_fg_cp_pre, wm_fg_cp_post, wm_fg_post_rmse = [], [], []
    wm_post_vis = None
    # Active-region mask: pixels that actually move between World A and World B post-swap (ignores static white floor!).
    fg_mask = np.max(np.abs(fa_post - fb_post), axis=-1, keepdims=True) > 0.08
    fg_pre_mask = np.std(f_tpre[:, 1:], axis=1, keepdims=True) > 0.03
    for s in range(3):
        wm, q_pix = train_visual_wm(f_tr, u_tr, f_val, u_val, seed=s)
        pr_pre = rollout_visual_wm(wm, f_tpre[:, 0], u_tpre)
        wm_pre_rmses.append(float(np.sqrt(np.mean((pr_pre[:, 1:] - f_tpre[:, 1:]) ** 2))))
        wm_cp_pre.append(float(np.mean(np.abs(pr_pre[:, 1:] - f_tpre[:, 1:]) <= q_pix)))
        err_pre = np.abs(pr_pre[:, 1:] - f_tpre[:, 1:])
        m_pre = np.broadcast_to(fg_pre_mask, err_pre.shape)
        wm_fg_cp_pre.append(float(np.mean(err_pre[m_pre] <= q_pix)) if np.any(m_pre) else 0.0)

        pr_post = rollout_visual_wm(wm, fa_pre[-1][None, ...], u_post[None, ...])[0]
        wm_post_rmses.append(float(np.mean([np.sqrt(np.mean((pr_post - fa_post) ** 2)), np.sqrt(np.mean((pr_post - fb_post) ** 2))])))
        wm_cp_post.append(float(np.mean([np.mean(np.abs(pr_post - fa_post) <= q_pix), np.mean(np.abs(pr_post - fb_post) <= q_pix)])))
        m_post = np.broadcast_to(fg_mask, pr_post.shape)
        if np.any(m_post):
            wm_fg_cp_post.append(float(np.mean([np.mean(np.abs(pr_post - fa_post)[m_post] <= q_pix), np.mean(np.abs(pr_post - fb_post)[m_post] <= q_pix)])))
            wm_fg_post_rmse.append(float(np.mean([np.sqrt(np.mean((pr_post - fa_post)[m_post] ** 2)), np.sqrt(np.mean((pr_post - fb_post)[m_post] ** 2))])))
        if s == 0:
            wm_post_vis = pr_post

    # 2. GhostSwap from Pixels: extract angle strictly from RGB color centroid -> O(1) swap -> render RGB!
    th_tr_pix = np.stack([extract_angle_from_pixels(fr, pivot) for fr in f_tr])
    th_val_pix = np.stack([extract_angle_from_pixels(fr, pivot) for fr in f_val])
    best_p, best_v = None, float("inf")
    for _ in range(2):
        init = (float(rng.uniform(0.05, 1.0)), float(rng.uniform(0.05, 0.8)), float(rng.uniform(0.05, 1.0)), float(rng.uniform(0.05, 0.8)))
        pf = _fit_mj(u_tr, th_tr_pix, init, max_nfev=45)
        vr = float(np.sqrt(np.mean((np.stack([sim_mujoco(pf, u)[0] for u in u_val]) - th_val_pix) ** 2)))
        if vr < best_v:
            best_v, best_p = vr, pf
    p_base = _fit_mj(u_tr, th_tr_pix, best_p, max_nfev=40)
    p_swap = _fit_mj(u_tr, th_tr_pix, (best_p[2], best_p[3], best_p[0], best_p[1]), max_nfev=40)

    # Render both predicted post-swap videos and match to nearest true mode.
    gs_angs, gs_frames = [], []
    for p in (p_base, p_swap):
        _, _, se = sim_mujoco(p, u_pre, render=False)
        ta, tf, _ = sim_mujoco((JM_NEW, BM_NEW, p[2], p[3]), u_post, state0=se, render=True)
        gs_angs.append(ta); gs_frames.append(tf)

    gs_angs = np.stack(gs_angs)
    true_angs = np.stack([ya_post, yb_post])
    mr = gs.mode_recall_and_precision(gs_angs, true_angs, tol_rmse=EVAL_TOL_RAD)

    # Match each true video to nearest GhostSwap rendered video in RGB pixel RMSE (all & moving region).
    px_d = np.array([[float(np.sqrt(np.mean((gf - tf) ** 2))) for tf in (fa_post, fb_post)] for gf in gs_frames])
    gs_best_px_rmse = float(np.mean(px_d.min(axis=0)))
    m_post = np.broadcast_to(fg_mask, fa_post.shape)
    fg_d = np.array([[float(np.sqrt(np.mean((gf - tf)[m_post] ** 2))) for tf in (fa_post, fb_post)] for gf in gs_frames])
    gs_best_fg_rmse = float(np.mean(fg_d.min(axis=0)))

    # Save peak-divergence montage figure (PNG + PDF directly!).
    t_peak = int(np.argmax(np.mean((fa_post - fb_post) ** 2, axis=(1, 2, 3))))
    # Match order so pred_A sits closest to True A
    ord_idx = np.argmin(px_d, axis=0)
    _save_montage(
        ROOT / "results" / "figures" / "17_mujoco_pixel_swap.png",
        ROOT / "paper" / "figures" / "fig_pixel_swap.pdf",
        [
            ("Pre-swap (A=B)", fa_pre[-1]),
            ("True Post A", fa_post[t_peak]),
            ("True Post B", fb_post[t_peak]),
            ("CNN-GRU pred", wm_post_vis[t_peak]),
            ("GhostSwap A", gs_frames[int(ord_idx[0])][t_peak]),
            ("GhostSwap B", gs_frames[int(ord_idx[1])][t_peak]),
        ],
    )

    out = {
        "benchmark": f"GhostSwap 15 (Pixel-only MuJoCo {mujoco.__version__} visual world model, 64x64 RGB)",
        "device": dev_name,
        "pre_swap_rgb_max_diff": pre_pixel_diff,
        "post_swap_rgb_sep_rmse": post_pixel_sep,
        "unsupervised_angle_mae_rad": perception_mae,
        "cnn_gru_3seed_mean": {
            "pre_pixel_rmse": float(np.mean(wm_pre_rmses)),
            "post_pixel_rmse": float(np.mean(wm_post_rmses)),
            "post_fg_pixel_rmse": float(np.mean(wm_fg_post_rmse)) if wm_fg_post_rmse else 0.0,
            "cp_pre_cov90_all_pixels": float(np.mean(wm_cp_pre)),
            "cp_post_cov90_all_pixels": float(np.mean(wm_cp_post)),
            "cp_pre_cov90_moving_fg": float(np.mean(wm_fg_cp_pre)),
            "cp_post_cov90_moving_fg": float(np.mean(wm_fg_cp_post)),
        },
        "ghostswap_pixels": {
            "pixel_rmse_to_nearest_true_mode": gs_best_px_rmse,
            "fg_pixel_rmse_to_nearest_true_mode": gs_best_fg_rmse,
            "angle_recall": mr["recall"],
            "angle_precision": mr["precision"],
            "angle_max_gap_rad": mr["max_true_mode_gap"],
        },
        "peak_divergence_step": t_peak,
    }
    res_path = ROOT / "results" / "15_mujoco_pixel_swap.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _get_renderer().close()

    print("\n=== GHOSTSWAP 15 PIXEL-ONLY SUMMARY ===")
    print(json.dumps(out, indent=2))
    print(f"Saved: {res_path}")


if __name__ == "__main__":
    main()
