"""Export selected SVGs from ../results/figures/ to tightly cropped vector PDFs for LaTeX.

Uses Microsoft Edge or Google Chrome headless (--print-to-pdf) with exact SVG page sizing.
"""
from __future__ import annotations

import pathlib
import re
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG_SRC = ROOT / "results" / "figures"
FIG_DST = ROOT / "paper" / "figures"

TARGETS = [
    ("00_problem_diagram.svg", "fig_problem.pdf"),
    ("06_swap_polish_trajectories.svg", "fig_swap_polish.pdf"),
    ("10_robot_pendulum_swap.svg", "fig_pendulum.pdf"),
    ("11_flexible_joint_robot.svg", "fig_flexible_joint.pdf"),
    ("12_sensitivity_conformal.svg", "fig_sensitivity.pdf"),
    ("13_scaling_swap_vs_multistart.svg", "fig_scaling.pdf"),
    ("14_mujoco_contact_arm.svg", "fig_mujoco.pdf"),
    ("15_mujoco_mc_conformal.svg", "fig_mujoco_mc.pdf"),
    ("16_2dof_mujoco_elbow.svg", "fig_2dof.pdf"),
]

BROWSER_PATHS = [
    pathlib.Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    pathlib.Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    pathlib.Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
]


def find_browser() -> pathlib.Path:
    for p in BROWSER_PATHS:
        if p.exists():
            return p
    raise FileNotFoundError("Could not find Edge or Chrome for headless SVG->PDF export.")


def svg_dims(text: str) -> tuple[float, float]:
    m = re.search(r'viewBox="[^"]*?\s+([\d.]+)\s+([\d.]+)"', text)
    if m:
        return float(m.group(1)), float(m.group(2))
    mw = re.search(r'width="([\d.]+)"', text)
    mh = re.search(r'height="([\d.]+)"', text)
    if mw and mh:
        return float(mw.group(1)), float(mh.group(1))
    return 800.0, 400.0


def main() -> None:
    browser = find_browser()
    FIG_DST.mkdir(parents=True, exist_ok=True)
    tmp_html = FIG_DST / "_tmp_export.html"
    tmp_prof = FIG_DST / "_edge_profile"
    try:
        for src_name, dst_name in TARGETS:
            src = FIG_SRC / src_name
            if not src.exists():
                print(f"SKIP (missing): {src}")
                continue
            svg_text = src.read_text(encoding="utf-8")
            w, h = svg_dims(svg_text)
            html = (
                f"<!doctype html><html><head><meta charset='utf-8'><style>"
                f"@page{{size:{w}px {h}px;margin:0;}}"
                f"html,body{{margin:0;padding:0;width:{w}px;height:{h}px;overflow:hidden;background:#fff;}}"
                f"svg{{display:block;width:{w}px;height:{h}px;}}"
                f"</style></head><body>{svg_text}</body></html>"
            )
            tmp_html.write_text(html, encoding="utf-8")
            dst = FIG_DST / dst_name
            cmd = [
                str(browser),
                "--headless=new",
                "--disable-gpu",
                f"--user-data-dir={tmp_prof}",
                "--no-pdf-header-footer",
                f"--print-to-pdf={dst}",
                tmp_html.as_uri(),
            ]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0 or not dst.exists():
                print(f"FAIL {src_name} -> {dst_name} (rc={r.returncode}): {r.stderr[:200]}", file=sys.stderr)
                sys.exit(1)
            print(f"OK {src_name} -> paper/figures/{dst_name} ({dst.stat().st_size} bytes, {w:.0f}x{h:.0f}px)")
    finally:
        tmp_html.unlink(missing_ok=True)
        shutil.rmtree(tmp_prof, ignore_errors=True)


if __name__ == "__main__":
    main()
