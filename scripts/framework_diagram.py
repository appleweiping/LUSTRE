"""Pure-vector + authentic-survey-data framework diagram generator for LUSTRE.

Renders `figures/lustre_framework.pdf` and `figures/lustre_framework.png` directly
in vector space with pure `#FFFFFF` white backgrounds everywhere, embedding:
- Authentic Palomar P48 ZTF Science & Difference CCD stamps (`ZTF22aaigqsr`),
- Authentic DESI Legacy Survey DR10 `g,r,z` color host-galaxy cutouts (`ZTF22aaigqsr`, `ZTF24abzxalv`),
- Authentic ZTF-BTS multi-band light curves (`ZTF22aaigqsr`, `ZTF20aavpnlv`) and Lupton `arcsinh` patches,
- Authentic Suite S1 empirical class-prior collapse probabilities,
- Bespoke flat 2D vector icons for every module (zero AI raster base, zero plastic shading).
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np
from PIL import Image


ROOT = Path("E:/LUSTRE")
SAMPLES_DIR = ROOT / "data" / "sample_ztf_events"
CUTOUTS_DIR = SAMPLES_DIR / "cutouts"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
PAPER_DIRS = [ROOT / "paper" / v / "figures" for v in ("icml2027", "kdd2027", "acl2027")]

# Consistent matte academic color palette (Okabe-Ito + slate neutrals on pure #FFFFFF)
C_BG = "#FFFFFF"
C_OUTER = "#9CA3AF"
C_STAGE = "#9CA3AF"
C_DASH = "#374151"
C_BOX = "#111827"
C_TEXT = "#111827"
C_SUB = "#374151"
C_BLUE = "#1F5A8A"
C_SKY = "#3B82B6"
C_TEAL = "#0F8B72"
C_VERM = "#D55E00"
C_AMBER = "#D97706"
C_PURP = "#6D28D9"
C_RED = "#B91C1C"
C_MUTED = "#6B7280"

FONT = "DejaVu Sans"


def _load_ztf_curve(obj_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (dt_days, mag_ab, mag_err, band_id, asinh_snr) from real ZTF-BTS .npz."""
    z = np.load(SAMPLES_DIR / f"{obj_id}.npz", allow_pickle=True)
    d = z["data"].astype(np.float64)
    if d.shape[1] >= 15:
        dt = d[:, 0]
        band = d[:, 2].astype(int)
        lf = d[:, 3]
        lfe = np.clip(d[:, 4], 0.01, 0.8)
        snr = np.clip(1.0 / (np.log(10.0) * lfe), 0.5, 80.0)
        asinh_snr = 0.25 * np.arcsinh(0.5 * snr)
    else:
        dt = d[:, 0] * 100.0
        asinh_snr = d[:, 3]
        lf = d[:, 4] * 1.5 + 2.0
        lfe = np.clip(np.expm1(d[:, 6]) / 10.0, 0.01, 0.8)
        band = np.argmax(d[:, 10:13], axis=1).astype(int)
    mag = 23.9 - 2.5 * lf
    mag_err = np.clip(2.5 * lfe, 0.02, 0.65)
    keep = (dt >= 0.0) & (dt <= 100.0) & np.isfinite(mag)
    order = np.argsort(dt[keep])
    return dt[keep][order], mag[keep][order], mag_err[keep][order], band[keep][order], asinh_snr[keep][order]


def _rbox(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    ec: str = C_BOX,
    fc: str = C_BG,
    lw: float = 1.4,
    ls: str = "-",
    rad: float = 0.8,
    zorder: int = 2,
) -> FancyBboxPatch:
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rad}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(p)
    return p


def _arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    color: str = C_BOX,
    lw: float = 1.45,
    ls: str = "-",
    mut: float = 11.0,
    rad: float = 0.0,
    zorder: int = 5,
) -> None:
    conn = f"arc3,rad={rad}" if rad != 0.0 else "arc3,rad=0.0"
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>",
        mutation_scale=mut,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=conn,
        zorder=zorder,
    )
    ax.add_patch(arr)


def _inset(fig: plt.Figure, x: float, y: float, w: float, h: float) -> plt.Axes:
    """Create an inset axis using 0..100 x 0..54 canvas coordinates."""
    ax_in = fig.add_axes([x / 100.0, y / 54.0, w / 100.0, h / 54.0], zorder=6)
    ax_in.set_facecolor(C_BG)
    return ax_in


def _place_cutout(
    fig: plt.Figure,
    img_path: Path,
    x: float,
    y: float,
    w: float,
    h: float,
    badge: str | None = None,
    reticle: bool = True,
) -> None:
    ax_im = _inset(fig, x, y, w, h)
    im = Image.open(img_path).convert("RGB")
    arr = np.asarray(im)
    ax_im.imshow(arr, aspect="auto", interpolation="bilinear")
    H, W = arr.shape[:2]
    if reticle:
        cx, cy = W * 0.5, H * 0.5
        gap, arm = W * 0.08, W * 0.20
        ax_im.plot([cx - arm, cx - gap], [cy, cy], color="#38BDF8", lw=0.85)
        ax_im.plot([cx + gap, cx + arm], [cy, cy], color="#38BDF8", lw=0.85)
        ax_im.plot([cx, cx], [cy - arm, cy - gap], color="#38BDF8", lw=0.85)
        ax_im.plot([cx, cx], [cy + gap, cy + arm], color="#38BDF8", lw=0.85)
    if badge:
        ax_im.text(
            0.05,
            0.93,
            badge,
            transform=ax_im.transAxes,
            ha="left",
            va="top",
            fontsize=5.8,
            fontfamily=FONT,
            fontweight="bold",
            color="#FFFFFF",
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "#111827", "alpha": 0.72, "edgecolor": "none"},
        )
    ax_im.set_xticks([])
    ax_im.set_yticks([])
    for sp in ax_im.spines.values():
        sp.set_visible(True)
        sp.set_color("#6B7280")
        sp.set_linewidth(0.8)


def _draw_transformer_stack(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    with_lora: bool = False,
) -> None:
    """Crisp flat 2D Transformer stack; when with_lora=True, adds low-rank A*B bypass."""
    stack_w = w * (0.64 if with_lora else 1.0)
    layer_colors = [C_BLUE, C_TEAL, C_SKY]
    n_layers = 3
    gap = h * 0.10
    lh = (h - gap * (n_layers - 1)) / n_layers

    for i in range(n_layers):
        ly = y + i * (lh + gap)
        col = layer_colors[i]
        _rbox(ax, x, ly, stack_w, lh, ec=col, fc=C_BG, lw=1.35, rad=0.35, zorder=4)
        # Attention head nodes inside block (pure white interior, clean flat nodes)
        xs = np.linspace(x + stack_w * 0.22, x + stack_w * 0.78, 3)
        cy = ly + lh * 0.5
        ax.plot([xs[0], xs[-1]], [cy, cy], color=col, lw=0.9, zorder=5)
        for nx in xs:
            ax.add_patch(Circle((nx, cy), radius=min(lh * 0.20, 0.26), facecolor=col, edgecolor=C_BG, lw=0.5, zorder=6))
        if i < n_layers - 1:
            for cx in (x + stack_w * 0.34, x + stack_w * 0.66):
                ax.plot([cx, cx], [ly + lh, ly + lh + gap], color=C_SUB, lw=1.0, zorder=3)

    if with_lora:
        # Side-branch low-rank LoRA hourglass (A down-proj -> rank r -> B up-proj)
        bx0 = x + stack_w + w * 0.08
        bw = w * 0.28
        by0 = y + h * 0.08
        bh = h * 0.84
        mid_y = by0 + bh * 0.50
        neck_w = bw * 0.36
        cx = bx0 + bw * 0.50

        # Tap from bottom & merge at top
        ax.plot([x + stack_w, cx], [y + lh * 0.5, by0], color=C_VERM, lw=1.1, zorder=4)
        ax.plot([cx, x + stack_w], [by0 + bh, y + h - lh * 0.5], color=C_VERM, lw=1.1, zorder=4)

        # Bottom trapezoid A
        poly_a = Polygon(
            [
                (bx0, by0),
                (bx0 + bw, by0),
                (cx + neck_w * 0.5, mid_y - bh * 0.05),
                (cx - neck_w * 0.5, mid_y - bh * 0.05),
            ],
            closed=True,
            facecolor=C_BG,
            edgecolor=C_VERM,
            linewidth=1.25,
            zorder=5,
        )
        # Top trapezoid B
        poly_b = Polygon(
            [
                (cx - neck_w * 0.5, mid_y + bh * 0.05),
                (cx + neck_w * 0.5, mid_y + bh * 0.05),
                (bx0 + bw, by0 + bh),
                (bx0, by0 + bh),
            ],
            closed=True,
            facecolor=C_BG,
            edgecolor=C_VERM,
            linewidth=1.25,
            zorder=5,
        )
        ax.add_patch(poly_a)
        ax.add_patch(poly_b)
        ax.plot([cx - neck_w * 0.55, cx + neck_w * 0.55], [mid_y, mid_y], color=C_VERM, lw=1.6, zorder=6)
        ax.text(cx, by0 + bh * 0.19, "A", ha="center", va="center", fontsize=5.8, fontfamily=FONT, fontweight="bold", color=C_VERM, zorder=7)
        ax.text(cx, by0 + bh * 0.81, "B", ha="center", va="center", fontsize=5.8, fontfamily=FONT, fontweight="bold", color=C_VERM, zorder=7)


def build_framework_diagram() -> None:
    """Render pure-vector LUSTRE framework diagram with authentic dataset cutouts and curves."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(14.0, 7.56), dpi=300, facecolor=C_BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=1)
    ax.set_facecolor(C_BG)
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 54.0)
    ax.axis("off")

    # =========================================================================
    # TOP TIER: Diagnosed Problem: Photometric Evidence & Prior Collapse
    # =========================================================================
    ax.text(
        50.0,
        51.6,
        "Diagnosed Problem: Photometric Evidence & Prior Collapse",
        ha="center",
        va="center",
        fontsize=12.5,
        fontfamily=FONT,
        fontweight="bold",
        color=C_TEXT,
    )
    _rbox(ax, 1.6, 30.8, 96.8, 19.2, ec=C_OUTER, fc=C_BG, lw=1.5, ls=(0, (5, 3.5)), rad=1.2, zorder=1)

    # --- 1. Survey Alerts (2x2 real telescope cutouts + real dataset light curve) ---
    ax.text(10.6, 48.0, "Survey Alerts", ha="center", va="center", fontsize=9.8, fontfamily=FONT, fontweight="bold", color=C_TEXT)
    _place_cutout(fig, CUTOUTS_DIR / "ZTF22aaigqsr_science.png", 4.6, 43.0, 5.6, 3.9, badge="Sci", reticle=True)
    _place_cutout(fig, CUTOUTS_DIR / "ZTF22aaigqsr_difference.png", 10.9, 43.0, 5.6, 3.9, badge="Diff", reticle=True)
    _place_cutout(fig, CUTOUTS_DIR / "ZTF24abzxalv_host_lsdr10.jpg", 4.6, 38.4, 5.6, 3.9, badge="Host", reticle=False)

    # 4th cell: crisp real ZTF20aavpnlv (SN Ia) multi-band light curve in vector space
    ax_s0 = _inset(fig, 10.9, 38.4, 5.6, 3.9)
    dt_ia, mag_ia, merr_ia, band_ia, _ = _load_ztf_curve("ZTF20aavpnlv")
    for b_id, col, mk in [(0, C_TEAL, "o"), (1, C_VERM, "s")]:
        m = band_ia == b_id
        if np.any(m):
            ax_s0.errorbar(dt_ia[m], mag_ia[m], yerr=merr_ia[m], fmt=mk, color=col, markersize=2.0, elinewidth=0.6, capsize=0.8, lw=0)
            ax_s0.plot(dt_ia[m], mag_ia[m], color=col, lw=0.65, alpha=0.65)
    ax_s0.invert_yaxis()
    ymin_s, ymax_s = ax_s0.get_ylim()
    ax_s0.set_ylim(ymin_s + 0.06 * (ymin_s - ymax_s), ymax_s - 0.34 * (ymin_s - ymax_s))
    ax_s0.set_xticks([])
    ax_s0.set_yticks([])
    ax_s0.text(0.06, 0.92, "LC g,r", transform=ax_s0.transAxes, ha="left", va="top", fontsize=5.2, fontfamily=FONT, fontweight="bold", color=C_TEXT)
    for sp in ax_s0.spines.values():
        sp.set_visible(True)
        sp.set_color("#6B7280")
        sp.set_linewidth(0.8)

    _arrow(ax, 17.4, 42.6, 22.8, 42.6)

    # --- 2. Open LLM (Zero-Shot / CoT) ---
    ax.text(31.8, 48.0, "Open LLM (Zero-Shot / CoT)", ha="center", va="center", fontsize=9.8, fontfamily=FONT, fontweight="bold", color=C_TEXT)
    _rbox(ax, 23.2, 38.8, 17.2, 7.6, ec=C_BOX, fc=C_BG, lw=1.5, rad=0.9, zorder=2)
    _draw_transformer_stack(ax, 24.6, 39.8, 4.8, 5.6, with_lora=False)
    # Token beam fan-out inside Open LLM box
    _rbox(ax, 30.6, 41.4, 2.3, 2.4, ec=C_TEAL, fc=C_BG, lw=1.2, rad=0.3, zorder=4)
    ax.text(31.75, 42.6, "CoT", ha="center", va="center", fontsize=6.2, fontfamily=FONT, fontweight="bold", color=C_TEAL, zorder=5)
    for ty, tcol, tlbl in [(44.5, C_BLUE, "Ia"), (42.6, C_AMBER, "CC"), (40.7, C_PURP, "?")]:
        _arrow(ax, 33.1, 42.6, 36.7, ty, color=C_SUB, lw=0.95, mut=7.5)
        _rbox(ax, 36.9, ty - 0.65, 2.3, 1.3, ec=tcol, fc=C_BG, lw=1.1, rad=0.2, zorder=4)
        ax.text(38.05, ty, tlbl, ha="center", va="center", fontsize=5.8, fontfamily=FONT, fontweight="bold", color=tcol, zorder=5)

    _arrow(ax, 40.8, 42.6, 45.4, 42.6)

    # --- 3. Text Serialization (Fragmented subword numeric tokens - replaces grey pie cards!) ---
    ax.text(52.8, 48.0, "Text Serialization", ha="center", va="center", fontsize=9.8, fontfamily=FONT, fontweight="bold", color=C_TEXT)
    _rbox(ax, 45.8, 38.8, 14.0, 7.6, ec=C_BOX, fc=C_BG, lw=1.45, rad=0.9, zorder=2)
    # Row 1: fragmented magnitude tokens ["18", ".", "42", "±0.3"] with red split ticks
    chips_top = [("18", 46.8, 2.5), (".", 49.9, 1.4), ("42", 51.9, 2.5), ("±0.3", 55.0, 3.8)]
    for txt, cx, cw in chips_top:
        _rbox(ax, cx, 43.0, cw, 2.1, ec=C_BLUE, fc=C_BG, lw=1.1, rad=0.25, zorder=4)
        ax.text(cx + cw * 0.5, 44.05, txt, ha="center", va="center", fontsize=6.6, fontfamily="monospace", fontweight="bold", color=C_TEXT, zorder=5)
    for sx in (49.6, 51.6, 54.7):
        ax.plot([sx, sx], [42.7, 45.4], color=C_VERM, lw=1.1, ls="--", zorder=5)
    # Row 2: missingness text tokens ["z:", "NaN", "w1:", "?"]
    chips_bot = [("z:", 46.8, 2.1), ("NaN", 49.4, 3.2), ("w1:", 53.1, 2.6), ("?", 56.2, 2.5)]
    for txt, cx, cw in chips_bot:
        ec_c = C_VERM if txt in ("NaN", "?") else C_MUTED
        _rbox(ax, cx, 39.8, cw, 2.0, ec=ec_c, fc=C_BG, lw=1.05, rad=0.25, zorder=4)
        ax.text(cx + cw * 0.5, 40.8, txt, ha="center", va="center", fontsize=6.3, fontfamily="monospace", fontweight="bold", color=ec_c, zorder=5)

    _arrow(ax, 60.2, 42.6, 64.6, 42.6)

    # --- 4. Post-Hoc Broker (Threshold / Decision-Tree Filter - replaces green neural net!) ---
    ax.text(71.4, 48.0, "Post-Hoc Broker", ha="center", va="center", fontsize=9.8, fontfamily=FONT, fontweight="bold", color=C_TEXT)
    _rbox(ax, 65.0, 38.8, 12.8, 7.6, ec=C_BOX, fc=C_BG, lw=1.45, rad=0.9, zorder=2)
    # Crisp flat 2D binary split tree inside Post-Hoc Broker
    rx, ry = 71.4, 44.6
    lx, ly = 68.4, 42.2
    mx, my = 74.4, 42.2
    leaves = [(66.9, 39.9, C_VERM), (69.9, 39.9, C_MUTED), (72.9, 39.9, C_BLUE), (75.9, 39.9, C_MUTED)]
    ax.plot([rx, lx], [ry - 0.55, ly + 0.55], color=C_SUB, lw=1.2, zorder=3)
    ax.plot([rx, mx], [ry - 0.55, my + 0.55], color=C_SUB, lw=1.2, zorder=3)
    ax.plot([lx, leaves[0][0]], [ly - 0.5, leaves[0][1] + 0.5], color=C_SUB, lw=1.05, zorder=3)
    ax.plot([lx, leaves[1][0]], [ly - 0.5, leaves[1][1] + 0.5], color=C_SUB, lw=1.05, zorder=3)
    ax.plot([mx, leaves[2][0]], [my - 0.5, leaves[2][1] + 0.5], color=C_SUB, lw=1.05, zorder=3)
    ax.plot([mx, leaves[3][0]], [my - 0.5, leaves[3][1] + 0.5], color=C_SUB, lw=1.05, zorder=3)
    for nx, ny, lbl in [(rx, ry, "τ₁"), (lx, ly, "τ₂"), (mx, my, "τ₃")]:
        _rbox(ax, nx - 1.15, ny - 0.58, 2.3, 1.16, ec=C_TEAL, fc=C_BG, lw=1.2, rad=0.25, zorder=4)
        ax.text(nx, ny, lbl, ha="center", va="center", fontsize=6.4, fontfamily=FONT, fontweight="bold", color=C_TEAL, zorder=5)
    for fx, fy, fcol in leaves:
        _rbox(ax, fx - 0.75, fy - 0.48, 1.5, 0.96, ec=fcol, fc=C_BG, lw=1.1, rad=0.18, zorder=4)

    _arrow(ax, 78.2, 42.6, 82.6, 42.6)

    # --- 5. Biased Triage (Real Suite S1 ZTF-BTS Per-Class F1 Collapse - replaces 1,2,3,4 list!) ---
    ax.text(89.8, 48.0, "Biased Triage", ha="center", va="center", fontsize=9.8, fontfamily=FONT, fontweight="bold", color=C_TEXT)
    _rbox(ax, 83.0, 38.8, 13.6, 7.6, ec=C_BOX, fc=C_BG, lw=1.45, rad=0.9, zorder=2)
    # Load exact empirical Suite S1 Zero-Shot Qwen2.5-7B per-class F1 collapse on ZTF-BTS
    s1_data = json.loads((RESULTS_DIR / "s1_open_llm_diagnostic.json").read_text(encoding="utf-8"))
    pf1 = s1_data["Qwen2.5-7B__zero_shot_summary"]["classification"]["per_class_f1"]
    ax_bias = _inset(fig, 84.7, 40.35, 11.1, 5.35)
    cls_names = ["Ia", "CC", "AGN", "SLS", "TDE"]
    s1_vals = [pf1["SN Ia"], pf1["SN CC"], pf1["AGN"], pf1["SLSN"], pf1["TDE"]]
    bar_cols = [C_VERM, C_MUTED, C_MUTED, C_MUTED, C_MUTED]
    xs_b = np.arange(len(cls_names))
    ax_bias.bar(xs_b, s1_vals, width=0.56, color=bar_cols, edgecolor=C_BOX, linewidth=0.6)
    ax_bias.set_ylim(0, 1.0)
    ax_bias.set_xticks(xs_b)
    ax_bias.set_xticklabels(cls_names, fontsize=5.2, fontfamily=FONT, fontweight="bold")
    ax_bias.set_yticks([0.0, 0.8])
    ax_bias.set_yticklabels(["0", ".8"], fontsize=5.0, fontfamily=FONT)
    ax_bias.text(0.56, 0.90, "Ia-Only Skew", transform=ax_bias.transAxes, ha="center", va="top", fontsize=5.5, fontfamily=FONT, fontweight="bold", color=C_VERM)
    ax_bias.spines["top"].set_visible(False)
    ax_bias.spines["right"].set_visible(False)
    ax_bias.spines["left"].set_linewidth(0.7)
    ax_bias.spines["bottom"].set_linewidth(0.7)
    ax_bias.tick_params(axis="x", length=1.5, pad=1.0)
    ax_bias.tick_params(axis="y", length=1.5, pad=1.0)

    # --- Three Bottom Diagnostic Callout Boxes (pure #FFFFFF fill!) ---
    # Box A: Flux Blindness (continuous curve lost to flat step quantization — zero X/cross!)
    _rbox(ax, 4.6, 32.0, 26.8, 4.4, ec=C_DASH, fc=C_BG, lw=1.35, ls=(0, (4.5, 3.0)), rad=0.85, zorder=2)
    wx = np.linspace(6.0, 10.8, 36)
    wy = 34.1 + 1.15 * np.sin((wx - 6.0) * 2.4) * np.exp(-0.22 * (wx - 8.4) ** 2)
    ax.plot(wx, wy, color=C_BLUE, lw=1.35, alpha=0.55, zorder=4)
    ax.step([6.0, 7.6, 9.2, 10.8], [33.5, 34.9, 33.4, 34.2], where="post", color=C_VERM, lw=1.55, ls="--", zorder=5)
    ax.text(20.2, 34.2, "Flux Blindness", ha="center", va="center", fontsize=10.0, fontfamily=FONT, fontweight="bold", color=C_TEXT)
    _arrow(ax, 17.5, 36.5, 22.8, 41.2, color=C_DASH, lw=1.3, ls=(0, (3.5, 2.5)), mut=9.5)

    # Box B: Missingness Shortcut (binary mask m in {0,1} [1, 0; 0, 1] + bypass arrow — zero checkmarks!)
    _rbox(ax, 34.8, 32.0, 29.6, 4.4, ec=C_DASH, fc=C_BG, lw=1.35, ls=(0, (4.5, 3.0)), rad=0.85, zorder=2)
    cells = [(36.4, 34.35, True), (38.05, 34.35, False), (36.4, 32.75, False), (38.05, 32.75, True)]
    for cx, cy, obs in cells:
        _rbox(
            ax,
            cx,
            cy,
            1.42,
            1.32,
            ec=C_TEAL if obs else C_VERM,
            fc=C_BG,
            lw=1.15,
            ls="-" if obs else "--",
            rad=0.18,
            zorder=4,
        )
        ax.text(
            cx + 0.71,
            cy + 0.66,
            "1" if obs else "0",
            ha="center",
            va="center",
            fontsize=6.4,
            fontfamily="monospace",
            fontweight="bold",
            color=C_TEAL if obs else C_VERM,
            zorder=5,
        )
    _arrow(ax, 39.7, 33.4, 42.1, 35.2, color=C_VERM, lw=1.35, rad=-0.35, mut=8.5, zorder=5)
    ax.text(52.8, 34.2, "Missingness Shortcut", ha="center", va="center", fontsize=10.0, fontfamily=FONT, fontweight="bold", color=C_TEXT)
    _arrow(ax, 46.5, 36.5, 51.5, 38.7, color=C_DASH, lw=1.3, ls=(0, (3.5, 2.5)), mut=9.5)

    # Box C: Majority Prior Collapse
    _rbox(ax, 67.8, 32.0, 28.8, 4.4, ec=C_DASH, fc=C_BG, lw=1.35, ls=(0, (4.5, 3.0)), rad=0.85, zorder=2)
    # Long-tail collapse icon
    ax.plot([69.3, 69.3, 73.8], [35.6, 32.8, 32.8], color=C_BOX, lw=1.25, zorder=4)
    ax.add_patch(Rectangle((69.7, 32.8), 0.95, 2.55, facecolor=C_VERM, edgecolor="none", zorder=4))
    ax.add_patch(Rectangle((71.0, 32.8), 0.85, 0.55, facecolor=C_BLUE, edgecolor="none", zorder=4))
    ax.add_patch(Rectangle((72.2, 32.8), 0.85, 0.25, facecolor=C_TEAL, edgecolor="none", zorder=4))
    ax.text(84.8, 34.2, "Majority Prior Collapse", ha="center", va="center", fontsize=10.0, fontfamily=FONT, fontweight="bold", color=C_TEXT)
    _arrow(ax, 79.5, 36.5, 85.2, 38.7, color=C_DASH, lw=1.3, ls=(0, (3.5, 2.5)), mut=9.5)

    # =========================================================================
    # BOTTOM TIER: Proposed Framework: LUSTRE
    # =========================================================================
    ax.text(
        50.0,
        28.4,
        "Proposed Framework: LUSTRE",
        ha="center",
        va="center",
        fontsize=12.8,
        fontfamily=FONT,
        fontweight="bold",
        color=C_TEXT,
    )
    _rbox(ax, 1.6, 1.2, 96.8, 25.6, ec=C_OUTER, fc=C_BG, lw=1.5, ls=(0, (5, 3.5)), rad=1.2, zorder=1)

    # -------------------------------------------------------------------------
    # PANEL 1: PIPT Reprogramming (x=2.7..34.2, y=2.2..25.8)
    # -------------------------------------------------------------------------
    _rbox(ax, 2.7, 2.2, 31.5, 23.6, ec=C_STAGE, fc=C_BG, lw=1.6, rad=1.0, zorder=2)
    ax.text(18.45, 24.1, "PIPT Reprogramming", ha="center", va="center", fontsize=11.0, fontfamily=FONT, fontweight="bold", color=C_TEXT)

    # Left Dashed Sub-Container: Inputs (100% Real Dataset Curves + Real Telescope Cutouts!)
    _rbox(ax, 3.5, 3.2, 13.5, 19.2, ec=C_DASH, fc=C_BG, lw=1.3, ls=(0, (4.2, 2.8)), rad=0.8, zorder=3)
    ax.text(10.25, 22.4, "Inputs", ha="center", va="center", fontsize=8.8, fontfamily=FONT, fontweight="bold", color=C_TEXT,
            bbox={"boxstyle": "square,pad=0.15", "facecolor": C_BG, "edgecolor": "none"}, zorder=5)

    # Top Input: ZTF22aaigqsr Multi-Band Light Curve (enclosed cleanly inside card & Inputs border!)
    ax.text(10.25, 20.95, "Multi-Band Light Curve", ha="center", va="center", fontsize=7.5, fontfamily=FONT, fontweight="bold", color=C_TEXT)
    _rbox(ax, 4.15, 11.45, 12.25, 8.65, ec="#6B7280", fc=C_BG, lw=0.9, rad=0.35, zorder=4)
    ax_lc = _inset(fig, 5.75, 13.05, 10.25, 6.65)
    dt_tde, mag_tde, merr_tde, band_tde, asinh_tde = _load_ztf_curve("ZTF22aaigqsr")
    for b_id, b_lbl, col, mk in [(0, "g", C_TEAL, "o"), (1, "r", C_VERM, "s"), (2, "i", C_PURP, "^")]:
        m = band_tde == b_id
        if np.any(m):
            ax_lc.errorbar(
                dt_tde[m],
                mag_tde[m],
                yerr=merr_tde[m],
                fmt=mk,
                color=col,
                markersize=2.5,
                elinewidth=0.65,
                capsize=1.0,
                label=b_lbl,
            )
    ax_lc.invert_yaxis()
    ax_lc.set_xlim(-3, 64)
    ax_lc.set_ylim(19.3, 16.5)
    ax_lc.set_xticks([0, 25, 50])
    ax_lc.set_yticks([17, 18, 19])
    ax_lc.tick_params(axis="both", labelsize=5.0, length=1.5, pad=0.8)
    ax_lc.set_xlabel("Days (ZTF22aaigqsr)", fontsize=5.1, fontfamily=FONT, labelpad=0.8)
    ax_lc.set_ylabel("AB mag", fontsize=5.1, fontfamily=FONT, labelpad=0.8)
    ax_lc.legend(loc="lower right", frameon=False, ncol=3, fontsize=5.0, handletextpad=0.12, columnspacing=0.3, borderpad=0.05)
    ax_lc.spines["top"].set_visible(False)
    ax_lc.spines["right"].set_visible(False)
    ax_lc.spines["left"].set_linewidth(0.65)
    ax_lc.spines["bottom"].set_linewidth(0.65)

    # Bottom Input: Real Pan-STARRS1 gri Host-Galaxy Sky Cutout + Exact Manifest Context!
    ax.text(10.25, 10.15, "Host & Survey Context", ha="center", va="center", fontsize=7.5, fontfamily=FONT, fontweight="bold", color=C_TEXT)
    _place_cutout(fig, CUTOUTS_DIR / "ZTF22aaigqsr_host_ps1_gri.png", 4.15, 4.05, 5.6, 5.25, badge="PS1 gri", reticle=True)
    # Right half of Host & Survey Context: exact ZTF22aaigqsr manifest values + missing block indicator on pure white
    _rbox(ax, 10.15, 4.05, 6.25, 5.25, ec="#6B7280", fc=C_BG, lw=0.95, rad=0.35, zorder=4)
    ctx_rows = [
        ("sep", "0.94\"", C_TEXT),
        ("r_host", "15.3m", C_TEXT),
        ("z_phot", "0.046", C_BLUE),
        ("WISE", "[Mask]", C_VERM),
    ]
    for r_i, (rk, rv, rcol) in enumerate(ctx_rows):
        ry = 8.48 - r_i * 1.16
        ax.text(10.5, ry, rk, ha="left", va="center", fontsize=5.5, fontfamily="monospace", color=C_SUB, zorder=5)
        ax.text(16.05, ry, rv, ha="right", va="center", fontsize=5.5, fontfamily="monospace", fontweight="bold", color=rcol, zorder=5)

    # Right Dashed Sub-Container of PIPT: 3 Pure-#FFFFFF Solid Cards (Comment 7: 统一白底!)
    _rbox(ax, 18.85, 3.2, 14.55, 19.2, ec=C_DASH, fc=C_BG, lw=1.3, ls=(0, (4.2, 2.8)), rad=0.8, zorder=3)

    # Clean horizontal arrows in the white gutter between Inputs (x=17.0) and PIPT dashed box (x=18.85)
    for ay in (19.0, 12.8, 6.6):
        _arrow(ax, 17.15, ay, 18.75, ay, lw=1.3, mut=8.5)

    # Card 1: Asinh Flux Patches (with REAL ZTF22aaigqsr arcsinh data sliced into patches!)
    _rbox(ax, 19.5, 16.4, 13.25, 5.2, ec=C_BOX, fc=C_BG, lw=1.4, rad=0.65, zorder=4)
    ax_ap = _inset(fig, 20.1, 17.0, 4.4, 4.0)
    for b_id, col in [(0, C_TEAL), (1, C_VERM), (2, C_PURP)]:
        m = band_tde == b_id
        if np.any(m):
            ax_ap.plot(dt_tde[m], asinh_tde[m], marker="o", markersize=1.8, lw=0.75, color=col)
    for px in (15, 32, 48):
        ax_ap.axvline(px, color="#9CA3AF", lw=0.65, ls="--")
    ax_ap.set_xticks([])
    ax_ap.set_yticks([])
    for sp in ax_ap.spines.values():
        sp.set_visible(True)
        sp.set_color("#9CA3AF")
        sp.set_linewidth(0.7)
    ax.text(28.65, 19.0, "Asinh Flux\nPatches", ha="center", va="center", fontsize=8.4, fontfamily=FONT, fontweight="bold", color=C_TEXT, zorder=5)

    # Card 2: Thin-QR Mask Gate (pure #FFFFFF fill + crisp orthogonal projection icon!)
    _rbox(ax, 19.5, 10.2, 13.25, 5.2, ec=C_BOX, fc=C_BG, lw=1.4, rad=0.65, zorder=4)
    # Orthogonal axes Q_m (horizontal) and z^\perp (vertical) + diagonal raw vector u projected onto vertical
    ox, oy = 20.6, 11.1
    _arrow(ax, ox, oy, ox + 3.4, oy, color=C_MUTED, lw=1.25, mut=7.5, zorder=5)
    _arrow(ax, ox, oy, ox, oy + 3.5, color=C_BLUE, lw=1.4, mut=8.0, zorder=5)
    _arrow(ax, ox, oy, ox + 2.7, oy + 2.8, color=C_VERM, lw=1.15, ls="--", mut=7.5, zorder=5)
    ax.plot([ox + 2.7, ox], [oy + 2.8, oy + 2.8], color=C_BLUE, lw=0.9, ls=":", zorder=5)
    # Right-angle square symbol
    ax.plot([ox, ox + 0.55, ox + 0.55], [oy + 0.55, oy + 0.55, oy], color=C_BOX, lw=0.9, zorder=5)
    ax.text(ox + 3.2, oy + 0.45, "Qm", ha="center", va="bottom", fontsize=5.4, fontfamily=FONT, color=C_MUTED, zorder=5)
    ax.text(28.65, 12.8, "Thin-QR\nMask Gate", ha="center", va="center", fontsize=8.4, fontfamily=FONT, fontweight="bold", color=C_TEXT, zorder=5)

    # Card 3: Lexical Prototypes (pure #FFFFFF fill + semantic word-anchor icon!)
    _rbox(ax, 19.5, 4.0, 13.25, 5.2, ec=C_BOX, fc=C_BG, lw=1.4, rad=0.65, zorder=4)
    proto_tags = [(20.2, 7.65, "rise", C_BLUE), (20.2, 6.25, "blue", C_TEAL), (20.2, 4.85, "host", C_VERM)]
    for px, py, plbl, pcol in proto_tags:
        _rbox(ax, px, py, 2.5, 1.02, ec=pcol, fc=C_BG, lw=1.05, rad=0.22, zorder=5)
        ax.text(px + 1.25, py + 0.51, plbl, ha="center", va="center", fontsize=5.5, fontfamily=FONT, fontweight="bold", color=pcol, zorder=6)
        ax.plot([px + 2.55, 23.85], [py + 0.51, 6.75], color=pcol, lw=0.85, zorder=5)
    ax.add_patch(Circle((24.0, 6.75), radius=0.35, facecolor=C_BLUE, edgecolor=C_BOX, lw=0.8, zorder=6))
    ax.text(28.65, 6.6, "Lexical\nPrototypes", ha="center", va="center", fontsize=8.4, fontfamily=FONT, fontweight="bold", color=C_TEXT, zorder=5)

    # Clean stage transition arrow in white gutter between Panel 1 (x=34.2) and Panel 2 (x=36.0)
    _arrow(ax, 34.35, 13.2, 35.9, 13.2, lw=1.5, mut=10.0)

    # -------------------------------------------------------------------------
    # PANEL 2: HLA + CPVA Alignment (x=36.0..66.5, y=2.2..25.8)
    # -------------------------------------------------------------------------
    _rbox(ax, 36.0, 2.2, 30.5, 23.6, ec=C_STAGE, fc=C_BG, lw=1.6, rad=1.0, zorder=2)
    ax.text(51.3, 24.1, "HLA + CPVA Alignment", ha="center", va="center", fontsize=11.0, fontfamily=FONT, fontweight="bold", color=C_TEXT)
    ax.text(59.2, 3.3, "LLM Training Phase", ha="center", va="center", fontsize=8.4, fontfamily=FONT, fontweight="bold", color=C_TEXT)

    # Soft Prefix Z_PIPT (14 continuous soft-token matrix columns on pure #FFFFFF)
    ax.text(39.4, 18.8, "Soft\nPrefix", ha="center", va="center", fontsize=8.6, fontfamily=FONT, fontweight="bold", color=C_TEXT)
    _rbox(ax, 37.0, 9.8, 4.8, 6.8, ec=C_BOX, fc=C_BG, lw=1.35, rad=0.45, zorder=4)
    tok_cols = [C_BLUE, C_SKY, C_TEAL, C_VERM, C_PURP]
    for c_i, tcol in enumerate(tok_cols):
        tx = 37.45 + c_i * 0.82
        for r_i in range(4):
            ty = 10.4 + r_i * 1.45
            _rbox(ax, tx, ty, 0.56, 1.05, ec=tcol, fc=C_BG if (r_i + c_i) % 2 == 1 else tcol, lw=0.85, rad=0.1, zorder=5)
    ax.text(39.4, 8.2, r"$\mathbf{Z}_{\mathrm{PIPT}}$", ha="center", va="center", fontsize=9.2, fontfamily=FONT, fontweight="bold", color=C_TEXT)

    _arrow(ax, 42.1, 13.2, 44.3, 13.2, lw=1.35, mut=9.5)

    # Open LLM (LoRA) — 100% glitch-free vector Transformer + LoRA A/B side adapter (Comment 6!)
    _draw_transformer_stack(ax, 44.6, 9.6, 6.6, 7.2, with_lora=True)
    ax.text(47.9, 7.4, "Open LLM\n(4-bit + LoRA)", ha="center", va="center", fontsize=8.3, fontfamily=FONT, fontweight="bold", color=C_TEXT)

    _arrow(ax, 51.5, 13.2, 53.6, 13.2, lw=1.35, mut=9.5)

    # Right Dashed Sub-Container: HLA Prior Decoupling + CPVA Rule Alignment
    _rbox(ax, 53.8, 5.0, 12.0, 17.4, ec=C_DASH, fc=C_BG, lw=1.3, ls=(0, (4.2, 2.8)), rad=0.8, zorder=3)
    ax.plot([54.6, 65.0], [13.6, 13.6], color=C_DASH, lw=1.0, ls="--", zorder=4)

    # Top half: HLA Prior Decoupling
    ax.text(59.8, 20.4, "HLA Prior\nDecoupling", ha="center", va="center", fontsize=8.4, fontfamily=FONT, fontweight="bold", color=C_TEXT)
    # Hierarchy tree (left) + balanced class bars (right)
    ax.plot([56.8, 55.5], [17.7, 16.2], color=C_SUB, lw=1.1, zorder=4)
    ax.plot([56.8, 58.1], [17.7, 16.2], color=C_SUB, lw=1.1, zorder=4)
    _rbox(ax, 56.15, 17.7, 1.3, 0.85, ec=C_BLUE, fc=C_BG, lw=1.1, rad=0.15, zorder=5)
    _rbox(ax, 54.85, 15.35, 1.3, 0.85, ec=C_TEAL, fc=C_BG, lw=1.1, rad=0.15, zorder=5)
    _rbox(ax, 57.45, 15.35, 1.3, 0.85, ec=C_VERM, fc=C_BG, lw=1.1, rad=0.15, zorder=5)
    for b_i, (blen, bcol) in enumerate([(3.6, C_BLUE), (3.3, C_TEAL), (3.5, C_VERM), (3.1, C_PURP)]):
        by = 18.0 - b_i * 0.92
        ax.add_patch(Rectangle((60.2, by), blen, 0.56, facecolor=bcol, edgecolor="none", zorder=5))

    # Bottom half: CPVA Rule Alignment (zero check/cross marks!)
    ax.text(59.8, 11.7, "CPVA Rule\nAlignment", ha="center", va="center", fontsize=8.4, fontfamily=FONT, fontweight="bold", color=C_TEXT)
    # Minimal-edit counterfactual preference pair: y+ (Aligned) vs y- (Perturbed)
    _rbox(ax, 54.8, 8.2, 4.6, 1.75, ec=C_TEAL, fc=C_BG, lw=1.2, rad=0.25, zorder=5)
    ax.text(57.1, 9.08, "y⁺  r = 1.0", ha="center", va="center", fontsize=6.0, fontfamily=FONT, fontweight="bold", color=C_TEAL, zorder=6)
    _rbox(ax, 54.8, 5.85, 4.6, 1.75, ec=C_VERM, fc=C_BG, lw=1.2, ls="--", rad=0.25, zorder=5)
    ax.text(57.1, 6.73, "y⁻  r = 0.0", ha="center", va="center", fontsize=6.0, fontfamily=FONT, fontweight="bold", color=C_VERM, zorder=6)
    # Margin separation double arrow Δ
    _arrow(ax, 60.5, 7.2, 60.5, 9.5, color=C_BLUE, lw=1.2, mut=7.5, zorder=5)
    _arrow(ax, 60.5, 8.4, 60.5, 6.1, color=C_VERM, lw=1.2, mut=7.5, zorder=5)
    ax.text(63.1, 7.85, "Δ margin\nDPO", ha="center", va="center", fontsize=6.2, fontfamily=FONT, fontweight="bold", color=C_SUB, zorder=5)

    # Clean stage transition arrow in white gutter between Panel 2 (x=66.5) and Panel 3 (x=68.3)
    _arrow(ax, 66.65, 13.2, 68.2, 13.2, lw=1.5, mut=10.0)

    # -------------------------------------------------------------------------
    # PANEL 3: DCTC Triage (x=68.3..97.3, y=2.2..25.8)
    # -------------------------------------------------------------------------
    _rbox(ax, 68.3, 2.2, 29.0, 23.6, ec=C_STAGE, fc=C_BG, lw=1.6, rad=1.0, zorder=2)
    ax.text(82.7, 24.1, "DCTC Triage", ha="center", va="center", fontsize=11.0, fontfamily=FONT, fontweight="bold", color=C_TEXT)
    ax.text(89.2, 3.3, "LLM Inference Phase", ha="center", va="center", fontsize=8.4, fontfamily=FONT, fontweight="bold", color=C_TEXT)

    # <DECISION> Logits vertical vector bar
    _rbox(ax, 69.3, 9.0, 2.6, 8.4, ec=C_BOX, fc=C_BG, lw=1.35, rad=0.35, zorder=4)
    ax.add_patch(Rectangle((69.75, 14.5), 1.7, 2.3, facecolor=C_BLUE, edgecolor="none", zorder=5))
    ax.add_patch(Rectangle((69.75, 12.5), 1.7, 1.4, facecolor=C_TEAL, edgecolor="none", zorder=5))
    ax.add_patch(Circle((70.6, 11.55), radius=0.16, facecolor=C_TEXT, zorder=5))
    ax.add_patch(Circle((70.6, 11.05), radius=0.16, facecolor=C_TEXT, zorder=5))
    ax.add_patch(Rectangle((69.75, 9.55), 1.7, 1.0, facecolor=C_AMBER, edgecolor="none", zorder=5))
    ax.text(70.6, 7.2, "<DECISION>\nLogits", ha="center", va="center", fontsize=7.6, fontfamily=FONT, fontweight="bold", color=C_TEXT)

    # Split arrows from <DECISION> Logits to Max-Mondrian Sets & Disguise OOD + PRV
    ax.plot([72.1, 73.3], [13.2, 13.2], color=C_BOX, lw=1.4, zorder=4)
    ax.plot([73.3, 73.3], [8.8, 17.8], color=C_BOX, lw=1.4, zorder=4)
    _arrow(ax, 73.3, 17.8, 74.8, 17.8, lw=1.4, mut=9.5)
    _arrow(ax, 73.3, 8.8, 74.8, 8.8, lw=1.4, mut=9.5)

    # Top Card: Max-Mondrian Sets (pure #FFFFFF fill + class x stratum quantile intersection!)
    _rbox(ax, 75.0, 14.2, 12.4, 7.2, ec=C_BOX, fc=C_BG, lw=1.45, rad=0.75, zorder=4)
    ax.text(81.2, 19.6, "Max-Mondrian\nSets", ha="center", va="center", fontsize=8.4, fontfamily=FONT, fontweight="bold", color=C_TEXT, zorder=5)
    # Quantile intersection visual: q_cls & q_str bars with max threshold line
    ax.plot([76.6, 85.8], [15.1, 15.1], color=C_SUB, lw=1.0, zorder=5)
    ax.add_patch(Rectangle((77.2, 15.1), 1.4, 1.45, facecolor=C_SKY, edgecolor=C_BOX, lw=0.6, zorder=5))
    ax.add_patch(Rectangle((79.5, 15.1), 1.4, 2.25, facecolor=C_BLUE, edgecolor=C_BOX, lw=0.6, zorder=5))
    ax.plot([76.6, 82.0], [17.35, 17.35], color=C_VERM, lw=1.2, ls="--", zorder=6)
    ax.text(84.1, 16.5, r"$\max(\hat{q}_y,\hat{q}_g)$", ha="center", va="center", fontsize=6.5, fontfamily=FONT, fontweight="bold", color=C_VERM, zorder=6)

    # Bottom Card: Disguise OOD & PRV Audit (Mahalanobis ellipse + 4-Axis Polar/Diamond Profile — zero shield, zero checkmarks!)
    _rbox(ax, 75.0, 5.2, 12.4, 7.2, ec=C_BOX, fc=C_BG, lw=1.45, rad=0.75, zorder=4)
    ax.text(81.2, 10.7, "Disguise OOD\n& PRV Audit", ha="center", va="center", fontsize=8.3, fontfamily=FONT, fontweight="bold", color=C_TEXT, zorder=5)
    # Left icon: Mahalanobis iso-contours + out-of-distribution star
    ex, ey = 78.0, 7.25
    ax.add_patch(Ellipse((ex, ey), width=3.2, height=1.9, angle=22, facecolor=C_BG, edgecolor=C_BLUE, lw=1.1, ls="--", zorder=5))
    ax.add_patch(Ellipse((ex, ey), width=1.8, height=1.05, angle=22, facecolor=C_BG, edgecolor=C_BLUE, lw=1.2, zorder=5))
    ax.add_patch(Circle((ex - 0.2, ey + 0.1), radius=0.18, facecolor=C_BLUE, zorder=6))
    ax.add_patch(Circle((ex + 0.25, ey - 0.12), radius=0.18, facecolor=C_BLUE, zorder=6))
    ax.plot([ex + 1.85], [ey + 1.05], marker="*", markersize=7.5, color=C_VERM, zorder=7)
    # Right icon: 4-Axis Physical Consistency Polar Diamond (Axes 1..4 of PRV — zero shield, zero checkmark!)
    px_c, py_c = 84.25, 7.25
    rad_out = 1.55
    ax.plot([px_c - rad_out, px_c + rad_out], [py_c, py_c], color="#9CA3AF", lw=0.85, zorder=5)
    ax.plot([px_c, px_c], [py_c - rad_out, py_c + rad_out], color="#9CA3AF", lw=0.85, zorder=5)
    outer_diam = Polygon(
        [(px_c, py_c + rad_out), (px_c + rad_out, py_c), (px_c, py_c - rad_out), (px_c - rad_out, py_c)],
        closed=True,
        facecolor=C_BG,
        edgecolor="#9CA3AF",
        linewidth=0.9,
        linestyle="--",
        zorder=5,
    )
    ax.add_patch(outer_diam)
    inner_pts = [(px_c, py_c + 1.32), (px_c + 1.25, py_c), (px_c, py_c - 1.18), (px_c - 1.35, py_c)]
    inner_diam = Polygon(
        inner_pts,
        closed=True,
        facecolor=C_BG,
        edgecolor=C_TEAL,
        linewidth=1.35,
        zorder=6,
    )
    ax.add_patch(inner_diam)
    for vx, vy in inner_pts:
        ax.add_patch(Circle((vx, vy), radius=0.17, facecolor=C_TEAL, edgecolor=C_BG, lw=0.4, zorder=7))

    # Merge arrows into Verified Triage
    ax.plot([87.5, 88.6], [17.8, 17.8], color=C_BOX, lw=1.4, zorder=4)
    ax.plot([87.5, 88.6], [8.8, 8.8], color=C_BOX, lw=1.4, zorder=4)
    ax.plot([88.6, 88.6], [8.8, 17.8], color=C_BOX, lw=1.4, zorder=4)
    _arrow(ax, 88.6, 13.3, 89.8, 13.3, lw=1.45, mut=9.5)

    # Right Output Card: Verified Triage (Conformal Set + OOD + PRV score — zero checkmarks!)
    ax.text(93.4, 20.6, "Verified\nTriage", ha="center", va="center", fontsize=8.8, fontfamily=FONT, fontweight="bold", color=C_TEXT)
    _rbox(ax, 90.0, 7.6, 6.8, 10.8, ec=C_BOX, fc=C_BG, lw=1.45, rad=0.65, zorder=4)
    # Pill 1: Calibrated 90% Conformal Set {TDE}
    _rbox(ax, 90.55, 14.9, 5.7, 2.7, ec=C_TEAL, fc=C_BG, lw=1.2, rad=0.35, zorder=5)
    ax.text(93.4, 16.75, "90% Set", ha="center", va="center", fontsize=5.6, fontfamily=FONT, color=C_SUB, zorder=6)
    ax.text(93.4, 15.65, "{TDE}", ha="center", va="center", fontsize=6.6, fontfamily=FONT, fontweight="bold", color=C_TEAL, zorder=6)
    # Pill 2: OOD Anomaly Score
    _rbox(ax, 90.55, 11.55, 5.7, 2.6, ec=C_AMBER, fc=C_BG, lw=1.15, rad=0.35, zorder=5)
    ax.text(93.4, 13.3, "Disguise OOD", ha="center", va="center", fontsize=5.3, fontfamily=FONT, color=C_SUB, zorder=6)
    ax.text(93.4, 12.25, "Low (14%)", ha="center", va="center", fontsize=6.1, fontfamily=FONT, fontweight="bold", color=C_AMBER, zorder=6)
    # Pill 3: Verified Rationale Score
    _rbox(ax, 90.55, 8.25, 5.7, 2.6, ec=C_BLUE, fc=C_BG, lw=1.15, rad=0.35, zorder=5)
    ax.text(93.4, 10.0, "Tier-2 PRV", ha="center", va="center", fontsize=5.4, fontfamily=FONT, color=C_SUB, zorder=6)
    ax.text(93.4, 8.95, "4/4 Axes", ha="center", va="center", fontsize=6.1, fontfamily=FONT, fontweight="bold", color=C_BLUE, zorder=6)

    # Export TRUE vector PDF + 300-DPI crisp PNG and sync to all 3 paper venue directories
    pdf_out = FIG_DIR / "lustre_framework.pdf"
    png_out = FIG_DIR / "lustre_framework.png"
    fig.savefig(pdf_out, format="pdf", facecolor=C_BG)
    fig.savefig(png_out, format="png", dpi=300, facecolor=C_BG)
    plt.close(fig)

    for pdir in PAPER_DIRS:
        pdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pdf_out, pdir / "lustre_framework.pdf")
        shutil.copy2(png_out, pdir / "lustre_framework.png")
    print(f"[SAVED PURE-VECTOR + REAL-DATA FRAMEWORK] {pdf_out} & {png_out}")


if __name__ == "__main__":
    build_framework_diagram()
