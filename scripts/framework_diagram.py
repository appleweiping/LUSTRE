"""TempoRAC-style publication framework diagram builder for LUSTRE.

Combines the clean `TempoRAC`-aesthetic two-tier vector-style illustration plate
(`figures/assets/lustre_temporac_base.png`, featuring the Qwen backbone icon,
multi-shade soft-token ribbons, counterfactual density alignment, and bold
condensed typography on pure `#FFFFFF` backgrounds) with lossless high-DPI
observational survey assets from our frozen ZTF-BTS benchmark:
- Palomar P48 ZTF Science & Difference CCD alert cutouts (`ZTF22aaigqsr`),
- DESI Legacy Survey DR10 (`ZTF24abzxalv`) & Pan-STARRS1 `gri` (`ZTF22aaigqsr`) host-galaxy cutouts,
- Authentic multi-band dataset light curves (`ZTF22aaigqsr` g/r/i and `ZTF20aavpnlv` g/r).
"""

from __future__ import annotations

import io
import math
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage


ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = ROOT / "data" / "sample_ztf_events"
CUTOUTS_DIR = SAMPLES_DIR / "cutouts"
FIG_DIR = ROOT / "figures"
ASSETS_DIR = FIG_DIR / "assets"
PAPER_DIRS = [ROOT / "paper" / v / "figures" for v in ("icml2027", "kdd2027", "acl2027")]


def _load_ztf_curve(obj_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    z = np.load(SAMPLES_DIR / f"{obj_id}.npz", allow_pickle=True)
    d = z["data"].astype(np.float64)
    if d.shape[1] >= 15:
        dt = d[:, 0]
        band = d[:, 2].astype(int)
        lf = d[:, 3]
        lfe = np.clip(d[:, 4], 0.01, 0.8)
    else:
        dt = d[:, 0] * 100.0
        lf = d[:, 4] * 1.5 + 2.0
        lfe = np.clip(np.expm1(d[:, 6]) / 10.0, 0.01, 0.8)
        band = np.argmax(d[:, 10:13], axis=1).astype(int)
    mag = 23.9 - 2.5 * lf
    mag_err = np.clip(2.5 * lfe, 0.02, 0.65)
    keep = (dt >= 0.0) & (dt <= 100.0) & np.isfinite(mag)
    order = np.argsort(dt[keep])
    return dt[keep][order], mag[keep][order], mag_err[keep][order], band[keep][order]


def _trim_stamp_margin(p: Path) -> Image.Image:
    """Trim ALeRCE's white PNG padding so dark CCD sky fills the stamp edge-to-edge."""
    im = Image.open(p).convert("RGB")
    arr = np.array(im)
    dark = np.any(arr < 240, axis=-1)
    ys, xs = np.where(dark)
    if len(xs) > 10:
        return im.crop((int(xs.min()) + 1, int(ys.min()) + 1, int(xs.max()), int(ys.max())))
    return im


def _framed(im: Image.Image, w_px: int, h_px: int, border_px: int = 4, nearest: bool = False) -> Image.Image:
    iw, ih = w_px - 2 * border_px, h_px - 2 * border_px
    resample = Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS
    inner = im.resize((iw, ih), resample)
    out = Image.new("RGB", (w_px, h_px), (38, 50, 56))
    out.paste(inner, (border_px, border_px))
    return out


def _render_clean_lc_card(obj_id: str, w_px: int, h_px: int, border_px: int = 4) -> Image.Image:
    """Render an axis-free real ZTF multi-band light-curve card on #FFFFFF."""
    iw, ih = w_px - 2 * border_px, h_px - 2 * border_px
    dt, mag, merr, band = _load_ztf_curve(obj_id)
    dpi = 200
    fig, ax = plt.subplots(figsize=(iw / dpi, ih / dpi), dpi=dpi)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    for gy in np.linspace(mag.min(), mag.max(), 4):
        ax.axhline(gy, color="#E5E7EB", lw=0.75, zorder=1)
    ms = 2.8 if iw >= 200 else 1.9
    palette = [(0, "#0D9488", "o"), (1, "#EA580C", "s"), (2, "#7C3AED", "^")]
    for b_id, col, mk in palette:
        m = band == b_id
        if np.any(m):
            ax.plot(dt[m], mag[m], color=col, lw=1.15, alpha=0.80, zorder=2)
            ax.errorbar(
                dt[m],
                mag[m],
                yerr=merr[m],
                fmt=mk,
                color=col,
                markersize=ms,
                elinewidth=0.8,
                capsize=1.2,
                zorder=3,
            )
    ax.invert_yaxis()
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin + 0.12 * (ymin - ymax), ymax - 0.15 * (ymin - ymax))
    xmin, xmax = dt.min(), dt.max()
    span = max(xmax - xmin, 1.0)
    ax.set_xlim(xmin - 0.08 * span, xmax + 0.08 * span)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.subplots_adjust(left=0.04, right=0.96, bottom=0.06, top=0.94)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="#FFFFFF")
    plt.close(fig)
    buf.seek(0)
    inner = Image.open(buf).convert("RGB").resize((iw, ih), Image.Resampling.LANCZOS)
    out = Image.new("RGB", (w_px, h_px), (38, 50, 56))
    out.paste(inner, (border_px, border_px))
    return out


def _fig_to_pil(fig: plt.Figure, w_px: int, h_px: int, dpi: int = 200) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="#FFFFFF")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB").resize((w_px, h_px), Image.Resampling.LANCZOS)


def _render_broker_partition_icon(w_px: int, h_px: int) -> Image.Image:
    """2D Axis-Aligned Tree/Rule Feature-Space Partition Map (TempoRAC matte style)."""
    dpi = 200
    fig, ax = plt.subplots(figsize=(w_px / dpi, h_px / dpi), dpi=dpi)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8.2)
    ax.axis("off")

    stroke = "#263238"
    # 5 axis-aligned decision regions inside x=0.8..9.2, y=0.7..7.5
    # Left-top (coral), Left-bot (slate), Right-top-left (teal), Right-top-right (gold), Right-bot (steel blue)
    regions = [
        (0.8, 4.1, 3.8, 3.4, "#E2785C"),
        (0.8, 0.7, 3.8, 3.4, "#CBD5E1"),
        (4.6, 3.6, 2.3, 3.9, "#639A8E"),
        (6.9, 3.6, 2.3, 3.9, "#E2A642"),
        (4.6, 0.7, 4.6, 2.9, "#537FA8"),
    ]
    for rx, ry, rw, rh, fc in regions:
        ax.add_patch(Rectangle((rx, ry), rw, rh, facecolor=fc, edgecolor=stroke, linewidth=1.8, zorder=2))

    # Crisp dark outer frame + sample dots inside partitions
    ax.add_patch(Rectangle((0.8, 0.7), 8.4, 6.8, facecolor="none", edgecolor=stroke, linewidth=2.3, zorder=4))
    dots = [
        (2.1, 6.1, "#FFFFFF"), (3.2, 5.2, "#FFFFFF"), (2.6, 2.4, "#475569"),
        (5.7, 5.7, "#FFFFFF"), (8.0, 5.5, "#FFFFFF"), (6.4, 2.1, "#FFFFFF"), (7.9, 1.8, "#FFFFFF"),
    ]
    for dx, dy, dc in dots:
        ax.add_patch(Circle((dx, dy), radius=0.30, facecolor=dc, edgecolor=stroke, linewidth=1.2, zorder=5))

    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    return _fig_to_pil(fig, w_px, h_px, dpi=dpi)


def _render_biased_confusion_icon(w_px: int, h_px: int) -> Image.Image:
    """4x4 Prediction Collapse Confusion Matrix (Column 1 'Ia' saturated coral, cols 2-4 pale slate)."""
    dpi = 200
    fig, ax = plt.subplots(figsize=(w_px / dpi, h_px / dpi), dpi=dpi)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 6.9)
    ax.axis("off")

    stroke = "#263238"
    # 4x4 matrix on left (x=0.7..6.7, y=0.55..6.35)
    cw, ch = 1.45, 1.38
    x0, y0 = 0.75, 0.55
    col1_shades = ["#DF6E52", "#E47E63", "#DF7458", "#DC684C"]
    other_shades = [
        ["#E2E8F0", "#F1F5F9", "#F1F5F9"],
        ["#CBD5E1", "#E2E8F0", "#F1F5F9"],
        ["#F1F5F9", "#E2E8F0", "#F1F5F9"],
        ["#E2E8F0", "#F1F5F9", "#E2E8F0"],
    ]
    for r in range(4):
        ry = y0 + (3 - r) * ch
        for c in range(4):
            cx = x0 + c * cw
            fc = col1_shades[r] if c == 0 else other_shades[r][c - 1]
            ax.add_patch(Rectangle((cx, ry), cw, ch, facecolor=fc, edgecolor=stroke, linewidth=1.35, zorder=2))
    # Highlight collapsed Column 1 border
    ax.add_patch(Rectangle((x0, y0), cw, 4 * ch, facecolor="none", edgecolor="#B9381E", linewidth=2.1, zorder=4))

    # Right label: bold condensed 'All ->' / 'SN Ia'
    ax.text(9.35, 4.45, "All →", ha="center", va="center", fontsize=8.8, fontfamily="Arial", fontweight="bold", color="#374151")
    ax.text(9.35, 2.35, "SN Ia", ha="center", va="center", fontsize=10.2, fontfamily="Arial", fontweight="bold", color="#D96548")

    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    return _fig_to_pil(fig, w_px, h_px, dpi=dpi)


def _render_prior_seesaw_icon(w_px: int, h_px: int) -> Image.Image:
    """Tilted Prior-Skew Balance Lever (heavy coral majority block weighing down left vs tiny rare blocks right)."""
    dpi = 200
    fig, ax = plt.subplots(figsize=(w_px / dpi, h_px / dpi), dpi=dpi)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 8.0)
    ax.set_ylim(0, 6.8)
    ax.axis("off")

    stroke = "#263238"
    # Base line & dark fulcrum triangle at bottom center
    ax.plot([1.2, 6.8], [0.75, 0.75], color=stroke, lw=2.2, solid_capstyle="round", zorder=2)
    fulcrum = Polygon([(4.0, 2.55), (3.1, 0.75), (4.9, 0.75)], closed=True, facecolor="#64748B", edgecolor=stroke, linewidth=1.8, zorder=3)
    ax.add_patch(fulcrum)

    # Tilted beam: left end low (1.0, 1.75) -> pivot (4.0, 2.65) -> right end high (7.0, 3.55)
    ax.plot([0.95, 7.05], [1.72, 3.58], color=stroke, lw=2.6, solid_capstyle="round", zorder=4)

    # Heavy coral majority block tilted on left end of beam
    theta = np.deg2rad(17.2)
    cos_t, sin_t = np.cos(theta), np.sin(theta)

    def _rot_rect(x_anchor: float, y_anchor: float, w: float, h: float, fc: str) -> Polygon:
        pts = [
            (x_anchor, y_anchor),
            (x_anchor + w * cos_t, y_anchor + w * sin_t),
            (x_anchor + w * cos_t - h * sin_t, y_anchor + w * sin_t + h * cos_t),
            (x_anchor - h * sin_t, y_anchor + h * cos_t),
        ]
        return Polygon(pts, closed=True, facecolor=fc, edgecolor=stroke, linewidth=1.65, zorder=5)

    # Large coral head-class block on left
    ax.add_patch(_rot_rect(1.15, 1.82, 2.05, 2.25, "#E2785C"))
    # Three tiny rare-class blocks on elevated right end
    ax.add_patch(_rot_rect(4.85, 2.95, 0.68, 0.78, "#537FA8"))
    ax.add_patch(_rot_rect(5.62, 3.19, 0.68, 0.62, "#639A8E"))
    ax.add_patch(_rot_rect(6.38, 3.42, 0.62, 0.50, "#E2A642"))

    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    return _fig_to_pil(fig, w_px, h_px, dpi=dpi)


def build_framework_diagram() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    base_asset = ASSETS_DIR / "lustre_temporac_base.png"
    raw_im = Image.open(base_asset).convert("RGB")

    # 1. Upsample 2x to 2752 x 1536 high-DPI publication resolution & snap near-white to pure #FFFFFF
    W2, H2 = raw_im.width * 2, raw_im.height * 2
    hi = raw_im.resize((W2, H2), Image.Resampling.LANCZOS)
    hi = hi.filter(ImageFilter.UnsharpMask(radius=1.0, percent=85, threshold=4))
    arr = np.array(hi, dtype=np.uint8)
    near_white = (arr[:, :, 0] >= 246) & (arr[:, :, 1] >= 246) & (arr[:, :, 2] >= 246)
    arr[near_white] = 255
    canvas = Image.fromarray(arr)

    # 2. Composite lossless 3-card staggered real survey stack at Top-Left `Survey Alerts`
    # Exact 2x slot: x=92..564 (w=472), y=218..504 (h=286)
    stag_w, stag_h = 472, 286
    stag = Image.new("RGB", (stag_w, stag_h), (255, 255, 255))
    cw, ch = 292, 184
    c_diff = _framed(_trim_stamp_margin(CUTOUTS_DIR / "ZTF22aaigqsr_difference.png"), cw, ch, border_px=4, nearest=True)
    c_host = _framed(Image.open(CUTOUTS_DIR / "ZTF24abzxalv_host_lsdr10.jpg").convert("RGB"), cw, ch, border_px=4)
    c_lc = _render_clean_lc_card("ZTF22aaigqsr", cw, ch, border_px=4)
    stag.paste(c_diff, (4, 2))
    stag.paste(c_host, (88, 48))
    stag.paste(c_lc, (174, 98))
    canvas.paste(stag, (92, 218))

    # 3. Composite lossless 2x2 real survey grid inside Bottom-Left `Stage 1 -> Survey Inputs`
    # Exact 2x slot: x=108..422 (w=314), y=1050..1254 (h=204)
    grid_w, grid_h = 314, 204
    grid = Image.new("RGB", (grid_w, grid_h), (255, 255, 255))
    gw, gh_top, gh_bot = 152, 98, 96
    g_sci = _framed(_trim_stamp_margin(CUTOUTS_DIR / "ZTF22aaigqsr_science.png"), gw, gh_top, border_px=4, nearest=True)
    g_dif = _framed(_trim_stamp_margin(CUTOUTS_DIR / "ZTF22aaigqsr_difference.png"), gw, gh_top, border_px=4, nearest=True)
    g_hst = _framed(Image.open(CUTOUTS_DIR / "ZTF22aaigqsr_host_ps1_gri.png").convert("RGB"), gw, gh_bot, border_px=4)
    g_lc = _render_clean_lc_card("ZTF20aavpnlv", gw, gh_bot, border_px=4)
    grid.paste(g_sci, (0, 0))
    grid.paste(g_dif, (162, 0))
    grid.paste(g_hst, (0, 108))
    grid.paste(g_lc, (162, 108))
    canvas.paste(grid, (108, 1050))

    # 4. Surgical in-place replacement of ONLY the 3 user-flagged top-right icons (strictly keeping all else identical!)
    # (a) Post-Hoc Broker interior (1x: x=930..1052, y=122..223 -> 2x: x=1860..2104 [w=244], y=244..446 [h=202])
    icon_broker = _render_broker_partition_icon(244, 202)
    canvas.paste(icon_broker, (1860, 244))

    # (b) Biased Triage interior (check exact top border row dynamically so black box border is untouched!)
    arr_cur = np.array(canvas)
    # Find bottom of top black border of Biased Triage around x=2450, y=230..268
    top_border_ys = np.where(np.mean(arr_cur[230:268, 2450], axis=-1) < 100)[0]
    bt_y0 = (int(top_border_ys.max()) + 230 + 3) if len(top_border_ys) else 258
    bt_y1 = 430
    bt_x0, bt_x1 = 2342, 2638
    icon_biased = _render_biased_confusion_icon(bt_x1 - bt_x0, bt_y1 - bt_y0)
    canvas.paste(icon_biased, (bt_x0, bt_y0))

    # (c) Majority Prior Collapse callout left icon (1x: x=944..1024, y=280..348 -> 2x: x=1888..2048 [w=160], y=560..696 [h=136])
    icon_seesaw = _render_prior_seesaw_icon(160, 136)
    canvas.paste(icon_seesaw, (1888, 560))

    # 5. Replace ALL raster dashed borders & 3 diagonal callout dashed arrows with phase-locked
    #    uniform-length vector dashes (zero dots, zero short stubs, zero fused double-dashes)
    canvas = _rebuild_phase_locked_dashed_borders(canvas)

    # 6. Save 300-DPI PNG + PDF and copy to all 3 paper venue folders
    png_out = FIG_DIR / "lustre_framework.png"
    pdf_out = FIG_DIR / "lustre_framework.pdf"
    canvas.save(png_out, format="PNG", dpi=(300, 300))
    canvas.save(pdf_out, format="PDF", resolution=300.0)

    for pdir in PAPER_DIRS:
        pdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png_out, pdir / "lustre_framework.png")
        shutil.copy2(pdf_out, pdir / "lustre_framework.pdf")
    print(f"[SAVED TEMPORAC-STYLE + REAL-DATA FRAMEWORK] {png_out} & {pdf_out} ({canvas.size})")


def _rebuild_phase_locked_dashed_borders(canvas: Image.Image) -> Image.Image:
    """Erase all 9 uneven/dotted raster dashed frames and 3 diagonal callout arrows via
    protected connected-component deletion, then redraw every dashed frame with exact
    closed-perimeter integer-period phase locking (100% uniform dash & gap lengths)."""
    arr = np.array(canvas.convert("RGB"), dtype=np.uint8)
    h, w, _ = arr.shape
    gray = arr.mean(axis=2)

    # Exact measured centerlines (x0, y0, x1, y1, radius) on 2752x1536 canvas
    top_outer = (41.5, 117.5, 2708.5, 737.5, 46.0)
    bot_outer = (43.5, 832.0, 2708.5, 1523.5, 46.0)
    callouts = [
        (128.5, 542.5, 946.5, 711.5, 34.0),
        (997.5, 542.5, 1800.0, 711.5, 34.0),
        (1854.5, 542.5, 2622.5, 711.5, 34.0),
    ]
    inner_boxes = [
        (90.0, 996.5, 440.5, 1495.0, 38.0),    # Stage 1: Survey Inputs
        (460.0, 996.5, 891.0, 1495.0, 38.0),   # Stage 1: Orthogonal Soft Prefix
        (1408.5, 996.5, 1824.5, 1427.0, 38.0), # Stage 2: Alignment Objectives
    ]
    lex_box = (636.0, 1323.5, 869.5, 1376.0)   # Stage 1: Lexical dashed token bar (aligned flush with Thin-QR)

    # Protect all interior content & Stage solid-gray cards so CC deletion only removes dashed borders
    protect = np.zeros((h, w), dtype=bool)
    protect[0:106, :] = True          # Top Band main title
    protect[750:825, 850:1900] = True # Bottom Band 'Proposed Framework: LUSTRE' title ('p' descender reaches y=821!)
    # Protect Stage 1..3 solid gray card borders (y=854..1507) except around inner_boxes perimeters
    protect[140:515, 75:2665] = True  # Top pipeline row interiors (Survey Alerts..Biased Triage)
    # Unprotect the 3 diagonal callout arrow corridors below the horizontal arrows (y=362..538)
    for x0_c, y0_c, x1_c, y1_c in [
        (567, 362, 732, 538),
        (505, 507, 575, 538),
        (1188, 362, 1365, 538),
        (1130, 472, 1195, 538),
        (2143, 362, 2325, 538),
        (2070, 472, 2150, 538),
    ]:
        protect[y0_c:y1_c, x0_c:x1_c] = False

    # Protect interior of Callouts 1..3 (inset by 13px from perimeter)
    for x0, y0, x1, y1, _ in callouts:
        protect[int(y0 + 13) : int(y1 - 13), int(x0 + 13) : int(x1 - 13)] = True

    # Protect Stage 1, 2, 3 solid gray frames & non-dashed interiors
    protect[850:1509, 62:2690] = True
    # Unprotect narrow 12px SDF rings strictly around the 3 inner dashed boxes + lexical box
    yy_all, xx_all = np.mgrid[0:h, 0:w]

    def rrect_sdf_mask(x0: float, y0: float, x1: float, y1: float, r: float, band: float) -> np.ndarray:
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        hx = max(1.0, 0.5 * (x1 - x0) - r)
        hy = max(1.0, 0.5 * (y1 - y0) - r)
        qx = np.abs(xx_all - cx) - hx
        qy = np.abs(yy_all - cy) - hy
        sdf = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - r
        return np.abs(sdf) <= band

    inner_ring = np.zeros((h, w), dtype=bool)
    for bx in inner_boxes:
        inner_ring |= rrect_sdf_mask(*bx, band=10.5)
    protect[inner_ring] = False
    # Re-protect interior text/cutouts inside Stage 1 & Stage 2 inner boxes so zero letters are touched
    protect[1008:1483, 103:428] = True    # Survey Inputs text + 2x2 cutouts + encoder
    protect[1008:1483, 473:878] = True    # Orthogonal Soft Prefix text + ribbons
    protect[1012:1415, 1428:1811] = True  # Alignment Objectives text + icons ('A' starts at x>=1436, ')' ends x<=1808)
    # Unprotect Lexical dashed bar perimeter (starts at x=627, clear of 'Lexical' final 'l' at x<=623)
    protect[1315:1384, 627:878] = False

    # Seed all old dashed borders + 3 diagonal callout arrows
    seed = np.zeros((h, w), dtype=bool)
    seed |= rrect_sdf_mask(*top_outer, band=11.0)
    seed |= rrect_sdf_mask(*bot_outer, band=11.0)
    for bx in callouts:
        seed |= rrect_sdf_mask(*bx, band=9.5)
    seed |= inner_ring

    # Seed the 3 diagonal dashed arrows
    for x0_c, y0_c, x1_c, y1_c in [
        (510, 365, 730, 538),
        (1135, 365, 1360, 538),
        (2075, 365, 2320, 538),
    ]:
        sub_mask = (~protect[y0_c:y1_c, x0_c:x1_c]) & (gray[y0_c:y1_c, x0_c:x1_c] < 150)
        seed[y0_c:y1_c, x0_c:x1_c] |= sub_mask

    fg = (~protect) & (arr.min(axis=2) < 245)
    lbl, _ = ndimage.label(fg, structure=np.ones((3, 3), dtype=int))
    hit_ids = set(np.unique(lbl[seed & (~protect)])) - {0}
    del_mask = np.isin(lbl, list(hit_ids))
    del_mask = ndimage.binary_dilation(del_mask, structure=np.ones((3, 3), dtype=bool), iterations=2) & (~protect)
    arr[del_mask] = 255

    # Clean Lexical box (x>=627 preserves 'Lexical' final 'l' 100%) and stray 3px tail sliver above Callout 1
    arr[1316:1383, 627:877] = 255
    arr[510:536, 520:568] = 255

    # Render crisp phase-locked vector dashes on exact 2752x1536 @ 200 DPI Matplotlib canvas
    dpi = 200.0
    fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi, facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False, facecolor="#FFFFFF")
    ax.set_xlim(0.0, float(w))
    ax.set_ylim(float(h), 0.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.imshow(arr, extent=(0.0, float(w), float(h), 0.0), interpolation="antialiased", zorder=1)

    def pt_for_px(px: float) -> float:
        return px * 72.0 / dpi

    def draw_phase_locked_dashed_rbox(
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        r_px: float,
        ec: str,
        lw_px: float,
        target_period_px: float,
        visual_dash_px: float,
        fc: str = "none",
        zorder: int = 5,
    ) -> None:
        if fc != "none":
            ax.add_patch(
                FancyBboxPatch(
                    (x0, y0),
                    x1 - x0,
                    y1 - y0,
                    boxstyle=f"round,pad=0.0,rounding_size={r_px}",
                    facecolor=fc,
                    edgecolor="none",
                    linewidth=0.0,
                    zorder=zorder - 1,
                )
            )
        top_len = max(0.0, (x1 - r_px) - (x0 + r_px))
        right_len = max(0.0, (y1 - r_px) - (y0 + r_px))
        arc_len = 0.5 * math.pi * r_px
        perim = 2.0 * (top_len + right_len) + 4.0 * arc_len
        segs = [
            ("arc", (x0 + r_px, y0 + r_px), math.pi, 1.5 * math.pi, arc_len),
            ("line", (x0 + r_px, y0), (x1 - r_px, y0), 0.0, top_len),
            ("arc", (x1 - r_px, y0 + r_px), 1.5 * math.pi, 2.0 * math.pi, arc_len),
            ("line", (x1, y0 + r_px), (x1, y1 - r_px), 0.0, right_len),
            ("arc", (x1 - r_px, y1 - r_px), 0.0, 0.5 * math.pi, arc_len),
            ("line", (x1 - r_px, y1), (x0 + r_px, y1), 0.0, top_len),
            ("arc", (x0 + r_px, y1 - r_px), 0.5 * math.pi, math.pi, arc_len),
            ("line", (x0, y1 - r_px), (x0, y0 + r_px), 0.0, right_len),
        ]

        def point_at_s(s_val: float) -> tuple[float, float]:
            s_mod = s_val % perim
            acc = 0.0
            for kind, p_a, p_b, p_c, slen in segs:
                if slen <= 1e-9:
                    continue
                if s_mod <= acc + slen + 1e-7:
                    t = max(0.0, min(1.0, (s_mod - acc) / slen))
                    if kind == "line":
                        return (p_a[0] + t * (p_b[0] - p_a[0]), p_a[1] + t * (p_b[1] - p_a[1]))
                    ang = p_b + t * (p_c - p_b)
                    return (p_a[0] + r_px * math.cos(ang), p_a[1] + r_px * math.sin(ang))
                acc += slen
            return (x0, y0 + r_px)

        n_dashes = max(6, int(round(perim / target_period_px)))
        period = perim / n_dashes
        center_dash_len = max(4.0, visual_dash_px - lw_px)
        s_offset = (0.5 * arc_len - 0.5 * center_dash_len) if r_px > 2.0 else (0.5 * (period - center_dash_len))

        for i in range(n_dashes):
            s0 = s_offset + i * period
            s1 = s0 + center_dash_len
            n_pts = max(6, int(math.ceil(center_dash_len / 1.5)) + 1)
            pts = [point_at_s(s0 + (s1 - s0) * (k / (n_pts - 1))) for k in range(n_pts)]
            ax.plot(
                [pt[0] for pt in pts],
                [pt[1] for pt in pts],
                color=ec,
                linewidth=pt_for_px(lw_px),
                solid_capstyle="round",
                solid_joinstyle="round",
                zorder=zorder,
            )

    def draw_phase_locked_dashed_arrow(
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        color: str = "#111827",
        lw_px: float = 5.2,
        n_dashes: int = 5,
        gap_ratio: float = 0.55,
        hl_px: float = 22.0,
        hw_px: float = 20.0,
        zorder: int = 6,
    ) -> None:
        dx, dy = x1 - x0, y1 - y0
        dist = math.hypot(dx, dy)
        ux, uy = dx / dist, dy / dist
        px, py = -uy, ux
        shaft_len = dist - hl_px * 0.82
        d_len = shaft_len / (n_dashes + (n_dashes - 1) * gap_ratio)
        g_len = d_len * gap_ratio
        for i in range(n_dashes):
            s = i * (d_len + g_len)
            e = min(shaft_len, s + d_len)
            ax.plot(
                [x0 + ux * s, x0 + ux * e],
                [y0 + uy * s, y0 + uy * e],
                color=color,
                linewidth=pt_for_px(lw_px),
                solid_capstyle="butt",
                zorder=zorder,
            )
        hx_b, hy_b = x1 - ux * hl_px, y1 - uy * hl_px
        ax.add_patch(
            Polygon(
                [
                    (x1, y1),
                    (hx_b + px * (hw_px * 0.5), hy_b + py * (hw_px * 0.5)),
                    (hx_b - px * (hw_px * 0.5), hy_b - py * (hw_px * 0.5)),
                ],
                closed=True,
                facecolor=color,
                edgecolor="none",
                zorder=zorder + 1,
            )
        )

    C_OUTER = "#8E96A0"
    C_INNER = "#1E293B"

    # Outer macro-containers (bold uniform dashes: 27px ink, 16px gap -> period 43px)
    draw_phase_locked_dashed_rbox(*top_outer, ec=C_OUTER, lw_px=5.4, target_period_px=43.0, visual_dash_px=27.0)
    draw_phase_locked_dashed_rbox(*bot_outer, ec=C_OUTER, lw_px=5.4, target_period_px=43.0, visual_dash_px=27.0)

    # Top 3 Bottleneck callouts & Bottom 3 inner sub-boxes (22px ink, 15px gap -> period 37px)
    for bx in callouts:
        draw_phase_locked_dashed_rbox(*bx, ec=C_INNER, lw_px=4.8, target_period_px=37.0, visual_dash_px=22.0)
    for bx in inner_boxes:
        draw_phase_locked_dashed_rbox(*bx, ec=C_INNER, lw_px=4.8, target_period_px=37.0, visual_dash_px=22.0)

    # Stage 1 Lexical soft-gray token bar (r=4px, 18px ink, 12px gap -> period 30px)
    draw_phase_locked_dashed_rbox(
        lex_box[0],
        lex_box[1],
        lex_box[2],
        lex_box[3],
        r_px=4.0,
        ec=C_INNER,
        lw_px=3.8,
        target_period_px=30.0,
        visual_dash_px=18.0,
        fc="#B8C2CC",
    )

    # 3 Top Band corridor-clean diagonal dashed callout arrows (zero tail dots, zero corner grazing)
    for p0, p1 in [
        ((538.0, 532.0), (712.0, 382.0)),
        ((1162.0, 532.0), (1336.0, 382.0)),
        ((2110.0, 532.0), (2284.0, 382.0)),
    ]:
        draw_phase_locked_dashed_arrow(*p0, *p1, color="#111827", lw_px=5.0, n_dashes=5, gap_ratio=0.52)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="#FFFFFF", edgecolor="none")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


if __name__ == "__main__":
    build_framework_diagram()
