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
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFilter


ROOT = Path("E:/LUSTRE")
SAMPLES_DIR = ROOT / "data" / "sample_ztf_events"
CUTOUTS_DIR = SAMPLES_DIR / "cutouts"
FIG_DIR = ROOT / "figures"
ASSETS_DIR = FIG_DIR / "assets"
PAPER_DIRS = [ROOT / "paper" / v / "figures" for v in ("icml2027", "kdd2027", "acl2027")]

RAW_ARTIFACT = Path(
    r"C:\Users\admin\.gemini\antigravity\brain\2f44a52d-a1aa-4c3b-b76d-52e4d8a0f64a\lustre_framework_v3_1796336084807.jpg"
)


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


def build_framework_diagram() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    base_asset = ASSETS_DIR / "lustre_temporac_base.png"
    if RAW_ARTIFACT.exists():
        raw_im = Image.open(RAW_ARTIFACT).convert("RGB")
        raw_im.save(base_asset, format="PNG")
    else:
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

    # 4. Save 300-DPI PNG + PDF and copy to all 3 paper venue folders
    png_out = FIG_DIR / "lustre_framework.png"
    pdf_out = FIG_DIR / "lustre_framework.pdf"
    canvas.save(png_out, format="PNG", dpi=(300, 300))
    canvas.save(pdf_out, format="PDF", resolution=300.0)

    for pdir in PAPER_DIRS:
        pdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png_out, pdir / "lustre_framework.png")
        shutil.copy2(pdf_out, pdir / "lustre_framework.pdf")
    print(f"[SAVED TEMPORAC-STYLE + REAL-DATA FRAMEWORK] {png_out} & {pdf_out} ({canvas.size})")


if __name__ == "__main__":
    build_framework_diagram()
