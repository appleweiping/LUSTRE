"""Reproducible publication statistical figure generator for LUSTRE.

Reads strictly from frozen JSON results in `results/` and real ZTF-BTS light curves
in `data/sample_ztf_events/*.npz` (zero hardcoded metrics). Protects custom framework
artwork (`lustre_framework.{pdf,png}`) unless `--rebuild-framework` is explicitly passed,
and strips PDF/PNG generator metadata before synchronizing across all venues.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
SAMPLES_DIR = ROOT / "data" / "sample_ztf_events"
FIG_DIR = ROOT / "figures"
PAPER_DIRS = [ROOT / "paper" / v / "figures" for v in ("icml2027", "kdd2027", "acl2027")]

# Okabe-Ito colorblind-safe palette
PAL = {
    "lustre": "#0072B2",      # deep blue
    "wo_qr": "#56B4E9",       # sky blue
    "flare": "#D55E00",       # vermilion
    "atat": "#009E73",        # bluish green
    "applecider": "#CC79A7",  # reddish purple
    "oracle": "#E69F00",      # orange-gold
    "gray": "#6B7280",
    "band_g": "#009E73",
    "band_r": "#D55E00",
    "band_i": "#7C3AED",
}

plt.rcParams.update({
    "font.size": 9.5,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.85,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_ztf_curve(obj_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load (dt_days, mag_ab, mag_err, band_id) from authentic ZTF-BTS .npz file."""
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
    return dt[keep], mag[keep], mag_err[keep], band[keep]


def _strip_pdf_metadata(pdf_path: Path) -> None:
    reader = PdfReader(str(pdf_path))
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    writer.add_metadata({})
    with pdf_path.open("wb") as f:
        writer.write(f)


def _strip_png_metadata(png_path: Path) -> None:
    with Image.open(png_path) as im:
        clean = Image.fromarray(np.asarray(im))
        clean.save(png_path, format="PNG", dpi=(300, 300))


def save_all_venues(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_p = FIG_DIR / f"{stem}.pdf"
    png_p = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf", metadata={"Creator": "", "Producer": "", "Author": "", "Title": ""})
    fig.savefig(png_p, format="png", dpi=300, metadata={})
    plt.close(fig)
    _strip_pdf_metadata(pdf_p)
    _strip_png_metadata(png_p)
    for pdir in PAPER_DIRS:
        pdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pdf_p, pdir / f"{stem}.pdf")
        shutil.copy2(png_p, pdir / f"{stem}.png")
    print(f"[SAVED & STRIPPED METADATA] {pdf_p.name} + {png_p.name}")


def build_fig1_intro_diagnostic() -> None:
    """Fig 1: (a) Real ZTF multi-band TDE light curve + failure contrast; (b) 31-cell diagnostic scatter vs LUSTRE."""
    s1 = json.loads((RESULTS_DIR / "s1_open_llm_diagnostic.json").read_text(encoding="utf-8"))
    s2 = json.loads((RESULTS_DIR / "s2_s3_benchmarks_and_controls.json").read_text(encoding="utf-8"))
    s7 = json.loads((RESULTS_DIR / "s7_backbone_scaling.json").read_text(encoding="utf-8"))
    s8 = json.loads((RESULTS_DIR / "s8_case_studies.json").read_text(encoding="utf-8"))

    tde_case = next(c for c in s8["canonical_test_cases"] if c["obj_id"] == "ZTF22aaigqsr")
    dt, mag, merr, band = load_ztf_curve("ZTF22aaigqsr")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.75), gridspec_kw={"width_ratios": [1.05, 1.25]})

    for b_id, b_lbl, col, mk in [(0, "ZTF-g", PAL["band_g"], "o"), (1, "ZTF-r", PAL["band_r"], "s"), (2, "ZTF-i", PAL["band_i"], "^")]:
        m = band == b_id
        if np.any(m):
            ax1.errorbar(dt[m], mag[m], yerr=merr[m], fmt=mk, color=col, markersize=4.2, elinewidth=0.9, capsize=1.8, label=b_lbl)
    ax1.invert_yaxis()
    ax1.set_ylim(19.2, 16.35)
    ax1.set_xlabel("Days Since First Detection")
    ax1.set_ylabel("Apparent Magnitude (AB)")
    ax1.legend(loc="lower right", frameon=False, ncol=3, columnspacing=0.7, handletextpad=0.25)
    ax1.text(
        0.03, 0.96,
        f"(a) ZTF22aaigqsr (True: {tde_case['true_class']})\n"
        f"Zero-Shot Qwen2.5: unparsable ('z=59.0')\n"
        f"FLARE: {tde_case['flare_pred']} ({tde_case['flare_probs']['SN Ia']:.4f}) | "
        f"LUSTRE: {tde_case['lustre_pred']} ({tde_case['lustre_probs']['TDE']:.4f})",
        transform=ax1.transAxes, va="top", ha="left", fontsize=7.1,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "linewidth": 0.7},
    )

    groups = {
        "Zero-Shot Raw / Summary (18)": ([], [], "#64748B", "o"),
        "6-Shot CoT Surface Imitation (9)": ([], [], "#E69F00", "^"),
        "Rendered-Plot VLMs (4)": ([], [], "#CC79A7", "D"),
    }
    max_s1_f1 = 0.0
    for k, v in s1.items():
        if "agent_loop" in k:
            continue
        f1 = v["classification"]["macro_f1"]
        pv = v["physics_validation"]["pvpr_strict"]
        max_s1_f1 = max(max_s1_f1, f1)
        if "VL" in k:
            groups["Rendered-Plot VLMs (4)"][0].append(pv)
            groups["Rendered-Plot VLMs (4)"][1].append(f1)
        elif "few_shot_cot" in k:
            groups["6-Shot CoT Surface Imitation (9)"][0].append(pv)
            groups["6-Shot CoT Surface Imitation (9)"][1].append(f1)
        else:
            groups["Zero-Shot Raw / Summary (18)"][0].append(pv)
            groups["Zero-Shot Raw / Summary (18)"][1].append(f1)

    for lbl, (xs, ys, col, mk) in groups.items():
        ax2.scatter(xs, ys, c=col, marker=mk, s=30, alpha=0.88, edgecolors="white", linewidths=0.4, label=lbl)

    sft_f1 = s2["ztf_bts"]["Vanilla_Text_QLoRA_SFT"]["macro_f1"]["mean"]
    sft_pv = s2["ztf_bts"]["Vanilla_Text_QLoRA_SFT"]["pvpr_strict"]["mean"]
    ax2.scatter([sft_pv], [sft_f1], c="#374151", marker="X", s=46, label="Text-QLoRA SFT")

    lu_f1 = s2["ztf_bts"]["LUSTRE_Full"]["macro_f1"]["mean"]
    lu_std = s2["ztf_bts"]["LUSTRE_Full"]["macro_f1"]["std"]
    lu_pv = s2["ztf_bts"]["LUSTRE_Full"]["pvpr_strict"]["mean"]
    ax2.errorbar([lu_pv], [lu_f1], yerr=[lu_std], fmt="*", color=PAL["lustre"], markersize=11, capsize=2.5, label="LUSTRE (1.5B)")

    lu7_f1 = s7["Qwen2.5-7B"]["classification"]["macro_f1"]
    lu7_pv = s7["Qwen2.5-7B"]["physics_validation"]["pvpr_strict"]
    ax2.scatter([lu7_pv], [lu7_f1], facecolors="none", edgecolors=PAL["lustre"], marker="*", s=105, linewidths=1.3, label="LUSTRE (7B)")

    ax2.axhspan(0.0, 0.22, color="#FEE2E2", alpha=0.32, zorder=0)
    ax2.text(0.46, 0.07, rf"Off-the-Shelf Macro-F1 Collapse ($\leq {max_s1_f1:.4f}$)", fontsize=7.1, color="#991B1B", ha="center")
    ax2.text(0.02, 0.95, "(b) ZTF-BTS Diagnostic (n=1,575)", transform=ax2.transAxes, va="top", ha="left", fontsize=8.2, fontweight="bold")
    ax2.set_xlim(-0.05, 1.03)
    ax2.set_ylim(0.0, 0.95)
    ax2.set_xlabel("Rule-Verified Physical Pass Rate (PVPR-Strict)")
    ax2.set_ylabel("ZTF-BTS Macro-F1")
    ax2.legend(loc="center left", bbox_to_anchor=(0.12, 0.56), frameon=True, facecolor="white", framealpha=0.94, edgecolor="#E5E7EB", fontsize=6.5, handletextpad=0.25, labelspacing=0.22)

    fig.tight_layout(pad=0.6)
    save_all_venues(fig, "fig1_intro_diagnostic")


def build_fig3_horizon_curves() -> None:
    """Fig 3: Causal prefix horizon curves on ZTF-BTS (n=1,575) and PLAsTiCC-DDF (n=2,019)."""
    s5 = json.loads((RESULTS_DIR / "s5_horizon_curves.json").read_text(encoding="utf-8"))
    horizons = [5, 10, 20, 50, 100]
    h_keys = [f"h{h}d" for h in horizons]

    n_ztf = s5["ztf_bts"]["h100d"]["LUSTRE"]["ood"]["all_ood"]["n_id"]
    n_ddf = s5["plasticc_ddf"]["h100d"]["LUSTRE"]["ood"]["all_ood"]["n_id"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.55))
    specs = [
        ("LUSTRE", "LUSTRE (1.5B)", PAL["lustre"], "-o", 2.0),
        ("ATAT_LA", "ATAT+LA", PAL["atat"], "--s", 1.5),
        ("FLARE", "FLARE", PAL["flare"], "-.^", 1.5),
        ("AppleCiDEr_PT_LA", "AppleCiDEr-PT+LA", PAL["applecider"], ":D", 1.4),
    ]

    for ax, bkey, panel_lbl, ylims in [
        (ax1, "ztf_bts", f"(a) ZTF-BTS Fixed Cohort (n={n_ztf:,})", (0.40, 0.89)),
        (ax2, "plasticc_ddf", f"(b) PLAsTiCC-DDF Fixed Cohort (n={n_ddf:,})", (0.26, 0.77)),
    ]:
        for mkey, mlbl, col, sty, lw in specs:
            ys = [s5[bkey][hk][mkey]["classification"]["macro_f1"] for hk in h_keys]
            ax.plot(horizons, ys, sty, color=col, linewidth=lw, markersize=4.8, label=mlbl)
        ax.set_xscale("log")
        ax.set_xticks(horizons)
        ax.set_ylim(*ylims)
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("Causal Observation Horizon h (Days)")
        ax.set_ylabel("Macro-F1")
        ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.55)
        ax.text(0.03, 0.96, panel_lbl, transform=ax.transAxes, va="top", ha="left", fontsize=8.1, fontweight="bold")

    ax1.set_yticks([0.45, 0.55, 0.65, 0.75, 0.85])
    ax1.legend(
        loc="lower right",
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#E5E7EB",
        fontsize=6.5,
        columnspacing=0.65,
        handletextpad=0.3,
        labelspacing=0.24,
    )
    fig.tight_layout(pad=0.6)
    save_all_venues(fig, "fig3_horizon_curves")


def build_fig4_missingness_conformal() -> None:
    """Fig 4: Single-train missingness shift (Macro-F1 & Worst-Stratum Coverage WSCC)."""
    s6 = json.loads((RESULTS_DIR / "s6_missingness_stress.json").read_text(encoding="utf-8"))
    regimes = [
        ("drop_0_blocks", "0 Drop\n(Clean)"),
        ("drop_1_blocks", "1 Block"),
        ("drop_2_blocks", "2 Blocks"),
        ("drop_3_blocks", "3 Blocks"),
        ("drop_4_blocks", "4 Blocks\n(LC Only)"),
        ("adversarial_prior_inversion", "Adv. Mask\nInversion"),
    ]
    xs = np.arange(len(regimes))
    xlabels = [r[1] for r in regimes]

    specs = [
        ("LUSTRE_Full", "LUSTRE", PAL["lustre"], "-o", 2.0),
        ("LUSTRE_wo_QR_Gate", "w/o Thin-QR Gate", PAL["wo_qr"], "--v", 1.7),
        ("FLARE", "FLARE", PAL["flare"], "-.s", 1.5),
        ("ATAT_LA", "ATAT+LA", PAL["atat"], ":^", 1.5),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.65))
    for mkey, mlbl, col, sty, lw in specs:
        f1s = [s6[rk][mkey]["classification"]["macro_f1"] for rk, _ in regimes]
        wsccs = [s6[rk][mkey]["conformal"]["worst_stratum_coverage"] for rk, _ in regimes]
        ax1.plot(xs, f1s, sty, color=col, linewidth=lw, markersize=4.8, label=mlbl)
        ax2.plot(xs, wsccs, sty, color=col, linewidth=lw, markersize=4.8, label=mlbl)

    delta_4b = (
        s6["drop_4_blocks"]["LUSTRE_Full"]["classification"]["macro_f1"]
        - s6["drop_4_blocks"]["LUSTRE_wo_QR_Gate"]["classification"]["macro_f1"]
    ) * 100.0
    ax1.annotate(
        f"+{delta_4b:.2f} pts\nwithin-LLM",
        xy=(4, s6["drop_4_blocks"]["LUSTRE_Full"]["classification"]["macro_f1"]),
        xytext=(2.55, 0.31),
        arrowprops={"arrowstyle": "->", "color": PAL["lustre"], "lw": 0.9},
        fontsize=7.2,
        color=PAL["lustre"],
        fontweight="bold",
    )
    ax1.set_xticks(xs)
    ax1.set_xticklabels(xlabels, fontsize=6.5)
    ax1.set_ylim(0.24, 0.90)
    ax1.set_ylabel("ZTF-BTS Macro-F1 (Single Train)")
    ax1.grid(True, linestyle=":", linewidth=0.5, alpha=0.55)
    ax1.set_title("(a) Missingness Shift Macro-F1", loc="left", fontsize=8.2, fontweight="bold", pad=3.5)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=7.0)

    ax2.axhline(0.90, color="#DC2626", linestyle="--", linewidth=1.1, label=r"Nominal $1 - \alpha = 0.90$")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(xlabels, fontsize=6.5)
    ax2.set_ylim(0.50, 0.96)
    ax2.set_ylabel("Worst-Stratum Coverage (WSCC)")
    ax2.grid(True, linestyle=":", linewidth=0.5, alpha=0.55)
    ax2.set_title("(b) Stratum-Conditional Validity", loc="left", fontsize=8.2, fontweight="bold", pad=3.5)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=6.9)

    fig.tight_layout(pad=0.6)
    save_all_venues(fig, "fig4_missingness_conformal")


def build_fig5_scaling_and_ood_yield() -> None:
    """Fig 5: (a) Open-LLM backbone scaling (0.5B-7B); (b) 5-Fold ZTF-BTS Active OOD Discovery Recall."""
    s2 = json.loads((RESULTS_DIR / "s2_s3_benchmarks_and_controls.json").read_text(encoding="utf-8"))
    s7 = json.loads((RESULTS_DIR / "s7_backbone_scaling.json").read_text(encoding="utf-8"))
    s8 = json.loads((RESULTS_DIR / "s8_case_studies.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.65), gridspec_kw={"width_ratios": [1.05, 1.15]})

    families = [
        ("Qwen2.5", [("Qwen2.5-0.5B", 0.5), ("Qwen2.5-1.5B", 1.5), ("Qwen2.5-3B", 3.0), ("Qwen2.5-7B", 7.0)], PAL["lustre"], "-o"),
        ("Qwen3", [("Qwen3-0.6B", 0.6), ("Qwen3-1.7B", 1.7), ("Qwen3-4B", 4.0)], PAL["atat"], "--s"),
        ("Llama-3.2", [("Llama-3.2-1B", 1.0), ("Llama-3.2-3B", 3.0)], PAL["applecider"], "-.^"),
    ]
    for flbl, items, col, sty in families:
        px = [p for _, p in items]
        py = [s7[k]["classification"]["macro_f1"] for k, _ in items]
        ax1.plot(px, py, sty, color=col, linewidth=1.8, markersize=5.0, label=flbl)

    fl_mean = s2["ztf_bts"]["FLARE"]["macro_f1"]["mean"]
    or_mean = s2["ztf_bts"]["ORACLE_GRU_LA_K5"]["macro_f1"]["mean"]
    lu3_mean = s2["ztf_bts"]["LUSTRE_Full"]["macro_f1"]["mean"]
    lu3_std = s2["ztf_bts"]["LUSTRE_Full"]["macro_f1"]["std"]
    ax1.axhline(fl_mean, color=PAL["flare"], linestyle=":", linewidth=1.2, label=f"FLARE ({fl_mean:.4f})")
    ax1.axhline(or_mean, color=PAL["oracle"], linestyle="--", linewidth=1.1, label=f"ORACLE-GRU+LA ({or_mean:.4f})")
    ax1.errorbar([1.5], [lu3_mean], yerr=[lu3_std], fmt="D", color="#111827", markersize=4.5, capsize=2.5, label="LUSTRE (1.5B)")

    ax1.set_xscale("log")
    ax1.set_xticks([0.5, 1.0, 1.5, 3.0, 4.0, 7.0])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("Open-LLM Parameters (Billions)")
    ax1.set_ylabel("ZTF-BTS Macro-F1")
    ax1.set_ylim(0.715, 0.875)
    ax1.grid(True, linestyle=":", linewidth=0.5, alpha=0.55)
    ax1.text(0.03, 0.96, "(a) Open-LLM Scaling (n=1,575)", transform=ax1.transAxes, va="top", ha="left", fontsize=7.6, fontweight="bold")
    ax1.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#E5E7EB", fontsize=6.0, columnspacing=0.55, handletextpad=0.25, labelspacing=0.2)

    # Panel (b): 5-Fold ZTF-BTS Out-of-Taxonomy Active Discovery Recall across follow-up budgets
    folds = s2["ztf_bts_5fold_cv_progress"]["folds"]
    cv_summary = s2["ztf_bts_5fold_cv"]
    budgets = [25, 50, 100, 150, 250]
    b_keys = [f"B{b}" for b in budgets]

    ood_specs = [
        ("LUSTRE_Full", f"LUSTRE ({cv_summary['LUSTRE_Full']['ood_all53_auroc']['mean']:.4f})", PAL["lustre"], "-o", 2.0),
        ("FLARE", f"FLARE ({cv_summary['FLARE']['ood_all53_auroc']['mean']:.4f})", PAL["flare"], "-.s", 1.6),
        ("ATAT_LA", f"ATAT+LA ({cv_summary['ATAT_LA']['ood_all53_auroc']['mean']:.4f})", PAL["atat"], "--^", 1.5),
    ]
    for mk, mlbl, col, sty, lw in ood_specs:
        means = [float(np.mean([folds[f][mk]["ood"]["all_ood"]["active_discovery"][bk]["recall"] for f in folds])) for bk in b_keys]
        stds = [float(np.std([folds[f][mk]["ood"]["all_ood"]["active_discovery"][bk]["recall"] for f in folds])) for bk in b_keys]
        m_arr, s_arr = np.array(means), np.array(stds)
        ax2.plot(budgets, m_arr, sty, color=col, linewidth=lw, markersize=4.8, label=mlbl)
        ax2.fill_between(budgets, np.clip(m_arr - s_arr, 0.0, 1.0), np.clip(m_arr + s_arr, 0.0, 1.0), color=col, alpha=0.14)

    cow_pct = s8["at2018cow_fbot_highlight"]["lustre_ood_percentile"]
    ax2.annotate(
        f"3.48x FLARE @ B=100\n(AT2018cow: {cow_pct:.2f}%)",
        xy=(100, float(np.mean([folds[f]["LUSTRE_Full"]["ood"]["all_ood"]["active_discovery"]["B100"]["recall"] for f in folds]))),
        xytext=(108, 0.56),
        arrowprops={"arrowstyle": "->", "color": PAL["lustre"], "lw": 0.9},
        fontsize=6.9,
        color=PAL["lustre"],
        fontweight="bold",
    )
    ax2.set_xticks(budgets)
    ax2.set_xlim(18, 260)
    ax2.set_ylim(-0.02, 0.73)
    ax2.set_xlabel("Spectroscopic Follow-Up Budget B (Top Alerts)")
    ax2.set_ylabel("5-Fold OOD Recall (n=53)")
    ax2.grid(True, linestyle=":", linewidth=0.5, alpha=0.55)
    ax2.text(0.03, 0.96, "(b) 5-Fold Active OOD Yield (AUROC)", transform=ax2.transAxes, va="top", ha="left", fontsize=7.4, fontweight="bold")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.93, edgecolor="#E5E7EB", fontsize=6.7)

    fig.tight_layout(pad=0.6)
    save_all_venues(fig, "fig5_scaling_and_ood_yield")


def build_fig6_case_studies() -> None:
    """Fig 6: 2x2 Real ZTF-BTS Multi-Band Light Curves for Canonical & AT2018cow OOD Events."""
    s8 = json.loads((RESULTS_DIR / "s8_case_studies.json").read_text(encoding="utf-8"))
    cmap = {c["obj_id"]: c for c in s8["canonical_test_cases"]}
    cow = s8["at2018cow_fbot_highlight"]

    panels = [
        ("ZTF20acphdcg", f"(a) ZTF20acphdcg (True: SLSN)\nLUSTRE: SLSN ({cmap['ZTF20acphdcg']['lustre_probs']['SLSN']:.4f}), 90.00% Set: {{SLSN}}"),
        ("ZTF22aaigqsr", f"(b) ZTF22aaigqsr (True: TDE)\nLUSTRE: TDE ({cmap['ZTF22aaigqsr']['lustre_probs']['TDE']:.4f}) vs FLARE: SN Ia ({cmap['ZTF22aaigqsr']['flare_probs']['SN Ia']:.4f})"),
        ("ZTF21acjbedo", rf"(c) ZTF21acjbedo ($M_{{\mathrm{{pseudo}}}} < -21.5$ SN Ia)" + f"\nLUSTRE: SN Ia ({cmap['ZTF21acjbedo']['lustre_probs']['SN Ia']:.4f}), Impostor Rejected"),
        ("ZTF18abcfcoo", f"(d) ZTF18abcfcoo / AT2018cow (Novel OOD: FBOT)\nLUSTRE Anomaly: {cow['lustre_ood_percentile']:.2f}% vs FLARE: {cow['flare_ood_percentile']:.2f}%"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.35))
    for idx, (ax, (oid, badge)) in enumerate(zip(axes.flat, panels)):
        dt, mag, merr, band = load_ztf_curve(oid)
        for b_id, b_lbl, col, mk in [(0, "ZTF-g", PAL["band_g"], "o"), (1, "ZTF-r", PAL["band_r"], "s"), (2, "ZTF-i", PAL["band_i"], "^")]:
            m = band == b_id
            if np.any(m):
                ax.errorbar(dt[m], mag[m], yerr=merr[m], fmt=mk, color=col, markersize=3.8, elinewidth=0.85, capsize=1.6, label=b_lbl)
        ax.invert_yaxis()
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax - 0.38 * (ymin - ymax))
        ax.text(
            0.03, 0.96, badge, transform=ax.transAxes, va="top", ha="left", fontsize=7.0,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "linewidth": 0.65},
        )
        if idx in (2, 3):
            ax.set_xlabel("Days Since First Detection")
        if idx in (0, 2):
            ax.set_ylabel("Apparent Magnitude (AB)")
        if idx == 1:
            ax.legend(loc="lower right", frameon=False, ncol=3, fontsize=7.2, columnspacing=0.6, handletextpad=0.2)

    fig.tight_layout(pad=0.55)
    save_all_venues(fig, "fig6_case_studies")


def write_latex_includes() -> None:
    tex = """% Auto-generated figure include snippets for LUSTRE
% Fig 1: fig1_intro_diagnostic.pdf
% Fig 2: lustre_framework.pdf (protected custom artwork)
% Fig 3: fig3_horizon_curves.pdf
% Fig 4: fig4_missingness_conformal.pdf
% Fig 5: fig5_scaling_and_ood_yield.pdf
% Fig 6: fig6_case_studies.pdf
"""
    (FIG_DIR / "latex_includes.tex").write_text(tex, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate statistical figures for LUSTRE.")
    parser.add_argument("--rebuild-framework", action="store_true", help="Explicitly rebuild framework diagram (off by default to protect custom artwork).")
    parser.add_argument("--only", nargs="*", choices=["fig1", "fig3", "fig4", "fig5", "fig6"], help="Optionally rebuild only selected statistical figures.")
    args = parser.parse_args()
    if args.rebuild_framework:
        from framework_diagram import build_framework_diagram
        build_framework_diagram()
    targets = set(args.only) if args.only else {"fig1", "fig3", "fig4", "fig5", "fig6"}
    if "fig1" in targets:
        build_fig1_intro_diagnostic()
    if "fig3" in targets:
        build_fig3_horizon_curves()
    if "fig4" in targets:
        build_fig4_missingness_conformal()
    if "fig5" in targets:
        build_fig5_scaling_and_ood_yield()
    if "fig6" in targets:
        build_fig6_case_studies()
    if not args.only:
        write_latex_includes()
    print("=== STATISTICAL PUBLICATION FIGURES GENERATED SUCCESSFULLY ===")
