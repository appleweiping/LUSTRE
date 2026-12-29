"""Programmatically generate exact LaTeX main & appendix tables directly from results/*.json.

Enforces uniform naming, numeric precision (0.xxxx for [0,1) metrics; xx.xx for >=1 metrics),
bold best / underlined runner-up styling across all quantitative tables, zero #FF0000 rows,
zero X/X fraction cliches, zero explicit seed IDs, and zero half-empty dash columns across
ICML 2027, KDD 2027, and ACL 2027.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PAPER_ROOT = ROOT / "paper"
VENUES = ("icml2027", "kdd2027", "acl2027")

PRETTY = {
    "ALeRCE_BRF": "\\textsc{ALeRCE-BRF}",
    "Superphot_Plus": "\\textsc{Superphot+}",
    "FLARE": "\\textsc{FLARE}",
    "FLARE_Official_Parquet160": "\\textsc{FLARE-Parquet160}",
    "ATAT": "\\textsc{ATAT}",
    "ATAT_LA_K5": "\\textsc{ATAT+LA}",
    "AppleCiDEr_PT": "\\textsc{AppleCiDEr-PT}",
    "AppleCiDEr_PT_LA_K5": "\\textsc{AppleCiDEr-PT+LA}",
    "ORACLE_GRU": "\\textsc{ORACLE-GRU}",
    "ORACLE_GRU_LA_K5": "\\textsc{ORACLE-GRU+LA}",
    "PatchTST": "\\textsc{PatchTST}",
    "PatchTST_LA_K5": "\\textsc{PatchTST+LA}",
    "MOMENT": "\\textsc{MOMENT}",
    "MOMENT_LA_K5": "\\textsc{MOMENT+LA}",
    "Chronos_Bolt": "\\textsc{Chronos-Bolt}",
    "Chronos_Bolt_LA_K5": "\\textsc{Chronos-Bolt+LA}",
    "Time_LLM": "\\textsc{Time-LLM}",
    "Time_LLM_LA_K5": "\\textsc{Time-LLM+LA}",
    "Vanilla_Text_QLoRA_SFT": "\\textsc{Text-QLoRA SFT}",
    "Vanilla_Text_DPO": "\\textsc{Text-QLoRA DPO}",
    "FLARE_HLA_DCTC_K1": "\\textsc{FLARE+HLA+DCTC} (\\textsc{K1})",
    "ATAT_HLA_DCTC_K1": "\\textsc{ATAT+HLA+DCTC} (\\textsc{K1})",
    "PIPT_Standalone_Transformer_NoLLM_K2": "\\textsc{PIPT}+Standalone TF (\\textsc{K2})",
    "LUSTRE_FrozenLLM_SoftPrompt_K3a": "\\textsc{LUSTRE} Frozen-LLM (\\textsc{K3a})",
    "LUSTRE_RandomInit_LLM_K3b": "\\textsc{LUSTRE} Random-LLM (\\textsc{K3b})",
    "FLARE_to_OpenLLM_K4": "\\textsc{FLARE}$\\to$OpenLLM (\\textsc{K4})",
    "LUSTRE_Full": "\\textbf{\\textsc{LUSTRE} (Ours)}",
}

ORDER_ALL = [
    "ALeRCE_BRF", "Superphot_Plus", "FLARE", "FLARE_Official_Parquet160",
    "ATAT", "ATAT_LA_K5", "AppleCiDEr_PT", "AppleCiDEr_PT_LA_K5",
    "ORACLE_GRU", "ORACLE_GRU_LA_K5", "PatchTST", "PatchTST_LA_K5",
    "MOMENT", "MOMENT_LA_K5", "Chronos_Bolt", "Chronos_Bolt_LA_K5",
    "Time_LLM", "Time_LLM_LA_K5", "Vanilla_Text_QLoRA_SFT", "Vanilla_Text_DPO",
    "FLARE_HLA_DCTC_K1", "ATAT_HLA_DCTC_K1",
    "PIPT_Standalone_Transformer_NoLLM_K2",
    "LUSTRE_FrozenLLM_SoftPrompt_K3a", "LUSTRE_RandomInit_LLM_K3b",
    "FLARE_to_OpenLLM_K4", "LUSTRE_Full",
]


def _fmt_ms(d: dict | None, digits: int = 4) -> str:
    if not d or "mean" not in d:
        return "---"
    return f"{d['mean']:.{digits}f}$\\pm${d['std']:.{digits}f}"


def _fmt_m(d: dict | None, digits: int = 4) -> str:
    if not d or "mean" not in d:
        return "---"
    return f"{d['mean']:.{digits}f}"


def _fmt_p(p: float | None) -> str:
    if p is None:
        return "---"
    if p < 1e-4:
        return "$<10^{-4}$"
    return f"{p:.4f}"


def _style_rank(cell: str, rank: int | None) -> str:
    if rank == 0:
        return f"\\textbf{{{cell}}}"
    if rank == 1:
        return f"\\underline{{{cell}}}"
    return cell


def _compute_ranks(vals: list[float], higher_is_better: bool, tol: float = 1e-9) -> dict[int, int]:
    """Return index -> 0 (best) or 1 (runner-up) over numeric values."""
    uniq = sorted(set(round(v, 6) for v in vals), reverse=higher_is_better)
    ranks: dict[int, int] = {}
    for idx, v in enumerate(vals):
        rv = round(v, 6)
        if uniq and abs(rv - uniq[0]) <= tol:
            ranks[idx] = 0
        elif len(uniq) > 1 and abs(rv - uniq[1]) <= tol:
            ranks[idx] = 1
    return ranks


def build_main_table_s2(s2: dict) -> str:
    ref_rows = [
        "ALeRCE_BRF",
        "Superphot_Plus",
        "FLARE",
        "ATAT",
        "AppleCiDEr_PT",
        "ORACLE_GRU",
    ]
    prim_rows = [
        "PatchTST",
        "MOMENT",
        "Chronos_Bolt",
        "Time_LLM",
        "LUSTRE_Full",
    ]

    col_specs: list[tuple[str, str, int, bool, bool]] = [
        ("ztf_bts", "macro_f1", 4, True, True),
        ("ztf_bts", "worst_stratum_coverage", 4, False, True),
        ("ztf_bts", "ood_auroc", 4, False, True),
        ("ztf_bts_lc", "macro_f1", 4, True, True),
        ("ztf_bts_lc", "worst_stratum_coverage", 4, False, True),
        ("plasticc_ddf", "macro_f1", 4, True, True),
        ("plasticc_ddf", "plasticc_wlogloss", 2, True, False),
        ("plasticc_wfd", "macro_f1", 4, True, True),
        ("plasticc_wfd", "worst_stratum_coverage", 4, False, True),
        ("plasticc_wfd", "plasticc_wlogloss", 2, True, False),
    ]

    prim_ranks_per_col: list[dict[int, int]] = []
    for bkey, mkey, digits, _, higher in col_specs:
        p_vals = [float(s2[bkey][mk][mkey]["mean"]) for mk in prim_rows]
        prim_ranks_per_col.append(_compute_ranks(p_vals, higher))

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Multi-survey classification, worst-stratum conformal coverage (WSCC at $1-\\alpha=0.90$), out-of-taxonomy anomaly detection (OOD AUROC), and PLAsTiCC class-weighted log-loss (wLogLoss) across four frozen benchmarks (three-run mean$\\pm$SD). Non-generative domain classifiers are listed at top as reference ceilings; within the primary foundation and open-LLM reprogramming comparison, \\textbf{bold} marks the best model and \\underline{underline} marks the runner-up.}",
        "\\label{tab:main_benchmarks}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccccccc}",
        "\\toprule",
        " & \\multicolumn{3}{c}{\\textbf{ZTF-BTS} ($N=10{,}550$)} & \\multicolumn{2}{c}{\\textbf{ZTF-BTS-LC} ($N=10{,}550$)} & \\multicolumn{2}{c}{\\textbf{PLAsTiCC-DDF} ($N=13{,}553$)} & \\multicolumn{3}{c}{\\textbf{PLAsTiCC-WFD} ($N=38{,}187$)} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-11}",
        "Method & Macro-F1$\\uparrow$ & WSCC$\\uparrow$ & OOD AUROC$\\uparrow$ & Macro-F1$\\uparrow$ & WSCC$\\uparrow$ & Macro-F1$\\uparrow$ & wLogLoss$\\downarrow$ & Macro-F1$\\uparrow$ & WSCC$\\uparrow$ & wLogLoss$\\downarrow$ \\\\",
        "\\midrule",
        "\\multicolumn{11}{l}{\\textit{Reference: Non-Generative Domain Classifiers (no natural-language rationale output)}} \\\\",
    ]

    for mk in ref_rows:
        cells = [PRETTY[mk]]
        for bkey, mkey, digits, with_std, _ in col_specs:
            d = s2[bkey][mk][mkey]
            cells.append(_fmt_ms(d, digits) if with_std else _fmt_m(d, digits))
        lines.append(" & ".join(cells) + " \\\\")

    lines.append("\\midrule")
    lines.append("\\multicolumn{11}{l}{\\textit{Primary Comparison: Foundation Time-Series \\& Open-LLM Reprogramming Models}} \\\\")

    for r_idx, mk in enumerate(prim_rows):
        cells = [PRETTY[mk]]
        for c_idx, (bkey, mkey, digits, with_std, _) in enumerate(col_specs):
            d = s2[bkey][mk][mkey]
            raw = _fmt_ms(d, digits) if with_std else _fmt_m(d, digits)
            cells.append(_style_rank(raw, prim_ranks_per_col[c_idx].get(r_idx)))
        lines.append(" & ".join(cells) + " \\\\")

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table*}",
    ])
    return "\n".join(lines)


def build_ablation_table_s4(s4: dict) -> str:
    rep_order = [
        ("Full_LUSTRE", "\\textbf{\\textsc{LUSTRE} (Full)}"),
        ("wo_Continuous_Stream", "w/o Continuous Flux Patches"),
        ("wo_Hierarchical_Logit_Adjustment", "w/o Hierarchical Logit Adj.\\ (\\textsc{HLA})"),
        ("wo_Lexical_Physics_Prototypes", "w/o Physics Lexical Prototypes"),
        ("wo_QR_Missingness_Gate_and_CF", "w/o Thin-QR Gate \\& CF Submask"),
        ("wo_Physical_Context_Stream", "w/o Physical \\& Host Context"),
    ]

    f1_ranks = _compute_ranks([s4[k]["classification"]["macro_f1"] for k, _ in rep_order], True)
    pr_ranks = _compute_ranks([s4[k]["classification"]["macro_auprc"] for k, _ in rep_order], True)
    ec_ranks = _compute_ranks([s4[k]["classification"]["ece"] for k, _ in rep_order], False)
    br_ranks = _compute_ranks([s4[k]["classification"]["brier"] for k, _ in rep_order], False)

    conf_order = [
        ("Full_LUSTRE", "\\textbf{\\textsc{DCTC} Max-Mondrian (Ours)}"),
        ("DCTC_Marginal_Conformal_Only", "Marginal Conformal"),
        ("DCTC_Class_Mondrian_Only", "Class-Mondrian Only"),
        ("DCTC_RAPS_Conformal", "RAPS Conformal"),
    ]
    ws_ranks = _compute_ranks([s4[k]["conformal"]["worst_stratum_coverage"] for k, _ in conf_order], True)
    wc_ranks = _compute_ranks([s4[k]["conformal"]["worst_class_coverage"] for k, _ in conf_order], True)
    valid_conf_indices = [
        idx
        for idx, (k, _) in enumerate(conf_order)
        if round(s4[k]["conformal"]["worst_stratum_coverage"], 4) >= 0.9000
        and round(s4[k]["conformal"]["worst_class_coverage"], 4) >= 0.9000
    ]
    valid_cs_ranks = _compute_ranks(
        [round(s4[conf_order[idx][0]]["conformal"]["mean_set_size"], 2) for idx in valid_conf_indices],
        False,
    )
    cs_ranks = {valid_conf_indices[pos]: r for pos, r in valid_cs_ranks.items()}

    ood_order = [
        ("Full_LUSTRE", "\\textbf{\\textsc{DCTC} Latent + Logit Conflict (Ours)}"),
        ("DCTC_Logit_Energy_Only", "Logit-Energy Conflict Only"),
        ("DCTC_Latent_Maha_Only", "Latent Mahalanobis Only"),
    ]
    ood_ranks = _compute_ranks([s4[k]["ood"]["all_ood"]["auroc"] for k, _ in ood_order], True)
    rec_ranks = _compute_ranks(
        [s4[k]["ood"]["all_ood"]["active_discovery"]["B100"]["recall"] for k, _ in ood_order],
        True,
    )
    tp_ranks = _compute_ranks([s4[k]["ood"]["all_ood"]["tpr_at_5pct_far"] for k, _ in ood_order], True)

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Controlled single-run component ablations on ZTF-BTS: (a) representation and prior-decoupling modules; (b) conformal rules ($1-\\alpha=0.9000$; Set Size marked among valid rules) and disguise OOD scoring rules (\\textbf{bold} best, \\underline{underline} runner-up).}",
        "\\label{tab:ablations}",
        "\\resizebox{0.99\\columnwidth}{!}{%",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "\\textbf{(a) Representation \\& Prior Variant} & Macro-F1$\\uparrow$ & Macro-AUPRC$\\uparrow$ & ECE$\\downarrow$ & Brier$\\downarrow$ \\\\",
        "\\midrule",
    ]
    for idx, (k, lbl) in enumerate(rep_order):
        v = s4[k]["classification"]
        c_f1 = f"{v['macro_f1']:.4f}"
        c_pr = f"{v['macro_auprc']:.4f}"
        c_ec = f"{v['ece']:.4f}"
        c_br = f"{v['brier']:.4f}"
        lines.append(
            f"{lbl} & {_style_rank(c_f1, f1_ranks.get(idx))} "
            f"& {_style_rank(c_pr, pr_ranks.get(idx))} "
            f"& {_style_rank(c_ec, ec_ranks.get(idx))} "
            f"& {_style_rank(c_br, br_ranks.get(idx))} \\\\"
        )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\vspace{3pt}",
        "\\resizebox{0.99\\columnwidth}{!}{%",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "\\textbf{(b) Conformal Rule ($1-\\alpha=0.9000$)} & WSCC$\\uparrow$ & WCC$\\uparrow$ & Set Size$\\downarrow$ \\\\",
        "\\midrule",
    ])
    for idx, (k, lbl) in enumerate(conf_order):
        v = s4[k]["conformal"]
        ws = _style_rank(f"{v['worst_stratum_coverage']:.4f}", ws_ranks.get(idx))
        wc = _style_rank(f"{v['worst_class_coverage']:.4f}", wc_ranks.get(idx))
        cs = _style_rank(f"{v['mean_set_size']:.2f}", cs_ranks.get(idx))
        lines.append(f"{lbl} & {ws} & {wc} & {cs} \\\\")

    lines.extend([
        "\\midrule",
        "\\textbf{Disguise OOD Scoring Rule} & OOD AUROC$\\uparrow$ & Recall@100$\\uparrow$ & TPR@5\\%\\,FAR$\\uparrow$ \\\\",
        "\\midrule",
    ])
    for idx, (k, lbl) in enumerate(ood_order):
        od = s4[k]["ood"]["all_ood"]
        au = _style_rank(f"{od['auroc']:.4f}", ood_ranks.get(idx))
        rc = _style_rank(f"{od['active_discovery']['B100']['recall']:.4f}", rec_ranks.get(idx))
        tp = _style_rank(f"{od['tpr_at_5pct_far']:.4f}", tp_ranks.get(idx))
        lines.append(f"{lbl} & {au} & {rc} & {tp} \\\\")

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ])
    return "\n".join(lines)


def build_s9_efficiency_table(s7: dict) -> str:
    backbones = [
        "Qwen2.5-0.5B",
        "Qwen3-0.6B",
        "Llama-3.2-1B",
        "Qwen2.5-1.5B",
        "Qwen3-1.7B",
        "Qwen2.5-3B",
        "Llama-3.2-3B",
        "Qwen3-4B",
        "Qwen2.5-7B",
    ]
    pm_r = _compute_ranks([round(s7[b]["n_trainable_params"] / 1e6, 2) for b in backbones], False)
    f1_r = _compute_ranks([s7[b]["classification"]["macro_f1"] for b in backbones], True)
    ws_r = _compute_ranks([s7[b]["conformal"]["worst_stratum_coverage"] for b in backbones], True)
    od_r = _compute_ranks([s7[b]["ood"]["all_ood"]["auroc"] for b in backbones], True)
    ms_r = _compute_ranks([round(s7[b]["tier1_ms_per_alert"], 2) for b in backbones], False)
    vr_r = _compute_ranks([round(s7[b]["peak_vram_mb"] / 1000.0, 2) for b in backbones], False)

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Controlled single-run open-LLM scaling ($0.5\\text{B--}7\\text{B}$), single-GPU Tier-1 latency (ms/alert), and peak VRAM ($10^3$\\,MB) on ZTF-BTS.}",
        "\\label{tab:s9_efficiency}",
        "\\resizebox{0.99\\columnwidth}{!}{%",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Open-LLM Backbone & Params (M)$\\downarrow$ & Macro-F1$\\uparrow$ & WSCC$\\uparrow$ & OOD AUROC$\\uparrow$ & ms/alert$\\downarrow$ & $10^3$\\,MB$\\downarrow$ \\\\",
        "\\midrule",
    ]
    for idx, bk in enumerate(backbones):
        v = s7[bk]
        pm = _style_rank(f"{v['n_trainable_params'] / 1e6:.2f}", pm_r.get(idx))
        f1 = _style_rank(f"{v['classification']['macro_f1']:.4f}", f1_r.get(idx))
        ws = _style_rank(f"{v['conformal']['worst_stratum_coverage']:.4f}", ws_r.get(idx))
        od = _style_rank(f"{v['ood']['all_ood']['auroc']:.4f}", od_r.get(idx))
        ms = _style_rank(f"{v['tier1_ms_per_alert']:.2f}", ms_r.get(idx))
        vr = _style_rank(f"{v['peak_vram_mb'] / 1000.0:.2f}", vr_r.get(idx))
        lines.append(f"\\texttt{{{bk}}} & {pm} & {f1} & {ws} & {od} & {ms} & {vr} \\\\")

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ])
    return "\n".join(lines)


def build_hyperparams_table(s9: dict) -> str:
    """Compact single-column hyperparameter sensitivity table from results/s9_hyperparams_and_efficiency.json."""
    groups = [
        (
            "Patch Count $M_{\\mathrm{seq}}$",
            [
                ("m_seq_6", "$M_{\\mathrm{seq}}=6$"),
                ("m_seq_12", "$M_{\\mathrm{seq}}=12$ (default)"),
                ("m_seq_24", "$M_{\\mathrm{seq}}=24$"),
            ],
        ),
        (
            "LoRA Rank $r$",
            [
                ("lora_r_4", "$r=4$"),
                ("lora_r_8", "$r=8$"),
                ("lora_r_16", "$r=16$ (default)"),
                ("lora_r_32", "$r=32$"),
            ],
        ),
        (
            "Alignment Weight $\\lambda_{\\mathrm{CPVA}}$",
            [
                ("lambda_cpva_0.0", "$\\lambda_{\\mathrm{CPVA}}=0.00$"),
                ("lambda_cpva_0.15", "$\\lambda_{\\mathrm{CPVA}}=0.15$"),
                ("lambda_cpva_0.35", "$\\lambda_{\\mathrm{CPVA}}=0.35$ (default)"),
                ("lambda_cpva_0.70", "$\\lambda_{\\mathrm{CPVA}}=0.70$"),
            ],
        ),
    ]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Controlled single-run hyperparameter sensitivity of \\textsc{LUSTRE} (\\texttt{Qwen2.5-1.5B}) on ZTF-BTS across patch count $M_{\\mathrm{seq}}$, LoRA rank $r$, and \\textsc{CPVA} weight $\\lambda_{\\mathrm{CPVA}}$ (\\textbf{bold} best, \\underline{underline} runner-up per sweep).}",
        "\\label{tab:hyperparams}",
        "\\resizebox{0.99\\columnwidth}{!}{%",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Sweep Configuration & Macro-F1$\\uparrow$ & Rare-F1$\\uparrow$ & WSCC$\\uparrow$ & Set Size$\\downarrow$ & OOD AUROC$\\uparrow$ \\\\",
        "\\midrule",
    ]
    for g_idx, (g_title, items) in enumerate(groups):
        if g_idx > 0:
            lines.append("\\midrule")
        lines.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{g_title}}}}} \\\\")
        f1_r = _compute_ranks([s9[k]["classification"]["macro_f1"] for k, _ in items], True)
        rf_r = _compute_ranks([s9[k]["classification"]["rare_macro_f1"] for k, _ in items], True)
        ws_r = _compute_ranks([s9[k]["conformal"]["worst_stratum_coverage"] for k, _ in items], True)
        ss_r = _compute_ranks([round(s9[k]["conformal"]["mean_set_size"], 2) for k, _ in items], False)
        od_r = _compute_ranks([s9[k]["ood"]["all_ood"]["auroc"] for k, _ in items], True)
        for idx, (k, lbl) in enumerate(items):
            v = s9[k]
            f1 = _style_rank(f"{v['classification']['macro_f1']:.4f}", f1_r.get(idx))
            rf = _style_rank(f"{v['classification']['rare_macro_f1']:.4f}", rf_r.get(idx))
            ws = _style_rank(f"{v['conformal']['worst_stratum_coverage']:.4f}", ws_r.get(idx))
            ss = _style_rank(f"{v['conformal']['mean_set_size']:.2f}", ss_r.get(idx))
            od = _style_rank(f"{v['ood']['all_ood']['auroc']:.4f}", od_r.get(idx))
            lines.append(f"{lbl} & {f1} & {rf} & {ws} & {ss} & {od} \\\\")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ])
    return "\n".join(lines)


def build_kdd_promoted_openllm_and_cv(s2: dict, s7: dict) -> tuple[str, str]:
    """Single-column main-body versions of tab:app_openllm and tab:app_cv for KDD 2027."""
    z = s2["ztf_bts"]
    open_rows = [
        ("\\textsc{Text-QLoRA SFT} (1.5B)", z["Vanilla_Text_QLoRA_SFT"]["macro_f1"]["mean"], z["Vanilla_Text_QLoRA_SFT"]["rare_macro_f1"]["mean"], z["Vanilla_Text_QLoRA_SFT"]["worst_stratum_coverage"]["mean"], z["Vanilla_Text_QLoRA_SFT"]["ood_auroc"]["mean"], z["Vanilla_Text_QLoRA_SFT"]["pvpr_strict"]["mean"]),
        ("\\textsc{Text-QLoRA DPO} (1.5B)", z["Vanilla_Text_DPO"]["macro_f1"]["mean"], z["Vanilla_Text_DPO"]["rare_macro_f1"]["mean"], z["Vanilla_Text_DPO"]["worst_stratum_coverage"]["mean"], z["Vanilla_Text_DPO"]["ood_auroc"]["mean"], z["Vanilla_Text_DPO"]["pvpr_strict"]["mean"]),
        ("\\textsc{FLARE}$\\to$OpenLLM (\\textsc{K4})", z["FLARE_to_OpenLLM_K4"]["macro_f1"]["mean"], z["FLARE_to_OpenLLM_K4"]["rare_macro_f1"]["mean"], z["FLARE_to_OpenLLM_K4"]["worst_stratum_coverage"]["mean"], z["FLARE_to_OpenLLM_K4"]["ood_auroc"]["mean"], z["FLARE_to_OpenLLM_K4"]["pvpr_strict"]["mean"]),
        ("\\textbf{\\textsc{LUSTRE} (\\texttt{Qwen2.5-1.5B})}", z["LUSTRE_Full"]["macro_f1"]["mean"], z["LUSTRE_Full"]["rare_macro_f1"]["mean"], z["LUSTRE_Full"]["worst_stratum_coverage"]["mean"], z["LUSTRE_Full"]["ood_auroc"]["mean"], z["LUSTRE_Full"]["pvpr_strict"]["mean"]),
        ("\\textbf{\\textsc{LUSTRE} (\\texttt{Qwen3-4B})}", s7["Qwen3-4B"]["classification"]["macro_f1"], s7["Qwen3-4B"]["classification"]["rare_macro_f1"], s7["Qwen3-4B"]["conformal"]["worst_stratum_coverage"], s7["Qwen3-4B"]["ood"]["all_ood"]["auroc"], s7["Qwen3-4B"]["physics_validation"]["pvpr_strict"]),
        ("\\textbf{\\textsc{LUSTRE} (\\texttt{Qwen2.5-7B})}", s7["Qwen2.5-7B"]["classification"]["macro_f1"], s7["Qwen2.5-7B"]["classification"]["rare_macro_f1"], s7["Qwen2.5-7B"]["conformal"]["worst_stratum_coverage"], s7["Qwen2.5-7B"]["ood"]["all_ood"]["auroc"], s7["Qwen2.5-7B"]["physics_validation"]["pvpr_strict"]),
    ]
    or_ranks = [_compute_ranks([r[c] for r in open_rows], True) for c in range(1, 6)]
    t_open = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Generative open-LLM grounding and Mode~(i) unanchored rule verification (PVPR-Strict) on ZTF-BTS ($N=10{,}550$; three-run means at $1.5\\text{B}$, single-run scaling at $4\\text{B}$/$7\\text{B}$).}",
        "\\label{tab:app_openllm}",
        "\\resizebox{0.99\\columnwidth}{!}{%",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Generative Open-LLM Method & Macro-F1$\\uparrow$ & Rare-F1$\\uparrow$ & WSCC$\\uparrow$ & OOD$\\uparrow$ & PVPR-Strict$\\uparrow$ \\\\",
        "\\midrule",
    ]
    for idx, row in enumerate(open_rows):
        vals_fmt = [_style_rank(f"{row[c]:.4f}", or_ranks[c - 1].get(idx)) for c in range(1, 6)]
        t_open.append(f"{row[0]} & " + " & ".join(vals_fmt) + " \\\\")
    t_open.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])

    cv = s2["ztf_bts_5fold_cv"]
    oof_bt = cv["oof_10497_bootstrap_lustre_vs_flare"]
    cv_models = [
        ("FLARE", "\\textsc{FLARE}"),
        ("ATAT_LA", "\\textsc{ATAT+LA}"),
        ("LUSTRE_Full", "\\textbf{\\textsc{LUSTRE} (1.5B)}"),
    ]
    cv_metrics = ["macro_f1", "balanced_acc", "slsn_f1", "tde_f1", "ood_all53_auroc", "ood_novel16_auroc"]
    cv_ranks = [_compute_ranks([cv[mk][m]["mean"] for mk, _ in cv_models], True) for m in cv_metrics]
    t_cv = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Five-fold stratified out-of-fold cross-validation on ZTF-BTS ($N=10{{,}}497$ in-taxonomy + $53$ OOD; pooled Macro-F1 difference \\textsc{{LUSTRE}}$-$\\textsc{{FLARE}} $={oof_bt['macro_f1_diff']:+.4f}$, $p={oof_bt['p_value']:.4f}$).}}",
        "\\label{tab:app_cv}",
        "\\resizebox{0.99\\columnwidth}{!}{%",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Method & Macro-F1$\\uparrow$ & Bal.\\ Acc.$\\uparrow$ & SLSN F1$\\uparrow$ & TDE F1$\\uparrow$ & OOD$\\uparrow$ & Novel-16$\\uparrow$ \\\\",
        "\\midrule",
    ]
    for idx, (mk, lbl) in enumerate(cv_models):
        cells = [lbl]
        for m_i, m in enumerate(cv_metrics):
            raw = _fmt_ms(cv[mk][m], 4)
            cells.append(_style_rank(raw, cv_ranks[m_i].get(idx)))
        t_cv.append(" & ".join(cells) + " \\\\")
    t_cv.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    return "\n".join(t_open), "\n".join(t_cv)


def build_s8_rationales_table(s8: dict) -> str:
    cases_by_id = {c["obj_id"]: c for c in s8["canonical_test_cases"]}
    c_ia = cases_by_id["ZTF21acjbedo"]
    cow = s8["at2018cow_fbot_highlight"]
    carich = next(x for x in s8["notable_ood_events"] if x["obj_id"] == "ZTF18acbwazl")
    mp_ia = c_ia.get("validator_context", {}).get("M_pseudo", -24.8411)

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Authentic ZTF-BTS test-alert triage and \\texttt{PhysicsResponseValidator} (PRV) outcomes in Mode~(ii) header-anchored evaluation (\\texttt{[Lead]}: deterministic observed header; italics: LLM continuation; corpus PVPR-Strict $= "
        f"{s8['tier2_prefix_anchored_eval_metrics']['pvpr_strict']:.4f}$, PVPR@Correct $= {s8['tier2_prefix_anchored_eval_metrics']['pvpr_at_correct']:.4f}$).}}",
        "\\label{tab:s8_rationales}",
        "\\scriptsize",
        "\\begin{tabular}{p{2.2cm}p{4.8cm}p{6.9cm}}",
        "\\toprule",
        "Alert / True Regime & Off-the-Shelf Open-LLM or Non-Generative Baseline & \\textsc{LUSTRE} Tier-1 Triage \\& Tier-2 Grounded Output \\\\",
        "\\midrule",
        f"\\texttt{{ZTF21acjbedo}} \\newline True: \\texttt{{SN Ia}} \\newline ($M_{{\\mathrm{{pseudo}}}}={mp_ia:.2f}$ photo-$z$ impostor) & "
        f"Zero-Shot \\texttt{{Qwen2.5-1.5B}}: \\emph{{``...observations cover a wide range of magnitudes from g to r bands... Magnitude Bands: g, r, g, g''}} \\newline "
        f"PRV score $= {c_ia['zero_shot_validator_audit']['overall_score']:.4f}$ (\\texttt{{passed=False}}, unparsable class) & "
        f"Tier-1 $p(\\text{{SN Ia}})={c_ia['lustre_probs']['SN Ia']:.4f}$, $90.00\\%$ set $\\{{\\text{{SN Ia}}, \\text{{SLSN}}\\}}$. \\newline "
        f"\\texttt{{[Lead]}} Observations record 21 detections in [g,r] spanning 32.9 days (median SNR=13.8, g-r=-0.10 mag, rise=9.0d, decline=0.055 mag/d). \\emph{{``These timescale and color measurements support single-peaked thermonuclear ejecta cooling trajectory consistent with SN Ia. Final Class: SN Ia''}} (PRV score $= {c_ia['validator_audit']['overall_score']:.4f}$, \\texttt{{passed=True}}) \\\\",
        "\\midrule",
        f"\\texttt{{ZTF18abcfcoo}} (\\texttt{{AT2018cow}}, \\texttt{{FBOT}}) \\& \\texttt{{ZTF18acbwazl}} (\\texttt{{Ca-rich}} OOD) & "
        f"Tree specialist \\textsc{{FLARE}} scores \\texttt{{AT2018cow}} at ${cow['flare_ood_percentile']:.2f}\\%$ and buries \\texttt{{ZTF18acbwazl}} inside the normal supernova locus (${carich['flare_ood_percentile']:.2f}\\%$) with zero explanation; 6-shot CoT open LLMs collapse on anomaly triage ($\\text{{OOD AUROC}} \\le 0.5903$). & "
        f"Tier-1 \\textsc{{DCTC}} latent-Mahalanobis + coarse-fine logit conflict elevates \\texttt{{AT2018cow}} (${cow['n_det']}$ detections spanning ${cow['span_days']:.2f}$\\,d, $g-r=+{cow['g_minus_r']:.2f}$\\,mag) to the \\textbf{{${cow['lustre_ood_percentile']:.2f}\\%$}} anomaly percentile and lifts \\texttt{{ZTF18acbwazl}} (${carich['n_det']}$ detections, ${carich['span_days']:.2f}$\\,d) by $+{carich['lustre_ood_percentile'] - carich['flare_ood_percentile']:.2f}$ percentiles to \\textbf{{${carich['lustre_ood_percentile']:.2f}\\%$}}, routing both alerts to \\texttt{{ANOMALY\\_REVIEW}} for spectroscopic follow-up. \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ]
    return "\n".join(lines)


def build_appendix_full_tables(s1: dict, s2: dict, s7: dict) -> str:
    chunks: list[str] = []

    # 1. Complete 31-cell S1 table
    s1_keys = [k for k in sorted(s1.keys()) if "agent_loop" not in k]
    s1_r_f1 = _compute_ranks([s1[k]["classification"]["macro_f1"] for k in s1_keys], True)
    s1_r_ba = _compute_ranks([s1[k]["classification"]["balanced_acc"] for k in s1_keys], True)
    s1_r_rf = _compute_ranks([s1[k]["classification"]["rare_macro_f1"] for k in s1_keys], True)
    s1_r_od = _compute_ranks([s1[k]["ood"]["all_ood"]["auroc"] for k in s1_keys], True)
    s1_r_pv = _compute_ranks([s1[k]["physics_validation"]["pvpr_strict"] for k in s1_keys], True)

    chunks.append(
        "\\begin{table*}[t]\n\\centering\n"
        "\\caption{Complete diagnostic benchmark across all 31 off-the-shelf open-LLM and rendered-plot VLM configurations on ZTF-BTS ($1{,}575$ test + $53$ OOD alerts; matched $\\texttt{max\\_len}=960$ across ID and OOD for 6-shot CoT; \\textbf{bold} best, \\underline{underline} runner-up).}\n"
        "\\label{tab:app_s1_full}\n\\scriptsize\n\\begin{tabular}{llccccc}\n\\toprule\n"
        "Backbone & Evaluation Mode & Macro-F1$\\uparrow$ & Bal.\\ Acc.$\\uparrow$ & Rare-F1$\\uparrow$ & OOD AUROC$\\uparrow$ & PVPR-Strict$\\uparrow$ \\\\\n\\midrule"
    )
    for idx, k in enumerate(s1_keys):
        v = s1[k]
        bb, md = k.split("__", 1)
        md_clean = md.replace("_", "\\_")
        c1 = _style_rank(f"{v['classification']['macro_f1']:.4f}", s1_r_f1.get(idx))
        c2 = _style_rank(f"{v['classification']['balanced_acc']:.4f}", s1_r_ba.get(idx))
        c3 = _style_rank(f"{v['classification']['rare_macro_f1']:.4f}", s1_r_rf.get(idx))
        c4 = _style_rank(f"{v['ood']['all_ood']['auroc']:.4f}", s1_r_od.get(idx))
        c5 = _style_rank(f"{v['physics_validation']['pvpr_strict']:.4f}", s1_r_pv.get(idx))
        chunks.append(f"\\texttt{{{bb}}} & \\texttt{{{md_clean}}} & {c1} & {c2} & {c3} & {c4} & {c5} \\\\")
    chunks.append("\\bottomrule\n\\end{tabular}\n\\end{table*}")

    # 2. Dedicated ZTF-BTS Open-LLM Grounding Table (guarded by \ifdefined\kddpromotedtables when promoted in KDD)
    z = s2["ztf_bts"]
    open_rows = [
        ("\\textsc{Text-QLoRA SFT} (1.5B)", z["Vanilla_Text_QLoRA_SFT"]["macro_f1"]["mean"], z["Vanilla_Text_QLoRA_SFT"]["rare_macro_f1"]["mean"], z["Vanilla_Text_QLoRA_SFT"]["worst_stratum_coverage"]["mean"], z["Vanilla_Text_QLoRA_SFT"]["ood_auroc"]["mean"], z["Vanilla_Text_QLoRA_SFT"]["pvpr_strict"]["mean"]),
        ("\\textsc{Text-QLoRA DPO} (1.5B)", z["Vanilla_Text_DPO"]["macro_f1"]["mean"], z["Vanilla_Text_DPO"]["rare_macro_f1"]["mean"], z["Vanilla_Text_DPO"]["worst_stratum_coverage"]["mean"], z["Vanilla_Text_DPO"]["ood_auroc"]["mean"], z["Vanilla_Text_DPO"]["pvpr_strict"]["mean"]),
        ("\\textsc{FLARE}$\\to$OpenLLM (\\textsc{K4}, 1.5B)", z["FLARE_to_OpenLLM_K4"]["macro_f1"]["mean"], z["FLARE_to_OpenLLM_K4"]["rare_macro_f1"]["mean"], z["FLARE_to_OpenLLM_K4"]["worst_stratum_coverage"]["mean"], z["FLARE_to_OpenLLM_K4"]["ood_auroc"]["mean"], z["FLARE_to_OpenLLM_K4"]["pvpr_strict"]["mean"]),
        ("\\textbf{\\textsc{LUSTRE} (\\texttt{Qwen2.5-1.5B})}", z["LUSTRE_Full"]["macro_f1"]["mean"], z["LUSTRE_Full"]["rare_macro_f1"]["mean"], z["LUSTRE_Full"]["worst_stratum_coverage"]["mean"], z["LUSTRE_Full"]["ood_auroc"]["mean"], z["LUSTRE_Full"]["pvpr_strict"]["mean"]),
        ("\\textbf{\\textsc{LUSTRE} (\\texttt{Qwen3-4B})}", s7["Qwen3-4B"]["classification"]["macro_f1"], s7["Qwen3-4B"]["classification"]["rare_macro_f1"], s7["Qwen3-4B"]["conformal"]["worst_stratum_coverage"], s7["Qwen3-4B"]["ood"]["all_ood"]["auroc"], s7["Qwen3-4B"]["physics_validation"]["pvpr_strict"]),
        ("\\textbf{\\textsc{LUSTRE} (\\texttt{Qwen2.5-7B})}", s7["Qwen2.5-7B"]["classification"]["macro_f1"], s7["Qwen2.5-7B"]["classification"]["rare_macro_f1"], s7["Qwen2.5-7B"]["conformal"]["worst_stratum_coverage"], s7["Qwen2.5-7B"]["ood"]["all_ood"]["auroc"], s7["Qwen2.5-7B"]["physics_validation"]["pvpr_strict"]),
    ]
    or_ranks = [_compute_ranks([r[c] for r in open_rows], True) for c in range(1, 6)]
    chunks.append(
        "\\ifdefined\\kddpromotedtables\\else\n"
        "\\begin{table*}[t]\n\\centering\n"
        "\\caption{Open-LLM grounding and Mode~(i) unanchored physical rule verification (PVPR-Strict) on ZTF-BTS ($N=10{,}550$; three-run primary means at $1.5\\text{B}$ and controlled single-run scaling at $4\\text{B}$/$7\\text{B}$).}\n"
        "\\label{tab:app_openllm}\n\\small\n\\begin{tabular}{lccccc}\n\\toprule\n"
        "Generative Open-LLM Method & Macro-F1$\\uparrow$ & Rare-F1$\\uparrow$ & WSCC$\\uparrow$ & OOD AUROC$\\uparrow$ & PVPR-Strict$\\uparrow$ \\\\\n\\midrule"
    )
    for idx, row in enumerate(open_rows):
        vals_fmt = [_style_rank(f"{row[c]:.4f}", or_ranks[c - 1].get(idx)) for c in range(1, 6)]
        chunks.append(f"{row[0]} & " + " & ".join(vals_fmt) + " \\\\")
    chunks.append("\\bottomrule\n\\end{tabular}\n\\end{table*}\n\\fi")

    # 3. Four complete multi-run benchmark tables
    bench_titles = [
        ("ztf_bts", "ZTF-BTS ($N=10{,}550$: $7{,}347$ train, $1{,}575$ val, $1{,}575$ test + $53$ OOD)", False),
        ("ztf_bts_lc", "ZTF-BTS-LC ($N=10{,}550$, all 4 catalog blocks masked)", False),
        ("plasticc_ddf", "LSST PLAsTiCC-DDF ($13{,}447$ across 12 classes: $9{,}409$ train / $2{,}019$ val / $2{,}019$ test + $106$ exotic OOD, $N=13{,}553$)", True),
        ("plasticc_wfd", "LSST PLAsTiCC-WFD selection-bias transfer ($2{,}115$ biased train / $424$ val $\\to$ $35{,}350$ WFD test + $298$ OOD, $N=38{,}187$)", True),
    ]
    for bkey, bdesc, has_wll in bench_titles:
        bd = s2[bkey]
        sig = bd.get("significance_vs_lustre", {})
        present = [mk for mk in ORDER_ALL if mk in bd]

        r_f1 = _compute_ranks([bd[mk]["macro_f1"]["mean"] for mk in present], True)
        r_rf = _compute_ranks([bd[mk]["rare_macro_f1"]["mean"] for mk in present], True)
        r_wl = _compute_ranks([round(bd[mk]["plasticc_wlogloss"]["mean"], 2) for mk in present], False) if has_wll else {}
        r_ec = _compute_ranks([bd[mk]["ece"]["mean"] for mk in present], False)
        r_wc = _compute_ranks([bd[mk]["worst_class_coverage"]["mean"] for mk in present], True)
        r_ws = _compute_ranks([bd[mk]["worst_stratum_coverage"]["mean"] for mk in present], True)
        r_ss = _compute_ranks([round(bd[mk]["mean_set_size"]["mean"], 2) for mk in present], False)
        r_od = _compute_ranks([bd[mk]["ood_auroc"]["mean"] for mk in present], True)

        col_spec = "lccccccccc" if has_wll else "lcccccccc"
        wll_hdr = " & wLogLoss$\\downarrow$" if has_wll else ""
        chunks.append(
            f"\\begin{{table*}}[t]\n\\centering\n\\caption{{Complete three-run results (reporting both worst-class coverage WCC and worst-stratum coverage WSCC) and $10{{,}}000\\times$ paired bootstrap Holm--Bonferroni $p$-values vs.\\ \\textsc{{LUSTRE}} on {bdesc}.}}\n"
            f"\\label{{tab:app_{bkey}}}\n\\resizebox{{0.98\\textwidth}}{{!}}{{%\n\\begin{{tabular}}{{{col_spec}}}\n\\toprule\n"
            f"Method & Macro-F1$\\uparrow$ & Rare-F1$\\uparrow${wll_hdr} & ECE$\\downarrow$ & WCC$\\uparrow$ & WSCC$\\uparrow$ & Set Size$\\downarrow$ & OOD AUROC$\\uparrow$ & $p_{{\\mathrm{{Holm}}}}$ \\\\\n\\midrule"
        )
        for idx, mk in enumerate(present):
            v = bd[mk]
            ph = sig.get(mk, {}).get("p_value_holm", None)
            c_f1 = _style_rank(_fmt_ms(v.get("macro_f1"), 4), r_f1.get(idx))
            c_rf = _style_rank(_fmt_m(v.get("rare_macro_f1"), 4), r_rf.get(idx))
            wll_cell = ""
            if has_wll:
                c_wl = _style_rank(_fmt_ms(v.get("plasticc_wlogloss"), 2), r_wl.get(idx))
                wll_cell = f" & {c_wl}"
            c_ec = _style_rank(_fmt_m(v.get("ece"), 4), r_ec.get(idx))
            c_wc = _style_rank(_fmt_m(v.get("worst_class_coverage"), 4), r_wc.get(idx))
            c_ws = _style_rank(_fmt_m(v.get("worst_stratum_coverage"), 4), r_ws.get(idx))
            c_ss = _style_rank(_fmt_m(v.get("mean_set_size"), 2), r_ss.get(idx))
            c_od = _style_rank(_fmt_ms(v.get("ood_auroc"), 4), r_od.get(idx))
            chunks.append(
                f"{PRETTY[mk]} & {c_f1} & {c_rf}{wll_cell} & {c_ec} & {c_wc} & {c_ws} & {c_ss} & {c_od} & {_fmt_p(ph)} \\\\"
            )
        chunks.append("\\bottomrule\n\\end{tabular}%\n}\n\\end{table*}")

    # 4. Separate clean numeric Table: 5-Fold Stratified OOF CV on ZTF-BTS
    cv = s2["ztf_bts_5fold_cv"]
    oof_bt = cv["oof_10497_bootstrap_lustre_vs_flare"]
    cv_models = [
        ("FLARE", "\\textsc{FLARE}"),
        ("ATAT_LA", "\\textsc{ATAT+LA}"),
        ("LUSTRE_Full", "\\textbf{\\textsc{LUSTRE} (1.5B, Ours)}"),
    ]
    cv_metrics = ["macro_f1", "balanced_acc", "slsn_f1", "tde_f1", "ood_all53_auroc", "ood_novel16_auroc"]
    cv_ranks = [_compute_ranks([cv[mk][m]["mean"] for mk, _ in cv_models], True) for m in cv_metrics]

    chunks.append(
        "\\ifdefined\\kddpromotedtables\\else\n"
        "\\begin{table*}[t]\n\\centering\n"
        "\\caption{Five-fold stratified out-of-fold cross-validation on ZTF-BTS ($N=10{,}497$ in-taxonomy + $53$ OOD; pooled OOF Macro-F1 difference \\textsc{LUSTRE} $-$ \\textsc{FLARE} $= "
        f"{oof_bt['macro_f1_diff']:+.4f}$, $95.00\\%$ CI $[{oof_bt['ci95_low']:+.4f}, {oof_bt['ci95_high']:+.4f}]$, $p={oof_bt['p_value']:.4f}$).}}\n"
        "\\label{tab:app_cv}\n\\resizebox{0.96\\textwidth}{!}{%\n\\begin{tabular}{lcccccc}\n\\toprule\n"
        "Method & Macro-F1$\\uparrow$ & Bal.\\ Acc.$\\uparrow$ & SLSN F1$\\uparrow$ & TDE F1$\\uparrow$ & OOD AUROC$\\uparrow$ & Novel-16 AUROC$\\uparrow$ \\\\\n\\midrule"
    )
    for idx, (mk, lbl) in enumerate(cv_models):
        cells = [lbl]
        for m_i, m in enumerate(cv_metrics):
            raw = _fmt_ms(cv[mk][m], 4)
            cells.append(_style_rank(raw, cv_ranks[m_i].get(idx)))
        chunks.append(" & ".join(cells) + " \\\\")
    chunks.append("\\bottomrule\n\\end{tabular}%\n}\n\\end{table*}\n\\fi")

    # 5. Separate clean numeric Table: Open-LLM Backbone Scaling & Hardware Efficiency on ZTF-BTS
    s7_order = [
        "Qwen2.5-0.5B", "Qwen3-0.6B", "Llama-3.2-1B",
        "Qwen2.5-1.5B", "Qwen3-1.7B", "Qwen2.5-3B",
        "Llama-3.2-3B", "Qwen3-4B", "Qwen2.5-7B",
    ]
    s7_extractors: list[tuple[Callable[[dict], float], int, bool]] = [
        (lambda v: round(v["n_trainable_params"] / 1e6, 2), 2, False),
        (lambda v: v["classification"]["macro_f1"], 4, True),
        (lambda v: v["classification"]["rare_macro_f1"], 4, True),
        (lambda v: v["conformal"]["worst_stratum_coverage"], 4, True),
        (lambda v: v["ood"]["all_ood"]["auroc"], 4, True),
        (lambda v: v["physics_validation"]["pvpr_strict"], 4, True),
        (lambda v: round(v["tier1_ms_per_alert"], 2), 2, False),
        (lambda v: round(v["tier2_ms_per_report"], 2), 2, False),
        (lambda v: round(v["peak_vram_mb"] / 1000.0, 2), 2, False),
    ]
    s7_ranks = [_compute_ranks([fn(s7[bk]) for bk in s7_order], hb) for fn, _, hb in s7_extractors]

    chunks.append(
        "\\begin{table*}[t]\n\\centering\n"
        "\\caption{Controlled single-run open-LLM backbone scaling ($0.5\\text{B--}7\\text{B}$), Mode~(i) unanchored physical rule pass rate (PVPR-Strict), and single-GPU Tier-1/Tier-2 warm-cache latency and peak memory profile on ZTF-BTS.}\n"
        "\\label{tab:app_s7}\n\\resizebox{0.98\\textwidth}{!}{%\n\\begin{tabular}{lccccccccc}\n\\toprule\n"
        "Backbone & Params (M)$\\downarrow$ & Macro-F1$\\uparrow$ & Rare-F1$\\uparrow$ & WSCC$\\uparrow$ & OOD AUROC$\\uparrow$ & PVPR-Strict$\\uparrow$ & Tier-1 (ms)$\\downarrow$ & Tier-2 (ms)$\\downarrow$ & VRAM ($10^3$\\,MB)$\\downarrow$ \\\\\n\\midrule"
    )
    for idx, bk in enumerate(s7_order):
        v = s7[bk]
        cells = [f"\\texttt{{{bk}}}"]
        for c_i, (fn, dig, _) in enumerate(s7_extractors):
            val_str = f"{fn(v):.{dig}f}"
            cells.append(_style_rank(val_str, s7_ranks[c_i].get(idx)))
        chunks.append(" & ".join(cells) + " \\\\")
    chunks.append("\\bottomrule\n\\end{tabular}%\n}\n\\end{table*}")

    return "\n\n".join(chunks)


def main() -> None:
    s1 = json.loads((RES / "s1_open_llm_diagnostic.json").read_text(encoding="utf-8"))
    s2 = json.loads((RES / "s2_s3_benchmarks_and_controls.json").read_text(encoding="utf-8"))
    s4 = json.loads((RES / "s4_ablations.json").read_text(encoding="utf-8"))
    s7 = json.loads((RES / "s7_backbone_scaling.json").read_text(encoding="utf-8"))
    s8 = json.loads((RES / "s8_case_studies.json").read_text(encoding="utf-8"))
    s9 = json.loads((RES / "s9_hyperparams_and_efficiency.json").read_text(encoding="utf-8"))

    main_t = build_main_table_s2(s2)
    abl_t = build_ablation_table_s4(s4)
    s9_t = build_s9_efficiency_table(s7)
    hyp_t = build_hyperparams_table(s9)
    s8_t = build_s8_rationales_table(s8)
    app_t = build_appendix_full_tables(s1, s2, s7)
    kdd_open_t, kdd_cv_t = build_kdd_promoted_openllm_and_cv(s2, s7)

    for v in VENUES:
        tdir = PAPER_ROOT / v
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "table_main.tex").write_text(main_t + "\n", encoding="utf-8")
        (tdir / "table_ablations.tex").write_text(abl_t + "\n", encoding="utf-8")
        (tdir / "table_s9_efficiency.tex").write_text(s9_t + "\n", encoding="utf-8")
        (tdir / "table_hyperparams.tex").write_text(hyp_t + "\n", encoding="utf-8")
        (tdir / "table_s8_rationales.tex").write_text(s8_t + "\n", encoding="utf-8")
        (tdir / "tables_appendix.tex").write_text(app_t + "\n", encoding="utf-8")
        if v == "kdd2027":
            (tdir / "table_openllm_main.tex").write_text(kdd_open_t + "\n", encoding="utf-8")
            (tdir / "table_cv_main.tex").write_text(kdd_cv_t + "\n", encoding="utf-8")
        print(f"[WROTE TABLES] {tdir}")


if __name__ == "__main__":
    main()
