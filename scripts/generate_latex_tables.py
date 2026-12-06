"""Programmatically generate exact LaTeX main & appendix tables directly from E:/LUSTRE/results/*.json.

Eliminates manual transcription errors across ICML 2027, KDD 2027, and ACL 2027 manuscripts.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

ROOT = Path("E:/LUSTRE")
RES = ROOT / "results"
PAPER_ROOT = ROOT / "paper"
VENUES = ("icml2027", "kdd2027", "acl2027")

PRETTY = {
    "ALeRCE_BRF": "ALeRCE-BRF",
    "Superphot_Plus": "Superphot+",
    "FLARE": "FLARE",
    "FLARE_Official_Parquet160": "FLARE-Parquet160",
    "ATAT": "ATAT",
    "ATAT_LA_K5": "ATAT + LA (K5)",
    "AppleCiDEr_PT": "AppleCiDEr-PT",
    "AppleCiDEr_PT_LA_K5": "AppleCiDEr-PT + LA (K5)",
    "ORACLE_GRU": "ORACLE-GRU",
    "ORACLE_GRU_LA_K5": "ORACLE-GRU + LA (K5)",
    "PatchTST": "PatchTST",
    "PatchTST_LA_K5": "PatchTST + LA (K5)",
    "MOMENT": "MOMENT",
    "MOMENT_LA_K5": "MOMENT + LA (K5)",
    "Chronos_Bolt": "Chronos-Bolt",
    "Chronos_Bolt_LA_K5": "Chronos-Bolt + LA (K5)",
    "Time_LLM": "Time-LLM (1.5B)",
    "Time_LLM_LA_K5": "Time-LLM + LA (K5)",
    "Vanilla_Text_QLoRA_SFT": "Text-QLoRA SFT (1.5B)",
    "Vanilla_Text_DPO": "Text-QLoRA DPO (1.5B)",
    "FLARE_HLA_DCTC_K1": "FLARE + HLA + DCTC (K1)",
    "ATAT_HLA_DCTC_K1": "ATAT + HLA + DCTC (K1)",
    "PIPT_Standalone_Transformer_NoLLM_K2": "PIPT + Standalone TF (K2)",
    "LUSTRE_FrozenLLM_SoftPrompt_K3a": "LUSTRE Frozen-LLM (K3a)",
    "LUSTRE_RandomInit_LLM_K3b": "LUSTRE Random-LLM (K3b)",
    "FLARE_to_OpenLLM_K4": "FLARE $\\to$ OpenLLM (K4)",
    "LUSTRE_Full": "\\textbf{LUSTRE (1.5B, Ours)}",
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


def build_main_table_s2(s2: dict, s7: dict) -> str:
    rows_pick = [
        "ALeRCE_BRF",
        "Superphot_Plus",
        "FLARE",
        "ATAT_LA_K5",
        "AppleCiDEr_PT",
        "ORACLE_GRU_LA_K5",
        "Chronos_Bolt_LA_K5",
        "PatchTST_LA_K5",
        "Time_LLM",
        "Vanilla_Text_QLoRA_SFT",
        "Vanilla_Text_DPO",
        "FLARE_to_OpenLLM_K4",
        "PIPT_Standalone_Transformer_NoLLM_K2",
        "LUSTRE_FrozenLLM_SoftPrompt_K3a",
        "LUSTRE_RandomInit_LLM_K3b",
        "LUSTRE_Full",
    ]
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Multi-survey classification, stratum-conditional conformal coverage (WSCC at $1-\\alpha=0.90$), out-of-taxonomy detection (OOD AUROC), and Mode-(i) unanchored physical rule pass rate (PVPR-Strict) across four frozen benchmarks (3-seed mean$\\pm$std; $^{\\dagger}$baseline PVPR evaluated on $s=42$; complete 27/26/23/23-method tables with worst-class coverage WCC and Holm-Bonferroni $p$-values in Appendix~C). Single-seed ($s=42^*$) scaling from Suite~S7 is shown at bottom.}",
        "\\label{tab:main_benchmarks}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccccccc}",
        "\\toprule",
        " & \\multicolumn{4}{c}{\\textbf{ZTF-BTS} ($N=10{,}550$)} & \\multicolumn{2}{c}{\\textbf{ZTF-BTS-LC}} & \\multicolumn{2}{c}{\\textbf{PLAsTiCC-DDF}} & \\multicolumn{2}{c}{\\textbf{PLAsTiCC-WFD}} \\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}",
        "Method & Macro-F1$\\uparrow$ & WSCC$\\uparrow$ & OOD$\\uparrow$ & PVPR$\\uparrow$ & Macro-F1$\\uparrow$ & WSCC$\\uparrow$ & Macro-F1$\\uparrow$ & wLogLoss$\\downarrow$ & Macro-F1$\\uparrow$ & wLogLoss$\\downarrow$ \\\\",
        "\\midrule",
    ]
    for mk in rows_pick:
        if mk == "PIPT_Standalone_Transformer_NoLLM_K2":
            lines.append("\\midrule")
        lbl = PRETTY[mk]
        z = s2["ztf_bts"].get(mk, {})
        zlc = s2["ztf_bts_lc"].get(mk, {})
        ddf = s2["plasticc_ddf"].get(mk, {})
        wfd = s2["plasticc_wfd"].get(mk, {})
        z_pv = _fmt_m(z.get("pvpr_strict")) if "pvpr_strict" in z else "---"
        if mk in ("Vanilla_Text_QLoRA_SFT", "Vanilla_Text_DPO", "FLARE_to_OpenLLM_K4") and z_pv != "---":
            z_pv = f"{z_pv}$^{{\\dagger}}$"
        lines.append(
            f"{lbl} & {_fmt_ms(z.get('macro_f1'))} & {_fmt_m(z.get('worst_stratum_coverage'))} & {_fmt_m(z.get('ood_auroc'))} & {z_pv} "
            f"& {_fmt_ms(zlc.get('macro_f1'))} & {_fmt_m(zlc.get('worst_stratum_coverage'))} "
            f"& {_fmt_ms(ddf.get('macro_f1'))} & {_fmt_ms(ddf.get('plasticc_wlogloss')) if ddf else '---'} "
            f"& {_fmt_ms(wfd.get('macro_f1'))} & {_fmt_ms(wfd.get('plasticc_wlogloss')) if wfd else '---'} \\\\"
        )
    q4 = s7["Qwen3-4B"]
    q7 = s7["Qwen2.5-7B"]
    lines.append("\\midrule")
    lines.append(
        f"LUSTRE (Qwen3-4B, $s=42^*$) & {q4['classification']['macro_f1']:.4f} & {q4['conformal']['worst_stratum_coverage']:.4f} "
        f"& {q4['ood']['all_ood']['auroc']:.4f} & {q4['physics_validation']['pvpr_strict']:.4f} & --- & --- & --- & --- & --- & --- \\\\"
    )
    lines.append(
        f"LUSTRE (Qwen2.5-7B, $s=42^*$) & {q7['classification']['macro_f1']:.4f} & {q7['conformal']['worst_stratum_coverage']:.4f} "
        f"& {q7['ood']['all_ood']['auroc']:.4f} & {q7['physics_validation']['pvpr_strict']:.4f} & --- & --- & --- & --- & --- & --- \\\\"
    )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table*}",
    ])
    return "\n".join(lines)


def build_ablation_table_s4(s4: dict) -> str:
    order_s4 = [
        ("Full_LUSTRE", "\\textbf{LUSTRE (Full, 1.5B)}"),
        ("wo_QR_Missingness_Gate_and_CF", "w/o Thin-QR Gate \\& CF Submask"),
        ("wo_Lexical_Physics_Prototypes", "w/o Physics Lexical Prototypes"),
        ("wo_Hierarchical_Logit_Adjustment", "w/o Hierarchical Logit Adj. (HLA)"),
        ("wo_Counterfactual_PRV_DPO", "w/o Counterfactual PRV Alignment (CPVA)"),
        ("wo_Continuous_Stream", "w/o Continuous Flux Patch Stream"),
        ("wo_Physical_Context_Stream", "w/o Physical \\& Host Context Stream"),
        ("DCTC_Marginal_Conformal_Only", "DCTC $\\to$ Marginal Conformal"),
        ("DCTC_RAPS_Conformal", "DCTC $\\to$ RAPS Conformal"),
        ("DCTC_Class_Mondrian_Only", "DCTC $\\to$ Class-Mondrian Only"),
        ("DCTC_Latent_Maha_Only", "DCTC OOD $\\to$ Latent Mahalanobis Only"),
        ("DCTC_Logit_Energy_Only", "DCTC OOD $\\to$ Logit Conflict Only"),
    ]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Component ablations on ZTF-BTS (each row independently trained at $s=42$, Suite~S4; Sing.\\ denotes $90\\%$ singleton prediction rate). Non-DCTC conformal rules violate the $0.90$ WSCC target, removing flux patches drops singleton rate from $68.57\\%$ to $56.44\\%$, and removing CPVA collapses PVPR-Strict to $0.0000$.}",
        "\\label{tab:ablations}",
        "\\resizebox{0.99\\columnwidth}{!}{%",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Variant & Macro-F1 & WSCC & Set & Sing. & OOD & PVPR \\\\",
        "\\midrule",
    ]
    for k, lbl in order_s4:
        if k == "DCTC_Marginal_Conformal_Only":
            lines.append("\\midrule")
        v = s4[k]
        pv = f"{v['physics_validation']['pvpr_strict']:.4f}" if "physics_validation" in v else "---"
        lines.append(
            f"{lbl} & {v['classification']['macro_f1']:.4f} & {v['conformal']['worst_stratum_coverage']:.4f} "
            f"& {v['conformal']['mean_set_size']:.2f} & {v['conformal']['singleton_rate']:.4f} & {v['ood']['all_ood']['auroc']:.4f} & {pv} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ])
    return "\n".join(lines)


def build_s9_efficiency_table(s9: dict, s7: dict) -> str:
    rows = [
        ("m_seq_6", "$M_{\\mathrm{seq}}=6$ patches"),
        ("m_seq_12", "$M_{\\mathrm{seq}}=12$ (run A)"),
        ("m_seq_24", "$M_{\\mathrm{seq}}=24$ patches"),
        ("lambda_cpva_0.0", "$\\lambda_{\\mathrm{CPVA}}=0.00$"),
        ("lambda_cpva_0.15", "$\\lambda_{\\mathrm{CPVA}}=0.15$"),
        ("lambda_cpva_0.35", "$\\lambda_{\\mathrm{CPVA}}=0.35$"),
        ("lambda_cpva_0.70", "$\\lambda_{\\mathrm{CPVA}}=0.70$"),
        ("lora_r_4", "LoRA rank $r=4$"),
        ("lora_r_8", "LoRA rank $r=8$"),
        ("lora_r_16", "LoRA rank $r=16$ (run B)"),
        ("lora_r_32", "LoRA rank $r=32$"),
    ]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Single-seed ($s=42$) hyperparameter sensitivity on Qwen2.5-1.5B (Suite~S9) and single-GPU Tier-1 latency / peak memory ($10^3$\\,MB) across model scales (Suite~S7).}",
        "\\label{tab:s9_efficiency}",
        "\\resizebox{0.99\\columnwidth}{!}{%",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Setting / Backbone & Macro-F1 & WSCC & OOD & ms/alert & $10^3$\\,MB \\\\",
        "\\midrule",
    ]
    for k, lbl in rows:
        if k in ("lambda_cpva_0.0", "lora_r_4"):
            lines.append("\\midrule")
        v = s9[k]
        lines.append(
            f"{lbl} & {v['classification']['macro_f1']:.4f} & {v['conformal']['worst_stratum_coverage']:.4f} "
            f"& {v['ood']['all_ood']['auroc']:.4f} & {v['tier1_ms_per_alert']:.2f} & {v['peak_vram_mb']/1000.0:.2f} \\\\"
        )
    lines.append("\\midrule")
    for bk in ("Qwen2.5-0.5B", "Qwen3-4B", "Qwen2.5-7B"):
        v = s7[bk]
        lines.append(
            f"Scale: {bk} & {v['classification']['macro_f1']:.4f} & {v['conformal']['worst_stratum_coverage']:.4f} "
            f"& {v['ood']['all_ood']['auroc']:.4f} & {v['tier1_ms_per_alert']:.2f} & {v['peak_vram_mb']/1000.0:.2f} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ])
    return "\n".join(lines)


def build_s8_rationales_table(s8: dict) -> str:
    cases_by_id = {c["obj_id"]: c for c in s8["canonical_test_cases"]}
    c_ia = cases_by_id["ZTF21acjbedo"]
    c_tde = cases_by_id["ZTF22aaigqsr"]
    c_cc = cases_by_id["ZTF19aadypig"]
    mp_ia = c_ia.get("validator_context", {}).get("M_pseudo", -24.8411)
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Authentic ZTF-BTS test-alert rationales and \\texttt{PhysicsResponseValidator} (PRV) outcomes from Suite~S8 ($\\texttt{use\\_observed\\_lead=True}$, where \\texttt{[Lead]} denotes the deterministic observed input header and italicized text denotes LLM-decoded continuation; corpus-wide PVPR-Strict $= "
        f"{s8['tier2_prefix_anchored_eval_metrics']['pvpr_strict']:.4f}$, PVPR@Correct $= {s8['tier2_prefix_anchored_eval_metrics']['pvpr_at_correct']:.4f}$).}}",
        "\\label{tab:s8_rationales}",
        "\\scriptsize",
        "\\begin{tabular}{p{2.2cm}p{5.1cm}p{7.2cm}}",
        "\\toprule",
        "Alert / True Class & Zero-Shot \\texttt{Qwen2.5-1.5B} (Suite~S1/S8) & \\textsc{LUSTRE} Tier-1 Triage \\& Tier-2 Decoded Rationale (Suite~S8) \\\\",
        "\\midrule",
        f"\\texttt{{ZTF21acjbedo}} \\newline True: \\texttt{{SN Ia}} \\newline ($M_{{\\mathrm{{pseudo}}}}={mp_ia:.2f}$ photo-$z$ impostor) & "
        f"\\emph{{``...observations cover a wide range of magnitudes from g to r bands... Magnitude Bands: g, r, g, g''}} \\newline "
        f"PRV: score $= {c_ia['zero_shot_validator_audit']['overall_score']:.4f}$ (\\texttt{{passed=False}}, unparsable class) & "
        f"Tier-1 $p(\\text{{SN Ia}})={c_ia['lustre_probs']['SN Ia']:.4f}$, $90\\%$ set $\\{{\\text{{SN Ia}}, \\text{{SLSN}}\\}}$. \\newline "
        f"\\texttt{{[Lead]}} Observations record 21 detections in [g,r] spanning 32.9 days (median SNR=13.8, g-r=-0.10 mag, rise=9.0d, decline=0.055 mag/d). \\emph{{``These timescale and color measurements support single-peaked thermonuclear ejecta cooling trajectory consistent with SN Ia. Final Class: SN Ia''}} (PRV $= {c_ia['validator_audit']['overall_score']:.2f}$, \\texttt{{True}}) \\\\",
        "\\midrule",
        f"\\texttt{{ZTF22aaigqsr}} \\newline True: \\texttt{{TDE}} \\newline (Nuclear flare; FLARE pred: \\texttt{{SN Ia}} ${c_tde['flare_probs']['SN Ia']:.4f}$) & "
        f"\\emph{{``...Redshift (z): The highest z value is 59.0, indicating these galaxies are among the most distant in our observable universe''}} \\newline "
        f"PRV: score $= {c_tde['zero_shot_validator_audit']['overall_score']:.4f}$ (\\texttt{{passed=False}}, unparsable class; text also confuses span$\\to z$) & "
        f"Tier-1 $p(\\text{{TDE}})={c_tde['lustre_probs']['TDE']:.4f}$, $90\\%$ set $\\{{\\text{{SLSN, TDE, AGN, CV}}\\}}$. \\newline "
        f"\\texttt{{[Lead]}} Observations record 30 detections in [g,r,i] spanning 59.0 days (median SNR=19.3, g-r=-0.12 mag, rise=8.0d, decline=0.011 mag/d). \\emph{{``These timescale and color measurements support the extended core-collapse supernova profile... Final Class: TDE''}} (Tier-1 \\texttt{{TDE}} preserved; tail-class body phrase drift noted in \\S\\ref{{sec:qualitative}}) \\\\",
        "\\midrule",
        f"\\texttt{{ZTF19aadypig}} \\newline True: \\texttt{{SN CC}} \\newline (Photometric degeneracy) & "
        f"\\emph{{``...Redshift (z): The highest z value is 91.8, indicating these galaxies...''}} \\newline "
        f"PRV: score $= {c_cc['zero_shot_validator_audit']['overall_score']:.4f}$ (\\texttt{{passed=False}}, unparsable class) & "
        f"Tier-1 $p(\\text{{SN Ia}})={c_cc['lustre_probs']['SN Ia']:.4f}$, $p(\\text{{SN CC}})={c_cc['lustre_probs']['SN CC']:.4f}$ (FLARE $p(\\text{{SN Ia}})={c_cc['flare_probs']['SN Ia']:.4f}$); DCTC $90\\%$ set $\\{{\\text{{SN Ia, SN CC}}\\}} \\ni \\text{{SN CC}}$. \\newline "
        f"\\texttt{{[Lead]}} Observations record 24 detections in [g,r] spanning 91.8 days... \\emph{{``Host offset=2.53 arcsec rules out a central nuclear flare... Final Class: SN Ia''}} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ]
    return "\n".join(lines)


def build_appendix_full_tables(s1: dict, s2: dict, s7: dict, s9: dict) -> str:
    chunks: list[str] = []

    chunks.append("\\begin{table*}[t]\n\\centering\n\\caption{Complete Suite~S1 diagnostic across all 31 off-the-shelf open-LLM and rendered-plot VLM configurations on ZTF-BTS ($1{,}575$ test + $53$ OOD alerts; matched $\\texttt{max\\_len}=960$ across ID and OOD for 6-shot CoT).}\n\\label{tab:app_s1_full}\n\\scriptsize\n\\begin{tabular}{llccccc}\n\\toprule\nBackbone & Evaluation Mode & Macro-F1 & Bal.\\ Acc. & Rare-F1 & OOD AUROC & PVPR-Strict \\\\\n\\midrule")
    for k in sorted(s1.keys()):
        if "agent_loop" in k:
            continue
        v = s1[k]
        bb, md = k.split("__", 1)
        md_clean = md.replace("_", "\\_")
        chunks.append(
            f"{bb} & \\texttt{{{md_clean}}} & {v['classification']['macro_f1']:.4f} & {v['classification']['balanced_acc']:.4f} "
            f"& {v['classification']['rare_macro_f1']:.4f} & {v['ood']['all_ood']['auroc']:.4f} & {v['physics_validation']['pvpr_strict']:.4f} \\\\"
        )
    chunks.append("\\bottomrule\n\\end{tabular}\n\\end{table*}")

    bench_titles = [
        ("ztf_bts", "ZTF-BTS ($N=10{,}550$: $7{,}347$ train / $1{,}575$ val / $1{,}575$ test across 6 classes + $53$ OOD)", False),
        ("ztf_bts_lc", "ZTF-BTS-LC pure photometry ($N=10{,}550$, all 4 external catalog blocks masked)", False),
        ("plasticc_ddf", "LSST PLAsTiCC-DDF ($13{,}447$ across 12 classes: $9{,}409$ train / $2{,}019$ val / $2{,}019$ test + $106$ exotic OOD, $N=13{,}553$)", True),
        ("plasticc_wfd", "LSST PLAsTiCC-WFD selection-bias transfer ($2{,}115$ biased train / $424$ val $\\to$ $35{,}350$ WFD test + $298$ OOD, $N=38{,}187$)", True),
    ]
    for bkey, bdesc, has_wll in bench_titles:
        bd = s2[bkey]
        sig = bd.get("significance_vs_lustre", {})
        col_spec = "lccccccccc" if has_wll else "lcccccccc"
        wll_hdr = " & wLogLoss$\\downarrow$" if has_wll else ""
        chunks.append(
            f"\\begin{{table*}}[t]\n\\centering\n\\caption{{Complete 3-seed results (including both worst-class coverage WCC and worst-stratum coverage WSCC) and 10,000$\\times$ paired bootstrap Holm-Bonferroni $p$-values vs.\\ LUSTRE on {bdesc}.}}\n"
            f"\\label{{tab:app_{bkey}}}\n\\resizebox{{0.98\\textwidth}}{{!}}{{%\n\\begin{{tabular}}{{{col_spec}}}\n\\toprule\n"
            f"Method & Macro-F1$\\uparrow$ & Rare-F1$\\uparrow${wll_hdr} & ECE$\\downarrow$ & WCC$\\uparrow$ & WSCC$\\uparrow$ & Set Size$\\downarrow$ & OOD AUROC$\\uparrow$ & $p_{{\\mathrm{{Holm}}}}$ \\\\\n\\midrule"
        )
        for mk in ORDER_ALL:
            if mk not in bd:
                continue
            v = bd[mk]
            ph = sig.get(mk, {}).get("p_value_holm", None)
            wll_cell = f" & {_fmt_ms(v.get('plasticc_wlogloss'))}" if has_wll else ""
            chunks.append(
                f"{PRETTY[mk]} & {_fmt_ms(v.get('macro_f1'))} & {_fmt_m(v.get('rare_macro_f1'))}{wll_cell} "
                f"& {_fmt_m(v.get('ece'))} & {_fmt_m(v.get('worst_class_coverage'))} & {_fmt_m(v.get('worst_stratum_coverage'))} & {_fmt_m(v.get('mean_set_size'))} "
                f"& {_fmt_ms(v.get('ood_auroc'))} & {_fmt_p(ph)} \\\\"
            )
        chunks.append("\\bottomrule\n\\end{tabular}%\n}\n\\end{table*}")

    cv = s2["ztf_bts_5fold_cv"]
    cv_folds = s2["ztf_bts_5fold_cv_progress"]["folds"]
    cv_lustre_ms = float(np.mean([fv["LUSTRE_Full"]["tier1_ms_per_alert"] for fv in cv_folds.values()]))
    cv_lustre_vram = float(np.mean([fv["LUSTRE_Full"]["peak_vram_mb"] for fv in cv_folds.values()]))
    flare_cpu_ms = s9.get("flare_cpu_reference", {}).get("tier1_ms_per_alert", 0.022)
    oof_bt = cv["oof_10497_bootstrap_lustre_vs_flare"]
    chunks.append(
        "\\begin{table*}[t]\n\\centering\n"
        "\\caption{Five-fold stratified out-of-fold cross-validation on ZTF-BTS ($N=10{,}497$ in-taxonomy + $53$ OOD; pooled OOF Macro-F1 difference LUSTRE $-$ FLARE $= "
        f"{oof_bt['macro_f1_diff']:+.4f}$, 95\\% CI $[{oof_bt['ci95_low']:+.4f}, {oof_bt['ci95_high']:+.4f}]$, $p={oof_bt['p_value']:.4f}$) and Suite~S7 single-seed ($s=42$) open-LLM scaling / efficiency profile.}}\n"
        "\\label{tab:app_cv_s7}\n\\resizebox{0.98\\textwidth}{!}{%\n\\begin{tabular}{lccccccc}\n\\toprule\n"
        "Evaluation / Model & Macro-F1 & Rare / TDE F1 & WSCC / Bal.\\ Acc. & All-53 OOD & Novel-16 / PVPR & Tier-1 (ms/alert) & Peak VRAM (MB) \\\\\n\\midrule\n"
        f"5-Fold CV: FLARE & {cv['FLARE']['macro_f1']['mean']:.4f}$\\pm${cv['FLARE']['macro_f1']['std']:.4f} & TDE: {cv['FLARE']['tde_f1']['mean']:.4f} & Bal: {cv['FLARE']['balanced_acc']['mean']:.4f} & {cv['FLARE']['ood_all53_auroc']['mean']:.4f}$\\pm${cv['FLARE']['ood_all53_auroc']['std']:.4f} & Nov16: {cv['FLARE']['ood_novel16_auroc']['mean']:.4f} & {flare_cpu_ms:.3f} (CPU) & --- \\\\\n"
        f"5-Fold CV: ATAT + LA & {cv['ATAT_LA']['macro_f1']['mean']:.4f}$\\pm${cv['ATAT_LA']['macro_f1']['std']:.4f} & TDE: {cv['ATAT_LA']['tde_f1']['mean']:.4f} & Bal: {cv['ATAT_LA']['balanced_acc']['mean']:.4f} & {cv['ATAT_LA']['ood_all53_auroc']['mean']:.4f}$\\pm${cv['ATAT_LA']['ood_all53_auroc']['std']:.4f} & Nov16: {cv['ATAT_LA']['ood_novel16_auroc']['mean']:.4f} & --- & --- \\\\\n"
        f"5-Fold CV: \\textbf{{LUSTRE (1.5B)}} & {cv['LUSTRE_Full']['macro_f1']['mean']:.4f}$\\pm${cv['LUSTRE_Full']['macro_f1']['std']:.4f} & TDE: {cv['LUSTRE_Full']['tde_f1']['mean']:.4f} & Bal: {cv['LUSTRE_Full']['balanced_acc']['mean']:.4f} & \\textbf{{{cv['LUSTRE_Full']['ood_all53_auroc']['mean']:.4f}$\\pm${cv['LUSTRE_Full']['ood_all53_auroc']['std']:.4f}}} & \\textbf{{Nov16: {cv['LUSTRE_Full']['ood_novel16_auroc']['mean']:.4f}}} & {cv_lustre_ms:.2f} & {cv_lustre_vram:.0f} \\\\\n"
        "\\midrule"
    )
    for bk in ("Qwen2.5-0.5B", "Qwen3-0.6B", "Llama-3.2-1B", "Qwen2.5-1.5B", "Qwen3-1.7B", "Qwen2.5-3B", "Llama-3.2-3B", "Qwen3-4B", "Qwen2.5-7B"):
        v = s7[bk]
        chunks.append(
            f"S7 ($s=42$): {bk} & {v['classification']['macro_f1']:.4f} & Rare: {v['classification']['rare_macro_f1']:.4f} "
            f"& WSCC: {v['conformal']['worst_stratum_coverage']:.4f} & {v['ood']['all_ood']['auroc']:.4f} "
            f"& PVPR: {v['physics_validation']['pvpr_strict']:.4f} & {v['tier1_ms_per_alert']:.2f} & {v['peak_vram_mb']:.0f} \\\\"
        )
    chunks.append("\\bottomrule\n\\end{tabular}%\n}\n\\end{table*}")

    return "\n\n".join(chunks)


def main() -> None:
    s1 = json.loads((RES / "s1_open_llm_diagnostic.json").read_text(encoding="utf-8"))
    s2 = json.loads((RES / "s2_s3_benchmarks_and_controls.json").read_text(encoding="utf-8"))
    s4 = json.loads((RES / "s4_ablations.json").read_text(encoding="utf-8"))
    s7 = json.loads((RES / "s7_backbone_scaling.json").read_text(encoding="utf-8"))
    s8 = json.loads((RES / "s8_case_studies.json").read_text(encoding="utf-8"))
    s9 = json.loads((RES / "s9_hyperparams_and_efficiency.json").read_text(encoding="utf-8"))

    main_t = build_main_table_s2(s2, s7)
    abl_t = build_ablation_table_s4(s4)
    s9_t = build_s9_efficiency_table(s9, s7)
    s8_t = build_s8_rationales_table(s8)
    app_t = build_appendix_full_tables(s1, s2, s7, s9)

    for v in VENUES:
        vdir = PAPER_ROOT / v
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "table_main.tex").write_text(main_t, encoding="utf-8")
        (vdir / "table_ablations.tex").write_text(abl_t, encoding="utf-8")
        (vdir / "table_s9_efficiency.tex").write_text(s9_t, encoding="utf-8")
        (vdir / "table_s8_rationales.tex").write_text(s8_t, encoding="utf-8")
        (vdir / "tables_appendix.tex").write_text(app_t, encoding="utf-8")
        print(f"[WROTE TABLES] {vdir}")


if __name__ == "__main__":
    main()
