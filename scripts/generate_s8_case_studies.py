"""Standalone runner to train LUSTRE (Qwen2.5-1.5B, seed=42) and decode authentic Tier-2 ZTF-BTS case studies (Suite S8)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import numpy as np

from lustre.baselines import FLAREBaseline
from lustre.llm_baselines import evaluate_open_llm_diagnostic
from lustre.trainer import train_and_evaluate_lustre
from lustre.validator import PhysicsResponseValidator


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate authentic LLM-decoded ZTF-BTS S8 case studies.")
    parser.add_argument("--cache-pkl", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--raw-preds-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--grad-accum", type=int, default=3)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    with args.cache_pkl.open("rb") as f:
        b = pickle.load(f)

    tr_idx = np.flatnonzero(b.splits == "train")
    va_idx = np.flatnonzero(b.splits == "val")
    te_idx = np.flatnonzero(b.splits == "test")
    ood_idx = np.flatnonzero(b.splits == "ood")

    old_s8 = json.loads(args.out_json.read_text(encoding="utf-8")) if args.out_json.exists() else {}
    old_zs_map = {
        c["obj_id"]: (c.get("zero_shot_qwen_rationale", ""), c.get("zero_shot_validator_audit", {}))
        for c in old_s8.get("canonical_test_cases", [])
    }

    res_lu = train_and_evaluate_lustre(
        b, tr_idx, va_idx, te_idx, ood_idx,
        model_path=str(args.model_dir / "Qwen2.5-1.5B-Instruct"),
        epochs=8, batch_size=args.batch_size, grad_accum=args.grad_accum,
        generate_eval_rationales=True, use_observed_lead=True,
        max_rationale_eval=None, seed=42, device=args.device,
    )
    res_fl = FLAREBaseline(use_context=True, seed=42, n_jobs=12).fit_predict(b, tr_idx, va_idx, te_idx, ood_idx)
    p_sft = np.load(args.raw_preds_dir / "Vanilla_Text_QLoRA_SFT_mean_probs.npy")

    prv = PhysicsResponseValidator()
    pl_all = res_lu["probs_eval"]
    pf_all = res_fl["probs_eval"]
    psets_all = res_lu["pred_sets_eval"]
    rats_lu = res_lu["rationales_eval"]

    audits_lu = [
        prv.validate(rats_lu[pos], b.lc_summaries[int(g)], b.lc_summaries[int(g)].get("validator_context", {}), valid_classes=b.classes)
        for pos, g in enumerate(te_idx)
    ]
    tier2_pvpr_strict = round(float(np.mean([a.passed for a in audits_lu])), 4)
    tier2_pvpr_correct = round(
        float(np.mean([a.passed and a.predicted_class == b.classes[int(b.y[int(te_idx[pos])])] for pos, a in enumerate(audits_lu)])),
        4,
    )

    te_pos_by_obj = {str(b.obj_ids[int(g)]): pos for pos, g in enumerate(te_idx)}

    def _pick_pos(pref_obj: str, fn) -> int:
        if pref_obj in te_pos_by_obj and fn(te_pos_by_obj[pref_obj], int(te_idx[te_pos_by_obj[pref_obj]])):
            return te_pos_by_obj[pref_obj]
        cands = [pos for pos in range(len(te_idx)) if fn(pos, int(te_idx[pos]))]
        if not cands:
            raise RuntimeError(f"No matching test object found for {pref_obj}!")
        return cands[0]

    sel_specs = [
        ("SLSN_success", "ZTF20acphdcg", lambda pos, g: b.classes[b.y[g]] == "SLSN" and np.argmax(pl_all[pos]) == b.y[g] and audits_lu[pos].passed and np.argmax(p_sft[pos]) != b.y[g]),
        ("TDE_nuclear_success", "ZTF22aaigqsr", lambda pos, g: b.classes[b.y[g]] == "TDE" and np.argmax(pl_all[pos]) == b.y[g] and np.argmax(pf_all[pos]) != b.y[g] and audits_lu[pos].passed),
        ("SN_Ia_Mpseudo_impostor", "ZTF21acjbedo", lambda pos, g: b.classes[b.y[g]] == "SN Ia" and float(b.lc_summaries[g].get("validator_context", {}).get("M_pseudo", 0.0) or 0.0) < -21.5 and np.argmax(pl_all[pos]) == b.y[g] and audits_lu[pos].passed),
        ("Photometric_degeneracy_hard_case", "ZTF19aadypig", lambda pos, g: b.classes[b.y[g]] == "SN CC" and np.argmax(pl_all[pos]) != b.y[g] and bool(psets_all[pos, b.y[g]])),
    ]

    chosen_positions = [(tag, _pick_pos(pobj, fn)) for tag, pobj, fn in sel_specs]
    missing_zs_idx = [int(te_idx[pos]) for _, pos in chosen_positions if str(b.obj_ids[int(te_idx[pos])]) not in old_zs_map]
    if missing_zs_idx:
        zs_sub = evaluate_open_llm_diagnostic(
            b, np.asarray(missing_zs_idx, dtype=np.int64), str(args.model_dir / "Qwen2.5-1.5B-Instruct"),
            mode="zero_shot_raw", max_gen_rationales=None, device=args.device,
        )
        for k_i, g_i in enumerate(missing_zs_idx):
            ctx_d = b.lc_summaries[g_i].get("validator_context", {})
            za = prv.validate(zs_sub["rationales_eval"][k_i], b.lc_summaries[g_i], ctx_d, valid_classes=b.classes).to_dict()
            old_zs_map[str(b.obj_ids[g_i])] = (zs_sub["rationales_eval"][k_i], za)

    cases = []
    for tag, pos in chosen_positions:
        g = int(te_idx[pos])
        oid = str(b.obj_ids[g])
        zs_txt, _ = old_zs_map[oid]
        ctx_d = b.lc_summaries[g].get("validator_context", {})
        zs_aud = prv.validate(zs_txt, b.lc_summaries[g], ctx_d, valid_classes=b.classes).to_dict()
        cset_names = [b.classes[c] for c in range(len(b.classes)) if bool(psets_all[pos, c])]
        cases.append({
            "case_id": tag,
            "obj_id": oid,
            "split": "test",
            "true_class": b.classes[int(b.y[g])],
            "lustre_pred": b.classes[int(np.argmax(pl_all[pos]))],
            "lustre_conformal_set_90": cset_names,
            "lustre_probs": {b.classes[c]: round(float(pl_all[pos, c]), 4) for c in range(len(b.classes))},
            "flare_pred": b.classes[int(np.argmax(pf_all[pos]))],
            "flare_probs": {b.classes[c]: round(float(pf_all[pos, c]), 4) for c in range(len(b.classes))},
            "vanilla_qlora_pred": b.classes[int(np.argmax(p_sft[pos]))],
            "zero_shot_qwen_rationale": zs_txt,
            "zero_shot_validator_audit": zs_aud,
            "lustre_decoded_rationale": rats_lu[pos],
            "decoding_mode": "tier2_prefix_anchored_max96",
            "validator_audit": audits_lu[pos].to_dict(),
            "lc_summary": {
                k: (round(float(v), 4) if isinstance(v, (int, float)) and np.isfinite(v) else v)
                for k, v in b.lc_summaries[g].items() if k != "validator_context"
            },
        })

    all_lu_ood = np.concatenate([res_lu["ood_score_id"], res_lu["ood_score_ood"]])
    all_fl_ood = np.concatenate([res_fl["ood_score_id"], res_fl["ood_score_ood"]])
    raw_sub = getattr(b, "ood_subtypes", b.ood_roles)
    ood_summary = []
    for opos, g in enumerate(ood_idx):
        g = int(g)
        lu_sc = float(res_lu["ood_score_ood"][opos])
        fl_sc = float(res_fl["ood_score_ood"][opos])
        ood_summary.append({
            "obj_id": str(b.obj_ids[g]),
            "raw_bts_type": str(raw_sub[g]),
            "ood_tier": str(b.ood_roles[g]),
            "lustre_ood_percentile": round(100.0 * float(np.mean(all_lu_ood <= lu_sc)), 2),
            "flare_ood_percentile": round(100.0 * float(np.mean(all_fl_ood <= fl_sc)), 2),
            "span_days": round(float(b.lc_summaries[g].get("span_days", 0.0) or 0.0), 2),
            "n_det": int(b.lc_summaries[g].get("n_det", 0) or 0),
            "g_minus_r": (
                round(float(b.lc_summaries[g].get("g_minus_r", 0.0) or 0.0), 3)
                if b.lc_summaries[g].get("g_minus_r") is not None and np.isfinite(b.lc_summaries[g].get("g_minus_r"))
                else None
            ),
        })

    role_counts: dict[str, int] = {}
    for item in ood_summary:
        role_counts[item["ood_tier"]] = role_counts.get(item["ood_tier"], 0) + 1

    out_s8_dict = {
        "tier2_prefix_anchored_eval_metrics": {
            "pvpr_strict": tier2_pvpr_strict,
            "pvpr_at_correct": tier2_pvpr_correct,
            "tier2_ms_per_report": res_lu.get("tier2_ms_per_report"),
        },
        "canonical_test_cases": cases,
        "ood_53_manifest_breakdown": role_counts,
        "notable_ood_events": [x for x in ood_summary if x["ood_tier"] == "novel"],
        "at2018cow_fbot_highlight": next((x for x in ood_summary if x["obj_id"] == "ZTF18abcfcoo" or x["raw_bts_type"] == "FBOT"), None),
        "photometric_blind_spot_taxonomy": {
            "spectroscopic_line_defined_peculiars": "Peculiar subtypes defined primarily by narrow/intermediate spectral emission or Ca II lines (SN Ibn/Icn, Ca-rich gap transients, ILRTs, LBV outbursts) overlap broad-band g/r light-curve morphology with normal SN CC or AGN, yielding lower anomaly separation than extreme FBOTs such as AT2018cow (ZTF18abcfcoo).",
            "high_z_photoz_mpseudo_scatter": "Noisy host photo-z estimates (sigma_z > 0.3) occasionally push normal SN Ia below M_pseudo < -21 mag; LUSTRE mitigates over-penalization via uncertainty-gated thin-QR projections and relaxed photo-z tolerance in Axis 3.",
        },
    }
    args.out_json.write_text(json.dumps(out_s8_dict, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
