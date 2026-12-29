"""Unified CLI runner for all LUSTRE experimental suites (S0--S9)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import sys
import time
from typing import Any

_ITEMS_DONE_THIS_PROC = 0
_MAX_ITEMS_THIS_PROC = 0


def _step_budget_check() -> None:
    global _ITEMS_DONE_THIS_PROC
    _ITEMS_DONE_THIS_PROC += 1
    if _MAX_ITEMS_THIS_PROC > 0 and _ITEMS_DONE_THIS_PROC >= _MAX_ITEMS_THIS_PROC:
        print(f"[STEP_BUDGET] Completed {_ITEMS_DONE_THIS_PROC} item(s); yielding subprocess (exit 42) for co-tenant GPU safety.", flush=True)
        sys.exit(42)

import numpy as np
import torch

from lustre.baselines import (
    ALeRCEBRFBaseline,
    FLAREBaseline,
    SuperphotPlusBaseline,
    train_neural_baseline,
)
from lustre.calibration import LatentLogitDisguiseDetector, StandardizedMaxMondrianCalibrator
from lustre.data import (
    TransientDatasetBundle,
    apply_adversarial_missingness_inversion,
    apply_survey_block_missingness,
    load_plasticc_bundle,
    load_ztf_bts_bundle,
)
from lustre.llm_baselines import (
    evaluate_open_llm_diagnostic,
    evaluate_plot_vlm_baseline,
    run_chronos_bolt_baseline,
    run_timellm_baseline,
    train_text_qlora_baseline,
)
from lustre.metrics import (
    evaluate_classification,
    evaluate_conformal_sets,
    evaluate_ood_detection,
    holm_bonferroni_adjust,
    paired_bootstrap_pvalue,
)
from lustre.taxonomy import PLASTICC_CLASS_WEIGHTS
from lustre.trainer import train_and_evaluate_lustre
from lustre.validator import evaluate_rationales_batch


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def _load_or_build_bundle(
    cache_dir: Path,
    bench_name: str,
    ztf_dir: Path,
    plasticc_dir: Path,
    horizon_days: float = 100.0,
) -> TransientDatasetBundle:
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = f"{bench_name}_h{int(horizon_days)}.pkl"
    cpath = cache_dir / key
    if cpath.exists():
        with cpath.open("rb") as f:
            return pickle.load(f)
    if bench_name == "ztf_bts":
        b = load_ztf_bts_bundle(ztf_dir, horizon_days=horizon_days, include_full_parquet_at_100d=False)
    elif bench_name == "ztf_bts_lc":
        b_full = load_ztf_bts_bundle(ztf_dir, horizon_days=horizon_days, include_full_parquet_at_100d=False)
        b = apply_survey_block_missingness(b_full, n_dropped_blocks=4, seed=42)
    elif bench_name == "plasticc_ddf":
        b = load_plasticc_bundle(plasticc_dir, mode="ddf", horizon_days=horizon_days)
    elif bench_name == "plasticc_wfd":
        b = load_plasticc_bundle(plasticc_dir, mode="wfd_transfer", horizon_days=horizon_days)
    else:
        raise ValueError(f"Unknown benchmark: {bench_name}")
    with cpath.open("wb") as f:
        pickle.dump(b, f, protocol=pickle.HIGHEST_PROTOCOL)
    return b


def summarize_model_output(
    res: dict[str, Any],
    bundle: TransientDatasetBundle,
    val_idx: np.ndarray,
    eval_idx: np.ndarray,
    ood_idx: np.ndarray | None = None,
    conformal_mode: str = "max_mondrian",
    apply_posthoc_dctc_ood: bool = False,
    train_idx: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute all 11 locked metrics (classification, WCC, WSCC, stratified OOD, PVPR-Strict/Correct)."""
    is_plasticc = len(bundle.classes) == 12
    cls_metrics = evaluate_classification(
        res["probs_eval"],
        bundle.y[eval_idx],
        bundle.classes,
        plasticc_weights=PLASTICC_CLASS_WEIGHTS if is_plasticc else None,
    )

    strata = bundle.missingness_strata()
    if "pred_sets_eval" in res:
        pred_sets = res["pred_sets_eval"]
    elif "probs_val" in res:
        cal = StandardizedMaxMondrianCalibrator(alpha=0.10, mode=conformal_mode).fit(
            cal_probs=res["probs_val"],
            cal_y=bundle.y[val_idx],
            cal_strata=strata[val_idx],
            oof_train_probs=res.get("probs_train"),
            oof_train_y=bundle.y[train_idx] if train_idx is not None else None,
            oof_train_strata=strata[train_idx] if train_idx is not None else None,
        )
        pred_sets = cal.predict_sets(res["probs_eval"], strata[eval_idx])
    else:
        pred_sets = res["probs_eval"] >= 0.10
        empty = ~np.any(pred_sets, axis=1)
        pred_sets[empty, np.argmax(res["probs_eval"][empty], axis=1)] = True

    conf_metrics = evaluate_conformal_sets(pred_sets, bundle.y[eval_idx], bundle.classes, strata=strata[eval_idx])

    ood_metrics: dict[str, Any] = {}
    if ood_idx is not None and len(ood_idx) > 0:
        id_s = res.get("ood_score_id")
        ood_s = res.get("ood_score_ood")
        if apply_posthoc_dctc_ood and "h_train" in res and "h_eval" in res and "h_ood" in res and train_idx is not None:
            # Post-hoc DCTC OOD detector for Killer Control K1 using unnormalized coarse logsumexp logits!
            c2g = np.asarray(bundle.class_to_coarse, dtype=np.int64)
            n_g = len(bundle.coarse_classes)

            def _coarse_from_logits_or_probs(lg_or_p: np.ndarray, pm: np.ndarray, has_raw_logits: bool) -> tuple[np.ndarray, np.ndarray]:
                eg = np.zeros((len(pm), n_g), dtype=np.float64)
                pg = np.zeros((len(pm), n_g), dtype=np.float64)
                for g in range(n_g):
                    mg = c2g == g
                    pg[:, g] = pm[:, mg].sum(axis=1)
                    if has_raw_logits:
                        sub = lg_or_p[:, mg]
                        mx = np.max(sub, axis=1, keepdims=True)
                        eg[:, g] = mx[:, 0] + np.log(np.sum(np.exp(sub - mx), axis=1))
                    else:
                        eg[:, g] = np.log(np.clip(pg[:, g], 1e-7, 1.0))
                pg = np.clip(pg, 1e-7, 1.0)
                pg /= pg.sum(axis=1, keepdims=True)
                return eg, pg

            has_lg = "logits_train" in res and "logits_eval" in res and "logits_ood" in res
            eg_tr, pg_tr = _coarse_from_logits_or_probs(res.get("logits_train", res["probs_train"]), res["probs_train"], has_lg)
            eg_ev, pg_ev = _coarse_from_logits_or_probs(res.get("logits_eval", res["probs_eval"]), res["probs_eval"], has_lg)
            eg_oo, pg_oo = _coarse_from_logits_or_probs(res.get("logits_ood", res["probs_ood"]), res["probs_ood"], has_lg)
            det = LatentLogitDisguiseDetector().fit(
                res["h_train"], bundle.y[train_idx], eg_tr, pg_tr, n_classes=len(bundle.classes)
            )
            id_s = det.score(res["h_eval"], eg_ev, pg_ev)
            ood_s = det.score(res["h_ood"], eg_oo, pg_oo)

        if id_s is not None and ood_s is not None:
            ood_metrics["all_ood"] = evaluate_ood_detection(id_s, ood_s)
            roles = bundle.ood_roles[ood_idx]
            for r_tag in np.unique(roles):
                if not r_tag:
                    continue
                m_r = roles == r_tag
                if int(np.sum(m_r)) >= 3:
                    ood_metrics[f"tier_{r_tag}"] = evaluate_ood_detection(id_s, ood_s[m_r])

    prv_metrics: dict[str, Any] = {}
    if "rationales_eval" in res and len(res["rationales_eval"]) > 0:
        r_idx = res["rationale_eval_idx"]
        n_r = len(res["rationales_eval"])
        p_full = res["probs_eval"][:n_r]
        p_mask = res["probs_eval_masked"][:n_r] if "probs_eval_masked" in res else None
        prv_metrics = evaluate_rationales_batch(
            res["rationales_eval"],
            [bundle.lc_summaries[int(i)] for i in r_idx],
            bundle.y[r_idx],
            bundle.classes,
            probs_full=p_full,
            probs_masked=p_mask,
        )

    summary: dict[str, Any] = {
        "classification": cls_metrics,
        "conformal": conf_metrics,
        "ood": ood_metrics,
    }
    if prv_metrics:
        summary["physics_validation"] = prv_metrics
    for k_meta in ("tier1_ms_per_alert", "tier2_ms_per_report", "peak_vram_mb", "n_trainable_params"):
        if k_meta in res:
            summary[k_meta] = res[k_meta]
    return summary


def run_s0_manifests(args: argparse.Namespace) -> None:
    out_dir = Path(args.results_dir) / "manifests"
    cache_dir = Path(args.cache_dir)
    manifest_summary: dict[str, Any] = {}
    for bname in ("ztf_bts", "ztf_bts_lc", "plasticc_ddf", "plasticc_wfd"):
        t0 = time.perf_counter()
        b = _load_or_build_bundle(cache_dir, bname, Path(args.ztf_dir), Path(args.plasticc_dir), horizon_days=100.0)
        manifest_summary[bname] = {
            "sha256": b.manifest_sha256(),
            "n_total": int(len(b.obj_ids)),
            "n_classes": len(b.classes),
            "classes": list(b.classes),
            "splits": {sp: int(np.sum(b.splits == sp)) for sp in ("train", "val", "test", "ood")},
            "seq_shape": list(b.seq_x.shape),
            "lc_feat_dim": int(b.lc_features.shape[1]),
            "ctx_feat_dim": int(b.ctx_features.shape[1]),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        print(f"[S0] Frozen {bname}: {manifest_summary[bname]}", flush=True)
    _save_json(out_dir / "frozen_benchmarks_manifest.json", manifest_summary)


def run_s1_diagnostic(args: argparse.Namespace) -> None:
    """Suite S1: Open-LLM 'Ask What They Think' Diagnostic Audit on full 1,575 ZTF test + 53 OOD."""
    out_path = Path(args.results_dir) / args.s1_out_name
    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    b = _load_or_build_bundle(Path(args.cache_dir), "ztf_bts", Path(args.ztf_dir), Path(args.plasticc_dir), 100.0)
    tr_idx = np.flatnonzero(b.splits == "train")
    va_idx = np.flatnonzero(b.splits == "val")
    te_idx = np.flatnonzero(b.splits == "test")
    ood_idx = np.flatnonzero(b.splits == "ood")

    flare_cache_p = Path(args.cache_dir) / "s1_flare_probs.npz"
    if flare_cache_p.exists():
        _fc = np.load(flare_cache_p)
        flare_res = {"probs_eval": _fc["probs_eval"], "probs_ood": _fc["probs_ood"]}
    else:
        flare_res = FLAREBaseline(use_context=True, seed=42, n_jobs=args.cpu_workers).fit_predict(b, tr_idx, va_idx, te_idx, ood_idx)
        np.savez(flare_cache_p, probs_eval=flare_res["probs_eval"], probs_ood=flare_res["probs_ood"])
    mdir = Path(args.models_dir)

    text_models = [
        ("Qwen2.5-0.5B", mdir / "Qwen2.5-0.5B-Instruct"),
        ("Qwen2.5-1.5B", mdir / "Qwen2.5-1.5B-Instruct"),
        ("Qwen2.5-3B", mdir / "Qwen2.5-3B-Instruct"),
        ("Qwen2.5-7B", mdir / "Qwen2.5-7B-Instruct"),
        ("Qwen3-0.6B", mdir / "Qwen3-0.6B"),
        ("Qwen3-1.7B", mdir / "Qwen3-1.7B"),
        ("Qwen3-4B", mdir / "Qwen3-4B"),
        ("Llama-3.2-1B", mdir / "Llama-3.2-1B-Instruct"),
        ("Llama-3.2-3B", mdir / "Llama-3.2-3B-Instruct"),
    ]

    from lustre.trainer import _normalize_cuda_target, load_open_llm_backbone

    vlm_models = [
        ("Qwen3-VL-2B", mdir / "Qwen3-VL-2B-Instruct"),
        ("Qwen3-VL-4B", mdir / "Qwen3-VL-4B-Instruct"),
        ("Qwen2.5-VL-7B", mdir / "Qwen2.5-VL-7B-Instruct"),
        ("Qwen3-VL-8B", mdir / "Qwen3-VL-8B-Instruct"),
    ]
    if getattr(args, "s1_reverse", False):
        text_models = list(reversed(text_models))
        vlm_models = list(reversed(vlm_models))

    def _run_vlm_block() -> None:
        if not args.include_vlm:
            return
        png_cache = str(Path(args.cache_dir) / "vlm_rendered_plots_ztf_bts.pkl")
        for v_label, v_dir in vlm_models:
            key = f"{v_label}__rendered_plot"
            if key in existing or not (v_dir / "config.json").exists():
                continue
            print(f"[S1 RUN VLM] {key} on ALL {len(te_idx)} test + {len(ood_idx)} OOD...", flush=True)
            vres = evaluate_plot_vlm_baseline(b, te_idx, str(v_dir), ood_idx=ood_idx, device=args.device, png_cache_path=png_cache)
            existing[key] = summarize_model_output(vres, b, va_idx, te_idx, ood_idx, conformal_mode="marginal")
            _save_json(out_path, existing)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _step_budget_check()

    if getattr(args, "s1_reverse", False):
        _run_vlm_block()

    for m_label, m_path in text_models:
        if not (m_path / "config.json").exists():
            continue
        modes = ["zero_shot_raw", "zero_shot_summary", "few_shot_cot"]
        pending_modes = [mode for mode in modes if f"{m_label}__{mode}" not in existing]
        if not pending_modes:
            for mode in modes:
                print(f"[S1 SKIP] {m_label}__{mode}", flush=True)
            continue
        dev_str = _normalize_cuda_target(args.device)
        llm_loaded = load_open_llm_backbone(str(m_path), backbone_mode="frozen_llm", lora_r=0, use_4bit=True, device=dev_str, inference_only=True)
        for mode in pending_modes:
            key = f"{m_label}__{mode}"
            print(f"[S1 RUN] {key} on ALL {len(te_idx)} test + {len(ood_idx)} OOD (zero subsampling)...", flush=True)
            res = evaluate_open_llm_diagnostic(
                b, te_idx, str(m_path), mode=mode,
                flare_probs_eval=flare_res["probs_eval"],
                ood_idx=ood_idx,
                flare_probs_ood=flare_res.get("probs_ood"),
                max_gen_rationales=None,
                device=args.device,
                preloaded=llm_loaded,
            )
            existing[key] = summarize_model_output(res, b, va_idx, te_idx, ood_idx, conformal_mode="marginal")
            existing[key]["sample_rationales"] = res["rationales_eval"][:5]
            _save_json(out_path, existing)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        del llm_loaded
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _step_budget_check()

    if not getattr(args, "s1_reverse", False):
        _run_vlm_block()


def run_s2_and_s3_benchmarks(args: argparse.Namespace) -> None:
    """Suites S2 & S3: Full 4-Benchmark Comparison (12 Baselines + 5 Killer Controls + LUSTRE across 3 seeds & 5-fold CV)."""
    out_path = Path(args.results_dir) / args.s2_out_name
    store = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    mdir = Path(args.models_dir)
    primary_llm = str(mdir / args.primary_backbone)
    chronos_dir = str(mdir / "chronos-bolt-small")

    benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    seeds = [int(s) for s in args.seeds.split(",")]

    for bname in benchmarks:
        use_ctx = bname != "ztf_bts_lc"
        b = _load_or_build_bundle(Path(args.cache_dir), bname, Path(args.ztf_dir), Path(args.plasticc_dir), 100.0)
        tr_idx = np.flatnonzero(b.splits == "train")
        va_idx = np.flatnonzero(b.splits == "val")
        te_idx = np.flatnonzero(b.splits == "test")
        ood_idx = np.flatnonzero(b.splits == "ood")
        b_store = store.setdefault(bname, {})

        preds_cache_dir = Path(args.results_dir) / "raw_preds" / bname
        preds_cache_dir.mkdir(parents=True, exist_ok=True)

        only_set = {m.strip() for m in getattr(args, "only_methods", "").split(",") if m.strip()}

        def _record_multiseed(method_key: str, runner_fn, conf_mode: str = "marginal", posthoc_dctc: bool = False, seed_list: list[int] = seeds) -> None:
            if only_set and method_key not in only_set:
                return
            if method_key in b_store and (preds_cache_dir / f"{method_key}_mean_probs.npy").exists():
                print(f"[S2 SKIP] {bname} :: {method_key}", flush=True)
                return
            print(f"[S2 RUN] {bname} :: {method_key} (seeds={seed_list}) ...", flush=True)
            seed_summaries = []
            probs_accum = []
            for sd in seed_list:
                seed_npy = preds_cache_dir / f"{method_key}_seed{sd}.npy"
                seed_js = preds_cache_dir / f"{method_key}_seed{sd}_summary.json"
                if seed_npy.exists() and seed_js.exists():
                    probs_accum.append(np.load(seed_npy))
                    seed_summaries.append(json.loads(seed_js.read_text(encoding="utf-8")))
                    continue
                r = runner_fn(sd)
                np.save(seed_npy, r["probs_eval"])
                probs_accum.append(r["probs_eval"])
                s_sum = summarize_model_output(
                    r, b, va_idx, te_idx, ood_idx,
                    conformal_mode=conf_mode, apply_posthoc_dctc_ood=posthoc_dctc, train_idx=tr_idx,
                )
                _save_json(seed_js, s_sum)
                seed_summaries.append(s_sum)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            agg: dict[str, Any] = {"per_seed": seed_summaries}
            for metric_k in ("macro_f1", "balanced_acc", "accuracy", "rare_macro_f1", "macro_auprc", "ece", "brier"):
                vals = [s["classification"][metric_k] for s in seed_summaries]
                agg[metric_k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
            if "plasticc_wlogloss" in seed_summaries[0]["classification"]:
                vals = [s["classification"]["plasticc_wlogloss"] for s in seed_summaries]
                agg["plasticc_wlogloss"] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
            for ck in ("marginal_coverage", "worst_class_coverage", "worst_stratum_coverage", "mean_set_size"):
                vals = [s["conformal"][ck] for s in seed_summaries]
                agg[ck] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
            if seed_summaries[0].get("ood", {}).get("all_ood"):
                for ok in ("auroc", "auprc", "tpr_at_1pct_far", "tpr_at_5pct_far"):
                    vals = [s["ood"]["all_ood"][ok] for s in seed_summaries]
                    agg[f"ood_{ok}"] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
            pv_seeds = [s["physics_validation"] for s in seed_summaries if "physics_validation" in s]
            if pv_seeds:
                for pk in ("pvpr_strict", "pvpr_at_correct"):
                    vals = [pv[pk] for pv in pv_seeds]
                    agg[pk] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}

            np.save(preds_cache_dir / f"{method_key}_mean_probs.npy", np.mean(probs_accum, axis=0))
            b_store[method_key] = agg
            _save_json(out_path, store)
            _step_budget_check()

        if not args.skip_non_llm:
            # 1. Domain Tree & Parametric Baselines + Killer Control K1 (`FLARE + HLA + DCTC`)
            _record_multiseed("FLARE", lambda sd: FLAREBaseline(use_context=use_ctx, apply_hla_posthoc=False, seed=sd, n_jobs=args.cpu_workers).fit_predict(b, tr_idx, va_idx, te_idx, ood_idx), conf_mode="class_mondrian")
            _record_multiseed("FLARE_HLA_DCTC_K1", lambda sd: FLAREBaseline(use_context=use_ctx, apply_hla_posthoc=True, seed=sd, n_jobs=args.cpu_workers).fit_predict(b, tr_idx, va_idx, te_idx, ood_idx), conf_mode="max_mondrian", posthoc_dctc=True)
            _record_multiseed("ALeRCE_BRF", lambda sd: ALeRCEBRFBaseline(use_context=use_ctx, seed=sd, n_jobs=args.cpu_workers).fit_predict(b, tr_idx, va_idx, te_idx, ood_idx), conf_mode="marginal")
            _record_multiseed("Superphot_Plus", lambda sd: SuperphotPlusBaseline(use_context=use_ctx, seed=sd, n_jobs=args.cpu_workers).fit_predict(b, tr_idx, va_idx, te_idx, ood_idx), conf_mode="marginal")

            if bname == "ztf_bts" and "FLARE_Official_Parquet160" not in b_store and Path(args.ztf_dir).exists():
                b_pq = load_ztf_bts_bundle(Path(args.ztf_dir), horizon_days=100.0, include_full_parquet_at_100d=True)
                _record_multiseed("FLARE_Official_Parquet160", lambda sd: FLAREBaseline(use_context=True, seed=sd, n_jobs=args.cpu_workers).fit_predict(b_pq, tr_idx, va_idx, te_idx, ood_idx), conf_mode="class_mondrian")

            # 2. Neural Baselines (Native, Killer Control K5 `+Logit Adjustment`, and `ATAT + HLA + DCTC` K1)
            for arch_key, arch_id in (("AppleCiDEr_PT", "applecider_pt"), ("ATAT", "atat"), ("ORACLE_GRU", "oracle_gru"), ("PatchTST", "patchtst"), ("MOMENT", "moment")):
                _record_multiseed(arch_key, lambda sd, a=arch_id: train_neural_baseline(a, b, tr_idx, va_idx, te_idx, ood_idx, use_context=use_ctx, use_logit_adjustment=False, seed=sd, device=args.device), conf_mode="marginal")
                _record_multiseed(f"{arch_key}_LA_K5", lambda sd, a=arch_id: train_neural_baseline(a, b, tr_idx, va_idx, te_idx, ood_idx, use_context=use_ctx, use_logit_adjustment=True, seed=sd, device=args.device), conf_mode="class_mondrian")

            _record_multiseed("ATAT_HLA_DCTC_K1", lambda sd: train_neural_baseline("atat", b, tr_idx, va_idx, te_idx, ood_idx, use_context=use_ctx, use_logit_adjustment=True, seed=sd, device=args.device), conf_mode="max_mondrian", posthoc_dctc=True)

            # 3. Pretrained TS Foundation Baseline (`Chronos-Bolt`) & Standalone No-LLM Control K2
            if (Path(chronos_dir) / "model.safetensors").exists():
                _record_multiseed("Chronos_Bolt", lambda sd: run_chronos_bolt_baseline(b, tr_idx, va_idx, te_idx, chronos_dir, ood_idx=ood_idx, use_context=use_ctx, use_logit_adjustment=False, seed=sd, device=args.device), conf_mode="marginal")
                _record_multiseed("Chronos_Bolt_LA_K5", lambda sd: run_chronos_bolt_baseline(b, tr_idx, va_idx, te_idx, chronos_dir, ood_idx=ood_idx, use_context=use_ctx, use_logit_adjustment=True, seed=sd, device=args.device), conf_mode="class_mondrian")
            _record_multiseed("PIPT_Standalone_Transformer_NoLLM_K2", lambda sd: train_and_evaluate_lustre(b, tr_idx, va_idx, te_idx, ood_idx, backbone_mode="standalone_transformer", use_context=use_ctx, epochs=18, batch_size=64, lr=8e-4, seed=sd, device=args.device), conf_mode="max_mondrian")

        if (Path(primary_llm) / "config.json").exists():
            _record_multiseed("Time_LLM", lambda sd: run_timellm_baseline(b, tr_idx, va_idx, te_idx, primary_llm, ood_idx=ood_idx, use_context=use_ctx, use_logit_adjustment=False, seed=sd, device=args.device), conf_mode="marginal")
            _record_multiseed("Time_LLM_LA_K5", lambda sd: run_timellm_baseline(b, tr_idx, va_idx, te_idx, primary_llm, ood_idx=ood_idx, use_context=use_ctx, use_logit_adjustment=True, seed=sd, device=args.device), conf_mode="class_mondrian")

            if bname in ("ztf_bts", "ztf_bts_lc"):
                fl_all_cache = Path(args.cache_dir) / f"s2_flare_all_{bname}.npy"
                if fl_all_cache.exists():
                    f_all_probs = np.load(fl_all_cache)
                else:
                    fl_base = FLAREBaseline(use_context=use_ctx, seed=42, n_jobs=args.cpu_workers).fit_predict(b, tr_idx, va_idx, np.arange(len(b.obj_ids)), None)
                    f_all_probs = fl_base["probs_eval"]
                    np.save(fl_all_cache, f_all_probs)
                _record_multiseed("Vanilla_Text_QLoRA_SFT", lambda sd: train_text_qlora_baseline(b, tr_idx, va_idx, te_idx, primary_llm, variant="vanilla_sft", ood_idx=ood_idx, generate_all_eval_rationales=(sd == seeds[0]), seed=sd, device=args.device), conf_mode="marginal", seed_list=seeds)
                _record_multiseed("Vanilla_Text_DPO", lambda sd: train_text_qlora_baseline(b, tr_idx, va_idx, te_idx, primary_llm, variant="vanilla_dpo", ood_idx=ood_idx, generate_all_eval_rationales=(sd == seeds[0]), seed=sd, device=args.device), conf_mode="marginal", seed_list=seeds)
                _record_multiseed("FLARE_to_OpenLLM_K4", lambda sd: train_text_qlora_baseline(b, tr_idx, va_idx, te_idx, primary_llm, variant="flare_to_llm_verifier", flare_probs_all=f_all_probs, ood_idx=ood_idx, generate_all_eval_rationales=(sd == seeds[0]), seed=sd, device=args.device), conf_mode="max_mondrian", seed_list=seeds)

            # 5. Killer Controls K3 (`Frozen-LLM`, `Random-Init LLM`)
            if not args.skip_non_llm:
                _record_multiseed("PIPT_Standalone_Transformer_NoLLM_K2", lambda sd: train_and_evaluate_lustre(b, tr_idx, va_idx, te_idx, ood_idx, backbone_mode="standalone_transformer", use_context=use_ctx, epochs=18, batch_size=64, lr=8e-4, seed=sd, device=args.device), conf_mode="max_mondrian")
            _record_multiseed("LUSTRE_FrozenLLM_SoftPrompt_K3a", lambda sd: train_and_evaluate_lustre(b, tr_idx, va_idx, te_idx, ood_idx, model_path=primary_llm, backbone_mode="frozen_llm", use_lexical_prototypes=False, use_counterfactual_dpo=False, use_context=use_ctx, epochs=8, batch_size=args.lustre_bs, seed=sd, device=args.device), conf_mode="max_mondrian")
            _record_multiseed("LUSTRE_RandomInit_LLM_K3b", lambda sd: train_and_evaluate_lustre(b, tr_idx, va_idx, te_idx, ood_idx, model_path=primary_llm, backbone_mode="random_init_llm", use_counterfactual_dpo=False, use_context=use_ctx, epochs=10, batch_size=args.lustre_bs, seed=sd, device=args.device), conf_mode="max_mondrian")

            # 6. Full Coupled LUSTRE across all 3 seeds (generating rationales across ALL test objects!)
            _record_multiseed(
                "LUSTRE_Full",
                lambda sd: train_and_evaluate_lustre(
                    b, tr_idx, va_idx, te_idx, ood_idx,
                    model_path=primary_llm,
                    backbone_mode="pretrained_lora",
                    use_context=use_ctx,
                    epochs=args.lustre_epochs,
                    batch_size=args.lustre_bs,
                    generate_eval_rationales=(bname == "ztf_bts"),
                    max_rationale_eval=None,
                    seed=sd,
                    device=args.device,
                ),
                conf_mode="max_mondrian",
            )

        lustre_p_file = preds_cache_dir / "LUSTRE_Full_mean_probs.npy"
        if lustre_p_file.exists():
            p_lustre = np.load(lustre_p_file)
            raw_pvals: dict[str, float] = {}
            boot_details: dict[str, Any] = {}
            for m_key in list(b_store.keys()):
                if m_key in ("LUSTRE_Full", "significance_vs_lustre"):
                    continue
                mp_file = preds_cache_dir / f"{m_key}_mean_probs.npy"
                if mp_file.exists():
                    p_base = np.load(mp_file)
                    bt = paired_bootstrap_pvalue(b.y[te_idx], p_lustre, p_base, n_boot=10000, seed=42)
                    boot_details[m_key] = bt
                    raw_pvals[m_key] = bt["p_value"]
            adj_pvals = holm_bonferroni_adjust(raw_pvals)
            for mk, ap in adj_pvals.items():
                boot_details[mk]["p_value_holm"] = ap
            b_store["significance_vs_lustre"] = boot_details
            _save_json(out_path, store)

    # 5-fold stratified CV on ZTF-BTS (10,497 objects) with per-fold checkpointing!
    if "ztf_bts" in benchmarks and (Path(primary_llm) / "config.json").exists():
        cv_store = store.setdefault("ztf_bts_5fold_cv_progress", {"folds": {}})
        if "ztf_bts_5fold_cv" not in store:
            b_z = _load_or_build_bundle(Path(args.cache_dir), "ztf_bts", Path(args.ztf_dir), Path(args.plasticc_dir), 100.0)
            ood_z = np.flatnonzero(b_z.splits == "ood")
            oof_dir = Path(args.results_dir) / "raw_preds" / "ztf_5fold_oof"
            oof_dir.mkdir(parents=True, exist_ok=True)

            for fk in range(5):
                f_str = f"fold_{fk}"
                if f_str in cv_store["folds"] and (oof_dir / f"lustre_f{fk}.npy").exists():
                    continue
                print(f"[S2 5-FOLD CV] Running fold {fk}/4 on ZTF-BTS...", flush=True)
                te_f = np.flatnonzero(b_z.folds == fk)
                rem_f = np.flatnonzero((b_z.folds >= 0) & (b_z.folds != fk))
                va_f = rem_f[::7]
                tr_f = np.setdiff1d(rem_f, va_f)

                r_fl = FLAREBaseline(use_context=True, seed=42 + fk, n_jobs=args.cpu_workers).fit_predict(b_z, tr_f, va_f, te_f, ood_z)
                np.save(oof_dir / f"flare_f{fk}.npy", r_fl["probs_eval"])

                r_at = train_neural_baseline("atat", b_z, tr_f, va_f, te_f, ood_z, use_context=True, use_logit_adjustment=True, seed=42 + fk, device=args.device)
                np.save(oof_dir / f"atat_f{fk}.npy", r_at["probs_eval"])

                r_lu = train_and_evaluate_lustre(b_z, tr_f, va_f, te_f, ood_z, model_path=primary_llm, epochs=args.lustre_epochs, batch_size=args.lustre_bs, seed=42 + fk, device=args.device)
                np.save(oof_dir / f"lustre_f{fk}.npy", r_lu["probs_eval"])

                cv_store["folds"][f_str] = {
                    "FLARE": summarize_model_output(r_fl, b_z, va_f, te_f, ood_z, conformal_mode="class_mondrian"),
                    "ATAT_LA": summarize_model_output(r_at, b_z, va_f, te_f, ood_z, conformal_mode="class_mondrian"),
                    "LUSTRE_Full": summarize_model_output(r_lu, b_z, va_f, te_f, ood_z, conformal_mode="max_mondrian"),
                }
                _save_json(out_path, store)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                _step_budget_check()

            oof_lustre = np.zeros((len(b_z.obj_ids), len(b_z.classes)), dtype=np.float64)
            oof_flare = np.zeros_like(oof_lustre)
            for fk in range(5):
                te_f = np.flatnonzero(b_z.folds == fk)
                oof_lustre[te_f] = np.load(oof_dir / f"lustre_f{fk}.npy")
                oof_flare[te_f] = np.load(oof_dir / f"flare_f{fk}.npy")

            in_all = np.flatnonzero(b_z.folds >= 0)
            oof_p = paired_bootstrap_pvalue(b_z.y[in_all], oof_lustre[in_all], oof_flare[in_all], n_boot=10000, seed=42)
            cv_agg: dict[str, Any] = {}
            for mk in ("FLARE", "ATAT_LA", "LUSTRE_Full"):
                flist = [cv_store["folds"][f"fold_{fk}"][mk] for fk in range(5)]
                f1s = [x["classification"]["macro_f1"] for x in flist]
                bals = [x["classification"]["balanced_acc"] for x in flist]
                slsns = [x["classification"]["per_class_f1"]["SLSN"] for x in flist]
                tdes = [x["classification"]["per_class_f1"]["TDE"] for x in flist]
                oods = [x["ood"]["all_ood"]["auroc"] for x in flist]
                novels = [x["ood"].get("tier_novel", x["ood"]["all_ood"])["auroc"] for x in flist]
                cv_agg[mk] = {
                    "macro_f1": {"mean": round(float(np.mean(f1s)), 4), "std": round(float(np.std(f1s)), 4)},
                    "balanced_acc": {"mean": round(float(np.mean(bals)), 4), "std": round(float(np.std(bals)), 4)},
                    "slsn_f1": {"mean": round(float(np.mean(slsns)), 4), "std": round(float(np.std(slsns)), 4)},
                    "tde_f1": {"mean": round(float(np.mean(tdes)), 4), "std": round(float(np.std(tdes)), 4)},
                    "ood_all53_auroc": {"mean": round(float(np.mean(oods)), 4), "std": round(float(np.std(oods)), 4)},
                    "ood_novel16_auroc": {"mean": round(float(np.mean(novels)), 4), "std": round(float(np.std(novels)), 4)},
                }
            cv_agg["oof_10497_bootstrap_lustre_vs_flare"] = oof_p
            store["ztf_bts_5fold_cv"] = cv_agg
            _save_json(out_path, store)


def run_s4_ablations(args: argparse.Namespace) -> None:
    """Suite S4: Comprehensive Leave-One-Out & Cumulative Module Ablations on ZTF-BTS."""
    out_path = Path(args.results_dir) / "s4_ablations.json"
    store = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    b = _load_or_build_bundle(Path(args.cache_dir), "ztf_bts", Path(args.ztf_dir), Path(args.plasticc_dir), 100.0)
    tr_idx = np.flatnonzero(b.splits == "train")
    va_idx = np.flatnonzero(b.splits == "val")
    te_idx = np.flatnonzero(b.splits == "test")
    ood_idx = np.flatnonzero(b.splits == "ood")
    primary_llm = str(Path(args.models_dir) / args.primary_backbone)

    variants = [
        ("Full_LUSTRE", dict(use_continuous_stream=True, use_physical_stream=True, use_qr_orthogonal_gate=True, use_lexical_prototypes=True, use_logit_adjustment=True, use_counterfactual_dpo=True, cf_drop_prob=0.35, conformal_mode="max_mondrian", ood_use_latent=True, ood_use_logit_conflict=True, generate_eval_rationales=True)),
        ("wo_Continuous_Stream", dict(use_continuous_stream=False, generate_eval_rationales=False)),
        ("wo_Physical_Context_Stream", dict(use_physical_stream=False, generate_eval_rationales=False)),
        ("wo_QR_Missingness_Gate_and_CF", dict(use_qr_orthogonal_gate=False, cf_drop_prob=0.0, generate_eval_rationales=False)),
        ("wo_Lexical_Physics_Prototypes", dict(use_lexical_prototypes=False, generate_eval_rationales=False)),
        ("wo_Hierarchical_Logit_Adjustment", dict(use_logit_adjustment=False, generate_eval_rationales=False)),
        ("wo_Counterfactual_PRV_DPO", dict(use_counterfactual_dpo=False, generate_eval_rationales=True)),
        ("DCTC_Marginal_Conformal_Only", dict(conformal_mode="marginal", generate_eval_rationales=False)),
        ("DCTC_RAPS_Conformal", dict(conformal_mode="raps", generate_eval_rationales=False)),
        ("DCTC_Class_Mondrian_Only", dict(conformal_mode="class_mondrian", generate_eval_rationales=False)),
        ("DCTC_Latent_Maha_Only", dict(ood_use_latent=True, ood_use_logit_conflict=False, generate_eval_rationales=False)),
        ("DCTC_Logit_Energy_Only", dict(ood_use_latent=False, ood_use_logit_conflict=True, generate_eval_rationales=False)),
    ]

    if getattr(args, "s4_reverse", False):
        variants = list(reversed(variants))

    for vname, kw in variants:
        if vname in store:
            continue
        print(f"[S4 ABLATION] {vname} ...", flush=True)
        res = train_and_evaluate_lustre(
            b, tr_idx, va_idx, te_idx, ood_idx,
            model_path=primary_llm, epochs=args.lustre_epochs, batch_size=args.lustre_bs,
            max_rationale_eval=None, seed=42, device=args.device, **kw,
        )
        disk_now = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
        disk_now[vname] = summarize_model_output(res, b, va_idx, te_idx, ood_idx, conformal_mode=kw.get("conformal_mode", "max_mondrian"))
        store = disk_now
        _save_json(out_path, store)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _step_budget_check()


def run_s5_horizons(args: argparse.Namespace) -> None:
    """Suite S5: Causal Early-Epoch Observation Horizon Curve h in {5, 10, 20, 50, 100} days."""
    out_path = Path(args.results_dir) / "s5_horizon_curves.json"
    store = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    primary_llm = str(Path(args.models_dir) / args.primary_backbone)

    for bname in ("ztf_bts", "plasticc_ddf"):
        b_dict = store.setdefault(bname, {})
        for h in (5, 10, 20, 50, 100):
            h_key = f"h{h}d"
            if h_key in b_dict:
                continue
            print(f"[S5 HORIZON] {bname} @ {h} days ...", flush=True)
            b = _load_or_build_bundle(Path(args.cache_dir), bname, Path(args.ztf_dir), Path(args.plasticc_dir), float(h))
            tr_idx = np.flatnonzero(b.splits == "train")
            va_idx = np.flatnonzero(b.splits == "val")
            te_idx = np.flatnonzero(b.splits == "test")
            ood_idx = np.flatnonzero(b.splits == "ood")

            r_fl = FLAREBaseline(use_context=True, seed=42, n_jobs=args.cpu_workers).fit_predict(b, tr_idx, va_idx, te_idx, ood_idx)
            r_at = train_neural_baseline("atat", b, tr_idx, va_idx, te_idx, ood_idx, use_context=True, use_logit_adjustment=True, seed=42, device=args.device)
            r_ac = train_neural_baseline("applecider_pt", b, tr_idx, va_idx, te_idx, ood_idx, use_context=True, use_logit_adjustment=True, seed=42, device=args.device)
            r_lu = train_and_evaluate_lustre(b, tr_idx, va_idx, te_idx, ood_idx, model_path=primary_llm, epochs=args.lustre_epochs, batch_size=args.lustre_bs, seed=42, device=args.device)

            b_dict[h_key] = {
                "FLARE": summarize_model_output(r_fl, b, va_idx, te_idx, ood_idx, conformal_mode="class_mondrian"),
                "ATAT_LA": summarize_model_output(r_at, b, va_idx, te_idx, ood_idx, conformal_mode="class_mondrian"),
                "AppleCiDEr_PT_LA": summarize_model_output(r_ac, b, va_idx, te_idx, ood_idx, conformal_mode="class_mondrian"),
                "LUSTRE": summarize_model_output(r_lu, b, va_idx, te_idx, ood_idx, conformal_mode="max_mondrian"),
            }
            _save_json(out_path, store)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _step_budget_check()


def run_s6_missingness_stress(args: argparse.Namespace) -> None:
    """Suite S6: Train ONCE on clean train/val, evaluate fixed Theta across 6 test missingness shifts (Prop. 1!)."""
    out_path = Path(args.results_dir) / "s6_missingness_stress.json"
    store = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    if len(store) >= 6 and all("LUSTRE_Full" in store[k] for k in store):
        print("[S6 SKIP] Already completed.", flush=True)
        return

    b_full = _load_or_build_bundle(Path(args.cache_dir), "ztf_bts", Path(args.ztf_dir), Path(args.plasticc_dir), 100.0)
    tr_idx = np.flatnonzero(b_full.splits == "train")
    va_idx = np.flatnonzero(b_full.splits == "val")
    te_idx = np.flatnonzero(b_full.splits == "test")
    primary_llm = str(Path(args.models_dir) / args.primary_backbone)

    extra_bundles: dict[str, tuple[TransientDatasetBundle, np.ndarray]] = {
        f"drop_{k}_blocks": (apply_survey_block_missingness(b_full, n_dropped_blocks=k, seed=42, target_splits=("test",)), te_idx)
        for k in (0, 1, 2, 3, 4)
    }
    extra_bundles["adversarial_prior_inversion"] = (
        apply_adversarial_missingness_inversion(b_full, seed=42, target_splits=("test",)),
        te_idx,
    )

    model_runners = [
        ("FLARE", "class_mondrian", lambda: FLAREBaseline(use_context=True, seed=42, n_jobs=args.cpu_workers).fit_predict(b_full, tr_idx, va_idx, te_idx, None, extra_eval_bundles=extra_bundles)),
        ("ATAT_LA", "class_mondrian", lambda: train_neural_baseline("atat", b_full, tr_idx, va_idx, te_idx, None, extra_eval_bundles=extra_bundles, use_context=True, use_logit_adjustment=True, seed=42, device=args.device)),
        ("LUSTRE_wo_QR_Gate", "max_mondrian", lambda: train_and_evaluate_lustre(b_full, tr_idx, va_idx, te_idx, None, extra_eval_bundles=extra_bundles, model_path=primary_llm, use_qr_orthogonal_gate=False, cf_drop_prob=0.0, epochs=args.lustre_epochs, batch_size=args.lustre_bs, seed=42, device=args.device)),
        ("LUSTRE_Full", "max_mondrian", lambda: train_and_evaluate_lustre(b_full, tr_idx, va_idx, te_idx, None, extra_eval_bundles=extra_bundles, model_path=primary_llm, use_qr_orthogonal_gate=True, cf_drop_prob=0.35, epochs=args.lustre_epochs, batch_size=args.lustre_bs, seed=42, device=args.device)),
    ]

    for m_name, c_mode, fn in model_runners:
        if len(store) >= 6 and all(m_name in store[rk] for rk in extra_bundles):
            continue
        print(f"[S6 SINGLE-TRAIN SHIFT EVAL] Training {m_name} once & evaluating across 6 regimes...", flush=True)
        res_m = fn()
        for r_key, (b_ext, ext_idx) in extra_bundles.items():
            ext_out = dict(res_m["extra_eval"][r_key])
            ext_out["probs_val"] = res_m["probs_val"]
            ext_out["probs_train"] = res_m.get("probs_train")
            store.setdefault(r_key, {})[m_name] = summarize_model_output(
                ext_out, b_ext, va_idx, ext_idx, None, conformal_mode=c_mode, train_idx=tr_idx
            )
        _save_json(out_path, store)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _step_budget_check()


def run_s7_scaling_and_s9_sensitivity(args: argparse.Namespace) -> None:
    """Suites S7 & S9: Open-LLM Backbone Scaling (0.5B--8B across 3 families) + Hyperparameter & Latency Profile."""
    out_s7 = Path(args.results_dir) / "s7_backbone_scaling.json"
    store_s7 = json.loads(out_s7.read_text(encoding="utf-8")) if out_s7.exists() else {}
    b = _load_or_build_bundle(Path(args.cache_dir), "ztf_bts", Path(args.ztf_dir), Path(args.plasticc_dir), 100.0)
    tr_idx = np.flatnonzero(b.splits == "train")
    va_idx = np.flatnonzero(b.splits == "val")
    te_idx = np.flatnonzero(b.splits == "test")
    ood_idx = np.flatnonzero(b.splits == "ood")
    mdir = Path(args.models_dir)

    backbones = [
        ("Qwen2.5-0.5B", mdir / "Qwen2.5-0.5B-Instruct", 32),
        ("Qwen2.5-1.5B", mdir / "Qwen2.5-1.5B-Instruct", 32),
        ("Qwen2.5-3B", mdir / "Qwen2.5-3B-Instruct", 24),
        ("Qwen3-0.6B", mdir / "Qwen3-0.6B", 32),
        ("Qwen3-1.7B", mdir / "Qwen3-1.7B", 32),
        ("Qwen3-4B", mdir / "Qwen3-4B", 16),
        ("Llama-3.2-1B", mdir / "Llama-3.2-1B-Instruct", 32),
        ("Llama-3.2-3B", mdir / "Llama-3.2-3B-Instruct", 20),
        ("Qwen2.5-7B", mdir / "Qwen2.5-7B-Instruct", 8),
    ]
    if args.extra_qwen3_8b and Path(args.extra_qwen3_8b).exists():
        backbones.append(("Qwen3-8B", Path(args.extra_qwen3_8b), 8))

    if not getattr(args, "s9_only", False):
        for b_label, b_path, b_bs in backbones:
            if b_label in store_s7 or not (b_path / "config.json").exists():
                continue
            print(f"[S7 SCALING] Training LUSTRE on {b_label} ...", flush=True)
            res = train_and_evaluate_lustre(
                b, tr_idx, va_idx, te_idx, ood_idx,
                model_path=str(b_path), epochs=args.lustre_epochs, batch_size=min(b_bs, args.lustre_bs),
                generate_eval_rationales=True, max_rationale_eval=None, seed=42, device=args.device,
            )
            disk_s7 = json.loads(out_s7.read_text(encoding="utf-8")) if out_s7.exists() else {}
            disk_s7[b_label] = summarize_model_output(res, b, va_idx, te_idx, ood_idx, conformal_mode="max_mondrian")
            store_s7 = disk_s7
            _save_json(out_s7, store_s7)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _step_budget_check()

    out_s9 = Path(args.results_dir) / "s9_hyperparams_and_efficiency.json"
    store_s9 = json.loads(out_s9.read_text(encoding="utf-8")) if out_s9.exists() else {}
    primary_llm = str(mdir / args.primary_backbone)

    hp_grid = [
        ("m_seq_6", dict(m_seq_tokens=6)),
        ("m_seq_12", dict(m_seq_tokens=12)),
        ("m_seq_24", dict(m_seq_tokens=24)),
        ("lora_r_4", dict(lora_r=4)),
        ("lora_r_8", dict(lora_r=8)),
        ("lora_r_16", dict(lora_r=16)),
        ("lora_r_32", dict(lora_r=32)),
        ("lambda_cpva_0.0", dict(lambda_cpva=0.0, use_counterfactual_dpo=False)),
        ("lambda_cpva_0.15", dict(lambda_cpva=0.15)),
        ("lambda_cpva_0.35", dict(lambda_cpva=0.35)),
        ("lambda_cpva_0.70", dict(lambda_cpva=0.70)),
    ]
    if getattr(args, "s9_reverse", False):
        hp_grid = list(reversed(hp_grid))
    for h_key, h_kw in hp_grid:
        if h_key in store_s9:
            continue
        print(f"[S9 HPARAM] {h_key} ...", flush=True)
        res = train_and_evaluate_lustre(
            b, tr_idx, va_idx, te_idx, ood_idx,
            model_path=primary_llm, epochs=args.lustre_epochs, batch_size=args.lustre_bs,
            seed=42, device=args.device, **h_kw,
        )
        disk_s9 = json.loads(out_s9.read_text(encoding="utf-8")) if out_s9.exists() else {}
        disk_s9[h_key] = summarize_model_output(res, b, va_idx, te_idx, ood_idx, conformal_mode="max_mondrian")
        store_s9 = disk_s9
        _save_json(out_s9, store_s9)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _step_budget_check()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=["s0", "s1", "s2_s3", "s4", "s5", "s6", "s7_s9", "all"])
    ap.add_argument("--ztf-dir", default="data/ztf_bts")
    ap.add_argument("--plasticc-dir", default="data/plasticc")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--extra-qwen3-8b", default="")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--primary-backbone", default="Qwen2.5-1.5B-Instruct")
    ap.add_argument("--benchmarks", default="ztf_bts,ztf_bts_lc,plasticc_ddf,plasticc_wfd")
    ap.add_argument("--seeds", default="42,1042,2042")
    ap.add_argument("--lustre-epochs", type=int, default=8)
    ap.add_argument("--lustre-bs", type=int, default=32)
    ap.add_argument("--cpu-workers", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-vram-frac", type=float, default=0.0)
    ap.add_argument("--include-vlm", action="store_true")
    ap.add_argument("--s1-reverse", action="store_true")
    ap.add_argument("--s4-reverse", action="store_true")
    ap.add_argument("--s9-only", action="store_true")
    ap.add_argument("--s9-reverse", action="store_true")
    ap.add_argument("--s1-out-name", default="s1_open_llm_diagnostic.json")
    ap.add_argument("--skip-non-llm", action="store_true")
    ap.add_argument("--only-methods", default="")
    ap.add_argument("--s2-out-name", default="s2_s3_benchmarks_and_controls.json")
    ap.add_argument("--max-items-per-proc", type=int, default=0)
    args = ap.parse_args()

    global _MAX_ITEMS_THIS_PROC
    _MAX_ITEMS_THIS_PROC = int(args.max_items_per_proc)

    if args.max_vram_frac > 0.0 and torch.cuda.is_available() and args.device.startswith("cuda"):
        dev_idx = int(args.device.split(":")[1]) if ":" in args.device else 0
        torch.cuda.set_per_process_memory_fraction(args.max_vram_frac, device=dev_idx)

    suites = ["s0", "s1", "s2_s3", "s4", "s5", "s6", "s7_s9"] if args.suite == "all" else [args.suite]
    for s in suites:
        if s == "s0":
            run_s0_manifests(args)
        elif s == "s1":
            run_s1_diagnostic(args)
        elif s == "s2_s3":
            run_s2_and_s3_benchmarks(args)
        elif s == "s4":
            run_s4_ablations(args)
        elif s == "s5":
            run_s5_horizons(args)
        elif s == "s6":
            run_s6_missingness_stress(args)
        elif s == "s7_s9":
            run_s7_scaling_and_s9_sensitivity(args)


if __name__ == "__main__":
    main()
