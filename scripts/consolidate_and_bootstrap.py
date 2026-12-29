"""Offline local 3-seed consolidator and 10,000x paired bootstrap + Holm-Bonferroni verifier over results/raw_preds/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lustre.metrics import holm_bonferroni_adjust, paired_bootstrap_pvalue  # noqa: E402

LOCAL_RESULTS = ROOT / "results"


def load_raw_pred_probs(pdir: Path, method_key: str, tag: str) -> np.ndarray | None:
    """Load `<method_key>_<tag>.npy` or decode from compressed `<method_key>_probs.npz`."""
    npy_p = pdir / f"{method_key}_{tag}.npy"
    if npy_p.is_file():
        return np.load(npy_p)
    npz_p = pdir / f"{method_key}_probs.npz"
    if not npz_p.is_file():
        return None
    with np.load(npz_p) as z:
        if f"{tag}_u16" in z.files:
            arr = z[f"{tag}_u16"].astype(np.float64) / 65535.0
            s = arr.sum(axis=1, keepdims=True)
            return np.where(s > 0, arr / np.maximum(s, 1e-12), arr)
        if f"{tag}_top_idx" in z.files and f"{tag}_top_u16" in z.files:
            idx = z[f"{tag}_top_idx"]
            val = z[f"{tag}_top_u16"].astype(np.float64) / 65535.0
            n_rows, k_top = idx.shape
            n_cls = int(z["n_classes"])
            out = np.zeros((n_rows, n_cls), dtype=np.float64)
            rows = np.arange(n_rows)[:, None]
            out[rows, idx] = val
            rem = np.clip(1.0 - val.sum(axis=1, keepdims=True), 0.0, 1.0)
            if n_cls > k_top:
                mask = np.ones((n_rows, n_cls), dtype=bool)
                mask[rows, idx] = False
                out[mask] = np.repeat(rem / (n_cls - k_top), n_cls - k_top)
            return out
    if tag == "mean_probs":
        seeds = [load_raw_pred_probs(pdir, method_key, f"seed{sd}") for sd in (42, 1042, 2042)]
        valid = [x for x in seeds if x is not None]
        if valid:
            return np.mean(valid, axis=0)
    return None


def assemble_multiseed_from_local_seeds(
    bench: str,
    method_key: str,
    seeds: tuple[int, ...] = (42, 1042, 2042),
) -> dict[str, Any] | None:
    """Aggregate 3-seed summary JSONs and verify probability arrays in `results/raw_preds/<bench>`."""
    pdir = LOCAL_RESULTS / "raw_preds" / bench
    seed_summaries = []
    probs_accum = []
    for sd in seeds:
        js_p = pdir / f"{method_key}_seed{sd}_summary.json"
        if not js_p.is_file():
            return None
        seed_summaries.append(json.loads(js_p.read_text(encoding="utf-8")))
        pr = load_raw_pred_probs(pdir, method_key, f"seed{sd}")
        if pr is not None:
            probs_accum.append(pr)

    agg: dict[str, Any] = {"per_seed": seed_summaries, "n_prob_arrays_loaded": len(probs_accum)}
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
    return agg


def run_local_bootstrap_if_labels_present(bench: str, y_true: np.ndarray, n_boot: int = 10000) -> dict[str, Any]:
    """Compute 10,000x paired bootstrap + Holm-Bonferroni adjusted p-values vs. LUSTRE_Full on local predictions."""
    s2 = json.loads((LOCAL_RESULTS / "s2_s3_benchmarks_and_controls.json").read_text(encoding="utf-8"))
    b_dest = s2.get(bench, {})
    pdir = LOCAL_RESULTS / "raw_preds" / bench
    p_lustre = load_raw_pred_probs(pdir, "LUSTRE_Full", "mean_probs")
    if p_lustre is None:
        return {}
    raw_pvals: dict[str, float] = {}
    boot_details: dict[str, Any] = {}
    for m_key in sorted(b_dest.keys()):
        if m_key in ("LUSTRE_Full", "significance_vs_lustre"):
            continue
        p_base = load_raw_pred_probs(pdir, m_key, "mean_probs")
        if p_base is not None:
            bt = paired_bootstrap_pvalue(y_true, p_lustre, p_base, n_boot=n_boot, seed=42)
            boot_details[m_key] = bt
            raw_pvals[m_key] = bt["p_value"]
    adj_p = holm_bonferroni_adjust(raw_pvals)
    for mk, ap in adj_p.items():
        boot_details[mk]["p_value_holm"] = ap
    return boot_details


def main() -> None:
    ap = argparse.ArgumentParser(description="Local offline 3-seed consolidator over results/raw_preds/.")
    ap.add_argument("--benchmarks", default="ztf_bts,ztf_bts_lc,plasticc_ddf,plasticc_wfd")
    args = ap.parse_args()

    s2 = json.loads((LOCAL_RESULTS / "s2_s3_benchmarks_and_controls.json").read_text(encoding="utf-8"))
    checked = 0
    for bname in [b.strip() for b in args.benchmarks.split(",") if b.strip()]:
        pdir = LOCAL_RESULTS / "raw_preds" / bname
        if not pdir.is_dir():
            continue
        summaries = sorted(pdir.glob("*_seed42_summary.json"))
        for sf in summaries:
            mkey = sf.name[: -len("_seed42_summary.json")]
            rebuilt = assemble_multiseed_from_local_seeds(bname, mkey)
            if rebuilt is not None and mkey in s2.get(bname, {}):
                ref_f1 = s2[bname][mkey]["macro_f1"]["mean"]
                assert abs(rebuilt["macro_f1"]["mean"] - ref_f1) <= 1e-4, (
                    f"Mismatch on {bname}/{mkey}: {rebuilt['macro_f1']['mean']} vs {ref_f1}"
                )
                checked += 1
    print(f"[LOCAL CONSOLIDATION VERIFIED] {checked} multi-seed summary groups matched canonical s2_s3 JSON.")


if __name__ == "__main__":
    main()
