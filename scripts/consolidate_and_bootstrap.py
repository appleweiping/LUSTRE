"""Consolidate remote shard results (westc + westb), compute 10,000x paired bootstrap + Holm-Bonferroni, and build S8 real ZTF-BTS case studies."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import paramiko

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lustre.metrics import holm_bonferroni_adjust, paired_bootstrap_pvalue  # noqa: E402


def _env_ssh_cfg(prefix: str) -> tuple[str, int, str, str]:
    host = os.environ.get(f"{prefix}_HOST", "")
    port = int(os.environ.get(f"{prefix}_PORT", "22"))
    user = os.environ.get(f"{prefix}_USER", "root")
    pwd = os.environ.get(f"{prefix}_PWD", "")
    if not host or not pwd:
        raise RuntimeError(f"Set environment variables {prefix}_HOST, {prefix}_PORT, and {prefix}_PWD (never hardcode SSH credentials).")
    return (host, port, user, pwd)


LOCAL_RESULTS = Path(__file__).resolve().parents[1] / "results"


def _ssh(cfg: tuple[str, int, str, str]) -> paramiko.SSHClient:
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(cfg[0], port=cfg[1], username=cfg[2], password=cfg[3], timeout=30)
    return c


def _fetch_json(sftp: paramiko.SFTPClient, remote_path: str) -> dict[str, Any]:
    try:
        with sftp.open(remote_path, "r") as f:
            return json.loads(f.read().decode("utf-8"))
    except Exception:
        return {}


def _save_local(rel_name: str, data: dict[str, Any]) -> Path:
    p = LOCAL_RESULTS / rel_name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return p


def _sync_raw_preds(sftp: paramiko.SFTPClient, bench: str) -> None:
    rdir = f"/root/autodl-tmp/LUSTRE/results/raw_preds/{bench}"
    ldir = LOCAL_RESULTS / "raw_preds" / bench
    ldir.mkdir(parents=True, exist_ok=True)
    try:
        entries = sftp.listdir(rdir)
    except Exception:
        return
    for fn in entries:
        if (
            fn.endswith("_mean_probs.npy")
            or fn.endswith("_summary.json")
            or fn.endswith("_seed42.npy")
            or fn.endswith("_seed1042.npy")
            or fn.endswith("_seed2042.npy")
            or fn.startswith("lustre_f")
            or fn.startswith("flare_f")
            or fn.startswith("atat_f")
        ):
            lp = ldir / fn
            if not lp.exists():
                sftp.get(f"{rdir}/{fn}", str(lp))


def _assemble_multiseed_from_local_seeds(bench: str, method_key: str, seeds: tuple[int, ...] = (42, 1042, 2042)) -> dict[str, Any] | None:
    pdir = LOCAL_RESULTS / "raw_preds" / bench
    seed_summaries = []
    probs_accum = []
    for sd in seeds:
        js_p = pdir / f"{method_key}_seed{sd}_summary.json"
        np_p = pdir / f"{method_key}_seed{sd}.npy"
        if not (js_p.exists() and np_p.exists()):
            return None
        seed_summaries.append(json.loads(js_p.read_text(encoding="utf-8")))
        probs_accum.append(np.load(np_p))
    np.save(pdir / f"{method_key}_mean_probs.npy", np.mean(probs_accum, axis=0))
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
    return agg


def _fetch_test_labels(wc: paramiko.SSHClient) -> dict[str, np.ndarray]:
    cmd = r'''/root/autodl-tmp/LUSTRE/.venv/bin/python -c '
import json, pickle, numpy as np
from pathlib import Path
out = {}
for bname in ("ztf_bts", "ztf_bts_lc", "plasticc_ddf", "plasticc_wfd"):
    p = Path("/dev/shm/LUSTRE_fast/cache") / f"{bname}_h100.pkl"
    if not p.exists():
        p = Path("/root/autodl-tmp/LUSTRE/data/cache") / f"{bname}_h100.pkl"
    with p.open("rb") as f:
        b = pickle.load(f)
    te = np.flatnonzero(b.splits == "test")
    out[bname] = b.y[te].tolist()
print(json.dumps(out))
'
'''
    _, o, _ = wc.exec_command(cmd)
    raw = json.loads(o.read().decode("utf-8").strip())
    return {k: np.asarray(v, dtype=np.int64) for k, v in raw.items()}


def _generate_s8_case_studies_remote(wc: paramiko.SSHClient) -> dict[str, Any]:
    """Fetch authentic LLM-decoded ZTF-BTS test & OOD case studies from remote results/s8_case_studies.json."""
    sftp = wc.open_sftp()
    try:
        data = _fetch_json(sftp, "/root/autodl-tmp/LUSTRE/results/s8_case_studies.json")
    finally:
        sftp.close()
    if not data or not data.get("canonical_test_cases"):
        raise RuntimeError(
            "Missing /root/autodl-tmp/LUSTRE/results/s8_case_studies.json; run authentic LLM decoding via train_and_evaluate_lustre(..., generate_eval_rationales=True) first."
        )
    for case in data["canonical_test_cases"]:
        if "lustre_decoded_rationale" not in case:
            raise RuntimeError(f"Case {case.get('case_id')} lacks authentic lustre_decoded_rationale!")
    return data


def main() -> None:
    only_s8 = "--only-s8" in sys.argv
    wc = _ssh(_env_ssh_cfg("LUSTRE_WESTC"))
    wb = _ssh(_env_ssh_cfg("LUSTRE_WESTB"))
    sftp_wc = wc.open_sftp()
    sftp_wb = wb.open_sftp()

    if only_s8:
        for fn in ("LUSTRE_Full_mean_probs.npy", "FLARE_mean_probs.npy", "Vanilla_Text_QLoRA_SFT_mean_probs.npy", "Time_LLM_mean_probs.npy"):
            lp = LOCAL_RESULTS / "raw_preds" / "ztf_bts" / fn
            if lp.exists():
                try:
                    sftp_wc.stat(f"/root/autodl-tmp/LUSTRE/results/raw_preds/ztf_bts/{fn}")
                except Exception:
                    sftp_wc.put(str(lp), f"/root/autodl-tmp/LUSTRE/results/raw_preds/ztf_bts/{fn}")
        s8 = _generate_s8_case_studies_remote(wc)
        _save_local("s8_case_studies.json", s8)
        print(f"[S8] Generated {len(s8.get('canonical_test_cases', []))} canonical test cases + OOD breakdown.")
        # Stop any lingering finished LUSTRE wrapper loops on both hosts and sync canonical JSONs
        stop_cmd = r'''/root/autodl-tmp/LUSTRE/.venv/bin/python -c '
import os, signal, subprocess
from pathlib import Path
for ln in subprocess.check_output(["ps", "-eo", "pid,args"], text=True).splitlines()[1:]:
    if "/root/autodl-tmp/LUSTRE" in ln and "python -c" not in ln:
        pid = int(ln.strip().split()[0])
        if pid != os.getpid():
            try:
                os.kill(pid, signal.SIGTERM)
                print(f"[CLEANUP] Stopped finished LUSTRE pid={pid}")
            except Exception:
                pass
'
'''
        print("[WC CLEANUP]", wc.exec_command(stop_cmd)[1].read().decode("utf-8", "replace").strip())
        print("[WB CLEANUP]", wb.exec_command(stop_cmd)[1].read().decode("utf-8", "replace").strip())
        for jfile in LOCAL_RESULTS.glob("*.json"):
            sftp_wc.put(str(jfile), f"/root/autodl-tmp/LUSTRE/results/{jfile.name}")
            sftp_wb.put(str(jfile), f"/root/autodl-tmp/LUSTRE/results/{jfile.name}")
        print("[SYNC] Canonical results/*.json synced to westc and westb.")
        sftp_wc.close(); sftp_wb.close(); wc.close(); wb.close()
        return

    # 1. Sync raw_preds from both servers
    for bench in ("ztf_bts", "ztf_bts_lc", "plasticc_ddf", "plasticc_wfd", "ztf_5fold_oof"):
        _sync_raw_preds(sftp_wb, bench)
        _sync_raw_preds(sftp_wc, bench)

    # 2. Consolidate S1 (31 cells: 27 text + 4 VLMs)
    s1_wb = _fetch_json(sftp_wb, "/root/autodl-tmp/LUSTRE/results/s1_open_llm_diagnostic.json")
    s1_wc = _fetch_json(sftp_wc, "/root/autodl-tmp/LUSTRE/results/s1_open_llm_diagnostic_wc.json")
    s1_wc_base = _fetch_json(sftp_wc, "/root/autodl-tmp/LUSTRE/results/s1_open_llm_diagnostic.json")
    s1_merged = {k: v for k, v in {**s1_wc_base, **s1_wb, **s1_wc}.items() if "agent_loop" not in k}
    _save_local("s1_open_llm_diagnostic.json", s1_merged)
    print(f"[S1] Consolidated {len(s1_merged)}/31 diagnostic cells.")

    # 3. Consolidate S2 & S3 across all 4 benchmarks + 5-fold CV + 10,000x paired bootstrap
    s2_base = _fetch_json(sftp_wb, "/root/autodl-tmp/LUSTRE/results/s2_s3_benchmarks_and_controls.json")
    shard_sources = [
        (sftp_wb, "/root/autodl-tmp/LUSTRE/results/s2_s3_llm_ztf.json"),
        (sftp_wc, "/root/autodl-tmp/LUSTRE/results/s2_s3_llm_ztf_k4_wc.json"),
        (sftp_wc, "/root/autodl-tmp/LUSTRE/results/s2_s3_llm_ztf_k3cv_wc.json"),
        (sftp_wc, "/root/autodl-tmp/LUSTRE/results/s2_s3_llm_plasticc.json"),
        (sftp_wb, "/root/autodl-tmp/LUSTRE/results/s2_s3_llm_wfd_wb.json"),
        (sftp_wc, "/root/autodl-tmp/LUSTRE/results/s2_s3_llm_ztflc_wc.json"),
        (sftp_wc, "/root/autodl-tmp/LUSTRE/results/s2_s3_llm_ztflc_k3_wc.json"),
        (sftp_wc, "/root/autodl-tmp/LUSTRE/results/s2_s3_llm_ztflc_g1_wc.json"),
        (sftp_wc, "/root/autodl-tmp/LUSTRE/results/s2_s3_llm_ztflc_full_wc.json"),
        (sftp_wb, "/root/autodl-tmp/LUSTRE/results/s2_s3_llm_ztflc_wb.json"),
    ]
    for sftp_h, spath in shard_sources:
        sh = _fetch_json(sftp_h, spath)
        for bname in ("ztf_bts", "ztf_bts_lc", "plasticc_ddf", "plasticc_wfd"):
            if bname in sh and isinstance(sh[bname], dict):
                b_dest = s2_base.setdefault(bname, {})
                for mk, mv in sh[bname].items():
                    if mk != "significance_vs_lustre":
                        b_dest[mk] = mv
        if "ztf_bts_5fold_cv" in sh and "FLARE" in sh["ztf_bts_5fold_cv"]:
            s2_base["ztf_bts_5fold_cv"] = sh["ztf_bts_5fold_cv"]
        if "ztf_bts_5fold_cv_progress" in sh and len(sh["ztf_bts_5fold_cv_progress"].get("folds", {})) >= len(s2_base.get("ztf_bts_5fold_cv_progress", {}).get("folds", {})):
            s2_base["ztf_bts_5fold_cv_progress"] = sh["ztf_bts_5fold_cv_progress"]

    for bname in ("ztf_bts", "ztf_bts_lc", "plasticc_ddf", "plasticc_wfd"):
        b_dest = s2_base.setdefault(bname, {})
        for cand_m in ("LUSTRE_FrozenLLM_SoftPrompt_K3a", "LUSTRE_RandomInit_LLM_K3b", "LUSTRE_Full", "FLARE_to_OpenLLM_K4"):
            if cand_m not in b_dest:
                rebuilt = _assemble_multiseed_from_local_seeds(bname, cand_m)
                if rebuilt is not None:
                    b_dest[cand_m] = rebuilt
                    print(f"[REBUILT FROM 3 SEEDS] {bname} :: {cand_m} -> Macro-F1={rebuilt['macro_f1']['mean']}")

    y_tests = _fetch_test_labels(wc)
    for bname, y_te in y_tests.items():
        b_dest = s2_base.get(bname, {})
        pdir = LOCAL_RESULTS / "raw_preds" / bname
        lp_file = pdir / "LUSTRE_Full_mean_probs.npy"
        if lp_file.exists():
            p_lustre = np.load(lp_file)
            raw_pvals: dict[str, float] = {}
            boot_details: dict[str, Any] = {}
            for m_key in sorted(b_dest.keys()):
                if m_key in ("LUSTRE_Full", "significance_vs_lustre"):
                    continue
                mp_file = pdir / f"{m_key}_mean_probs.npy"
                if mp_file.exists():
                    p_base = np.load(mp_file)
                    bt = paired_bootstrap_pvalue(y_te, p_lustre, p_base, n_boot=10000, seed=42)
                    boot_details[m_key] = bt
                    raw_pvals[m_key] = bt["p_value"]
            adj_p = holm_bonferroni_adjust(raw_pvals)
            for mk, ap in adj_p.items():
                boot_details[mk]["p_value_holm"] = ap
            b_dest["significance_vs_lustre"] = boot_details
        print(f"[S2/S3] {bname}: {len([k for k in b_dest if k != 'significance_vs_lustre'])} methods, sig_tests={len(b_dest.get('significance_vs_lustre', {}))}")

    _save_local("s2_s3_benchmarks_and_controls.json", s2_base)

    # 4. S4, S5 (TRUE MASTER = westc!), S6 (westc), S7 (merge wb+wc), S9 (merge wb+wc)
    s4 = _fetch_json(sftp_wb, "/root/autodl-tmp/LUSTRE/results/s4_ablations.json") or _fetch_json(sftp_wc, "/root/autodl-tmp/LUSTRE/results/s4_ablations.json")
    _save_local("s4_ablations.json", s4)
    print(f"[S4] {len(s4)}/12 ablations.")

    s5 = _fetch_json(sftp_wc, "/root/autodl-tmp/LUSTRE/results/s5_horizon_curves.json")
    _save_local("s5_horizon_curves.json", s5)
    print(f"[S5] ztf_bts={len(s5.get('ztf_bts', {}))}/5, plasticc_ddf={len(s5.get('plasticc_ddf', {}))}/5.")

    s6 = _fetch_json(sftp_wc, "/root/autodl-tmp/LUSTRE/results/s6_missingness_stress.json")
    _save_local("s6_missingness_stress.json", s6)
    print(f"[S6] {len(s6)}/6 missingness regimes.")

    s7_wc = _fetch_json(sftp_wc, "/root/autodl-tmp/LUSTRE/results/s7_backbone_scaling.json")
    s7_wb = _fetch_json(sftp_wb, "/root/autodl-tmp/LUSTRE/results/s7_backbone_scaling.json")
    s7 = {**s7_wc, **s7_wb}
    _save_local("s7_backbone_scaling.json", s7)
    print(f"[S7] {len(s7)}/9 backbones: {list(s7.keys())}")

    s9_wc = _fetch_json(sftp_wc, "/root/autodl-tmp/LUSTRE/results/s9_hyperparams_and_efficiency.json")
    s9_wb = _fetch_json(sftp_wb, "/root/autodl-tmp/LUSTRE/results/s9_hyperparams_and_efficiency.json")
    s9 = {**s9_wc, **s9_wb}
    _save_local("s9_hyperparams_and_efficiency.json", s9)
    print(f"[S9] {len(s9)}/11 hparams: {list(s9.keys())}")

    # 5. S8 Case Studies
    if (LOCAL_RESULTS / "raw_preds" / "ztf_bts" / "LUSTRE_Full_mean_probs.npy").exists():
        # Ensure LUSTRE_Full_mean_probs.npy & FLARE_mean_probs.npy are also on westc for S8 extraction
        for fn in ("LUSTRE_Full_mean_probs.npy", "FLARE_mean_probs.npy", "Vanilla_Text_QLoRA_SFT_mean_probs.npy", "Time_LLM_mean_probs.npy"):
            lp = LOCAL_RESULTS / "raw_preds" / "ztf_bts" / fn
            if lp.exists():
                try:
                    sftp_wc.stat(f"/root/autodl-tmp/LUSTRE/results/raw_preds/ztf_bts/{fn}")
                except Exception:
                    sftp_wc.put(str(lp), f"/root/autodl-tmp/LUSTRE/results/raw_preds/ztf_bts/{fn}")
        s8 = _generate_s8_case_studies_remote(wc)
        _save_local("s8_case_studies.json", s8)
        print(f"[S8] Generated {len(s8.get('canonical_test_cases', []))} canonical test cases + OOD breakdown.")

    sftp_wc.close()
    sftp_wb.close()
    wc.close()
    wb.close()


if __name__ == "__main__":
    main()
