# Experiment Audit Report — LUSTRE

**Date**: 2026-11-29
**Auditor**: Native Antigravity `aris-reviewer` (`b91b7d9d-d441-4d39-ac73-1a93ddcda122`, Round 3 Final Verification, read-only disk inspection)
**Project**: `LUSTRE: Light-Curve Uncertainty-Stratified Token Reprogramming and Evidence Alignment for Open Language Models`

## Overall Verdict: PASS (`9.2 / 10`, `ready`)

## Integrity Status: `pass`

## Checks (`A–F`)

### A. Ground Truth Provenance: `PASS`
- Zero `y_true` or `z_spec` leakage across data ingestion (`src/lustre/data.py`), feature extraction (`src/lustre/features.py`), missingness-orthogonal token reprogramming (`src/lustre/tokenization.py`), `HLA`/`CPVA` (`src/lustre/alignment.py`), `DCTC` conformal/OOD calibration (`src/lustre/calibration.py`), `PhysicsResponseValidator.validate()` (`src/lustre/validator.py:115-317`), or Tier-2 observed-header-anchored decoding (`src/lustre/trainer.py:244-258, 677-708`, which conditions strictly on Tier-1 predicted `hla_b["probs"]` + causal `lc_summary`).

### B. Score Normalization: `PASS`
- All classification probabilities lie on the raw probability simplex; conformal sets are unrescaled indicator matrices; out-of-taxonomy anomaly scores use training-split-only median/IQR standardization (`src/lustre/calibration.py`). Zero test-split min/max/mean normalization.

### C. Result File Existence & Exact Number Match: `PASS`
- All `S0–S9` JSONs in `results/`, `.aris/claims.json` (`26` claims), and BOM-free `.aris/evidence_precheck.json` (`26/26 verified`) exist and match `NARRATIVE_REPORT.md` digit-for-digit (`PLAsTiCC-DDF wLogLoss = 0.7439 ± 0.1756`, `Superphot_Plus wLogLoss = 1.4154`, `PLAsTiCC-WFD wLogLoss = 1.1909 ± 0.0396`, `FLARE_HLA_DCTC_K1 p_Holm = 0.0360`, `S1 few_shot_cot OOD AUROC in [0.3738, 0.5903]` with matched `max_len=960`, `S8 AT2018cow = 96.13`th anomaly percentile, Tier-2 `PVPR-Strict = 0.9949`).
- Plaintext SSH credentials and stale template helpers removed (`scripts/consolidate_and_bootstrap.py:18-25, 132-146`); standalone `S8` decoding script archived at `scripts/generate_s8_case_studies.py`.

### D. Dead Code Detection: `PASS`
- All `8/8` metric functions in `src/lustre/metrics.py` are called in `scripts/run_experiments.py` and `scripts/consolidate_and_bootstrap.py`; `Superphot_Plus` stochastic subsampling (`std > 0`) is active across all 4 benchmarks.

### E. Scope Assessment: `PASS`
- Full frozen cohorts (`ZTF-BTS: 10,550`, `ZTF-BTS-LC: 10,550`, `PLAsTiCC-DDF: 13,553`, `PLAsTiCC-WFD: 38,187`), 3-seed evaluation + 5-fold stratified OOF CV (`10,497`), 10,000x paired bootstrap with Holm-Bonferroni correction across 12 external families + 5 Killer Controls (`K1–K5`), and full scope qualification for all competitive baselines and ablations.

### F. Evaluation Type Classification: `PASS`
- Hybrid `real_gt` (`ZTF-BTS` spectroscopic BTC labels), interventional missingness shift on `real_gt` (`ZTF-BTS-LC`, `Suite S6`), `official_simulation_challenge_gt` (`PLAsTiCC-DDF`, `PLAsTiCC-WFD`), and `programmatic_rule_verifier` (`PVPR-Strict` via `PhysicsResponseValidator`).

## Claim Impact (`C1–C5`)
- **Claim C1** *(Open-LLM / VLM / Agent Diagnostic Failure Taxonomy)*: `supported` (`YES`)
- **Claim C2** *(Multi-Benchmark Performance, `K2/K3` Attribution, & Scaling)*: `supported` (`YES`)
- **Claim C3** *(Within-LLM Missingness-Orthogonal Reprogramming, Prop. 1)*: `supported` (`YES`)
- **Claim C4** *(Max-Mondrian Conformal & Disguise OOD Triage, Prop. 2)*: `supported` (`YES`)
- **Claim C5** *(Counterfactual Rule-Verified Alignment `CPVA`)*: `supported` (`YES`)

## Six Mandatory Methodological Caveats Preserved in Paper Text & Appendices
1. **Two-Mode `PVPR-Strict` Definition (`use_observed_lead=False` vs `True`)**: `S2/S4/S7` (`use_observed_lead=False`, `PVPR-Strict = 0.9532`) evaluate unanchored continuous-prefix decoding (`z_pipt`, computed prior to adding `across`/`spanning` to `span_match`, with soft-token scalars regressing toward training means), whereas `S8` Tier-2 operator reporting (`use_observed_lead=True`, `PVPR-Strict = 0.9949` under the tightened `span_match` regex) prepends the deterministic observed `lc_summary` measurement header (`trainer.py:677-689`, satisfying Axis 1 measurement citation by construction so `PVPR-Strict` primarily audits pitfall immunity, missingness invariance, and non-contradictory continuation). Also disclose the `<DECISION>` `Final Class:` fallback (`trainer.py:709-710`) shared across fine-tuned `<DECISION>` models relative to untuned `S1` models.
2. **Rare-Class Generative `lm_head` Drift (`S8` `ZTF20acphdcg` & `ZTF22aaigqsr`)**: On `<2%` tail classes (`SLSN`, `TDE`), Tier-1 `HLA` predicts the correct rare class while the unadjusted 4-bit `1.5B` `lm_head` can drift toward majority `SN CC` mechanism phrasing (and malformed `Final Class host:...` on `ZTF20acphdcg`, reflected in `PVPR@Correct = 0.8838 < 0.9949`), motivating token-level prior-decoupled `CPVA` as future work.
3. **Architectural vs. Pretrained-LLM Attribution (`K2` vs `K3a/K3b`)**: Report `K2`, `K3a`, and `K3b` transparently (`p_Holm in [0.9212, 1.0000]` for `K3a/K3b` vs `LUSTRE_Full`), attributing primary `Macro-F1` gains to `PIPT + deep Transformer + HLA` and generative rationale alignment to `pretrained LLM + LoRA + CPVA`.
4. **Single-Seed `S7` Scaling & Co-Tenant Micro-Batch Variance (`S4–S9`)**: Label `S7` (`Qwen3-4B = 0.8427`, `Qwen2.5-7B = 0.8496`) explicitly as `seed=42` alongside 3-seed `S2` domain baselines (`ORACLE_GRU_LA_K5 = 0.8352 ± 0.0256`, `p_Holm = 0.6864`; 5-fold CV `FLARE = 0.8143` vs `LUSTRE = 0.7961`), and document the `~0.01–0.03` historical single-seed micro-batch variance prior to the `is_update_boundary` gradient-accumulation lock.
5. **Proposition 2 Finite-Sample & Exchangeability Conditions**: State $n_{\mathrm{cal}}(g) \ge \lceil(1-\alpha)^{-1}-1\rceil = 9$ and marginal exchangeability explicitly, and report DDF$\to$WFD covariate shift (`WSCC = 0.8694 < 0.90` vs marginal `AppleCiDEr-PT = 0.7970`, `Macro-F1 = 0.5956`, `wLogLoss = 1.0857`).
6. **`S1` OOD Dict Schema Note**: The 9 refreshed `few_shot_cot` `ood` dicts in `s1_open_llm_diagnostic.json` use key `"novel_ood"` (`n_ood=16`) whereas zero-shot cells use `"tier_novel"` (`n_ood=16`); downstream scripts read `ood.get("tier_novel") or ood.get("novel_ood")`.
