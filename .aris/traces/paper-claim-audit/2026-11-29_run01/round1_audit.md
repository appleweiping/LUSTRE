# ARIS Stage 4 Paper Claim Audit — Round 1 Trace

- **Subagent ID**: `16f5d951-e7fd-4bb8-a170-4f3917724276`
- **Role**: `ARIS Stage 4 Paper Claim Auditor`
- **Timestamp**: `2026-11-29T11:05:24Z`
- **Context Policy**: `fresh` (zero prior context; read only `.tex` files and raw `.json` result files)
- **Round 1 Verdict**: `FAIL` (`reason_code: claim_mismatch`, Score `6.2/10`; `1,104 exact_match`, `96 rounding_ok`, `6 ambiguous_mapping`, `18 missing_evidence`, `9 mismatch` across `1,233` unique claims/cells)

## Actionable Remediation Items (All Queued for Immediate Fix + Round-2 Zero-Context Re-Audit)
1. Locate exact Suite S5 JSON file in `E:\LUSTRE\results\` (`ME-1..10`) and verify all 10 S5 numbers; ensure `frozen_benchmarks_manifest.json`, `s8_case_studies.json`, and `s9_hyperparams_and_efficiency.json` include exact verifiable class counts (`ME-15..18`), `ZTF21acjbedo` `photo_z`/`m_pseudo` (`ME-14`), and measured baseline latency/VRAM (`ME-11..13`).
2. Fix `MM-1`: `+27.3--43.2` -> `+22.3--43.7` pts vs unadjusted end-to-end `Text-QLoRA SFT/DPO` and `Time-LLM` (`+21.1--45.7` across all end-to-end text/Time-LLM variants including `+LA`, noting decoupled `FLARE->OpenLLM K4` separately).
3. Fix `MM-2`: `1.33--1.41 classes` -> `1.33--1.41` classes on full-context ZTF-BTS and PLAsTiCC-DDF (`2.61` on pure-photometry ZTF-BTS-LC).
4. Fix `MM-3`: `+10.00 to +18.51` -> `+4.95` to `+18.51` points across 2--4 dropped blocks (`+10.00`, `+4.95`, `+18.51`).
5. Fix `MM-4`: KDD `1.74--13.49 ms/alert` (`6.71 ms` / `5.36e5 alerts/hr` at `1.5B`; `7.30 ms` / `4.93e5 alerts/hr` at `7B`).
6. Fix `MM-5`: `tab:app_cv_s7` `5-Fold CV: LUSTRE (1.5B)` Tier-1 latency `6.71` -> `7.08` ms/alert (exact 5-fold mean from `s2_s3_benchmarks_and_controls.json`).
7. Fix `MM-6` & `MM-7` & `AM-4`: `62,287` -> `62,290` unique alerts (`72,840` total benchmark instances); PLAsTiCC-DDF `13,447` across 12 classes + `106` exotic OOD ($N=13,553$); PLAsTiCC-WFD `2,115` train / `424` val / `35,350` test + `298` OOD ($N=38,187$).
8. Fix `MM-8`: Single-seed variance `~0.01--0.052` (`0.7864--0.8382` across identical default $s=42$ runs prior to `is_update_boundary`), disclosing `lora_r_16 = 0.7864` alongside `m_seq_12 = 0.8382`.
9. Fix `MM-9`: `table_s8_rationales.tex` `ZTF22aaigqsr` PRV note -> `unparsable class; text also confuses span->z`.
10. Fix `AM-1..5`: Clarify decimal GB (`10^3 MB`), report empirical `worst_class_coverage` (`WCC`) alongside `WSCC` in Appendix C, note full-retrain protocol in `table_ablations.tex` caption, and specify Mode-ii `112.34` ms (`111.75` ms Mode-i 3-seed).
