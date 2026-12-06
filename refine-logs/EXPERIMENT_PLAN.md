# EXPERIMENT PLAN — LUSTRE (Frozen Pre-Execution Protocol)

## 1. Frozen Benchmarks (4 Full Benchmarks, Zero Subsampling Caps)

1. **Benchmark 1 — `ZTF-BTS` (`10,550` Real ZTF Transients)**:
   - `10,497` spectroscopically confirmed events across 6 classes (`SN Ia` 7,159; `SN CC` 2,559; `CV` 304; `AGN` 251; `SLSN` 156; `TDE` 68) on official stratified `7,347 / 1,575 / 1,575` split (3 seeds) AND 5-fold stratified CV (`10,497` OOF predictions).
   - `53` out-of-taxonomy hold-out events reported both overall (`All OOD = 53`) and broken into **`Novel Extragalactic (16)`** (`LBV` 6, `LRN` 4, `ILRT` 3, `Ca-rich` 2, `FBOT` 1 `AT2018cow`) vs. **`Galactic Classical Novae (37)`**.
   - Evaluated across 5 strictly causal prefixes $h \in \{5, 10, 20, 50, 100\}$ days (`recompute_colors` enforced; causal `M_pseudo` recomputed from prefix peak; `include_full_parquet_at_100d=False` for strict causal parity, plus separate `FLARE-Official-Parquet` reference row).
2. **Benchmark 2 — `ZTF-BTS-LC` (Pure Photometry, Survey-Block Missingness, & Adversarial Shortcut Inversion)**:
   - Evaluates all `10,550` ZTF objects under pure $(g, r, i)$ photometry (`0/4` context blocks), progressive **Survey-Block Missingness** (`0, 1, 2, 3, 4` semantic blocks dropped from `{host, photoz, gaia_wise, ps1_pos}`), and an **Adversarial Missingness-Prior Inversion Test** (occluding host/photo-$z$ on extragalactic supernovae while retaining context on Galactic `CV`/nuclear `AGN` to directly test `Proposition 1`).
3. **Benchmark 3 — `PLAsTiCC-DDF` (LSST 6-Band Deep Drilling Fields + Exotic OOD)**:
   - Full quality-passing unblinded Zenodo `PLAsTiCC` DDF cohort (`test_01`, `ddf_bool == 1`), preserving all **12 distinct training classes** (`SNIa`, `SNIa-91bg`, `SNIax`, `SNII`, `SNIbc`, `SLSN-I`, `TDE`, `AGN`, `M-dwarf`, `EB`, `Mira`, `RRL`) + signed-asinh pre-explosion baselines + official **PLAsTiCC Weighted Log-Loss**, plus OOD evaluation split into **Held-Out Rare (`Kilonova [64]`, `uLens-Single [6]`)** and **True Unseen Class-99 (`uLens-Binary [991]`, `ILOT [992]`, `CaRT [993]`, `PISN [994]`)**.
4. **Benchmark 4 — `PLAsTiCC-WFD` Selection-Bias Transfer (`Train-Biased -> Unbiased WFD & DDF`)**:
   - Trains strictly on spectroscopically biased bright `PLAsTiCC-Train` and evaluates zero-shot transfer + `DCTC` calibration on unbiased Wide-Fast-Deep (`test_02`, `ddf_bool == 0`, frozen SHA-256 manifest) and `DDF` (`test_01`) streams.

---

## 2. External Baselines (12 Frameworks) + 5 Mandatory Killer Controls

### A. 12 External Baselines
1. **`FLARE`** (Sasli et al., 2026; LightGBM hierarchical `bts6` full context & LC-only + IForest/GMM anomaly detector).
2. **`AppleCiDEr-PT`** (Junell et al., 2025; irregular multi-band Photometric Transformer + metadata fusion).
3. **`ATAT`** (Cabrera-Vives et al., 2024; Astronomical Transformer for Time Series and Tabular Data).
4. **`ORACLE-GRU`** (Shah et al., 2025; hierarchical coarse-to-fine recurrent photometric classifier).
5. **`ALeRCE-BRF` / `Superphot+`** (Förster et al., 2021; de Soto et al., 2024; Balanced Random Forest + parametric supernova fit classifier).
6. **`Time-LLM`** (Jin et al., ICLR 2024; patch-reprogrammed LLM baseline).
7. **`Chronos-Bolt`** (Ansari et al., TMLR 2024/2025; pretrained time-series foundation backbone + multimodal head).
8. **`PatchTST`** (Nie et al., ICLR 2023; channel-independent patched Transformer).
9. **`MOMENT`** (Goswami et al., ICML 2024; patched time-series foundation encoder).
10. **`Zero-Shot & Few-Shot CoT Open LLMs`** (`Qwen2.5-0.5B/1.5B/3B/7B`, `Qwen3-0.6B/1.7B/4B/8B`, `Llama-3.2-1B/3B` on raw photometry vs. causal summary prompts).
11. **`Rendered Plot VLMs` (`Qwen2.5-VL-7B`, `Qwen3-VL-8B`)**.
12. **`Vanilla Text-QLoRA SFT` & `Vanilla Text-DPO`** (serialized light-curve fine-tuning of open LLMs without `PIPT`/`CPVA`/`DCTC`).

### B. 5 Killer Controls (Isolating Representation, Backbone Priors, Loss Parity, and Calibration)
- **Control K1 (`FLARE + HLA + DCTC` & `ATAT + HLA + DCTC`)**: Applies identical prior logit adjustment + Standardized Max-Mondrian Conformal + Mahalanobis/Energy OOD post-hoc onto `FLARE` and `ATAT`.
- **Control K2 (`PIPT + Standalone Transformer [No LLM]`)**: Trains `PIPT` + a 4-layer Transformer head directly under $\mathcal{L}_{\mathrm{HLA}} + \mathcal{L}_{\mathrm{PIPT}} + \text{DCTC}$ (Tan et al., NeurIPS 2024 LLM-necessity test).
- **Control K3 (`LUSTRE [Random-Init Backbone]` & `LUSTRE [Frozen-LLM Unconstrained Soft-Prompt]`)**: Isolates pretrained open-LLM weights and physics-prototype lexical grounding $E_{\mathcal{V}_{\mathrm{phys}}}$.
- **Control K4 (`FLARE-to-Open-LLM` QLoRA Neuro-Symbolic Verifier)**: Feeds `FLARE` probabilities + top features + photometry into a QLoRA-tuned open LLM.
- **Control K5 (`+Logit Adjustment` Loss Parity across Neural Baselines)**: Evaluates `AppleCiDEr-PT`, `ATAT`, `PatchTST`, `MOMENT`, and `Time-LLM` with matched logit-adjusted loss.

---

## 3. Metrics (11 Locked Metrics) & Statistical Protocol

1. **Macro-$F_1$** (primary headline metric)
2. **Balanced Accuracy (`BalAcc`)**
3. **Rare-Class $F_1$ (`SLSN` $F_1$, `TDE` $F_1$, Rare Macro-$F_1$)**
4. **Macro AUPRC**
5. **PLAsTiCC Official Weighted Log-Loss** (on Benchmarks 3 & 4)
6. **Expected Calibration Error (`ECE`)** & **Brier Score**
7. **Worst-Class Conformal Coverage (`WCC@90%`)**
8. **Worst-Stratum Conformal Coverage (`WSCC@90%`)** across $(h_b, m_b)$ strata (`Proposition 2` check)
9. **Mean Conformal Set Size (`|C|@90%`)**
10. **Out-of-Taxonomy `AUROC`, `AUPR-OOD`, `TPR@1%/5%FAR`, & Active Discovery Yield @ Budget $B \in \{25, 50, 100, 150, 250\}$**
11. **Strict Physics Verification Pass Rate (`PVPR-Strict`) & Verified Accuracy (`PVPR@Correct`)**

- **Statistical Testing**: 5-fold stratified OOF + 3-seed test runs (`mean ± std`), 10,000x paired bootstrap 95% CIs, and Holm-Bonferroni corrected two-sided $p$-values.
- **Latency & Memory**: Profile both Tier-1 `<DECISION>` single-prefill alert throughput (ms/alert, peak VRAM) and Tier-2 full autoregressive `PRV`-verified `Report` generation.
