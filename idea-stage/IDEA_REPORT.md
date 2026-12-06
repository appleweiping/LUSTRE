# ARIS Stage 1 — Idea Discovery & Novelty Verification Report (`LUSTRE`)

## 1. Research Mandate & Self-Interrogation Answers (Top-Venue Bar)

Before committing to a design, we explicitly answer the five top-venue scoping questions derived from analyzing `FLARE` (`arXiv:2610.30656`), `ASTRANet` (`arXiv:2607.08044`), `AppleCiDEr I & II` (`arXiv:2507.16088`, `arXiv:2510.07215`), `AstroBridge` (`arXiv:2610.36375`), `applecider-agents`, `SkyBot`, and recent `ICML / KDD / ACL` time-series + LLM papers:

1. **How many benchmarks and at what quality bar?**
   - **4 full frozen benchmarks** (zero toy subsampling or debug caps):
     1. **`ZTF-BTS` (Full Multimodal Real Survey Benchmark)**: All `10,550` spectroscopically confirmed ZTF Bright Transient Survey events (`10,497` in-taxonomy across 6 classes `SN Ia` [7,159], `SN CC` [2,559], `CV` [304], `AGN` [251], `SLSN` [156], `TDE` [68] under severe `105:1` imbalance; official stratified `7,347 / 1,575 / 1,575` split + 5-fold stratified CV; plus `53` out-of-taxonomy hold-out events: `37` classical novae + `16` novel transients `LBV` [6], `LRN` [4], `ILRT` [3], `Ca-rich` [2], `FBOT` [1, `AT2018cow`]), evaluated across causal prefixes $h \in \{5, 10, 20, 50, 100\}$ days with `recompute_colors` strictly enforced.
     2. **`ZTF-BTS-LC` (Pure Photometry & Controlled Partial-Context Stress Benchmark)**: All `10,550` ZTF events under pure irregular $(g, r, i)$ photometry (`0%` external host/archival context) and controlled context occlusion (`25%, 50%, 75%, 100%` missingness) to test missingness-shortcut immunity when catalog cross-matches fail at high redshift or Galactic plane fields.
     3. **`PLAsTiCC-DDF` (Rubin/LSST Deep Drilling Fields 6-Band Benchmark)**: Unblinded Zenodo LSST Deep Drilling Fields benchmark (`ugrizy` 6-band heteroscedastic photometry + photo-$z$ host context + exotic out-of-taxonomy hold-outs `Kilonova`, `ILOT`, `CaRT`, `PISN`).
     4. **`PLAsTiCC-WFD` Selection-Bias Transfer Benchmark**: Training on spectroscopically biased bright `PLAsTiCC` events and evaluating zero-shot / calibrated transfer on unbiased `DDF` & `WFD` (Wide-Fast-Deep) streams under simultaneous cadence, SNR, redshift, and missingness shift.

2. **How many external top-venue / domain SOTA baselines?**
   - **12 distinct external frameworks** spanning all three competing paradigms:
     - *Astronomical Time-Domain SOTA (5)*: `FLARE` (Sasli et al., 2026; LightGBM full & LC-only), `AppleCiDEr-PT` (Junell et al., 2025; irregular photometric Transformer), `ATAT` (Cabrera-Vives et al., 2024; Astronomical Transformer for Time Series & Tabular Data), `ORACLE-GRU` (Shah et al., 2025; hierarchical recurrent transient classifier), `ALeRCE-BRF` / `Superphot+` (Förster et al., 2021; de Soto et al., 2024).
     - *Top-Venue Time-Series Foundation & LLM-Reprogramming Models (4)*: `Time-LLM` (Jin et al., ICLR 2024), `Chronos` / `Chronos-Bolt` (Ansari et al., TMLR 2024/2025), `PatchTST` (Nie et al., ICLR 2023), `MOMENT` (Goswami et al., ICML 2024).
     - *Open-Weight LLM & VLM Paradigms (2 families across multiple open backbones)*: `Zero-Shot & Few-Shot CoT Open LLMs` (`Qwen2.5-1.5B/3B/7B`, `Qwen3-1.7B/4B/8B`, `Llama-3.2-1B/3B`), `AppleCiDEr-Agents` Open-LLM Tool Loop (`v0.2.0`), and `Vanilla Text-QLoRA SFT` + `Vanilla Text-DPO` (serialized light-curve fine-tuning without `PIPT`/`CPVA`/`DCTC`).

3. **How many architectural components and at what quality bar?**
   - **1 deterministic Physics Response Validator (`PRV`) + 3 tightly coupled trainable/statistical components (`PIPT`, `CPVA`, `DCTC`)**, each solving a concrete failure mode revealed by our open-LLM diagnostic audit and backed by formal invariance/calibration properties:
     - *Diagnostic Validator (`PRV`)*: Audits open-LLM outputs on 4 orthogonal physical axes (*Measurement Fidelity*, *Morphological Consistency*, *Pitfall Immunity*, *Missingness Invariance*) with zero ground-truth leakage (`applecider_agents.core.blind.leak_scan`-verified).
     - *Component 1 (`PIPT` — Physics-Anchored Irregular Photometric Tokenization)*: Dual-stream continuous reprogramming combining SNR-aware continuous-time multi-band sequence tokens with **Missingness-Orthogonal Context Gates** (explicitly decoupling observed values from missingness indicators via counterfactual dropout) projected onto lexical vocabulary prototypes of the open LLM.
     - *Component 2 (`CPVA` — Counterfactual Pitfall-Verified Alignment)*: Joint LoRA adaptation combining **Logit-Adjusted Hierarchical Progenitor-to-Class Routing** (addressing `105:1` class imbalance) with **Counterfactual Pitfall Preference Alignment** (`DPO`/margin ranking over `PRV`-verified physical rationales vs. validator-rejected $M_{\mathrm{pseudo}}$ photo-$z$ and missingness shortcut trajectories).
     - *Component 3 (`DCTC` — Disguise-Aware Conformal & Triage Calibration)*: **Horizon- & Missingness-Stratified Mondrian Cross-Conformal Prediction** (provable finite-sample coverage across early/late horizons and missing/complete context strata) paired with a **Latent-Logit Cross-Family Disguise Score** (fusing open-LLM hidden-state typicality with hierarchical free energy to catch `Regime I/II` disguised anomalies where pure logit entropy fails).

4. **How many metrics and which ones?**
   - **9 rigorous metrics** covering rare-class accuracy, reasoning fidelity, calibration, set efficiency, and anomaly discovery:
     1. **Macro-$F_1$** (primary headline metric across uneven transient classes, matching `FLARE` & `ASTRANet`).
     2. **Balanced Accuracy (`BalAcc`)** (equal-weight recall across all classes).
     3. **Rare-Class $F_1$ (`SLSN` $F_1$, `TDE` $F_1$)** (high-priority scientific targets where `FLARE` drops to `0.53` on `SLSN`).
     4. **Macro AUPRC** (threshold-free precision-recall under extreme `105:1` imbalance).
     5. **Expected Calibration Error (`ECE`)** & **Brier Score** (probabilistic trustworthiness).
     6. **Worst-Class Conformal Coverage (`WCC@90%`)** (minimum empirical coverage across classes and horizons at $\alpha = 0.10$, exposing minority under-coverage of marginal conformal sets).
     7. **Mean Conformal Set Size (`|C|@90%`)** (follow-up ambiguity budget).
     8. **Out-of-Taxonomy `AUROC` & `TPR@1%FAR` (+ Active Discovery Yield @ Budget $B$)** (rare anomaly triage under realistic spectroscopic follow-up budgets).
     9. **Physics Verification Pass Rate (`PVPR`)** (fraction of generated open-LLM rationales passing all 4 deterministic `PRV` physical checks without numeric hallucination or pitfall reliance).

5. **Beyond main performance comparison and ablations, what additional experiments are mandatory for top-venue acceptance?**
   - **7 additional experimental suites**:
     1. **Open-LLM "Ask What They Think" Diagnostic Audit**: Zero-shot, Few-Shot CoT, and VLM plot-reading (`Qwen2.5-VL`, `Qwen3-VL`) across `Qwen2.5`, `Qwen3`, and `Llama-3.2` families (`0.5B`–`8B`), quantifying the 3 failure modes across all 4 `PRV` axes.
     2. **Early-Epoch Causal Horizon Curve ($h \in \{5, 10, 20, 50, 100\}$ days)**: Demonstrating early pre-peak/near-peak classification gains with strictly causal `recompute_colors`.
     3. **Context Missingness / Occlusion Stress Test (`0%, 25%, 50%, 75%, 100%` dropped)** & **Missingness-Shortcut Falsification**: Proving `Missingness-Orthogonal Context Gates` eliminate catastrophic collapse when host catalogs are absent.
     4. **Cross-Survey & Selection-Bias Transfer (`PLAsTiCC` Biased Train $\to$ Unbiased `DDF`/`WFD`)**: Validating calibration and accuracy under LSST survey shift.
     5. **Open-LLM Backbone Scaling & Cross-Family Generality (`0.5B` to `8B` across `Qwen2.5`, `Qwen3`, `Llama-3.2`)**: Showing `LUSTRE` consistently lifts every open-weight family and scales cleanly with model capacity.
     6. **Out-of-Taxonomy Disguise Regime Breakdown & Active Discovery Yield Curve ($B \in \{25, 50, 100, 150, 250\}$)**: Evaluating all `53` ZTF OOD objects (`37` novae + `16` novel transients including `AT2018cow`) and `PLAsTiCC` exotic transients (`KN`, `ILOT`, `CaRT`, `PISN`).
     7. **Hyperparameter Sensitivity ($M_{\mathrm{seq}}, \lambda_{\mathrm{CPVA}}, r_{\mathrm{LoRA}}, p_{\mathrm{drop}}$), Inference Latency / Memory Footprint Profile, and Real ZTF Qualitative Case & Honest Failure Taxonomy** (with unfavorable/tradeoff regimes documented transparently in the Appendix).

---

## 2. Literature Landscape & Structural Gap (2024–2026 Verified Works)

| Work | Venue / ID | Modality & Backbone | Key Limitation Relative to `LUSTRE` |
|---|---|---|---|
| **FLARE** (Sasli et al., 2026) | `arXiv:2610.30656` | Hand-engineered 125 features + LightGBM + IForest/GMM | Scalar black-box; `SLSN` $F_1 = 0.53$ due to $M_{\mathrm{pseudo}}$ photo-$z$ confusion; degrades to `0.72` without host context; no natural-language rationale or stratum conformal guarantee. |
| **ASTRANet** (Sasli et al., 2026) | `arXiv:2607.08044` | 1D CNN + Transformer on **spectra** + Mondrian CP | Requires expensive follow-up spectroscopy (unavailable for 99% of nightly alerts); no photometric or open-LLM reasoning capability. |
| **AppleCiDEr I** (Junell et al., 2025) | `arXiv:2507.16088` | Irregular Photometric Transformer + MoE | Closed-set neural classifier (`0.64 ± 0.03` Macro-$F_1$ photometry-only on ZTF-BTS); no open-LLM evidence generation, pitfall alignment, or OOD disguise detection. |
| **ATAT** (Cabrera-Vives et al., 2024) | `arXiv:2405.03078` | Time-modulation Transformer + Tabular Transformer | Vulnerable to class-dependent tabular missingness shortcuts and long-tail `105:1` collapse; no language reasoning or conformal OOD triage. |
| **Superphot+** (de Soto et al., 2024) | `arXiv:2403.07975` | Parametric piecewise fitting + LightGBM/MLP | Assumes smooth supernova-like single-peak templates; misfits stochastic `AGN`, recurrent `CV`, and multi-component `FBOT`/`ILRT` anomalies. |
| **AstroBridge** (Habib et al., Oct 2026) | `arXiv:2610.36375` | Literature-caption matching + Multimodal Adapter | Depends on matching known cataloged objects to published papers (impossible for newly discovered uncataloged alerts); no counterfactual pitfall alignment or calibrated rare-class/OOD triage. |
| **AstroVLBench** (Ren et al., Apr 2026) | `arXiv:2604.24589` | Evaluation of 6 frontier VLMs on plot images | Demonstrates VLMs fail severely on astronomical time-domain reasoning when reading rendered plots; offers no reprogramming or alignment solution. |
| **applecider-agents** (Sasli et al., 2026) | GitHub `v0.2.0` | OpenAI/vLLM tool-calling wrapper around FLARE/ASTRANet | Explicitly restricts LLM to summarizing frozen tool JSONs (*"the language model never does science"*); cannot improve underlying classification or inspect raw light curves directly. |
| **Time-LLM** (Jin et al., 2024) | ICLR 2024 (`2310.01728`) | Patch reprogramming of regular univariate TS into frozen LLM | Assumes uniform cadence without heteroscedastic measurement uncertainties $\sigma_j$, multi-band asynchronous passbands, or domain pitfall alignment. |
| **Chronos / Chronos-2** (Ansari et al., 2024/2025) | TMLR (`2403.07815`, `2510.15821`) | Quantized scalar bin tokenization in T5 encoder-decoder | Quantization destroys irregular $\Delta t_j$, multi-band color phase relationships, and heteroscedastic SNR weights critical for faint early-epoch transients. |

## 3. Novelty Verification (`LUSTRE`)

- **Acronym Search (`arXiv` API across `astro-ph.*`, `cs.LG`, `cs.CL`)**: `ti:"LUSTRE"` returns **0 collisions**.
- **Conceptual & Algorithmic Novelty**:
  1. **First end-to-end reprogramming and physics-verified alignment framework enabling open-weight LLMs to directly classify irregular heteroscedastic astronomical light curves at SOTA accuracy**, overturning the prevailing assumption in astronomical agent systems (`applecider-agents`) that language models cannot perform quantitative photometric inference.
  2. **Missingness-Orthogonal Photometric-Context Reprogramming (`PIPT`)**: Unlike `Time-LLM` (uniform grid patches) or `ATAT` (concatenated tabular tokens that exploit missingness shortcuts), `PIPT` couples SNR-weighted continuous-time cross-band attention with an explicit orthogonal projection gate that prevents observation-mask indicators from leaking spurious class priors into lexical prototypes.
  3. **Validator-Driven Counterfactual Pitfall Preference Alignment (`CPVA`)**: Uses a deterministic, zero-leakage 4-axis Physics Response Validator (`PRV`) to construct counterfactual hard-negative rationales (e.g., $M_{\mathrm{pseudo}} < -21$ photo-$z$ outlier hallucinations and host-missingness shortcuts) paired with logit-adjusted hierarchical progenitor routing.
  4. **Horizon- & Missingness-Stratified Conformal + Latent-Logit Disguise Triage (`DCTC`)**: Establishes finite-sample coverage guarantees stratified jointly by observation horizon and context completeness while combining open-LLM hidden-state geometry with hierarchical free energy to catch `Regime I/II` disguised out-of-taxonomy transients (`FBOT`, `ILRT`, `LRN`, `Ca-rich`, `Kilonova`).
