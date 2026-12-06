# LUSTRE: Light-Curve Uncertainty-Stratified Token Reprogramming and Evidence Alignment for Open Language Models

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](pyproject.toml)

**LUSTRE** (*Light-Curve Uncertainty-Stratified Token Reprogramming and Evidence Alignment*) adapts compact open-weight language models (`Qwen2.5`, `Qwen3`, `Llama-3.2`; `0.5B–7B`) for real-time astronomical transient triage from irregular, heteroscedastic multi-band light curves and partially missing survey catalogs.

Rather than serializing noisy flux measurements into subword text tokens—where 31 off-the-shelf open-LLM and rendered-plot VLM configurations collapse to `Macro-F1 <= 0.1805` under ZTF's ~73% `SN Ia` base rate—LUSTRE introduces a two-tier continuous reprogramming, alignment, and conformal calibration architecture:

1. **Physics-Informed Photometric Tokenization (`PIPT`)**: Jointly encodes variable-length multi-band detections in Lupton inverse-hyperbolic-sine (`arcsinh`) flux-SNR coordinates + log-cadence lags and causal light-curve/catalog summaries, projects continuous tokens orthogonal to centered catalog-missingness indicators via thin-QR decomposition (`Proposition 1`), distills counterfactual block-dropout consistency, and anchors soft tokens to frozen astrophysical lexical prototypes.
2. **Hierarchical Prior-Decoupled Logit Adjustment (`HLA`)**: Decouples severe survey class skew simultaneously across coarse astrophysical superfamilies and fine transient classes on a single-pass `<DECISION>` representation (`1.74–13.49 ms/alert` across `0.5B–7B`).
3. **Counterfactual Pitfall-Verified Alignment (`CPVA`)**: Aligns selective Tier-2 natural-language rationales without human labels using minimally edited counterfactual preference pairs audited by our deterministic four-axis `PhysicsResponseValidator` (`PRV`: measurement fidelity, morphological consistency, astrophysical impostor immunity, and missingness invariance).
4. **Disguise-Aware Conformal Triage Calibration (`DCTC`)**: Intersects class-conditional and missingness-stratum empirical quantiles via a standardized Max-Mondrian rule for finite-sample simultaneous group coverage under exchangeability (`Proposition 2`), paired with Ledoit-Wolf shrinkage Mahalanobis distance and hierarchical coarse-vs.-fine logit-energy conflict scoring for out-of-taxonomy anomaly discovery.

---

## Key Empirical Highlights (`Suites S0–S9`)

Evaluated across **four cryptographically frozen benchmarks (`62,290` unique survey alerts; `72,840` benchmark evaluations including pure-photometry `ZTF-BTS-LC`)** against **12 external baseline families** and **5 diagnostic Killer Controls (`K1–K5`)** (`3` seeds + `10,000x` paired bootstrap Holm-Bonferroni $p$-values + `5`-fold stratified OOF CV on `10,497` ZTF-BTS transients):

| Benchmark | Split / Scale | LUSTRE (1.5B, 3-seed) Macro-F1 | LUSTRE WSCC ($1-\alpha=0.90$) | ZTF / Survey OOD AUROC | Highlights & Comparisons |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **ZTF-BTS** | `7,347` tr / `1,575` val / `1,575` te + `53` OOD (`N=10,550`) | `0.8180 ± 0.0212` | **`0.9267`** | **`0.8486 ± 0.0140`** (`0.8579` 5-fold CV) | `+27.30` pts over `Text-QLoRA DPO` (`0.5450`) & `+27.62` over `Time-LLM` (`0.5418`); scales ($s=42$) to **`0.8427`** (`Qwen3-4B`) & **`0.8496`** (`Qwen2.5-7B`); `PVPR-Strict = 0.9532` (unanchored) / **`0.9949`** (Tier-2 header-anchored) |
| **ZTF-BTS-LC** | `10,550` alerts (all 4 catalog blocks masked) | `0.6797 ± 0.0013` | **`0.9551`** | `0.7384 ± 0.0135` | `+22.26` pts over `Text-QLoRA SFT` (`0.4571`); `+24.42` pts over `Time-LLM` (`0.4355`) |
| **PLAsTiCC-DDF** | `13,447` LSST 6-band alerts (`12` classes) + `106` OOD (`N=13,553`) | `0.7641 ± 0.0232` | **`0.9093`** | `0.8261 ± 0.0044` | `+43.69` pts over `Time-LLM`; beats `Superphot+` (`0.6956`, $p_{\text{Holm}}=0.0007$) & `FLARE` (`0.6446`, $p_{\text{Holm}}<10^{-4}$); trails 28-epoch `ORACLE-GRU` (`0.8228`, `WSCC < 0.90`) |
| **PLAsTiCC-WFD** | `2,115` tr / `424` val $\to$ `35,350` WFD te + `298` OOD (`N=38,187`) | **`0.5395 ± 0.0036`** | **`0.8694`** | `0.6564 ± 0.0241` | Beats `Superphot+` (`0.5050`, $p_{\text{Holm}}=0.0324$), `ORACLE-GRU+LA` (`0.4851`, $p_{\text{Holm}}=0.0014$), & `FLARE` (`0.4846`, $p_{\text{Holm}}=0.0066$); trails marginal-conformal `AppleCiDEr-PT` (`0.5956`, `WSCC = 0.7970`) |

- **Scientific Attribution (`K2` vs. `K3a/K3b`)**: Replacing the LLM with a standalone 4-layer Transformer (`K2`) significantly degrades Macro-F1 on 3 of 4 benchmarks ($p_{\text{Holm}} \in [<10^{-4}, 0.0266]$), while `K3a/K3b` ($p_{\text{Holm}} \in [0.9212, 1.0000]$) establish cleanly that `PIPT` + deep Transformer capacity + `HLA` drives discriminative classification and pretrained open-LLM weights + LoRA + `CPVA` specifically unlock rule-verified physical rationale generation.
- **AppleCiDEr Ecosystem Compatibility**: Imports causal prefix truncation, `1.5 d` paired-color recomputation, and anonymization/leak-scanning utilities directly from [`FLARE`](https://github.com/applecider-ml/flare) and [`applecider-agents`](https://github.com/applecider-ml/applecider-agents) (linked via [`applecider-agents` PR #1](https://github.com/applecider-ml/applecider-agents/pull/1)).

---

## Repository Layout

```text
LUSTRE/
├── src/lustre/                 # Core LUSTRE library
│   ├── data.py                 # Causal light-curve loaders (via FLARE), asinh features, manifests
│   ├── taxonomy.py             # Astrophysical class & superfamily definitions (ZTF & PLAsTiCC)
│   ├── blind.py                # Leak-scanning & anonymization (importing applecider_agents.core.blind)
│   ├── open_lc_eval.py         # Standalone leak-free light-curve prompt serializer & PRV loop
│   ├── tokenization.py         # PIPT dual-stream reprogrammer + Thin-QR missingness gate
│   ├── alignment.py            # HLA hierarchical logit adjustment + CPVA counterfactual pairs
│   ├── validator.py            # Deterministic 4-axis PhysicsResponseValidator (PRV)
│   ├── calibration.py          # DCTC standardized Max-Mondrian conformal + disguise OOD triage
│   ├── baselines.py            # External tree, neural, and foundation-TS baselines
│   ├── llm_baselines.py        # Open-LLM, VLM, Time-LLM, and QLoRA/DPO baselines
│   ├── trainer.py              # 4-bit NF4 QLoRA + two-tier (<DECISION> / rationale) trainer
│   └── metrics.py              # Paired bootstrap, Holm-Bonferroni, OOD, conformal metrics
├── scripts/                    # Experiment runners, consolidation, figure & LaTeX table builders
├── tests/                      # CPU unit & pipeline integrity tests (pytest)
├── results/                    # Canonical raw JSON outputs for Suites S0–S9 + SHA-256 manifests
├── figures/                    # Publication framework diagram & real-data vector PDFs/PNGs
├── paper/                      # Three complete 2027 conference manuscripts + Stage 4 audits
│   ├── icml2027/               # ICML 2027 manuscript (main.tex, main.pdf)
│   ├── kdd2027/                # KDD 2027 Research Track manuscript (main.tex, main.pdf)
│   ├── acl2027/                # ACL 2027 Long Paper manuscript (main.tex, main.pdf)
│   ├── appendix_body.tex       # Shared Appendices A–F (proofs, full tables, limitations ledger)
│   └── references.bib          # Verified BibTeX bibliography (53 entries)
└── EXPERIMENT_AUDIT.md         # ARIS Stage 3 independent code & claim audit report
```

---

## Installation & Verification

```bash
pip install -e .
pytest tests/test_core_pipeline.py -q
```

Regenerate all publication vector figures and LaTeX tables directly from `results/*.json`:

```bash
python scripts/generate_paper_figures.py
python scripts/generate_latex_tables.py
```

---

## Manuscripts

Compiled camera-clean anonymous review PDFs are located at:
- **ICML 2027**: [`paper/icml2027/main.pdf`](paper/icml2027/main.pdf)
- **KDD 2027**: [`paper/kdd2027/main.pdf`](paper/kdd2027/main.pdf)
- **ACL 2027**: [`paper/acl2027/main.pdf`](paper/acl2027/main.pdf)
