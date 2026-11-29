# Research Contract — LUSTRE

## Frozen Scope & Integrity Commitments

1. **Primary Scientific Claim**:
   Off-the-shelf open-weight LLMs fail on raw photometric transient classification due to *Evidence Discretization Blindness*, *Context Pitfall Hallucination*, and *Disguised Overconfidence* (quantified via our deterministic 4-axis Physics Response Validator `PRV`). Reprogramming open-weight LLMs via **LUSTRE** (`PIPT` + `CPVA` + `DCTC`) enables open models (`1.5B`–`8B`) to surpass specialized astronomical classifiers (`FLARE`, `AppleCiDEr-PT`, `ATAT`, `ORACLE-GRU`, `ALeRCE-BRF`) and top-venue time-series foundation/reprogramming models (`Time-LLM`, `Chronos`, `PatchTST`, `MOMENT`) in Macro-$F_1$, rare-class (`SLSN`, `TDE`) recovery, worst-class conformal coverage, physical rationale verification (`PVPR`), and out-of-taxonomy anomaly discovery.

2. **Frozen Data Splits & Anti-Leakage Rules**:
   - `ZTF-BTS` (`10,550` total objects): Official stratified `train.csv` (`7,347`), `val.csv` (`1,575`), `test.csv` (`1,575`), `anomaly.csv` (`53`), plus 5-fold stratified CV on the `10,497` in-taxonomy events matching `FLARE` (`arXiv:2610.30656`).
   - Strict causal truncation at observation horizons $h \in \{5, 10, 20, 50, 100\}$ days from first detection $t_0$: all light-curve features and cross-band colors (`g_r`, `r_i`) are recomputed strictly from detections in $[t_0, t_0 + h]$ (`recompute_colors`), never read from full-curve precomputed tables.
   - Spectroscopic redshift (`z_spec`) is **strictly excluded** from all photometric inputs (`FLARE` leak-free protocol).
   - Every text prompt or rationale input to an open LLM is audited with `applecider_agents.core.blind.leak_scan` (`ZTF/AT/SN/TNS` IDs stripped, `RA/Dec` stripped, calendar MJDs $40000 < |x| < 70000$ converted to relative days $t - t_0 \ge 0$).

3. **Zero Toy / Subsampling Rule (`e:\AGENTS.md`)**:
   - Every reported table and figure in the paper and supplement is computed on the **complete frozen benchmark splits** (`10,550` ZTF objects; full unblinded `PLAsTiCC-DDF` and `PLAsTiCC-WFD` evaluation cohorts).
   - Multi-seed / 5-fold uncertainty (`mean ± std` + paired bootstrap $p$-values) is reported honestly.
   - Any regime where a specialized baseline remains competitive (e.g., ultra-low CPU-only sub-millisecond tabular inference latency of LightGBM vs. GPU open-LLM inference, or 0.5B tiny-backbone capacity ceiling) is reported transparently in the Appendix without hiding or cherry-picking.
