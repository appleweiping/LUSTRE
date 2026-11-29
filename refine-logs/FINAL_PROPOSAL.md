# FINAL PROPOSAL — LUSTRE

**Title**: `LUSTRE: Light-Curve Uncertainty-Stratified Token Reprogramming and Evidence Alignment for Open Language Models`

---

## 1. Executive Thesis

Off-the-shelf open-weight language models (`Qwen2.5`, `Qwen3`, `Llama-3.2`) fail systematically when asked to classify real astronomical transients from raw multi-band photometry due to three coupled bottlenecks quantified by our deterministic 4-axis **Physics Response Validator (`PRV`)**:
1. **Evidence Discretization Blindness**: Subword text serialization fractures continuous irregular arrival times $\Delta t_j$, asynchronous passband offsets, and heteroscedastic flux error bars $\sigma_j$.
2. **Context Pitfall Hallucination**: Models latch onto spurious catalog correlations—mistaking host photo-$z$ outliers ($M_{\mathrm{pseudo}} < -21$, where $99\%$ of fast/red ZTF events are `SN Ia`/`SN CC` rather than `SLSN`) or class-dependent catalog missingness (`missing host -> CV`) for physical signatures.
3. **Disguised Overconfidence**: Standard cross-entropy / SFT collapses `105:1` rare classes (`SLSN`, `TDE`), under-covers minority/early-epoch strata, and commits with near-unity confidence on disguised out-of-taxonomy transients (`FBOT`, `ILRT`, `LRN`, `Ca-rich`, `Kilonova`).

**LUSTRE** resolves these three bottlenecks through a mathematically coupled 3-module architecture (`PIPT` $\to$ `CPVA` $\to$ `DCTC`) audited by `PRV`, turning `1.5B`–`8B` open-weight LLMs into calibrated, leak-free scientific classifiers that surpass specialized domain pipelines (`FLARE`, `AppleCiDEr-PT`, `ATAT`, `ORACLE-GRU`, `ALeRCE-BRF`, `Superphot+`) and top-venue time-series foundation models (`Time-LLM`, `Chronos-Bolt`, `PatchTST`, `MOMENT`).

---

## 2. Tightly Coupled Architecture & Equations

### Module 1: Physics-Anchored Irregular Photometric Tokenization (`PIPT`)
Given a causal light-curve prefix $X_{\mathrm{LC}}^{\le h} = \{(t_j, b_j, f_j, \sigma_j)\}_{j : t_j \le h}$ and partially observed external context $(c_{\mathrm{obs}}, m) = (c^* \odot m, m) \in \mathbb{R}^{d_c} \times \{0, 1\}^{d_c}$:
- **Heteroscedastic Continuous-Time Stream**: Encodes continuous relative times $t_j - t_0$, global and same-band inter-arrival gaps $(\Delta t_j, \Delta t_{j, b_j})$, signed inverse-hyperbolic-sine luptitudes $\mu_j = \mathrm{asinh}(f_j / 2\sigma_j)$, log-SNR weights $\log(1 + |f_j|/\sigma_j)$, upper-limit indicators $\mathbb{I}[f_j/\sigma_j < 3]$, and strictly causal prefix paired colors (`recompute_colors`) via continuous Fourier time embeddings, multi-scale dilated causal convolutions, and SNR-gated cross-band attention into patch states $H_{\mathrm{LC}} \in \mathbb{R}^{M_{\mathrm{seq}} \times d_h}$.
- **Missingness-Orthogonal Context Projection**: Let $\tilde{m} = m - \hat{\mu}_m^{\mathrm{train}}$ be centered block-missingness indicators embedded into nuisance basis $Q_M \in \mathbb{R}^{d_h \times r_M}$ ($Q_M^\top Q_M = I_{r_M}$) via thin QR decomposition. `PIPT` projects raw context representations orthogonally out of the missingness subspace:
  $$z_{\mathrm{ctx}}(c_{\mathrm{obs}}, m) = \Pi_{\mathcal{U}_M^\perp}\!\big(\phi_\theta(c_{\mathrm{obs}}, m)\big), \qquad \Pi_{\mathcal{U}_M^\perp} = I - Q_M Q_M^\top,$$
  regularized by cross-covariance suppression and counterfactual block sub-mask ($m' \preceq m$) Jensen-Shannon invariance:
  $$\mathcal{L}_{\mathrm{PIPT}} = \big\|\widehat{\mathrm{Cov}}(z_{\mathrm{ctx}}, \tilde{m})\big\|_F^2 + \lambda_{\mathrm{cf}}\,\mathbb{E}_{m' \sim q(\cdot \mid m)}\!\Big[\mathrm{JS}\big(p_\Theta(\cdot \mid H_{\mathrm{LC}}, z_{\mathrm{ctx}}(c_{\mathrm{obs}}, m)),\, p_\Theta(\cdot \mid H_{\mathrm{LC}}, z_{\mathrm{ctx}}(c_{\mathrm{obs}}, m'))\big)\Big].$$
- **Physics-Prototype Lexical Grounding**: Both $H_{\mathrm{LC}}$ and $[z_{\mathrm{func}}(X_{\mathrm{LC}}^{\le h}); z_{\mathrm{ctx}}]$ cross-attend onto frozen **physics-anchored vocabulary embeddings** $E_{\mathcal{V}_{\mathrm{phys}}} = W_{\mathrm{emb}}[\mathcal{V}_{\mathrm{phys}}] \in \mathbb{R}^{V_p \times d_{\mathrm{LLM}}}$ of the open LLM:
  $$Z_{\mathrm{PIPT}}(x) = \mathrm{Softmax}\!\left(\frac{Q(x) E_{\mathcal{V}_{\mathrm{phys}}}^\top}{\sqrt{d_k}}\right) E_{\mathcal{V}_{\mathrm{phys}}} \in \mathbb{R}^{(M_{\mathrm{seq}} + M_{\mathrm{ctx}}) \times d_{\mathrm{LLM}}}.$$

### Module 2: Counterfactual Pitfall-Verified Alignment (`CPVA`)
`CPVA` appends a dedicated `<DECISION>` token immediately after `[Z_PIPT(x); Prompt_anon]`, yielding single-prefill hidden state $h_{\mathrm{dec}}(x) \in \mathbb{R}^{d_{\mathrm{LLM}}}$, followed by autoregressive generation of physical rationale $r$:
- **Two-Level Hierarchical Logit Adjustment ($\mathcal{L}_{\mathrm{HLA}}$)**: Coarse progenitor logits $\ell_g(x) = u_g^\top h_{\mathrm{dec}}(x)$ and within-family fine logits $\ell_{y \mid g}(x) = v_y^\top h_{\mathrm{dec}}(x)$ (initialized from lexical class unembeddings) optimize prior-adjusted hierarchical cross-entropy with training priors $(\pi_g, \pi_{y \mid g})$:
  $$\mathcal{L}_{\mathrm{HLA}}(x, y) = -\log \frac{e^{\ell_{g(y)}(x) + \tau_1 \log \pi_{g(y)}}}{\sum_{g'} e^{\ell_{g'}(x) + \tau_1 \log \pi_{g'}}} - \log \frac{e^{\ell_{y \mid g(y)}(x) + \tau_2 \log \pi_{y \mid g(y)}}}{\sum_{y' \in \mathcal{Y}_{g(y)}} e^{\ell_{y' \mid g(y)}(x) + \tau_2 \log \pi_{y' \mid g(y)}}}.$$
  At inference, balanced posterior scores $s_y(x) = \ell_{g(y)}(x) + \ell_{y \mid g(y)}(x)$ achieve Bayes-optimal balanced/macro classification in a **single `<DECISION>` prefill forward pass (~2–4 ms/alert batched)**.
- **`PRV`-Margin Counterfactual Preference Alignment**: Conditioned on the **exact same `PIPT` prefix $Z_{\mathrm{PIPT}}(x)$**, LoRA adapters optimize a `PRV`-weighted preference margin contrasting verified physical rationales $r^+$ against minimally edited counterfactual pitfall negatives $r^-$ ($M_{\mathrm{pseudo}} < -21$ photo-$z$ impostors, nuclear-offset `TDE` confusions, missingness shortcuts, and morphological inversions):
  $$\mathcal{L}_{\mathrm{CPVA}} = \mathcal{L}_{\mathrm{HLA}} + \lambda_{\mathrm{PIPT}}\mathcal{L}_{\mathrm{PIPT}} - \lambda_{\mathrm{DPO}}\,\mathbb{E}_{(x, r^+, r^-)}\!\left[\Delta_{\mathrm{PRV}}(r^+, r^-) \log \sigma\!\left(\beta \log \frac{\pi_\Theta(r^+ \mid Z_{\mathrm{PIPT}}(x))}{\pi_{\mathrm{ref}}(r^+ \mid Z_{\mathrm{PIPT}}(x))} - \beta \log \frac{\pi_\Theta(r^- \mid Z_{\mathrm{PIPT}}(x))}{\pi_{\mathrm{ref}}(r^- \mid Z_{\mathrm{PIPT}}(x))} - \gamma_{\mathrm{pit}}\right)\right].$$

### Module 3: Disguise-Aware Conformal & Triage Calibration (`DCTC`)
- **Bias Removal (`PIPT`) vs. Heteroscedastic Entropy Calibration (`DCTC`)**: While `PIPT` removes spurious *directional bias* from missingness shortcuts, early horizons ($h=5\text{d}$) and missing host catalogs ($m=0$) still carry higher irreducible *Bayes conditional entropy* $H(Y \mid X_{\mathrm{LC}}^{\le h}) \ge H(Y \mid X_{\mathrm{LC}}^{\le 100}, C^*)$. `DCTC` standardizes prior-balanced nonconformity scores $\tilde{s}(x, y) = (1 - p_{\mathrm{HLA}}(y \mid x)) / \hat{\sigma}_{h_b(x), m_b(x)}$ using training OOF dispersion $\hat{\sigma}_{h_b, m_b}$ and forms **Standardized Max-Mondrian Conformal Sets**:
  $$C_\alpha(x) = \Big\{ y \in \mathcal{Y} : \tilde{s}(x, y) \le \max\!\big(\hat{q}_{1-\alpha}^{\mathrm{cov}}(h_b(x), m_b(x)),\, \hat{q}_{1-\alpha}^{\mathrm{cls}}(y, h_b(x))\big) \Big\}.$$
- **Latent-Logit Cross-Family Disguise Score**: Combines normalized `<DECISION>` hidden-state tied-covariance Mahalanobis distance (`Regime I`: confident single-class impostors) with coarse-progenitor free energy + entropy (`Regime II`: cross-family physical conflicts):
  $$D(x) = \min_{y \in \mathcal{Y}} \big(\tilde{h}(x) - \hat{\mu}_y\big)^\top \widehat{\Sigma}_{\mathrm{tied}}^{-1} \big(\tilde{h}(x) - \hat{\mu}_y\big) + \lambda_F \left(-T \log \sum_{g \in \mathcal{G}} e^{\ell_g(x)/T} + \lambda_G H\!\big(p_{\mathrm{HLA}}(\mathcal{G} \mid x)\big)\right).$$

---

## 3. Formal Propositions

- **Proposition 1 (First-Order Shortcut Nullity & Interventional Missingness-Shift Risk Bound)**:
  Under `PIPT`'s thin-QR projection $z_{\mathrm{ctx}} = \Pi_{\mathcal{U}_M^\perp}\phi_\theta(c_{\mathrm{obs}}, m)$, $\mathrm{Cov}(z_{\mathrm{ctx}}, m) = 0$ identically (zero linear readout shortcut). Moreover, for any test-time interventional missingness distribution $Q = P_{do(M \sim Q_M)}$ coupled via sub-mask transition $q(m' \mid m)$, if counterfactual predictive JS divergence satisfies $\mathbb{E}[\mathrm{JS}(p_\Theta(\cdot \mid x, c^* \odot m, m),\, p_\Theta(\cdot \mid x, c^* \odot m', m'))] \le \varepsilon_{\mathrm{cf}}$, then for any $[0, 1]$-bounded classification risk $\mathcal{R}$:
  $$\big|\mathcal{R}_Q(p_\Theta) - \mathcal{R}_P(p_\Theta)\big| \le \sqrt{2 \ln 2 \cdot \varepsilon_{\mathrm{cf}}} + \Delta_{\mathrm{Bayes}}(P_M, Q_M).$$
- **Proposition 2 (Simultaneous Finite-Sample Stratum- & Worst-Class Coverage Without Rare-Cell Shattering)**:
  Assume calibration examples are exchangeable within each covariate stratum $(h_b, m_b)$ and within each class-horizon pair $(y, h_b)$ with $\min(n_{h_b, m_b}, n_{y, h_b}) \ge \lceil(1-\alpha)/\alpha\rceil$. Then `DCTC`'s Standardized Max-Mondrian prediction set $C_\alpha(X_{\mathrm{test}})$ is non-trivial ($\hat{q} < \infty$ even for rare `TDE` with $n_{\mathrm{val}}=10$ at $\alpha=0.10$) and satisfies **both** $\mathbb{P}(Y_{\mathrm{test}} \in C_\alpha(X_{\mathrm{test}}) \mid \Phi(X_{\mathrm{test}}) = (h_b, m_b)) \ge 1 - \alpha$ **and** $\min_{y \in \mathcal{Y}} \mathbb{P}(Y_{\mathrm{test}} \in C_\alpha(X_{\mathrm{test}}) \mid Y_{\mathrm{test}} = y, H_{\mathrm{test}} = h_b) \ge 1 - \alpha$.
