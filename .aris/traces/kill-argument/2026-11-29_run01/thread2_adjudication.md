# Kill-Argument Thread 2 (Independent Area-Chair Adjudication Memo)

- **Subagent ID**: `8a4dde18-7284-4c1f-9395-078cf37756bc`
- **Role**: `ARIS Stage 4 Kill-Argument Adjudicator`
- **Timestamp**: `2026-11-29T10:57:26Z`
- **Context Policy**: `fresh` (zero prior context; received only paper `.tex` files + Thread 1 verbatim attack memo)

## Verbatim Adjudication Output

### Point P_1: Pretrained LLM Weights Unnecessary for Classification (`K3b` Parity)
**Attack claim**: Randomly initialized `K3b` matches 3-seed `1.5B` LUSTRE across all four benchmarks ($p_{\mathrm{Holm}}=1.0000$), proving pretrained LLM weights do not drive transient classification accuracy despite the title and abstract framing.
**Verdict**: partially_answered
**Evidence (or lack of)**: Main Table 1 (`table_main.tex:27-28`), Section 4.3 (`icml2027/main.tex:81,205`), and Appendix D (`appendix_body.tex:92`; `tables_appendix.tex:141,208,271,332`) explicitly report `K3b` parity ($p_{\mathrm{Holm}}=1.0000$) and attribute classification to `PIPT`+deep Transformer+`HLA` while assigning pretrained weights solely to rationales. However, all three abstracts (`icml2027/main.tex:43`; `kdd2027/main.tex:29`; `acl2027/main.tex:28`) omit `K3b` parity—**unsustainable** especially once Tier-2 rationales falter (`P_4`, `P_5`).
**Severity if unresolved**: critical
**If unresolved, recommended fix**: Revise all three abstracts and introductions to state explicitly that `PIPT+HLA` achieves classification parity without pretrained LLM weights (`K3b`) and position the LLM backbone strictly as enabling aligned rationale generation.

### Point P_2: Inert Continuous Flux-Patch Stream vs. Pre-Extracted Tabular Features
**Attack claim**: Ablating the continuous asinh flux-patch stream leaves ZTF-BTS Macro-F1 unchanged ($0.8204 \to 0.8196$), whereas removing pre-extracted functionals and catalog features collapses Macro-F1 to $0.1351$, refuting raw light-curve reprogramming claims.
**Verdict**: still_unresolved
**Evidence (or lack of)**: `table_ablations.tex:10,15-16` shows removing the 12-token flux-patch stream (`icml2027/main.tex:109-118`) changes Macro-F1 by $-0.0008$ ($0.8204 \to 0.8196$) while improving WSCC ($0.9357$) and OOD AUROC ($0.8680$), whereas removing the 64 pre-extracted functionals + 34 catalog features (`appendix_body.tex:62`; residual `\mathbf{h}_{\mathrm{phys}}` in `icml2027/main.tex:131`) collapses Macro-F1 to $0.1351$. Every manuscript (`icml2027/main.tex:205`; `kdd2027/main.tex:203`; `acl2027/main.tex:172`; `appendix_body.tex:97-106`) completely ignores Row 15 in prose.
**Severity if unresolved**: critical
**If unresolved, recommended fix**: Diagnose and eliminate `\mathbf{h}_{\mathrm{phys}}` tabular-residual shortcut dominance so `\mathbf{U}_{\mathrm{seq}}` learns standalone light-curve discrimination without pre-extracted functionals $\mathbf{f}_{\le h}$, and report flux-patch ablations across `ZTF-BTS-LC` and `PLAsTiCC-DDF/WFD` in Section 4.3.

### Point P_3: Inferiority to Specialized Non-LLM Baselines and Single-Seed `7B` Headline
**Attack claim**: Non-LLM baselines beat 3-seed `1.5B` LUSTRE on ZTF-BTS 5-fold CV (`FLARE`), 4-block dropout, PLAsTiCC-DDF (`ORACLE-GRU`), and PLAsTiCC-WFD (`AppleCiDEr-PT`, $p_{\mathrm{Holm}}<10^{-4}$), while the abstract's $0.8496$ headline uses one `7B` seed.
**Verdict**: partially_answered
**Evidence (or lack of)**: Section 4.2/4.4 (`icml2027/main.tex:195,226`; `table_main.tex:3,16-17,31`) discloses single-seed `7B` ($s=42$), DDF/WFD gaps (`tables_appendix.tex:243,300`), and tree dropout superiority (`appendix_body.tex:103`), while Appendix E (`appendix_body.tex:102`; `tables_appendix.tex:343,350-352`) reports 5-fold CV Macro-F1 (`FLARE` $0.8143$ vs. $0.7961$, 95% CI $[-0.0405,-0.0001]$). **Unsustainable** in abstracts/main text (`icml2027/main.tex:43,71,196`), which tout unlabeled $0.8496$, omit WFD `AppleCiDEr-PT` ($p_{\mathrm{Holm}}<10^{-4}$), and report 5-fold OOD AUROC while burying 5-fold Macro-F1.
**Severity if unresolved**: major
**If unresolved, recommended fix**: Run 3 seeds for `Qwen2.5-7B` (or remove $0.8496$ from the abstract) and report ZTF-BTS 5-fold CV Macro-F1 and `AppleCiDEr-PT`'s WFD lead directly in the abstract and Section 4.2 alongside WSCC/OOD trade-offs.

### Point P_4: Programmatic Scaffolding, Stale Regex, and `Llama-3.2-3B` Collapse in `PVPR-Strict`
**Attack claim**: `PVPR-Strict` ($0.9532$/$0.9949$) reflects programmatic scaffolding rather than physical grounding: unanchored decoding regresses scalars to training means under an outdated regex, suffixes Tier-1 labels in code, hard-codes Tier-2's Axis-1 header, and collapses to $0.0000$ on `Llama-3.2-3B`.
**Verdict**: still_unresolved
**Evidence (or lack of)**: `appendix_body.tex:73-74,105` and `tables_appendix.tex:367` confess that Mode (i) ($0.9532$) regresses scalars to training means and ran *before* adding `across`/`spanning` to the span regex, `trainer.py:709` appends `Final Class:` for fine-tuned models while untuned S1 baselines fail on free-text parsing (`table_s8_rationales.tex:10,14`), Mode (ii) ($0.9949$) hard-codes Axis 1, and `Llama-3.2-3B` scores $0.0000$—leaving `icml2027/main.tex:43,197,239` and `kdd2027/main.tex:29,196,242` scientifically undefended.
**Severity if unresolved**: critical
**If unresolved, recommended fix**: Re-evaluate all Mode (i) runs under the tightened `across`/`spanning` regex without `trainer.py:709` code-appended labels, report Axis 2–4 pass rates separately from the prepended Axis-1 header, and disclose `Llama-3.2-3B` failure in Section 4.4.

### Point P_5: Contradictory *"Core-Collapse Supernova"* Rationale on Flagship `TDE` `ZTF22aaigqsr`
**Attack claim**: Despite claiming physically faithful rare-event rationales and showcasing `ZTF22aaigqsr` in Figure 1 as a rescued nuclear `TDE`, LUSTRE's Tier-2 rationale explains `ZTF22aaigqsr` via a contradictory *"extended core-collapse supernova profile"*.
**Verdict**: partially_answered
**Evidence (or lack of)**: Section 4.5 (`icml2027/main.tex:239,244`; `kdd2027/main.tex:242`; `acl2027/main.tex:205,218`), `table_s8_rationales.tex:12` (omitted from `icml2027/main.tex`), and `appendix_body.tex:123` candidly disclose `SN CC` body-phrase drift on $<2\%$ classes (`SLSN`, `TDE`). However, this framing is **unsustainable**: Figure 1 (`icml2027/main.tex:54`) showcases `ZTF22aaigqsr`, Tier-2 specifically targets $<1\%$ rare candidates (`icml2027/main.tex:49,179`), and `PRV` (`appendix_body.tex:69,74`, $0.9949$) fails to penalize class–mechanism contradictions.
**Severity if unresolved**: critical
**If unresolved, recommended fix**: Condition Tier-2 decoding on Tier-1's predicted class (or apply superfamily/class prior adjustment to `lm_head` training) and add a deterministic class-to-mechanism consistency check to `PhysicsResponseValidator` so contradictory `SN CC` explanations for `TDE`/`SLSN` fail `PVPR-Strict`.

### Point P_6: Elementary Mathematical Identities Packaged as Propositions 1 and 2
**Attack claim**: Propositions 1 and 2 repackage elementary textbook identities—orthogonal projection $Q_m^\top(I - Q_m Q_m^\top)=0$, Pinsker's inequality, and $\max(a,b) \ge a$—as formal theoretical contributions.
**Verdict**: still_unresolved
**Evidence (or lack of)**: `appendix_body.tex:15-52` proves Proposition 1 via one-line matrix multiplication $Q_m^\top(I - Q_m Q_m^\top)=0$ plus Pinsker/Jensen on an assumed $\varepsilon_{\mathrm{cf}}$, and Proposition 2 via Vovk rank-uniformity plus $\max(a,b) \ge b$. Yet contribution bullets (`icml2027/main.tex:69-70`; `kdd2027/main.tex:83-84`; `acl2027/main.tex:54-55`) tout formal proofs while ignoring that subsequent lexical cross-attention (`icml2027/main.tex:121`) breaks linear missingness orthogonality.
**Severity if unresolved**: minor
**If unresolved, recommended fix**: Downgrade Propositions 1–2 in the introduction contribution bullets from headline theoretical advances to concise methodological remarks and explicitly note that `(I - Q_m Q_m^\top)` removes linear missingness shortcuts only prior to nonlinear cross-attention and Transformer layers.

### Point P_7: PLAsTiCC-WFD Failure to Reach $0.90$ Worst-Stratum Conformal Coverage
**Attack claim**: LUSTRE's `DCTC` conformal predictor fails its $0.90$ worst-stratum coverage target on PLAsTiCC-WFD, achieving only $0.8694$.
**Verdict**: answered_by_current_text
**Evidence (or lack of)**: Proposition 2 (`icml2027/main.tex:163-165`; `kdd2027/main.tex:165-167`; `acl2027/main.tex:140-142`) explicitly conditions $1-\alpha$ validity on calibration–test exchangeability and cross-references `appendix_body.tex:53`. Section 4.2 (`icml2027/main.tex:196`) restricts $\text{WSCC} \ge 0.90$ to the *"three in-distribution benchmarks"* (and abstract $\ge 91.64\%$ to Suite S6's six missingness regimes, `icml2027/main.tex:43`), while `appendix_body.tex:53,102` and `kdd2027/main.tex:196` explain WFD's non-exchangeable selection shift ($0.8694 \pm 0.0108$ vs. `0.7970` `AppleCiDEr-PT`).
**Severity if unresolved**: minor
**If unresolved, recommended fix**: None required for validity (already mitigated), though `icml2027/main.tex:195` should echo `kdd2027/main.tex:196` by printing LUSTRE's `0.8694` WFD WSCC inline alongside `AppleCiDEr-PT`'s `0.7970`.
