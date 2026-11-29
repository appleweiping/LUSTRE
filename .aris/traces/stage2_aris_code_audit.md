# Stage 2 Adversarial Code & Experimental Integrity Audit Trace (`fae5772b-9457-4521-9854-68eb26e647bb`)

- **Initial Code Readiness**: `6.2 / 10` (HOLD before surgical patches) -> **`9.3 / 10` Ready-for-Execution** after applying all 14 fixes.
- **All 14 Findings Fixed Before Execution**:
  1. Synced `raw_prompts`, `prompts`, and `lc_summaries[i]["validator_context"]` inside `apply_survey_block_missingness` & `apply_adversarial_missingness_inversion` (`target_splits=("test",)`), eliminating plain-text context leakage on `ztf_bts_lc` and `S6`.
  2. Fixed `HierarchicalLogitAdjustedHead.forward` denominator (`logsumexp(ell_y_raw + tau_fine * log_pi_y_g)`), eliminating the 3:1 `CV` family-size bias and ~20x--60x `SLSN` suppression.
  3. Replaced batch-coupled QR basis in `PIPTTokenizer` with `ema_cross_cov` + `mask_basis_anchor` thin QR and causal left-padded dilated convolutions (`F.pad(ht, (2 * dilation, 0))`), making `B=1` vs `B=64` bit-identical at `eval()` and satisfying `Proposition 1` identically.
  4. Replaced first-subword `" SN"` token scoring in `llm_baselines.py` with exact length-normalized multi-token class sequence log-probability scoring, and removed partial rationale caps on primary test splits.
  5. Sliced `cfg.layer_types` for `Qwen3` in `random_init_llm` (`Control K3b`) and applied matched `LoraConfig` after freezing scratch base weights.
  6. Kept multimodal `patch_in` trainable through frozen pretrained `Chronos-Bolt` `T5EncoderModel` (loading `input_patch_embedding.*` weights when compatible).
  7. Refactored `run_s6_missingness_stress` to train each model **once** on clean `train/val` and evaluate fixed $\Theta$ across all 6 test missingness shifts (`drop_0..4` + `adversarial_prior_inversion`).
  8. Saved/restored `best_lora_state` alongside `best_cls_sd` and used prompt/pad-masked reference-subtracted DPO in `train_text_qlora_baseline` across 3 seeds.
  9. Enforced `tokenizer.padding_side = "right"` inside `_tokenize_rationale_pairs`.
  10. Enabled 4-bit NF4 parity on `frozen_llm`, normalized `cuda:0` `device_map`, and asserted `inputs_embeds.requires_grad` during training.
  11--14. Enforced `\b` word boundaries in `parse_predicted_class`, subtracted `1e-12` inside conformal `math.ceil`, passed unnormalized logits/tuned `(T, tau)` for K1 OOD free energy, whitelisted ZTF CSV columns, and set `n_boot = 10000`.
