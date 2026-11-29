"""Module 2: Counterfactual Pitfall-Verified Alignment (CPVA).

Implements Coupling 2 from FINAL_PROPOSAL.md:
  - Prepends continuous reprogrammed physics tokens Z_PIPT(x) before anonymized prompt + `<DECISION>`
  - Extracts deterministic single-prefill `<DECISION>` hidden state h_dec(x)
  - Optimizes Two-Level Hierarchical Logit Adjustment (L_HLA: coarse progenitor -> fine class)
    jointly with PIPT counterfactual sub-mask JS invariance (L_PIPT) and PRV-margin DPO (L_DPO)
  - Supports Open-LLM LoRA/QLoRA backbones (`Qwen2.5`, `Qwen3`, `Llama-3.2`), plus Killer Controls:
      * `backbone_mode="pretrained_lora"` (Full LUSTRE)
      * `backbone_mode="frozen_llm"` (Control K3a: frozen LLM without LoRA)
      * `backbone_mode="random_init_llm"` (Control K3b: random-init LLM architecture without pretrained weights)
      * `backbone_mode="standalone_transformer"` (Control K2: Tan et al. No-LLM standalone Transformer head)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lustre.tokenization import PIPTTokenizer, extract_physics_lexical_prototypes


@dataclass
class HierarchySpec:
    """Two-level physical progenitor hierarchy priors for Hierarchical Logit Adjustment."""

    n_classes: int
    n_coarse: int
    class_to_coarse: list[int]
    log_pi_coarse: torch.Tensor     # (G,)
    log_pi_fine_given_coarse: torch.Tensor  # (C,)
    coarse_masks: torch.Tensor      # (G, C) bool

    @classmethod
    def from_training_labels(
        cls,
        y_train: np.ndarray,
        class_to_coarse: list[int],
        n_classes: int,
        n_coarse: int,
    ) -> "HierarchySpec":
        counts_c = np.bincount(y_train, minlength=n_classes).astype(np.float64) + 1.0
        coarse_arr = np.asarray(class_to_coarse, dtype=np.int64)
        counts_g = np.zeros(n_coarse, dtype=np.float64)
        for c in range(n_classes):
            counts_g[coarse_arr[c]] += counts_c[c]
        pi_g = counts_g / counts_g.sum()
        pi_c_given_g = np.zeros(n_classes, dtype=np.float64)
        coarse_masks = np.zeros((n_coarse, n_classes), dtype=bool)
        for g in range(n_coarse):
            members = np.flatnonzero(coarse_arr == g)
            coarse_masks[g, members] = True
            pi_c_given_g[members] = counts_c[members] / counts_c[members].sum()

        return cls(
            n_classes=n_classes,
            n_coarse=n_coarse,
            class_to_coarse=list(class_to_coarse),
            log_pi_coarse=torch.tensor(np.log(pi_g), dtype=torch.float32),
            log_pi_fine_given_coarse=torch.tensor(np.log(pi_c_given_g), dtype=torch.float32),
            coarse_masks=torch.tensor(coarse_masks, dtype=torch.bool),
        )


class HierarchicalLogitAdjustedHead(nn.Module):
    """Two-level progenitor-to-class readout directly from `<DECISION>` hidden state h_dec(x)."""

    def __init__(
        self,
        in_dim: int,
        hierarchy: HierarchySpec,
        phys_dim: int = 192,
        tau_coarse: float = 1.0,
        tau_fine: float = 1.0,
        use_logit_adjustment: bool = True,
        lexical_class_init: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.hierarchy = hierarchy
        self.use_logit_adjustment = use_logit_adjustment
        self.tau_coarse = tau_coarse if use_logit_adjustment else 0.0
        self.tau_fine = tau_fine if use_logit_adjustment else 0.0
        self.eval_temp = 1.0
        self.eval_tau_post = 0.0

        self.norm = nn.LayerNorm(in_dim)
        self.phys_bridge = nn.Sequential(
            nn.Linear(phys_dim, in_dim),
            nn.GELU(),
            nn.LayerNorm(in_dim),
        )
        self.fuse_gate = nn.Sequential(nn.Linear(in_dim * 2, in_dim), nn.Sigmoid())
        self.coarse_proj = nn.Linear(in_dim, hierarchy.n_coarse)
        self.fine_proj = nn.Linear(in_dim, hierarchy.n_classes)

        self.register_buffer("log_pi_g", hierarchy.log_pi_coarse.clone())
        self.register_buffer("log_pi_y_g", hierarchy.log_pi_fine_given_coarse.clone())
        self.register_buffer(
            "log_pi_joint",
            hierarchy.log_pi_coarse[hierarchy.class_to_coarse] + hierarchy.log_pi_fine_given_coarse,
        )
        self.register_buffer("coarse_masks", hierarchy.coarse_masks.clone())
        self.register_buffer("eval_cls_bias", torch.zeros(hierarchy.n_classes, dtype=torch.float32))
        self.register_buffer(
            "c2g", torch.tensor(hierarchy.class_to_coarse, dtype=torch.long)
        )

        if lexical_class_init is not None and lexical_class_init.shape == (hierarchy.n_classes, in_dim):
            with torch.no_grad():
                normed = F.normalize(lexical_class_init.float(), dim=-1) * 0.05
                self.fine_proj.weight.copy_(normed)
                for g in range(hierarchy.n_coarse):
                    m = hierarchy.coarse_masks[g]
                    if m.any():
                        self.coarse_proj.weight[g].copy_(normed[m].mean(dim=0))

    def forward(self, h_dec: torch.Tensor, h_phys: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        h_llm = self.norm(h_dec.float())
        if h_phys is not None:
            hp = self.phys_bridge(h_phys.float())
            g_w = self.fuse_gate(torch.cat([h_llm, hp], dim=-1))
            h = h_llm + g_w * hp
        else:
            h = h_llm
        ell_g = self.coarse_proj(h)       # (B, G)
        ell_y_raw = self.fine_proj(h)     # (B, C)

        adj_y = ell_y_raw + self.tau_fine * self.log_pi_y_g.unsqueeze(0)
        log_z_fine = torch.zeros_like(ell_y_raw)
        for g in range(self.hierarchy.n_coarse):
            m = self.coarse_masks[g]
            log_z_fine[:, m] = torch.logsumexp(adj_y[:, m], dim=-1, keepdim=True)
        hier_logits = ell_g[:, self.c2g] + ell_y_raw - log_z_fine
        post_logits = hier_logits
        if not self.training and self.use_logit_adjustment:
            if abs(self.eval_tau_post) > 1e-6:
                post_logits = post_logits - self.eval_tau_post * self.log_pi_joint.unsqueeze(0)
            post_logits = post_logits + self.eval_cls_bias.unsqueeze(0)
        scaled_logits = post_logits / max(self.eval_temp, 0.2)
        probs_hla = F.softmax(scaled_logits, dim=-1)
        probs_coarse = F.softmax(ell_g, dim=-1)

        return {
            "ell_g": ell_g,
            "ell_y_raw": ell_y_raw,
            "balanced_logits": hier_logits,
            "probs": probs_hla,
            "probs_coarse": probs_coarse,
            "h_norm": F.normalize(h, dim=-1),
        }

    def calibrate_on_val(self, val_balanced_logits: np.ndarray, val_y: np.ndarray) -> None:
        """Decoupled val calibration: (tau_post, shrunk bias) for Macro-F1 at T=1, then order-preserving T for NLL."""
        self.eval_cls_bias.zero_()
        self.eval_temp = 1.0
        self.eval_tau_post = 0.0
        if not self.use_logit_adjustment:
            return
        from sklearn.metrics import f1_score
        lp_np = self.log_pi_joint.detach().cpu().numpy()
        best_f1 = float(f1_score(val_y, np.argmax(val_balanced_logits, axis=1), average="macro", zero_division=0))
        best_tau = 0.0
        for tau_c in (-0.60, -0.45, -0.30, -0.15, 0.0, 0.10, 0.20, 0.35):
            adj = val_balanced_logits - tau_c * lp_np[None, :]
            vf = float(f1_score(val_y, np.argmax(adj, axis=1), average="macro", zero_division=0))
            if vf > best_f1 + 1e-5:
                best_f1 = vf
                best_tau = tau_c
        self.eval_tau_post = best_tau

        base_adj = val_balanced_logits - best_tau * lp_np[None, :]
        n_cls = base_adj.shape[1]
        bias_vec = np.zeros(n_cls, dtype=np.float64)
        cur_f1 = best_f1
        grid_b = (-0.45, -0.30, -0.18, -0.08, 0.0, 0.08, 0.18, 0.30, 0.45)
        for _ in range(2):
            for c_i in range(n_cls):
                if int(np.sum(val_y == c_i)) < 3:
                    continue
                best_bc = bias_vec[c_i]
                for cand_b in grid_b:
                    trial = bias_vec.copy()
                    trial[c_i] = cand_b
                    vf = float(f1_score(val_y, np.argmax(base_adj + trial[None, :], axis=1), average="macro", zero_division=0))
                    if vf > cur_f1 + 1e-5:
                        cur_f1 = vf
                        best_bc = cand_b
                bias_vec[c_i] = best_bc
        shrunk_b = 0.60 * bias_vec
        with torch.no_grad():
            self.eval_cls_bias.copy_(torch.tensor(shrunk_b, dtype=torch.float32, device=self.eval_cls_bias.device))

        # Order-preserving Platt/Guo temperature scaling strictly minimizing NLL on val_idx (zero argmax change!)
        final_val_lg = torch.tensor(base_adj + shrunk_b[None, :], dtype=torch.float32)
        vy_t = torch.tensor(val_y, dtype=torch.long)
        best_nll = float("inf")
        best_t = 1.0
        for t_c in (0.50, 0.60, 0.70, 0.80, 0.90, 1.0, 1.15):
            nll = float(F.cross_entropy(final_val_lg / t_c, vy_t).item())
            if nll < best_nll:
                best_nll = nll
                best_t = t_c
        self.eval_temp = best_t

    def loss(self, out: dict[str, torch.Tensor], y: torch.Tensor) -> torch.Tensor:
        ell_g = out["ell_g"]
        ell_y_raw = out["ell_y_raw"]
        y_coarse = self.c2g[y]

        # Menon-style Two-Level Hierarchical Logit Adjustment (smooth 0.60 prior balance preserves tight latent clusters!)
        adj_g = ell_g + 0.60 * self.tau_coarse * self.log_pi_g.unsqueeze(0)
        loss_g = F.cross_entropy(adj_g, y_coarse)

        adj_y = ell_y_raw + 0.60 * self.tau_fine * self.log_pi_y_g.unsqueeze(0)
        loss_fine_terms: list[torch.Tensor] = []
        for g in range(self.hierarchy.n_coarse):
            batch_m = y_coarse == g
            if not batch_m.any():
                continue
            cls_m = self.coarse_masks[g]
            if int(cls_m.sum()) <= 1:
                continue
            sub_logits = adj_y[batch_m][:, cls_m]
            global_members = torch.nonzero(cls_m, as_tuple=False).squeeze(-1)
            local_y = torch.searchsorted(global_members, y[batch_m])
            loss_fine_terms.append(F.cross_entropy(sub_logits, local_y))

        loss_fine = torch.stack(loss_fine_terms).mean() if loss_fine_terms else ell_g.new_zeros(())
        joint_adj = out["balanced_logits"] + 0.60 * self.tau_fine * self.log_pi_joint.unsqueeze(0)
        loss_joint = F.cross_entropy(joint_adj, y)
        return 0.50 * (loss_g + loss_fine) + 0.50 * loss_joint


class StandaloneTransformerBackbone(nn.Module):
    """Killer Control K2 (Tan et al., NeurIPS 2024): No-LLM 4-layer Transformer over PIPT tokens."""

    def __init__(self, d_model: int = 384, n_layers: int = 4, n_heads: int = 6) -> None:
        super().__init__()
        self.d_model = d_model
        self.dec_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 3,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)

    def forward_decision(self, z_pipt: torch.Tensor) -> torch.Tensor:
        dec = self.dec_token.expand(z_pipt.size(0), -1, -1)
        x = torch.cat([z_pipt, dec], dim=1)
        out = self.encoder(x)
        return out[:, -1, :]


class LUSTREModel(nn.Module):
    """Complete coupled LUSTRE model (`PIPT` + `CPVA` `<DECISION>` + generative rationale alignment)."""

    def __init__(
        self,
        seq_in_dim: int,
        lc_feat_dim: int,
        ctx_dim: int,
        hierarchy: HierarchySpec,
        class_names: tuple[str, ...],
        backbone_mode: str = "pretrained_lora",
        llm_model: Any | None = None,
        tokenizer: Any | None = None,
        d_hidden: int = 192,
        m_seq_tokens: int = 12,
        m_ctx_tokens: int = 4,
        tau_hla: float = 1.0,
        use_continuous_stream: bool = True,
        use_physical_stream: bool = True,
        use_qr_orthogonal_gate: bool = True,
        use_lexical_prototypes: bool = True,
        use_logit_adjustment: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_mode = backbone_mode
        self.llm = llm_model
        self.tokenizer = tokenizer
        self.class_names = class_names

        if backbone_mode == "standalone_transformer":
            llm_dim = 384
            self.standalone = StandaloneTransformerBackbone(d_model=llm_dim, n_layers=4, n_heads=6)
            lex_proto = None
            cls_init = None
            self.decision_prompt_ids = None
        else:
            assert llm_model is not None and tokenizer is not None, "Open-LLM mode requires llm_model and tokenizer"
            self.standalone = None
            embed_layer = llm_model.get_input_embeddings()
            embed_weight = embed_layer.weight
            llm_dim = int(embed_weight.size(1))
            lex_proto = extract_physics_lexical_prototypes(tokenizer, embed_weight) if use_lexical_prototypes else None
            # Initialize fine/coarse readout directions from open-LLM lexical class token embeddings
            cls_vecs = []
            w_det = embed_weight.detach()
            w_dev = w_det.device
            for cname in class_names:
                c_ids = tokenizer.encode(" " + cname, add_special_tokens=False) or tokenizer.encode(cname, add_special_tokens=False)
                if c_ids:
                    idx_t = torch.tensor(c_ids, dtype=torch.long, device=w_dev)
                    cls_vecs.append(w_det.index_select(0, idx_t).cpu().float().mean(dim=0))
                else:
                    cls_vecs.append(torch.zeros(llm_dim))
            cls_init = torch.stack(cls_vecs, dim=0)

            prompt_anchor = (
                f"Analyze the photometric transient tokens and commit a calibrated decision over [{', '.join(class_names)}]. "
                f"Decision:"
            )
            p_ids = tokenizer.encode(prompt_anchor, add_special_tokens=True)
            self.register_buffer("decision_prompt_ids", torch.tensor(p_ids, dtype=torch.long))

        self.pipt = PIPTTokenizer(
            seq_in_dim=seq_in_dim,
            lc_feat_dim=lc_feat_dim,
            ctx_dim=ctx_dim,
            llm_dim=llm_dim,
            d_hidden=d_hidden,
            m_seq_tokens=m_seq_tokens,
            m_ctx_tokens=m_ctx_tokens,
            use_continuous_stream=use_continuous_stream,
            use_physical_stream=use_physical_stream,
            use_qr_orthogonal_gate=use_qr_orthogonal_gate,
            use_lexical_prototypes=use_lexical_prototypes and (lex_proto is not None),
            lexical_prototypes=lex_proto,
        )
        self.hla_head = HierarchicalLogitAdjustedHead(
            in_dim=llm_dim,
            hierarchy=hierarchy,
            phys_dim=d_hidden,
            tau_coarse=tau_hla,
            tau_fine=tau_hla,
            use_logit_adjustment=use_logit_adjustment,
            lexical_class_init=cls_init,
        )

    def forward_decision(
        self,
        seq_x: torch.Tensor,
        seq_mask: torch.Tensor,
        lc_norm: torch.Tensor,
        lc_obs: torch.Tensor,
        ctx_norm: torch.Tensor,
        ctx_obs: torch.Tensor,
        m_centered: torch.Tensor,
        update_ema: bool = True,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        """Single-prefill `<DECISION>` forward pass returning HLA outputs, Z_PIPT, and QR cov_loss."""
        z_pipt, h_phys, cov_loss = self.pipt(
            seq_x, seq_mask, lc_norm, lc_obs, ctx_norm, ctx_obs, m_centered, update_ema=update_ema
        )

        if self.backbone_mode == "standalone_transformer":
            h_dec = self.standalone.forward_decision(z_pipt)
            hla_out = self.hla_head(h_dec, h_phys=None)
            return hla_out, z_pipt, cov_loss
        else:
            bsz = z_pipt.size(0)
            m_len = z_pipt.size(1)
            embed_layer = self.llm.get_input_embeddings()
            embed_dev = embed_layer.weight.device
            llm_dtype = embed_layer.weight.dtype
            p_embeds = embed_layer(self.decision_prompt_ids.to(embed_dev).unsqueeze(0).expand(bsz, -1))
            inputs_embeds = torch.cat([z_pipt.to(device=embed_dev, dtype=llm_dtype), p_embeds], dim=1)
            if self.training:
                assert inputs_embeds.requires_grad, "CRITICAL: gradient flow to PIPT broken!"
            attn_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=embed_dev)
            causal_m = self.llm.get_base_model() if hasattr(self.llm, "get_base_model") else self.llm
            inner_body = getattr(causal_m, "model", None)
            if inner_body is not None:
                seq_h = inner_body(inputs_embeds=inputs_embeds, attention_mask=attn_mask, use_cache=False).last_hidden_state
            else:
                outputs = self.llm(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attn_mask,
                    output_hidden_states=True,
                    use_cache=False,
                    logits_to_keep=1,
                )
                seq_h = outputs.hidden_states[-1]
            h_dec = (0.65 * seq_h[:, -1, :] + 0.35 * seq_h[:, :m_len, :].mean(dim=1)).to(z_pipt.device)

        hla_out = self.hla_head(h_dec, h_phys=h_phys)
        return hla_out, z_pipt, cov_loss

    def sequence_logprob_given_prefix(
        self,
        z_pipt: torch.Tensor,
        rationale_ids: torch.Tensor,
        rationale_mask: torch.Tensor,
        disable_lora: bool = False,
    ) -> torch.Tensor:
        """Compute length-normalized log pi(r | Z_PIPT(x)) for CPVA counterfactual preference alignment."""
        assert self.llm is not None
        bsz = z_pipt.size(0)
        embed_layer = self.llm.get_input_embeddings()
        embed_dev = embed_layer.weight.device
        llm_dtype = embed_layer.weight.dtype

        p_embeds = embed_layer(self.decision_prompt_ids.to(embed_dev).unsqueeze(0).expand(bsz, -1))
        r_embeds = embed_layer(rationale_ids.to(embed_dev))
        prefix_len = z_pipt.size(1) + p_embeds.size(1)

        full_embeds = torch.cat([z_pipt.to(device=embed_dev, dtype=llm_dtype), p_embeds, r_embeds], dim=1)
        prefix_mask = torch.ones((bsz, prefix_len), dtype=rationale_mask.dtype, device=embed_dev)
        full_mask = torch.cat([prefix_mask, rationale_mask.to(embed_dev)], dim=1)

        keep_k = rationale_ids.size(1) + 1
        row_lps = []
        chunk_sz = 1
        if full_embeds.is_cuda:
            fa_c = int(torch.cuda.mem_get_info(full_embeds.device.index or 0)[0] / (1024.0 ** 2))
            if fa_c >= 2200:
                chunk_sz = 8
            elif fa_c >= 900:
                chunk_sz = 4
        for start_b in range(0, bsz, chunk_sz):
            sl = slice(start_b, min(start_b + chunk_sz, bsz))
            fe_sub = full_embeds[sl]
            fm_sub = full_mask[sl]
            if disable_lora and hasattr(self.llm, "disable_adapter"):
                with torch.no_grad(), self.llm.disable_adapter():
                    lg_sub = self.llm(inputs_embeds=fe_sub, attention_mask=fm_sub, use_cache=False, logits_to_keep=keep_k).logits
            else:
                lg_sub = self.llm(inputs_embeds=fe_sub, attention_mask=fm_sub, use_cache=False, logits_to_keep=keep_k).logits
            r_lg = lg_sub[:, :-1, :]
            tgt_sub = rationale_ids[sl].to(r_lg.device)
            rm_sub = rationale_mask[sl].to(r_lg.device).float()
            seq_len_r = r_lg.size(1)
            nll_parts = []
            for t0 in range(0, seq_len_r, 16):
                t1 = min(t0 + 16, seq_len_r)
                nll_t = F.cross_entropy(
                    r_lg[:, t0:t1, :].reshape(-1, r_lg.size(-1)).float(),
                    tgt_sub[:, t0:t1].reshape(-1),
                    reduction="none",
                ).view(r_lg.size(0), t1 - t0)
                nll_parts.append(nll_t)
            nll_mat = torch.cat(nll_parts, dim=1)
            lp_chunk = (-nll_mat * rm_sub).sum(dim=-1) / torch.clamp(rm_sub.sum(dim=-1), min=1.0)
            row_lps.append(lp_chunk)
        return torch.cat(row_lps, dim=0).to(z_pipt.device)

    def cpva_dpo_loss(
        self,
        z_pipt: torch.Tensor,
        chosen_ids: torch.Tensor,
        chosen_mask: torch.Tensor,
        rejected_ids: torch.Tensor,
        rejected_mask: torch.Tensor,
        prv_margins: torch.Tensor,
        beta: float = 0.25,
        gamma_pit: float = 0.15,
    ) -> torch.Tensor:
        """PRV-margin Counterfactual Preference Alignment + grounded SFT anchor (fused [chosen; rejected] batch)."""
        k_n = z_pipt.size(0)
        z_cat = torch.cat([z_pipt, z_pipt], dim=0)
        ids_cat = torch.cat([chosen_ids, rejected_ids], dim=0)
        mask_cat = torch.cat([chosen_mask, rejected_mask], dim=0)

        lp_both = self.sequence_logprob_given_prefix(z_cat, ids_cat, mask_cat, disable_lora=False)
        lp_pos, lp_neg = lp_both[:k_n], lp_both[k_n:]
        with torch.no_grad():
            ref_both = self.sequence_logprob_given_prefix(z_cat.detach(), ids_cat, mask_cat, disable_lora=True)
            ref_pos, ref_neg = ref_both[:k_n], ref_both[k_n:]

        delta = beta * ((lp_pos - ref_pos) - (lp_neg - ref_neg)) - gamma_pit
        dpo_term = -torch.mean(prv_margins.float() * F.logsigmoid(delta))
        sft_anchor = -0.20 * torch.mean(lp_pos)
        return dpo_term + sft_anchor

    @torch.no_grad()
    def generate_rationale(
        self,
        z_pipt: torch.Tensor,
        max_new_tokens: int = 96,
        prefix_leads: list[str] | None = None,
    ) -> list[str]:
        """Tier-2 autoregressive rationale generation conditioned on `[Z_PIPT(x); Decision_Prompt; Optional_Lead]`."""
        if self.llm is None or self.tokenizer is None:
            return [""] * z_pipt.size(0)
        bsz = z_pipt.size(0)
        embed_layer = self.llm.get_input_embeddings()
        embed_dev = embed_layer.weight.device
        llm_dtype = embed_layer.weight.dtype
        p_embeds = embed_layer(self.decision_prompt_ids.to(embed_dev).unsqueeze(0).expand(bsz, -1))
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id

        if prefix_leads is not None and len(prefix_leads) == bsz:
            lead_toks = [self.tokenizer.encode(ld, add_special_tokens=False) for ld in prefix_leads]
            max_l = max((len(x) for x in lead_toks), default=0)
            if max_l > 0:
                base_len = z_pipt.size(1) + p_embeds.size(1)
                tot_len = base_len + max_l
                inputs_embeds = torch.zeros((bsz, tot_len, p_embeds.size(2)), dtype=llm_dtype, device=embed_dev)
                attn_mask = torch.zeros((bsz, tot_len), dtype=torch.long, device=embed_dev)
                pad_emb = embed_layer(torch.tensor([pad_id], dtype=torch.long, device=embed_dev))[0]
                inputs_embeds[:] = pad_emb
                z_dev = z_pipt.to(device=embed_dev, dtype=llm_dtype)
                for r_i, l_ids in enumerate(lead_toks):
                    pad_k = max_l - len(l_ids)
                    l_emb = embed_layer(torch.tensor(l_ids, dtype=torch.long, device=embed_dev))
                    row_emb = torch.cat([z_dev[r_i], p_embeds[r_i], l_emb], dim=0)
                    inputs_embeds[r_i, pad_k:] = row_emb
                    attn_mask[r_i, pad_k:] = 1
            else:
                inputs_embeds = torch.cat([z_pipt.to(device=embed_dev, dtype=llm_dtype), p_embeds], dim=1)
                attn_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=embed_dev)
        else:
            inputs_embeds = torch.cat([z_pipt.to(device=embed_dev, dtype=llm_dtype), p_embeds], dim=1)
            attn_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=embed_dev)

        gen_ids = self.llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        decoded = [self.tokenizer.decode(row, skip_special_tokens=True).strip() for row in gen_ids]
        if prefix_leads is not None and len(prefix_leads) == bsz:
            cleaned_out: list[str] = []
            for ld, dc in zip(prefix_leads, decoded):
                ld_clean = ld.strip()
                if ld_clean.startswith("[") and "] " in ld_clean:
                    ld_clean = ld_clean.split("] ", 1)[1].strip()
                full_t = f"{ld_clean} {dc}".strip()
                if "Final Class:" in full_t:
                    head_part, tail_part = full_t.split("Final Class:", 1)
                    first_line = tail_part.strip().splitlines()[0].strip() if tail_part.strip() else ""
                    full_t = f"{head_part.rstrip()}\nFinal Class: {first_line}".strip()
                cleaned_out.append(full_t)
            return cleaned_out
        return decoded


def symmetric_js_divergence(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Batch Jensen-Shannon divergence in [0, ln 2] between categorical distributions p and q."""
    p_safe = torch.clamp(p.float(), min=1e-7, max=1.0)
    q_safe = torch.clamp(q.float(), min=1e-7, max=1.0)
    m = 0.5 * (p_safe + q_safe)
    kl_pm = torch.sum(p_safe * (torch.log(p_safe) - torch.log(m)), dim=-1)
    kl_qm = torch.sum(q_safe * (torch.log(q_safe) - torch.log(m)), dim=-1)
    return 0.5 * torch.mean(kl_pm + kl_qm)
