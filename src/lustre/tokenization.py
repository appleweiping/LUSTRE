"""Module 1: Physics-Anchored Irregular Photometric Tokenization (PIPT).

Implements Coupling 1 and Proposition 1 from FINAL_PROPOSAL.md:
  1. Continuous-Time Heteroscedastic Multi-Scale Stream (Fourier time encodings + SNR-gated causal left-padded dilated convs + cross-band attention)
  2. Deterministic EMA Cross-Covariance Thin-QR Missingness-Orthogonal Context Projection (Pi_{U_M^perp} = I - Q_M Q_M^T)
  3. Physics-Prototype Lexical Cross-Attention Grounding into the open LLM's vocabulary cone E_{V_phys}
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


PHYSICS_PROTOTYPE_WORDS: tuple[str, ...] = (
    "rise", "decline", "decay", "peak", "plateau", "flare", "outburst", "amplitude",
    "blue", "red", "color", "cooling", "continuum", "bright", "faint", "luminosity",
    "fast", "slow", "timescale", "duration", "cadence", "noise", "uncertainty", "flux",
    "supernova", "thermonuclear", "collapse", "tidal", "disruption", "accretion", "nucleus", "quasar",
    "galactic", "binary", "stellar", "variable", "stochastic", "periodic", "eclipse", "pulsating",
    "offset", "host", "galaxy", "redshift", "infrared", "dust", "extinction", "anomaly",
)


@dataclass
class TrainOnlyFeatureScaler:
    """Strictly train-fitted median/IQR scaler for LC functionals and observed context values."""

    lc_med: np.ndarray
    lc_scale: np.ndarray
    ctx_med: np.ndarray
    ctx_scale: np.ndarray
    mask_mean: np.ndarray

    @classmethod
    def fit(cls, lc_train: np.ndarray, ctx_train: np.ndarray) -> "TrainOnlyFeatureScaler":
        lc_med = np.nanmedian(lc_train, axis=0)
        lc_med = np.where(np.isfinite(lc_med), lc_med, 0.0).astype(np.float32)
        q75_lc = np.nanpercentile(lc_train, 75, axis=0)
        q25_lc = np.nanpercentile(lc_train, 25, axis=0)
        lc_scale = np.where(np.isfinite(q75_lc - q25_lc) & ((q75_lc - q25_lc) > 1e-4), q75_lc - q25_lc, 1.0).astype(np.float32)

        ctx_med = np.nanmedian(ctx_train, axis=0)
        ctx_med = np.where(np.isfinite(ctx_med), ctx_med, 0.0).astype(np.float32)
        q75_c = np.nanpercentile(ctx_train, 75, axis=0)
        q25_c = np.nanpercentile(ctx_train, 25, axis=0)
        ctx_scale = np.where(np.isfinite(q75_c - q25_c) & ((q75_c - q25_c) > 1e-4), q75_c - q25_c, 1.0).astype(np.float32)

        mask_obs = np.isfinite(ctx_train).astype(np.float32)
        mask_mean = np.mean(mask_obs, axis=0).astype(np.float32)
        return cls(lc_med=lc_med, lc_scale=lc_scale, ctx_med=ctx_med, ctx_scale=ctx_scale, mask_mean=mask_mean)

    def transform_lc(self, lc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        obs = np.isfinite(lc).astype(np.float32)
        norm = np.where(np.isfinite(lc), (lc - self.lc_med) / self.lc_scale, 0.0)
        norm = np.clip(norm, -8.0, 8.0).astype(np.float32)
        return norm, obs

    def transform_ctx(self, ctx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        obs = np.isfinite(ctx).astype(np.float32)
        norm = np.where(np.isfinite(ctx), (ctx - self.ctx_med) / self.ctx_scale, 0.0)
        norm = np.clip(norm, -8.0, 8.0).astype(np.float32)
        m_centered = (obs - self.mask_mean).astype(np.float32)
        return norm, obs, m_centered


class ContinuousTimeFourierEncoding(nn.Module):
    """Log-spaced continuous-time Fourier features for irregular astronomical cadences."""

    def __init__(self, d_out: int, n_freqs: int = 16) -> None:
        super().__init__()
        freqs = torch.logspace(-1.5, 2.0, n_freqs)
        self.register_buffer("freqs", freqs)
        self.proj = nn.Linear(3 * 2 * n_freqs, d_out)

    def forward(self, t_triplets: torch.Tensor) -> torch.Tensor:
        angles = 2.0 * math.pi * t_triplets.unsqueeze(-1) * self.freqs
        sin_cos = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1).flatten(-2)
        return self.proj(sin_cos)


class PIPTTokenizer(nn.Module):
    """Physics-Anchored Irregular Photometric Tokenizer reprogrammed onto Open-LLM lexical prototypes."""

    def __init__(
        self,
        seq_in_dim: int,
        lc_feat_dim: int,
        ctx_dim: int,
        llm_dim: int,
        d_hidden: int = 192,
        m_seq_tokens: int = 12,
        m_ctx_tokens: int = 4,
        qr_rank: int = 8,
        use_continuous_stream: bool = True,
        use_physical_stream: bool = True,
        use_qr_orthogonal_gate: bool = True,
        use_lexical_prototypes: bool = True,
        lexical_prototypes: torch.Tensor | None = None,
        n_soft_prototypes: int = 48,
    ) -> None:
        super().__init__()
        self.qr_rank = max(1, min(qr_rank, max(ctx_dim - 1, 1)))
        self.llm_dim = llm_dim
        self.d_hidden = d_hidden
        self.ctx_dim = ctx_dim
        self.m_seq_tokens = m_seq_tokens
        self.m_ctx_tokens = m_ctx_tokens
        self.use_continuous_stream = use_continuous_stream
        self.use_physical_stream = use_physical_stream
        self.use_qr_orthogonal_gate = use_qr_orthogonal_gate
        self.use_lexical_prototypes = use_lexical_prototypes

        # Stream 1: Continuous-time heteroscedastic irregular sequence encoder (strictly causal left-padded dilated convs!)
        self.time_enc = ContinuousTimeFourierEncoding(d_hidden // 2, n_freqs=16)
        self.val_enc = nn.Linear(seq_in_dim, d_hidden // 2)
        self.snr_gate = nn.Sequential(nn.Linear(3, d_hidden), nn.Sigmoid())

        self.conv_d1 = nn.Conv1d(d_hidden, d_hidden, kernel_size=3, padding=0, dilation=1)
        self.conv_d2 = nn.Conv1d(d_hidden, d_hidden, kernel_size=3, padding=0, dilation=2)
        self.conv_d4 = nn.Conv1d(d_hidden, d_hidden, kernel_size=3, padding=0, dilation=4)
        self.conv_fuse = nn.Sequential(nn.Linear(3 * d_hidden, d_hidden), nn.GELU(), nn.LayerNorm(d_hidden))
        self.causal_gru = nn.GRU(d_hidden, d_hidden, num_layers=2, batch_first=True, bidirectional=False, dropout=0.10)
        self.gru_norm = nn.LayerNorm(d_hidden)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_hidden, nhead=4, dim_feedforward=d_hidden * 2,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.seq_transformer = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.patch_queries = nn.Parameter(torch.randn(1, m_seq_tokens, d_hidden) * 0.02)
        self.patch_attn = nn.MultiheadAttention(d_hidden, num_heads=4, dropout=0.1, batch_first=True)
        self.patch_norm = nn.LayerNorm(d_hidden)

        # Stream 2: Causal LC functionals + Deterministic EMA Cross-Covariance Thin-QR Gate
        self.lc_func_mlp = nn.Sequential(
            nn.Linear(lc_feat_dim * 2, d_hidden * 2),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.LayerNorm(d_hidden * 2),
            nn.Linear(d_hidden * 2, (m_ctx_tokens // 2) * d_hidden),
            nn.LayerNorm((m_ctx_tokens // 2) * d_hidden),
        )
        self.ctx_val_mlp = nn.Sequential(
            nn.Linear(ctx_dim * 2, d_hidden),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.LayerNorm(d_hidden),
            nn.Linear(d_hidden, d_hidden),
        )
        self.direct_phys_skip = nn.Sequential(
            nn.Linear(lc_feat_dim + d_hidden, d_hidden),
            nn.GELU(),
            nn.Dropout(0.08),
            nn.LayerNorm(d_hidden),
        )
        self.phys_res_tower = nn.Sequential(
            nn.Linear(d_hidden * 4, d_hidden * 2),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.LayerNorm(d_hidden * 2),
            nn.Linear(d_hidden * 2, d_hidden),
            nn.LayerNorm(d_hidden),
        )
        # Per-functional & observed physical context feature token cross-attention (zero missingness indicator leak)
        self.lc_feat_w = nn.Parameter(torch.randn(1, lc_feat_dim, 64) * 0.02)
        self.lc_feat_b = nn.Parameter(torch.zeros(1, lc_feat_dim, 64))
        self.lc_feat_miss = nn.Parameter(torch.randn(1, lc_feat_dim, 64) * 0.02)
        self.ctx_feat_w = nn.Parameter(torch.randn(1, ctx_dim, 64) * 0.02)
        self.ctx_feat_b = nn.Parameter(torch.zeros(1, ctx_dim, 64))
        self.ctx_orth_to_64 = nn.Linear(d_hidden, 4 * 64)
        self.ft_queries = nn.Parameter(torch.randn(1, 6, 64) * 0.02)
        self.ft_attn = nn.MultiheadAttention(64, num_heads=4, dropout=0.10, batch_first=True)
        self.ft_out = nn.Sequential(nn.Linear(6 * 64, d_hidden), nn.GELU(), nn.LayerNorm(d_hidden))
        # EMA cross-covariance buffer + static full-rank anchor guarantees B=1 == B=64 determinism at eval()!
        self.register_buffer("ema_cross_cov", torch.zeros(d_hidden, ctx_dim))
        self.mask_basis_anchor = nn.Parameter(torch.randn(d_hidden, ctx_dim) * 1e-3)

        n_ctx_slots = m_ctx_tokens - (m_ctx_tokens // 2)
        self.ctx_slot_expand = nn.Sequential(
            nn.Linear(d_hidden, n_ctx_slots * d_hidden),
            nn.GELU(),
        )
        self.n_func_slots = m_ctx_tokens // 2
        self.n_ctx_slots = n_ctx_slots

        if use_lexical_prototypes and lexical_prototypes is not None:
            self.register_buffer("proto_bank", lexical_prototypes.detach().float().clone())
            self.soft_proto = None
        else:
            self.register_buffer("proto_bank", torch.empty(0))
            self.soft_proto = nn.Parameter(torch.randn(n_soft_prototypes, llm_dim) * 0.02)

        d_key = min(256, d_hidden)
        self.q_reprog = nn.Linear(d_hidden, d_key)
        self.k_reprog = nn.Linear(llm_dim, d_key, bias=False)
        self.residual_to_llm = nn.Linear(d_hidden, llm_dim)
        self.out_norm = nn.LayerNorm(llm_dim)

    def _orthogonal_context_projection(
        self,
        ctx_norm: torch.Tensor,
        ctx_obs: torch.Tensor,
        m_centered: torch.Tensor,
        update_ema: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Pi_{U_M^perp}(phi_theta(c_obs, m)) with exact Proposition 1 nullity & eval() batch-invariance."""
        raw_ctx = self.ctx_val_mlp(torch.cat([ctx_norm * ctx_obs, ctx_obs], dim=-1))
        if not self.use_qr_orthogonal_gate:
            return raw_ctx, raw_ctx.new_zeros(())

        raw_f32 = raw_ctx.float()
        m_f32 = m_centered.float()
        bsz = raw_f32.size(0)

        if self.training and update_ema and bsz > 2:
            rc = raw_f32 - raw_f32.mean(dim=0, keepdim=True)
            mc = m_f32 - m_f32.mean(dim=0, keepdim=True)
            batch_cov = (rc.transpose(0, 1) @ mc) / float(bsz - 1)  # (d_h, d_c)
            with torch.no_grad():
                self.ema_cross_cov.mul_(0.95).add_(batch_cov.detach(), alpha=0.05)
            basis_src = 0.5 * batch_cov + 0.5 * self.ema_cross_cov + self.mask_basis_anchor.float()
            q_full, _ = torch.linalg.qr(basis_src[:, : self.qr_rank], mode="reduced")
            z_f32 = raw_f32 - (raw_f32 @ q_full) @ q_full.transpose(0, 1)
            cov_raw = torch.mean(batch_cov ** 2)
            return z_f32.to(raw_ctx.dtype), cov_raw

        # Deterministic frozen-EMA path (used at eval() AND on synthetic counterfactual submask views!)
        basis_eval = self.ema_cross_cov.float() + self.mask_basis_anchor.float()
        q_eval, _ = torch.linalg.qr(basis_eval[:, : self.qr_rank], mode="reduced")
        z_eval = raw_f32 - (raw_f32 @ q_eval) @ q_eval.transpose(0, 1)
        return z_eval.to(raw_ctx.dtype), raw_ctx.new_zeros(())

    def forward(
        self,
        seq_x: torch.Tensor,
        seq_mask: torch.Tensor,
        lc_norm: torch.Tensor,
        lc_obs: torch.Tensor,
        ctx_norm: torch.Tensor,
        ctx_obs: torch.Tensor,
        m_centered: torch.Tensor,
        update_ema: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = seq_x.size(0)
        tokens_h: list[torch.Tensor] = []
        h_seq_pool = seq_x.new_zeros((bsz, self.d_hidden))
        h_func_pool = seq_x.new_zeros((bsz, self.d_hidden))
        h_ctx_pool = seq_x.new_zeros((bsz, self.d_hidden))
        h_ft_pool = seq_x.new_zeros((bsz, self.d_hidden))

        if self.use_continuous_stream:
            t_feat = self.time_enc(seq_x[:, :, :3])
            v_feat = self.val_enc(seq_x)
            m_step = seq_mask.unsqueeze(-1).to(t_feat.dtype)
            h = (torch.cat([t_feat, v_feat], dim=-1) * self.snr_gate(seq_x[:, :, 5:8])) * m_step

            ht = h.transpose(1, 2)
            # Causal left-only padding: kernel_size=3 -> left pad = 2 * dilation
            c1 = F.gelu(self.conv_d1(F.pad(ht, (2, 0))))
            c2 = F.gelu(self.conv_d2(F.pad(ht, (4, 0))))
            c4 = F.gelu(self.conv_d4(F.pad(ht, (8, 0))))
            h_ms = self.conv_fuse(torch.cat([c1, c2, c4], dim=1).transpose(1, 2)) * m_step
            h_gru, _ = self.causal_gru(h_ms)
            h_ms = self.gru_norm(h_ms + 0.65 * h_gru) * m_step

            safe_mask = seq_mask.clone()
            safe_mask[:, 0] = True
            h_enc = self.seq_transformer(h_ms, src_key_padding_mask=~safe_mask)
            q_patch = self.patch_queries.expand(bsz, -1, -1)
            h_lc, _ = self.patch_attn(q_patch, h_enc, h_enc, key_padding_mask=~safe_mask, need_weights=False)
            h_lc_tok = self.patch_norm(h_lc + q_patch)
            tokens_h.append(h_lc_tok)
            h_seq_pool = h_lc_tok.mean(dim=1)

        cov_loss = seq_x.new_zeros(())
        h_direct_skip = seq_x.new_zeros((bsz, self.d_hidden))
        if self.use_physical_stream:
            z_func = self.lc_func_mlp(torch.cat([lc_norm, lc_obs], dim=-1)).view(bsz, self.n_func_slots, self.d_hidden)
            z_ctx_vec, cov_loss = self._orthogonal_context_projection(ctx_norm, ctx_obs, m_centered, update_ema=update_ema)
            z_ctx = self.ctx_slot_expand(z_ctx_vec).view(bsz, self.n_ctx_slots, self.d_hidden)
            tokens_h.append(z_func)
            tokens_h.append(z_ctx)
            h_func_pool = z_func.mean(dim=1)
            h_ctx_pool = z_ctx_vec
            h_direct_skip = self.direct_phys_skip(torch.cat([lc_norm * lc_obs, z_ctx_vec], dim=-1))

            # Fine-grained per-feature token cross-attention over causal LC features + zero-masked observed context + QR context
            lc_o_u = lc_obs.unsqueeze(-1)
            lc_toks = lc_o_u * (lc_norm.unsqueeze(-1) * self.lc_feat_w + self.lc_feat_b) + (1.0 - lc_o_u) * self.lc_feat_miss
            ctx_o_u = ctx_obs.unsqueeze(-1)
            ctx_val_toks = ctx_o_u * (ctx_norm.unsqueeze(-1) * self.ctx_feat_w + self.ctx_feat_b)
            ctx_toks = self.ctx_orth_to_64(z_ctx_vec).view(bsz, 4, 64)
            kv_ft = torch.cat([lc_toks, ctx_val_toks, ctx_toks], dim=1)
            q_ft = self.ft_queries.expand(bsz, -1, -1)
            ft_h, _ = self.ft_attn(q_ft, kv_ft, kv_ft, need_weights=False)
            h_ft_pool = self.ft_out((ft_h + q_ft).reshape(bsz, -1))

        h_joint = torch.cat(tokens_h, dim=1)
        h_phys_summary = self.phys_res_tower(torch.cat([h_seq_pool, h_func_pool, h_ctx_pool, h_ft_pool], dim=-1)) + 0.5 * h_direct_skip
        proto = self.proto_bank.to(h_joint.dtype) if self.soft_proto is None else self.soft_proto.to(h_joint.dtype)
        q_lex = self.q_reprog(h_joint)
        k_lex = self.k_reprog(proto)
        attn_weights = torch.softmax(torch.matmul(q_lex, k_lex.transpose(0, 1)) / math.sqrt(q_lex.size(-1)), dim=-1)
        z_lex = torch.matmul(attn_weights, proto)
        z_pipt = self.out_norm(z_lex + 0.35 * self.residual_to_llm(h_joint))
        return z_pipt, h_phys_summary, cov_loss


def extract_physics_lexical_prototypes(tokenizer, embed_weight: torch.Tensor) -> torch.Tensor:
    """Extract frozen word/subword embeddings for PHYSICS_PROTOTYPE_WORDS without full-vocab GPU cast."""
    vecs: list[torch.Tensor] = []
    w_det = embed_weight.detach()
    w_dev = w_det.device
    for word in PHYSICS_PROTOTYPE_WORDS:
        ids = tokenizer.encode(" " + word, add_special_tokens=False) or tokenizer.encode(word, add_special_tokens=False)
        if ids:
            idx_t = torch.tensor(ids, dtype=torch.long, device=w_dev)
            vecs.append(w_det.index_select(0, idx_t).cpu().float().mean(dim=0))
    if not vecs:
        return w_det[:48].cpu().float().clone()
    return torch.stack(vecs, dim=0)
