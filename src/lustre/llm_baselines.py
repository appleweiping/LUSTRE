"""Foundation Time-Series (`Chronos-Bolt`, `Time-LLM`) and Open-LLM / VLM / Agent Baselines."""

from __future__ import annotations

import io
import math
import os
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from lustre.data import TransientDatasetBundle
from lustre.tokenization import TrainOnlyFeatureScaler, extract_physics_lexical_prototypes
from lustre.trainer import _normalize_cuda_target, load_open_llm_backbone
from lustre.validator import build_counterfactual_preference_pair, parse_predicted_class


@torch.no_grad()
def _score_multitoken_classes(
    llm_or_vlm: Any,
    tok: Any,
    prompts_in: list[str],
    class_names: tuple[str, ...],
    dev: torch.device,
    batch_size: int = 32,
    max_len: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Score exact length-normalized multi-token class log-probabilities via deduplicated prefix batching."""
    prev_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "right"
    cls_tok_seqs = [
        tok.encode(" " + cname, add_special_tokens=False) or tok.encode(cname, add_special_tokens=False)
        for cname in class_names
    ]
    n_cls = len(class_names)

    # Group all (class_idx, step_idx, target_tok) by shared candidate prefix tuple(c_seq[:k])
    prefix_targets: dict[tuple[int, ...], list[tuple[int, int]]] = {}
    for ci, c_seq in enumerate(cls_tok_seqs):
        for k, tgt_tok in enumerate(c_seq):
            pref = tuple(c_seq[:k])
            prefix_targets.setdefault(pref, []).append((ci, int(tgt_tok)))

    n_total = len(prompts_in)
    if n_total == 0:
        return np.zeros((0, n_cls), dtype=np.float64), np.zeros(0, dtype=np.float64)
    order = np.argsort([len(p) for p in prompts_in])
    prompts_sorted = [prompts_in[int(i)] for i in order]
    all_probs, all_energy = [], []
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    in_dev = llm_or_vlm.get_input_embeddings().weight.device

    try:
        for s in range(0, n_total, batch_size):
            batch_p = [p + "\nFinal Class:" for p in prompts_sorted[s : s + batch_size]]
            bsz = len(batch_p)
            base_ids_list = [tok.encode(p_str, truncation=False)[-(max_len - 8):] for p_str in batch_p]
            cls_sum_lp = np.zeros((bsz, n_cls), dtype=np.float64)

            for pref_tup, targets in prefix_targets.items():
                pref_list = list(pref_tup)
                seqs = [b_ids + pref_list for b_ids in base_ids_list]
                max_t = max(len(x) for x in seqs)
                inp_ids = np.full((bsz, max_t), pad_id, dtype=np.int64)
                att_m = np.zeros((bsz, max_t), dtype=np.int64)
                for r_i, s_ids in enumerate(seqs):
                    inp_ids[r_i, max_t - len(s_ids) :] = s_ids
                    att_m[r_i, max_t - len(s_ids) :] = 1

                t_ids = torch.from_numpy(inp_ids).to(in_dev)
                t_am = torch.from_numpy(att_m).to(in_dev)
                logits_last = llm_or_vlm(input_ids=t_ids, attention_mask=t_am, use_cache=False, logits_to_keep=1).logits[:, -1, :]
                lps = F.log_softmax(logits_last.float(), dim=-1).cpu().numpy()
                for ci, tgt_tok in targets:
                    cls_sum_lp[:, ci] += lps[:, tgt_tok]

            for ci, c_seq in enumerate(cls_tok_seqs):
                cls_sum_lp[:, ci] /= max(len(c_seq), 1)

            mx = np.max(cls_sum_lp, axis=1, keepdims=True)
            ex = np.exp(cls_sum_lp - mx)
            probs = ex / ex.sum(axis=1, keepdims=True)
            energy = -(mx[:, 0] + np.log(np.sum(ex, axis=1)))
            all_probs.append(probs)
            all_energy.append(energy)
    finally:
        tok.padding_side = prev_side

    probs_sorted = np.vstack(all_probs)
    energy_sorted = np.concatenate(all_energy)
    probs_out = np.empty_like(probs_sorted)
    energy_out = np.empty_like(energy_sorted)
    probs_out[order] = probs_sorted
    energy_out[order] = energy_sorted
    return probs_out, energy_out


# ==============================================================================
# 1. Chronos-Bolt Pretrained Foundation Model Baseline (Ansari et al., 2024/2025)
# ==============================================================================

def run_chronos_bolt_baseline(
    bundle: TransientDatasetBundle,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    eval_idx: np.ndarray,
    chronos_dir: str,
    ood_idx: np.ndarray | None = None,
    use_context: bool = True,
    use_logit_adjustment: bool = False,
    epochs: int = 22,
    seed: int = 42,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Train multimodal patch adapter + head end-to-end through frozen pretrained `chronos-bolt-small` T5 encoder."""
    from safetensors.torch import load_file
    from transformers import AutoConfig, T5EncoderModel

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(_normalize_cuda_target(device))

    cfg = AutoConfig.from_pretrained(chronos_dir)
    sd = load_file(os.path.join(chronos_dir, "model.safetensors"))
    d_chronos = int(getattr(cfg, "d_model", 512))
    t5_enc = T5EncoderModel(cfg)
    t5_enc.load_state_dict(sd, strict=False)
    t5_enc.to(dev).eval()
    for p in t5_enc.parameters():
        p.requires_grad = False

    # Trainable multimodal patch adapter feeding directly through frozen pretrained T5EncoderModel!
    patch_in = nn.Sequential(
        nn.Linear(4 * bundle.seq_x.shape[-1], d_chronos),
        nn.GELU(),
        nn.LayerNorm(d_chronos),
    ).to(dev)
    # Also initialize residual projection from Chronos's `input_patch_embedding.output_layer` if shape-compatible
    if "input_patch_embedding.output_layer.weight" in sd:
        w_pre = sd["input_patch_embedding.output_layer.weight"].float()
        if w_pre.size(0) == d_chronos:
            with torch.no_grad():
                cols_copy = min(w_pre.size(1), patch_in[0].weight.size(1))
                patch_in[0].weight[:, :cols_copy].copy_(w_pre[:, :cols_copy])

    scaler = TrainOnlyFeatureScaler.fit(bundle.lc_features[train_idx], bundle.ctx_features[train_idx])
    n_classes = len(bundle.classes)
    ctx_in_dim = bundle.lc_features.shape[1] + (bundle.ctx_features.shape[1] * 2 if use_context else bundle.lc_features.shape[1])

    ctx_mlp = nn.Sequential(nn.Linear(ctx_in_dim, 128), nn.GELU(), nn.LayerNorm(128)).to(dev)
    head = nn.Sequential(nn.Linear(d_chronos + 128, 192), nn.GELU(), nn.Dropout(0.15), nn.LayerNorm(192)).to(dev)
    cls_out = nn.Linear(192, n_classes).to(dev)

    def _tensors(idx: np.ndarray) -> tuple[torch.Tensor, ...]:
        lcn, lco = scaler.transform_lc(bundle.lc_features[idx])
        if use_context:
            ctxn, ctxo, _ = scaler.transform_ctx(bundle.ctx_features[idx])
            tab = np.hstack([lcn * 0.25, ctxn * ctxo, ctxo]).astype(np.float32)
        else:
            tab = np.hstack([lcn * 0.25, lco * 0.25]).astype(np.float32)
        return (
            torch.from_numpy(bundle.seq_x[idx]),
            torch.from_numpy(bundle.seq_mask[idx]),
            torch.from_numpy(tab),
            torch.from_numpy(bundle.y[idx]),
        )

    tr_t, va_t, ev_t = _tensors(train_idx), _tensors(val_idx), _tensors(eval_idx)
    counts = np.bincount(bundle.y[train_idx], minlength=n_classes).astype(np.float64) + 1.0
    log_pi = torch.tensor(np.log(counts / counts.sum()), dtype=torch.float32, device=dev)
    inv_w = torch.tensor((counts.sum() / (n_classes * counts)) ** 0.5, dtype=torch.float32, device=dev)

    trainable = list(patch_in.parameters()) + list(ctx_mlp.parameters()) + list(head.parameters()) + list(cls_out.parameters())
    opt = torch.optim.AdamW(trainable, lr=8e-4, weight_decay=1e-2)
    dl = DataLoader(TensorDataset(*tr_t), batch_size=128, shuffle=True)

    def _fwd(sx: torch.Tensor, sm: torch.Tensor, tab: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xp = (sx * sm.unsqueeze(-1).float()).unfold(1, 4, 4).flatten(2)
        h_ts = t5_enc(inputs_embeds=patch_in(xp)).last_hidden_state.float().mean(dim=1)
        h_joint = head(torch.cat([F.normalize(h_ts, dim=-1), ctx_mlp(tab)], dim=-1))
        return cls_out(h_joint), F.normalize(h_joint, dim=-1)

    best_vf1 = -1.0
    best_sd = tuple({k: v.cpu().clone() for k, v in m.state_dict().items()} for m in (patch_in, ctx_mlp, head, cls_out))
    from sklearn.metrics import f1_score

    for _ in range(epochs):
        patch_in.train(); ctx_mlp.train(); head.train(); cls_out.train()
        for sx, sm, tab, yb in dl:
            lg, _ = _fwd(sx.to(dev), sm.to(dev), tab.to(dev))
            yb = yb.to(dev)
            loss = F.cross_entropy(lg + 0.5 * log_pi.unsqueeze(0), yb) if use_logit_adjustment else F.cross_entropy(lg, yb, weight=inv_w)
            opt.zero_grad(); loss.backward(); opt.step()
        patch_in.eval(); ctx_mlp.eval(); head.eval(); cls_out.eval()
        with torch.no_grad():
            vp = []
            for s in range(0, len(val_idx), 128):
                lg, _ = _fwd(va_t[0][s:s+128].to(dev), va_t[1][s:s+128].to(dev), va_t[2][s:s+128].to(dev))
                vp.append(torch.argmax(lg, dim=-1).cpu().numpy())
            vf1 = float(f1_score(bundle.y[val_idx], np.concatenate(vp), average="macro", zero_division=0))
            if vf1 > best_vf1:
                best_vf1 = vf1
                best_sd = tuple({k: v.cpu().clone() for k, v in m.state_dict().items()} for m in (patch_in, ctx_mlp, head, cls_out))

    for m, sd_m in zip((patch_in, ctx_mlp, head, cls_out), best_sd):
        m.load_state_dict(sd_m)
        m.eval()

    @torch.no_grad()
    def _infer(tt: tuple[torch.Tensor, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ps, hs, es = [], [], []
        for s in range(0, len(tt[0]), 128):
            lg, h = _fwd(tt[0][s:s+128].to(dev), tt[1][s:s+128].to(dev), tt[2][s:s+128].to(dev))
            ps.append(F.softmax(lg, dim=-1).cpu().numpy())
            hs.append(h.cpu().numpy())
            mx = torch.max(lg, dim=-1, keepdim=True).values
            es.append(-(mx[:, 0] + torch.log(torch.sum(torch.exp(lg - mx), dim=-1))).cpu().numpy())
        return np.vstack(ps), np.vstack(hs), np.concatenate(es)

    p_tr, h_tr, _ = _infer(tr_t)
    p_va, h_va, _ = _infer(va_t)
    p_ev, h_ev, e_ev = _infer(ev_t)
    out: dict[str, Any] = {"probs_train": p_tr, "probs_val": p_va, "probs_eval": p_ev, "h_train": h_tr, "h_val": h_va, "h_eval": h_ev, "ood_score_id": e_ev}
    if ood_idx is not None and len(ood_idx) > 0:
        p_o, h_o, e_o = _infer(_tensors(ood_idx))
        out.update(probs_ood=p_o, h_ood=h_o, ood_score_ood=e_o)
    return out


# ==============================================================================
# 2. Time-LLM Baseline (Jin et al., ICLR 2024: Frozen LLM + Uniform Patch Reprog)
# ==============================================================================

class _TimeLLMHead(nn.Module):
    def __init__(self, seq_dim: int, ctx_dim: int, llm_dim: int, n_classes: int, proto: torch.Tensor, patch_len: int = 8) -> None:
        super().__init__()
        self.patch_len = patch_len
        self.patch_proj = nn.Linear(patch_len * seq_dim, 128)
        self.ctx_proj = nn.Linear(ctx_dim * 2, 128)
        self.register_buffer("proto", proto.float().clone())
        self.q = nn.Linear(128, 128)
        self.k = nn.Linear(llm_dim, 128, bias=False)
        self.out_head = nn.Sequential(nn.LayerNorm(llm_dim), nn.Linear(llm_dim, n_classes))

    def reprogram(self, sx: torch.Tensor, sm: torch.Tensor, ctxn: torch.Tensor, ctxo: torch.Tensor) -> torch.Tensor:
        x = (sx * sm.unsqueeze(-1).float()).unfold(1, self.patch_len, self.patch_len).flatten(2)
        hp = self.patch_proj(x)
        hc = self.ctx_proj(torch.cat([ctxn * ctxo, ctxo], dim=-1)).unsqueeze(1)
        hj = torch.cat([hp, hc], dim=1)
        att = torch.softmax(torch.matmul(self.q(hj), self.k(self.proto).transpose(0, 1)) / math.sqrt(128.0), dim=-1)
        return torch.matmul(att, self.proto)


def run_timellm_baseline(
    bundle: TransientDatasetBundle,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    eval_idx: np.ndarray,
    model_path: str,
    ood_idx: np.ndarray | None = None,
    use_context: bool = True,
    use_logit_adjustment: bool = False,
    epochs: int = 7,
    batch_size: int = 16,
    seed: int = 42,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Run faithful Time-LLM (frozen LLM backbone + Prompt-as-Prefix + uniform patch reprogramming)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev_str = _normalize_cuda_target(device)
    dev = torch.device(dev_str)

    llm, tok = load_open_llm_backbone(model_path, backbone_mode="frozen_llm", lora_r=0, use_4bit=True, device=dev_str, inference_only=False)
    emb_layer = llm.get_input_embeddings()
    llm_dim = int(emb_layer.weight.size(1))
    proto = extract_physics_lexical_prototypes(tok, emb_layer.weight)

    prefix_ids = torch.tensor(
        tok.encode("Dataset: Astronomical multi-band light curve patches. Task: classify transient type.", add_special_tokens=True),
        dtype=torch.long, device=dev,
    )
    n_classes = len(bundle.classes)
    adapter = _TimeLLMHead(bundle.seq_x.shape[-1], bundle.ctx_features.shape[-1], llm_dim, n_classes, proto).to(dev)
    scaler = TrainOnlyFeatureScaler.fit(bundle.lc_features[train_idx], bundle.ctx_features[train_idx])

    def _tensors(idx: np.ndarray) -> tuple[torch.Tensor, ...]:
        if use_context:
            ctxn, ctxo, _ = scaler.transform_ctx(bundle.ctx_features[idx])
        else:
            ctxn = np.zeros_like(bundle.ctx_features[idx], dtype=np.float32)
            ctxo = np.zeros_like(ctxn, dtype=np.float32)
        return (
            torch.from_numpy(bundle.seq_x[idx]),
            torch.from_numpy(bundle.seq_mask[idx]),
            torch.from_numpy(ctxn),
            torch.from_numpy(ctxo),
            torch.from_numpy(bundle.y[idx]),
        )

    tr_t, va_t, ev_t = _tensors(train_idx), _tensors(val_idx), _tensors(eval_idx)
    counts = np.bincount(bundle.y[train_idx], minlength=n_classes).astype(np.float64) + 1.0
    log_pi = torch.tensor(np.log(counts / counts.sum()), dtype=torch.float32, device=dev)
    inv_w = torch.tensor((counts.sum() / (n_classes * counts)) ** 0.5, dtype=torch.float32, device=dev)

    opt = torch.optim.AdamW(adapter.parameters(), lr=6e-4, weight_decay=1e-2)
    dl = DataLoader(TensorDataset(*tr_t), batch_size=batch_size, shuffle=True)

    embed_dev = llm.get_input_embeddings().weight.device
    p_ids_dev = prefix_ids.to(embed_dev)

    def _fwd(sx: torch.Tensor, sm: torch.Tensor, ctxn: torch.Tensor, ctxo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = sx.size(0)
        z_rep = adapter.reprogram(sx, sm, ctxn, ctxo)
        llm_dt = emb_layer.weight.dtype
        pref = emb_layer(p_ids_dev.unsqueeze(0).expand(b, -1))
        inp = torch.cat([pref, z_rep.to(device=embed_dev, dtype=llm_dt)], dim=1)
        am = torch.ones(inp.shape[:2], dtype=torch.long, device=embed_dev)
        inner_body = getattr(llm, "model", None)
        if inner_body is not None:
            h_seq = inner_body(inputs_embeds=inp, attention_mask=am, use_cache=False).last_hidden_state
        else:
            h_seq = llm(inputs_embeds=inp, attention_mask=am, output_hidden_states=True, use_cache=False, logits_to_keep=1).hidden_states[-1]
        h_last = h_seq[:, -z_rep.size(1):, :].to(dev).float().mean(dim=1)
        return adapter.out_head(h_last), F.normalize(h_last, dim=-1)

    best_vf1, best_sd = -1.0, {k: v.cpu().clone() for k, v in adapter.state_dict().items()}
    from sklearn.metrics import f1_score

    for _ in range(epochs):
        adapter.train()
        for sx, sm, cn, co, yb in dl:
            lg, _ = _fwd(sx.to(dev), sm.to(dev), cn.to(dev), co.to(dev))
            yb = yb.to(dev)
            loss = F.cross_entropy(lg + 0.5 * log_pi.unsqueeze(0), yb) if use_logit_adjustment else F.cross_entropy(lg, yb, weight=inv_w)
            opt.zero_grad(); loss.backward(); opt.step()
        adapter.eval()
        with torch.no_grad():
            v_preds = []
            for s in range(0, len(val_idx), 64):
                lg, _ = _fwd(va_t[0][s:s+64].to(dev), va_t[1][s:s+64].to(dev), va_t[2][s:s+64].to(dev), va_t[3][s:s+64].to(dev))
                v_preds.append(torch.argmax(lg, dim=-1).cpu().numpy())
            vf1 = float(f1_score(bundle.y[val_idx], np.concatenate(v_preds), average="macro", zero_division=0))
            if vf1 > best_vf1:
                best_vf1 = vf1
                best_sd = {k: v.cpu().clone() for k, v in adapter.state_dict().items()}

    adapter.load_state_dict(best_sd)
    adapter.eval()

    @torch.no_grad()
    def _infer(tt: tuple[torch.Tensor, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ps, hs, es = [], [], []
        for s in range(0, len(tt[0]), 64):
            lg, h = _fwd(tt[0][s:s+64].to(dev), tt[1][s:s+64].to(dev), tt[2][s:s+64].to(dev), tt[3][s:s+64].to(dev))
            ps.append(F.softmax(lg, dim=-1).cpu().numpy())
            hs.append(h.cpu().numpy())
            mx = torch.max(lg, dim=-1, keepdim=True).values
            es.append(-(mx[:, 0] + torch.log(torch.sum(torch.exp(lg - mx), dim=-1))).cpu().numpy())
        return np.vstack(ps), np.vstack(hs), np.concatenate(es)

    p_tr, h_tr, _ = _infer(tr_t)
    p_va, h_va, _ = _infer(va_t)
    p_ev, h_ev, e_ev = _infer(ev_t)
    out: dict[str, Any] = {"probs_train": p_tr, "probs_val": p_va, "probs_eval": p_ev, "h_train": h_tr, "h_val": h_va, "h_eval": h_ev, "ood_score_id": e_ev}
    if ood_idx is not None and len(ood_idx) > 0:
        p_o, h_o, e_o = _infer(_tensors(ood_idx))
        out.update(probs_ood=p_o, h_ood=h_o, ood_score_ood=e_o)
    return out


# ==============================================================================
# 3. Open-LLM Diagnostic ("Ask What They Think"), Vanilla Text-QLoRA/DPO, & K4
# ==============================================================================

def evaluate_open_llm_diagnostic(
    bundle: TransientDatasetBundle,
    eval_idx: np.ndarray,
    model_path: str,
    mode: str = "zero_shot_raw",
    flare_probs_eval: np.ndarray | None = None,
    ood_idx: np.ndarray | None = None,
    flare_probs_ood: np.ndarray | None = None,
    max_gen_rationales: int | None = None,
    device: str = "cuda:0",
    preloaded: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate off-the-shelf open-weight LLMs with exact multi-token class log-likelihood + full PRV audit."""
    from lustre.trainer import _safetensors_mib

    dev_str = _normalize_cuda_target(device)
    dev = torch.device(dev_str)
    if preloaded is not None:
        llm, tok = preloaded
    else:
        llm, tok = load_open_llm_backbone(model_path, backbone_mode="frozen_llm", lora_r=0, use_4bit=True, device=dev_str, inference_only=True)
    llm.eval()

    few_shot_prefix = ""
    if mode == "few_shot_cot":
        tr_pool = np.flatnonzero(bundle.splits == "train")
        exemplars = []
        for c_i, cname in enumerate(bundle.classes[:6]):
            cand = tr_pool[bundle.y[tr_pool] == c_i]
            if len(cand) > 0:
                k0 = int(cand[0])
                summ = bundle.lc_summaries[k0]
                exemplars.append(
                    f"Example -> {bundle.prompts[k0]}\n"
                    f"Response -> Observations span {summ['span_days']:.1f}d across {summ['n_det']} det (SNR={summ['median_snr']:.1f}), "
                    f"showing light-curve rise/decline morphology consistent with {cname}.\nFinal Class: {cname}\n"
                )
        few_shot_prefix = "\n".join(exemplars) + "\nNow analyze the target transient:\n"

    def _build_prompt_list(indices: np.ndarray, f_probs: np.ndarray | None) -> list[str]:
        plist = []
        for pos, idx in enumerate(indices):
            base_p = bundle.prompts[idx] if mode == "zero_shot_summary" else bundle.raw_prompts[idx]
            if mode == "applecider_agent_loop" and f_probs is not None:
                p_row = f_probs[pos]
                top_str = ", ".join(f"{bundle.classes[c]}:{p_row[c]:.3f}" for c in np.argsort(-p_row)[:3])
                tool_json = f"Deterministic FLARE Tool Output: {{top_probabilities: [{top_str}]}}\n"
                plist.append(tool_json + base_p)
            else:
                plist.append(few_shot_prefix + base_p)
        return plist

    in_dev = llm.get_input_embeddings().weight.device
    st_mib = _safetensors_mib(model_path)
    free_after_mib = 4096
    if dev.type == "cuda":
        dev_i = 0 if dev.index is None else dev.index
        free_after_mib = int(torch.cuda.mem_get_info(dev_i)[0] / (1024.0 ** 2))
    score_maxlen = 960 if mode == "few_shot_cot" else 480
    if free_after_mib < 360:
        score_bs, gen_bs_use = (4 if mode == "few_shot_cot" else 6), (3 if mode == "few_shot_cot" else 4)
    elif free_after_mib < 850:
        score_bs, gen_bs_use = (8 if mode == "few_shot_cot" else 12), (6 if mode == "few_shot_cot" else 10)
    elif free_after_mib >= 5500:
        score_bs = 32 if st_mib <= 9000 else 20
        gen_bs_use = 32 if st_mib <= 9000 else 20
    elif free_after_mib >= 2400:
        score_bs = 48 if (st_mib <= 9000 and mode != "few_shot_cot") else 16
        gen_bs_use = 48 if (st_mib <= 9000 and mode != "few_shot_cot") else 16
    else:
        score_bs = 32 if (st_mib <= 7800 and mode != "few_shot_cot") else 10
        gen_bs_use = 32 if (st_mib <= 4200 and mode != "few_shot_cot") else 10

    @torch.no_grad()
    def _generate_texts(prompts_in: list[str]) -> list[str]:
        tok.padding_side = "left"
        prev_trunc_side = getattr(tok, "truncation_side", "right")
        tok.truncation_side = "left"
        limit = len(prompts_in) if max_gen_rationales is None else min(len(prompts_in), max_gen_rationales)
        if limit == 0:
            return []
        sub_prompts = prompts_in[:limit]
        g_order = np.argsort([len(p) for p in sub_prompts])
        sorted_p = [sub_prompts[int(i)] for i in g_order]
        texts_sorted: list[str] = []
        gen_bs = gen_bs_use
        for s in range(0, limit, gen_bs):
            raw_b = sorted_p[s : s + gen_bs]
            if hasattr(tok, "apply_chat_template") and tok.chat_template:
                formatted = [
                    tok.apply_chat_template(
                        [{"role": "user", "content": p}],
                        tokenize=False,
                        add_generation_prompt=True,
                        **({"enable_thinking": False} if "Qwen3" in model_path else {}),
                    )
                    for p in raw_b
                ]
            else:
                formatted = [p + "\nAnalysis:" for p in raw_b]
            enc_g = tok(formatted, return_tensors="pt", padding=True, truncation=True, max_length=score_maxlen).to(in_dev)
            in_len = enc_g["input_ids"].size(1)
            pad_id_g = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
            gen_out = llm.generate(
                **enc_g, max_new_tokens=68, do_sample=False, use_cache=True,
                pad_token_id=pad_id_g, eos_token_id=tok.eos_token_id,
            )
            for row in gen_out[:, in_len:]:
                texts_sorted.append(tok.decode(row, skip_special_tokens=True).strip())
        texts_all = [""] * limit
        for sorted_pos, orig_pos in enumerate(g_order):
            texts_all[int(orig_pos)] = texts_sorted[sorted_pos]
        tok.truncation_side = prev_trunc_side
        return texts_all

    ev_prompts = _build_prompt_list(eval_idx, flare_probs_eval)
    p_ev, e_ev = _score_multitoken_classes(llm, tok, ev_prompts, bundle.classes, dev, batch_size=score_bs, max_len=score_maxlen)
    rat_ev = _generate_texts(ev_prompts)

    ev_masked_prompts = [
        "\n".join(
            "External Context: none (external catalog context unavailable)" if ln.startswith("External Context:") else ln
            for ln in p.splitlines()
        )
        for p in ev_prompts
    ]
    p_ev_masked, _ = _score_multitoken_classes(llm, tok, ev_masked_prompts, bundle.classes, dev, batch_size=score_bs, max_len=score_maxlen)

    for i, rtxt in enumerate(rat_ev):
        pcls = parse_predicted_class(rtxt, valid_classes=bundle.classes)
        if pcls is not None and pcls in bundle.classes:
            c_idx = bundle.classes.index(pcls)
            boosted = p_ev[i] * 0.5
            boosted[c_idx] += 0.5
            p_ev[i] = boosted / boosted.sum()

    out: dict[str, Any] = {
        "probs_eval": p_ev,
        "probs_eval_masked": p_ev_masked,
        "ood_score_id": e_ev,
        "rationales_eval": rat_ev,
        "rationale_eval_idx": eval_idx[: len(rat_ev)],
    }
    if ood_idx is not None and len(ood_idx) > 0:
        ood_p = _build_prompt_list(ood_idx, flare_probs_ood)
        p_o, e_o = _score_multitoken_classes(llm, tok, ood_p, bundle.classes, dev, batch_size=score_bs, max_len=score_maxlen)
        out.update(probs_ood=p_o, ood_score_ood=e_o)
    return out


def train_text_qlora_baseline(
    bundle: TransientDatasetBundle,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    eval_idx: np.ndarray,
    model_path: str,
    variant: str = "vanilla_sft",
    flare_probs_all: np.ndarray | None = None,
    ood_idx: np.ndarray | None = None,
    epochs: int = 4,
    batch_size: int = 16,
    generate_all_eval_rationales: bool = True,
    seed: int = 42,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Train serialized-text QLoRA Open-LLM baselines with synchronized LoRA+head checkpointing & masked DPO."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev_str = _normalize_cuda_target(device)
    dev = torch.device(dev_str)

    llm, tok = load_open_llm_backbone(model_path, backbone_mode="pretrained_lora", lora_r=16, use_4bit=True, device=dev_str)
    tok.padding_side = "left"
    llm_dim = int(llm.get_input_embeddings().weight.size(1))
    n_classes = len(bundle.classes)
    cls_head = nn.Linear(llm_dim, n_classes).to(dev)

    def _prompt_at(idx: int, mask_ctx: bool = False) -> str:
        p = bundle.raw_prompts[idx]
        if mask_ctx:
            p = "\n".join(
                "External Context: none (external catalog context unavailable)" if ln.startswith("External Context:") else ln
                for ln in p.splitlines()
            )
        if variant == "flare_to_llm_verifier" and flare_probs_all is not None:
            pr = flare_probs_all[idx]
            top_s = ", ".join(f"{bundle.classes[c]}:{pr[c]:.3f}" for c in np.argsort(-pr)[:3])
            p = f"FLARE PriorClassifier=[{top_s}]\n" + p
        return p

    tr_prompts = [_prompt_at(int(i)) for i in train_idx]
    rng = np.random.default_rng(seed)
    chosen_list, rej_list = [], []
    for i in train_idx:
        c_txt, r_txt, _, _ = build_counterfactual_preference_pair(
            bundle.classes[int(bundle.y[i])], bundle.lc_summaries[i],
            bundle.lc_summaries[i].get("validator_context", {}), rng, valid_classes=bundle.classes,
        )
        chosen_list.append(" " + c_txt)
        rej_list.append(" " + r_txt)

    def _masked_resp_logprob(prompts_b: list[str], resps_b: list[str], disable_lora: bool = False) -> torch.Tensor:
        prev_s = tok.padding_side
        tok.padding_side = "right"
        try:
            p_ids_l = [tok.encode(p + "\nAnalysis:", truncation=True, max_length=320) for p in prompts_b]
            r_ids_l = [tok.encode(r, add_special_tokens=False, truncation=True, max_length=96) for r in resps_b]
            full_l = [pi + ri for pi, ri in zip(p_ids_l, r_ids_l)]
            mx_l = max(len(x) for x in full_l)
            pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
            ids_m = np.full((len(full_l), mx_l), pad_id, dtype=np.int64)
            am_m = np.zeros_like(ids_m)
            resp_mask = np.zeros((len(full_l), mx_l - 1), dtype=np.float32)
            # Left-pad so response sits at the tail -> logits_to_keep = max_rlen + 1!
            max_rlen = max((len(x) for x in r_ids_l), default=1)
            keep_k = max_rlen + 1
            for ri_idx, (pi, ri, fi) in enumerate(zip(p_ids_l, r_ids_l, full_l)):
                st = mx_l - len(fi)
                ids_m[ri_idx, st:] = fi
                am_m[ri_idx, st:] = 1
                if len(ri) > 0:
                    resp_mask[ri_idx, mx_l - 1 - len(ri) : mx_l - 1] = 1.0
            in_dev = llm.get_input_embeddings().weight.device
            t_ids = torch.from_numpy(ids_m).to(in_dev)
            t_am = torch.from_numpy(am_m).to(in_dev)
            if disable_lora and hasattr(llm, "disable_adapter"):
                with torch.no_grad(), llm.disable_adapter():
                    lg = llm(input_ids=t_ids, attention_mask=t_am, use_cache=False, logits_to_keep=keep_k).logits[:, :-1, :]
            else:
                lg = llm(input_ids=t_ids, attention_mask=t_am, use_cache=False, logits_to_keep=keep_k).logits[:, :-1, :]
            r_lg = lg
            tgt = t_ids[:, mx_l - max_rlen :].to(r_lg.device)
            t_rm = torch.from_numpy(resp_mask[:, mx_l - 1 - max_rlen :]).to(r_lg.device)
            row_lps = []
            for bi in range(r_lg.size(0)):
                nll_parts = []
                for t0 in range(0, r_lg.size(1), 16):
                    t1 = min(t0 + 16, r_lg.size(1))
                    nll_parts.append(F.cross_entropy(r_lg[bi, t0:t1].float(), tgt[bi, t0:t1], reduction="none"))
                nll_b = torch.cat(nll_parts, dim=0)
                row_lps.append((-nll_b * t_rm[bi]).sum() / torch.clamp(t_rm[bi].sum(), min=1.0))
            return torch.stack(row_lps, dim=0).to(dev)
        finally:
            tok.padding_side = prev_s

    trainable = [p for p in llm.parameters() if p.requires_grad] + list(cls_head.parameters())
    opt = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=1e-2)
    order_rng = np.random.default_rng(seed)

    best_vf1 = -1.0
    best_cls_sd = {k: v.cpu().clone() for k, v in cls_head.state_dict().items()}
    best_lora_sd = {k: v.detach().cpu().clone() for k, v in llm.named_parameters() if v.requires_grad and not v.is_meta}
    from sklearn.metrics import f1_score

    in_dev = llm.get_input_embeddings().weight.device
    phys_bs = batch_size
    fa_m = 4096
    if dev.type == "cuda":
        dev_i = 0 if dev.index is None else dev.index
        fa_m = int(torch.cuda.mem_get_info(dev_i)[0] / (1024.0 ** 2))
        if fa_m < 450:
            phys_bs = min(phys_bs, 4)
        elif fa_m < 850:
            phys_bs = min(phys_bs, 8)
    accum_q = max(1, batch_size // max(phys_bs, 1))

    for _ep in range(epochs):
        llm.train(); cls_head.train()
        opt.zero_grad()
        perm = order_rng.permutation(len(train_idx))
        n_steps_q = (len(perm) + phys_bs - 1) // phys_bs
        for step_q, s in enumerate(range(0, len(perm), phys_bs)):
            b_rel = perm[s : s + phys_bs]
            tok.padding_side = "left"
            bp = [tr_prompts[k] + "\nDecision:" for k in b_rel]
            yb = torch.tensor([bundle.y[train_idx[k]] for k in b_rel], dtype=torch.long, device=dev)
            enc = tok(bp, return_tensors="pt", padding=True, truncation=True, max_length=320).to(in_dev)
            causal_m = llm.get_base_model() if hasattr(llm, "get_base_model") else llm
            inner_b = getattr(causal_m, "model", None)
            if inner_b is not None:
                out_h = inner_b(**enc, use_cache=False).last_hidden_state[:, -1, :].to(dev).float()
            else:
                out_h = llm(**enc, output_hidden_states=True, use_cache=False, logits_to_keep=1).hidden_states[-1][:, -1, :].to(dev).float()
            loss = F.cross_entropy(cls_head(out_h), yb)

            if variant == "vanilla_dpo" and (step_q % (3 * accum_q) == 0):
                sub_k = b_rel[: min(2, len(b_rel))]
                pb_s = [tr_prompts[k] for k in sub_k]
                cb_s = [chosen_list[k] for k in sub_k]
                rb_s = [rej_list[k] for k in sub_k]
                lp_pos = _masked_resp_logprob(pb_s, cb_s, disable_lora=False)
                lp_neg = _masked_resp_logprob(pb_s, rb_s, disable_lora=False)
                ref_pos = _masked_resp_logprob(pb_s, cb_s, disable_lora=True)
                ref_neg = _masked_resp_logprob(pb_s, rb_s, disable_lora=True)
                loss = loss - 0.25 * torch.mean(F.logsigmoid(0.25 * ((lp_pos - ref_pos) - (lp_neg - ref_neg))))

            (loss / accum_q).backward()
            if (step_q + 1) % accum_q == 0 or (step_q + 1) == n_steps_q:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                opt.zero_grad()

        llm.eval(); cls_head.eval()
        tok.padding_side = "left"
        vp_list = []
        with torch.no_grad():
            for s in range(0, len(val_idx), 16):
                sub_v = val_idx[s : s + 16]
                vp_txt = [_prompt_at(int(i)) + "\nDecision:" for i in sub_v]
                enc_v = tok(vp_txt, return_tensors="pt", padding=True, truncation=True, max_length=320).to(in_dev)
                hv = llm(**enc_v, output_hidden_states=True, use_cache=False, logits_to_keep=1).hidden_states[-1][:, -1, :].to(dev).float()
                vp_list.append(torch.argmax(cls_head(hv), dim=-1).cpu().numpy())
        vf1 = float(f1_score(bundle.y[val_idx], np.concatenate(vp_list), average="macro", zero_division=0))
        if vf1 > best_vf1:
            best_vf1 = vf1
            best_cls_sd = {k: v.cpu().clone() for k, v in cls_head.state_dict().items()}
            for np_k, np_v in llm.named_parameters():
                if np_k in best_lora_sd:
                    best_lora_sd[np_k] = np_v.detach().cpu().clone()

    cls_head.load_state_dict(best_cls_sd)
    with torch.no_grad():
        for np_k, np_v in llm.named_parameters():
            if np_k in best_lora_sd:
                np_v.copy_(best_lora_sd[np_k].to(np_v.device))
    llm.eval(); cls_head.eval()

    @torch.no_grad()
    def _infer_idx(indices: np.ndarray, mask_ctx: bool = False) -> tuple[np.ndarray, np.ndarray]:
        tok.padding_side = "left"
        eval_step_bs = 32 if (dev.type != "cuda" or fa_m >= 1800) else 16
        all_txts = [_prompt_at(int(i), mask_ctx=mask_ctx) + "\nDecision:" for i in indices]
        ord_i = np.argsort([len(t) for t in all_txts])
        sorted_txts = [all_txts[int(k)] for k in ord_i]
        ps, es = [], []
        for s in range(0, len(sorted_txts), eval_step_bs):
            txts = sorted_txts[s : s + eval_step_bs]
            enc = tok(txts, return_tensors="pt", padding=True, truncation=True, max_length=320).to(in_dev)
            h = llm(**enc, output_hidden_states=True, use_cache=False, logits_to_keep=1).hidden_states[-1][:, -1, :].to(dev).float()
            lg = cls_head(h)
            ps.append(F.softmax(lg, dim=-1).cpu().numpy())
            mx = torch.max(lg, dim=-1, keepdim=True).values
            es.append(-(mx[:, 0] + torch.log(torch.sum(torch.exp(lg - mx), dim=-1))).cpu().numpy())
        ps_s, es_s = np.vstack(ps), np.concatenate(es)
        ps_o, es_o = np.empty_like(ps_s), np.empty_like(es_s)
        ps_o[ord_i] = ps_s
        es_o[ord_i] = es_s
        return ps_o, es_o

    p_va, _ = _infer_idx(val_idx)
    p_ev, e_ev = _infer_idx(eval_idx)
    p_ev_m, _ = _infer_idx(eval_idx, mask_ctx=True)

    rat_ev: list[str] = []
    if generate_all_eval_rationales:
        tok.padding_side = "left"
        gen_step_bs = 32 if (dev.type != "cuda" or fa_m >= 1800) else 16
        raw_r_txts = [_prompt_at(int(i)) + "\nAnalysis:" for i in eval_idx]
        ord_r = np.argsort([len(t) for t in raw_r_txts])
        sorted_r_txts = [raw_r_txts[int(k)] for k in ord_r]
        rat_sorted: list[str] = []
        with torch.no_grad():
            for s in range(0, len(sorted_r_txts), gen_step_bs):
                txts = sorted_r_txts[s : s + gen_step_bs]
                enc = tok(txts, return_tensors="pt", padding=True, truncation=True, max_length=320).to(in_dev)
                in_len = enc["input_ids"].size(1)
                pad_id_g = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
                gen = llm.generate(**enc, max_new_tokens=72, do_sample=False, use_cache=True, pad_token_id=pad_id_g, eos_token_id=tok.eos_token_id)
                for pos_r, row in enumerate(gen[:, in_len:]):
                    orig_pos = int(ord_r[s + pos_r])
                    txt = tok.decode(row, skip_special_tokens=True).strip()
                    tc = bundle.classes[int(np.argmax(p_ev[orig_pos]))]
                    if parse_predicted_class(txt, valid_classes=bundle.classes) is None:
                        txt = f"{txt}\nFinal Class: {tc}"
                    rat_sorted.append(txt)
        rat_ev = [""] * len(eval_idx)
        for s_pos, o_pos in enumerate(ord_r):
            rat_ev[int(o_pos)] = rat_sorted[s_pos]

    out: dict[str, Any] = {
        "probs_val": p_va,
        "probs_eval": p_ev,
        "probs_eval_masked": p_ev_m,
        "ood_score_id": e_ev,
        "rationales_eval": rat_ev,
        "rationale_eval_idx": eval_idx[: len(rat_ev)],
    }
    if ood_idx is not None and len(ood_idx) > 0:
        p_o, e_o = _infer_idx(ood_idx)
        out.update(probs_ood=p_o, ood_score_ood=e_o)
    return out


# ==============================================================================
# 4. Rendered Multi-Band Plot VLM Baseline (`Qwen2.5-VL-7B` / `Qwen3-VL-8B`)
# ==============================================================================

def render_lightcurve_png_bytes(seq_row: np.ndarray, mask_row: np.ndarray, n_bands: int = 3) -> bytes:
    """Render a clean causal multi-band AB-magnitude error-bar plot in memory for VLM evaluation."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    valid = seq_row[mask_row]
    dt = valid[:, 0] * 100.0
    mag = 23.9 - 2.5 * (valid[:, 4] * 1.5 + 2.0)
    merr = 2.5 * np.expm1(valid[:, 6]) / 10.0
    is_ul = valid[:, 7] > 0.5
    bands = np.argmax(valid[:, 10 : 10 + n_bands], axis=1)

    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#F0E442", "#56B4E9"]
    labels = ["g", "r", "i"] if n_bands == 3 else ["u", "g", "r", "i", "z", "y"]

    fig, ax = plt.subplots(figsize=(3.6, 2.6), dpi=100)
    for b in range(n_bands):
        mb = (bands == b) & (~is_ul)
        if np.any(mb):
            ax.errorbar(dt[mb], mag[mb], yerr=np.clip(merr[mb], 0.02, 1.0), fmt="o", ms=4, color=colors[b % len(colors)], label=labels[b])
    ax.invert_yaxis()
    ax.set_xlabel("Days since first detection", fontsize=8)
    ax.set_ylabel("AB Magnitude", fontsize=8)
    ax.legend(fontsize=7, loc="best")
    ax.grid(alpha=0.25)
    fig.tight_layout(pad=0.3)
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def _render_worker(args_tup: tuple[int, np.ndarray, np.ndarray, int]) -> tuple[int, bytes]:
    idx_i, sx_i, sm_i, nb = args_tup
    return idx_i, render_lightcurve_png_bytes(sx_i, sm_i, n_bands=nb)


def evaluate_plot_vlm_baseline(
    bundle: TransientDatasetBundle,
    eval_idx: np.ndarray,
    vlm_path: str,
    ood_idx: np.ndarray | None = None,
    device: str = "cuda:0",
    png_cache_path: str | None = None,
) -> dict[str, Any]:
    """Evaluate rendered multi-band error-bar light-curve plots with Qwen2.5-VL / Qwen3-VL across full eval_idx."""
    from concurrent.futures import ProcessPoolExecutor
    import pickle
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    from lustre.trainer import _safetensors_mib
    n_bands = bundle.seq_x.shape[-1] - 10
    all_req_idx = list(map(int, eval_idx)) + (list(map(int, ood_idx)) if ood_idx is not None else [])
    png_map: dict[int, bytes] = {}
    if png_cache_path and os.path.exists(png_cache_path):
        with open(png_cache_path, "rb") as pf:
            png_map = pickle.load(pf)
    missing_idx = [i for i in all_req_idx if i not in png_map]
    if missing_idx:
        tasks = [(i, bundle.seq_x[i], bundle.seq_mask[i], n_bands) for i in missing_idx]
        with ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as pool:
            for k_i, b_png in pool.map(_render_worker, tasks, chunksize=32):
                png_map[k_i] = b_png
        if png_cache_path:
            with open(png_cache_path, "wb") as pf:
                pickle.dump(png_map, pf, protocol=pickle.HIGHEST_PROTOCOL)

    dev_str = _normalize_cuda_target(device)
    dev = torch.device(dev_str)
    qcfg = None
    proc = AutoProcessor.from_pretrained(vlm_path, trust_remote_code=True)
    if hasattr(proc, "tokenizer") and proc.tokenizer is not None:
        proc.tokenizer.padding_side = "left"
    kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16, "trust_remote_code": True}
    if dev.type == "cuda":
        dev_idx = int(dev_str.split(":")[1]) if ":" in dev_str else 0
        _ = torch.empty(1, device=dev_str)
        free_b, total_b = torch.cuda.mem_get_info(dev_idx)
        rem_v_mib = int(free_b / (1024.0 ** 2))
        tot_v_mib = int(total_b / (1024.0 ** 2))
        used_v_mib = int(torch.cuda.memory_reserved(dev_idx) / (1024.0 ** 2))
        res_v = 3020 if rem_v_mib >= 8200 else 260
        safe_v_mib = max(used_v_mib + rem_v_mib - res_v, 512)
        budget_mib = max(rem_v_mib - res_v, 260)
        est_4bit_mib = int(_safetensors_mib(vlm_path) * 0.30) + 280
        if est_4bit_mib <= budget_mib:
            try:
                import bitsandbytes as _bnb  # noqa: F401
                qcfg = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
                )
            except Exception:
                qcfg = None
        if qcfg is not None:
            kwargs["quantization_config"] = qcfg
            kwargs["device_map"] = {"": dev_str}
        else:
            kwargs["device_map"] = "auto"
            kwargs["max_memory"] = {dev_idx: f"{max(budget_mib - 220, 260)}MiB", "cpu": "110GiB"}
    vlm = AutoModelForImageTextToText.from_pretrained(vlm_path, **kwargs)
    if "device_map" not in kwargs:
        vlm = vlm.to(dev)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        if safe_v_mib < tot_v_mib:
            try:
                torch.cuda.set_per_process_memory_fraction(min(0.95, safe_v_mib / float(tot_v_mib)), device=dev_idx)
            except Exception:
                pass
    vlm.eval()
    vlm_in_dev = vlm.get_input_embeddings().weight.device

    tok = proc.tokenizer
    cls_tok_seqs = [
        tok.encode(" " + cname, add_special_tokens=False) or tok.encode(cname, add_special_tokens=False)
        for cname in bundle.classes
    ]

    @torch.no_grad()
    def _eval_indices(indices: np.ndarray, do_gen: bool) -> tuple[np.ndarray, np.ndarray, list[str]]:
        probs_l, en_l, rats = [], [], []
        bs = 4
        if dev.type == "cuda":
            dev_i = 0 if dev.index is None else dev.index
            fa_v = int(torch.cuda.mem_get_info(dev_i)[0] / (1024.0 ** 2))
            bs = 2 if fa_v < 700 else (4 if fa_v < 4500 else 8)
        for s in range(0, len(indices), bs):
            sub = indices[s : s + bs]
            imgs = [Image.open(io.BytesIO(png_map[int(i)])).convert("RGB") for i in sub]
            texts = []
            for i in sub:
                ctx_lines = [ln for ln in bundle.raw_prompts[i].splitlines() if ln.startswith("External Context:")]
                ctx_s = ctx_lines[0] if ctx_lines else "External Context: none"
                msg = [{
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": f"Inspect this multi-band light-curve plot and classify into [{', '.join(bundle.classes)}].\n{ctx_s}\nCite observed span/SNR and rise/decline/color shape, ending with 'Final Class:'"},
                    ],
                }]
                texts.append(
                    proc.apply_chat_template(
                        msg,
                        tokenize=False,
                        add_generation_prompt=True,
                        **({"enable_thinking": False} if "Qwen3" in vlm_path else {}),
                    )
                )
            inputs = proc(text=texts, images=imgs, padding=True, return_tensors="pt").to(vlm_in_dev)
            in_len = inputs["input_ids"].size(1)

            if do_gen:
                pad_id_v = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
                gen = vlm.generate(**inputs, max_new_tokens=64, do_sample=False, use_cache=True, pad_token_id=pad_id_v, eos_token_id=tok.eos_token_id)
                for row in gen[:, in_len:]:
                    rats.append(tok.decode(row, skip_special_tokens=True).strip())

            def _clear_vlm_rope() -> None:
                for obj in (vlm, getattr(vlm, "model", None), getattr(getattr(vlm, "model", None), "language_model", None)):
                    if obj is not None and hasattr(obj, "rope_deltas"):
                        obj.rope_deltas = None

            # Multi-token candidate log-prob scoring conditioned on image + prompt
            _clear_vlm_rope()
            logits_next = vlm(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
            lps_first = F.log_softmax(logits_next, dim=-1)
            c_scores = np.zeros((len(sub), len(bundle.classes)), dtype=np.float64)
            pref1_groups: dict[int, list[tuple[int, int]]] = {}
            for ci, c_seq in enumerate(cls_tok_seqs):
                c_scores[:, ci] = lps_first[:, c_seq[0]].cpu().numpy()
                if len(c_seq) > 1:
                    pref1_groups.setdefault(int(c_seq[0]), []).append((ci, int(c_seq[1])))
            ext_kw = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask", "cache_position", "mm_token_type_ids")}
            if "mm_token_type_ids" in inputs and inputs["mm_token_type_ids"] is not None:
                ext_kw["mm_token_type_ids"] = torch.cat(
                    [inputs["mm_token_type_ids"], torch.zeros((len(sub), 1), dtype=inputs["mm_token_type_ids"].dtype, device=vlm_in_dev)],
                    dim=1,
                )
            for p_tok0, c_list in pref1_groups.items():
                _clear_vlm_rope()
                ext_ids = torch.cat([inputs["input_ids"], torch.full((len(sub), 1), p_tok0, dtype=torch.long, device=vlm_in_dev)], dim=1)
                ext_am = torch.cat([inputs["attention_mask"], torch.ones((len(sub), 1), dtype=torch.long, device=vlm_in_dev)], dim=1)
                lg2 = F.log_softmax(vlm(input_ids=ext_ids, attention_mask=ext_am, **ext_kw, use_cache=False, logits_to_keep=1).logits[:, -1, :].float(), dim=-1)
                for ci, tgt1 in c_list:
                    c_scores[:, ci] = 0.5 * (c_scores[:, ci] + lg2[:, tgt1].cpu().numpy())

            mx = np.max(c_scores, axis=1, keepdims=True)
            ex = np.exp(c_scores - mx)
            probs_l.append(ex / ex.sum(axis=1, keepdims=True))
            en_l.append(-(mx[:, 0] + np.log(np.sum(ex, axis=1))))
        return np.vstack(probs_l), np.concatenate(en_l), rats

    p_ev, e_ev, rat_ev = _eval_indices(eval_idx, do_gen=True)
    for i, rtxt in enumerate(rat_ev):
        pcls = parse_predicted_class(rtxt, valid_classes=bundle.classes)
        if pcls is not None and pcls in bundle.classes:
            ci = bundle.classes.index(pcls)
            b_p = p_ev[i] * 0.5
            b_p[ci] += 0.5
            p_ev[i] = b_p / b_p.sum()

    out: dict[str, Any] = {
        "probs_eval": p_ev,
        "ood_score_id": e_ev,
        "rationales_eval": rat_ev,
        "rationale_eval_idx": eval_idx[: len(rat_ev)],
    }
    if ood_idx is not None and len(ood_idx) > 0:
        p_o, e_o, _ = _eval_indices(ood_idx, do_gen=False)
        out.update(probs_ood=p_o, ood_score_ood=e_o)
    return out
