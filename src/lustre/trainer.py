"""End-to-end Training, Evaluation, and Calibration Engine for LUSTRE."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from lustre.alignment import HierarchySpec, LUSTREModel, symmetric_js_divergence
from lustre.calibration import LatentLogitDisguiseDetector, StandardizedMaxMondrianCalibrator
from lustre.data import TransientDatasetBundle
from lustre.tokenization import TrainOnlyFeatureScaler
from lustre.validator import build_counterfactual_preference_pair, parse_predicted_class


class _LUSTRETrainDataset(Dataset):
    """Training dataset pairing irregular sequences, context blocks, and PRV counterfactual rationales."""

    def __init__(
        self,
        seq_x: np.ndarray,
        seq_mask: np.ndarray,
        lc_norm: np.ndarray,
        lc_obs: np.ndarray,
        ctx_norm: np.ndarray,
        ctx_obs: np.ndarray,
        m_centered: np.ndarray,
        y: np.ndarray,
        chosen_ids: np.ndarray | None = None,
        chosen_mask: np.ndarray | None = None,
        rejected_ids: np.ndarray | None = None,
        rejected_mask: np.ndarray | None = None,
        prv_margins: np.ndarray | None = None,
    ) -> None:
        self.seq_x = torch.from_numpy(seq_x)
        self.seq_mask = torch.from_numpy(seq_mask)
        self.lc_norm = torch.from_numpy(lc_norm)
        self.lc_obs = torch.from_numpy(lc_obs)
        self.ctx_norm = torch.from_numpy(ctx_norm)
        self.ctx_obs = torch.from_numpy(ctx_obs)
        self.m_centered = torch.from_numpy(m_centered)
        self.y = torch.from_numpy(y)
        self.has_dpo = chosen_ids is not None
        if self.has_dpo:
            self.chosen_ids = torch.from_numpy(chosen_ids)
            self.chosen_mask = torch.from_numpy(chosen_mask)
            self.rejected_ids = torch.from_numpy(rejected_ids)
            self.rejected_mask = torch.from_numpy(rejected_mask)
            self.prv_margins = torch.from_numpy(prv_margins)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        item = {
            "seq_x": self.seq_x[i],
            "seq_mask": self.seq_mask[i],
            "lc_norm": self.lc_norm[i],
            "lc_obs": self.lc_obs[i],
            "ctx_norm": self.ctx_norm[i],
            "ctx_obs": self.ctx_obs[i],
            "m_centered": self.m_centered[i],
            "y": self.y[i],
        }
        if self.has_dpo:
            item["chosen_ids"] = self.chosen_ids[i]
            item["chosen_mask"] = self.chosen_mask[i]
            item["rejected_ids"] = self.rejected_ids[i]
            item["rejected_mask"] = self.rejected_mask[i]
            item["prv_margins"] = self.prv_margins[i]
        return item


def _normalize_cuda_target(device: str) -> str:
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        return f"cuda:{0 if dev.index is None else dev.index}"
    return "cpu"


def _safetensors_mib(model_path: str) -> float:
    from pathlib import Path
    p = Path(model_path)
    if not p.exists():
        return 0.0
    total = sum(f.stat().st_size for f in p.glob("*.safetensors"))
    return float(total) / (1024.0 ** 2)


def load_open_llm_backbone(
    model_path: str,
    backbone_mode: str = "pretrained_lora",
    lora_r: int = 16,
    lora_alpha: int = 32,
    use_4bit: bool = True,
    device: str = "cuda:0",
    inference_only: bool = False,
) -> tuple[Any, Any]:
    """Load an open-weight causal LM (`Qwen2.5`, `Qwen3`, `Llama-3.2`) with co-tenant-safe VRAM budgeting & zero meta-tensor bugs."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    dev_target = _normalize_cuda_target(device)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if backbone_mode == "random_init_llm":
        cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        n_lay = min(int(getattr(cfg, "num_hidden_layers", 12)), 6)
        cfg.num_hidden_layers = n_lay
        if hasattr(cfg, "layer_types") and cfg.layer_types is not None:
            cfg.layer_types = list(cfg.layer_types)[:n_lay]
        if hasattr(cfg, "max_window_layers") and cfg.max_window_layers is not None:
            cfg.max_window_layers = min(int(cfg.max_window_layers), n_lay)
        llm = AutoModelForCausalLM.from_config(
            cfg, torch_dtype=torch.bfloat16
        ).to(dev_target)
        for p in llm.parameters():
            p.requires_grad = False
        if not inference_only and hasattr(llm, "gradient_checkpointing_enable"):
            llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if lora_r > 0:
            lora_cfg = LoraConfig(
                r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.05, bias="none",
                task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            )
            llm = get_peft_model(llm, lora_cfg)
        return llm, tokenizer

    quant_cfg = None
    load_kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "trust_remote_code": True,
    }
    need_post_dispatch = False
    dev_idx = 0
    gpu_cap = 1024
    est_4bit_mib = int(_safetensors_mib(model_path) * 0.31) + 80
    budget_mib = 24000

    if dev_target.startswith("cuda"):
        dev_idx = int(dev_target.split(":")[1]) if ":" in dev_target else 0
        # Pre-initialize BOTH forward and C++ autograd backward cuBLAS handles before measuring free VRAM!
        _w = torch.ones((4, 4), device=dev_target, dtype=torch.bfloat16, requires_grad=True)
        (_w @ _w).sum().backward()
        del _w
        torch.cuda.empty_cache()
        free_b, total_b = torch.cuda.mem_get_info(dev_idx)
        rem_mib = int(free_b / (1024.0 ** 2))
        tot_mib = int(total_b / (1024.0 ** 2))
        # Cap PyTorch caching allocator so co-tenant >3000 MiB guard (or >=60 MiB on tight slots) always holds
        used_now_mib = int(torch.cuda.memory_reserved(dev_idx) / (1024.0 ** 2))
        reserve_guard = 3050 if rem_mib >= 5200 else 60
        safe_cap_mib = max(used_now_mib + rem_mib - reserve_guard, 256)
        budget_mib = max(rem_mib - max(reserve_guard, 220), 240)
        raw_bf16_mib = int(_safetensors_mib(model_path)) + 80

        if inference_only and (not use_4bit or raw_bf16_mib <= budget_mib - 2200):
            load_kwargs["device_map"] = {"": dev_target}
        elif use_4bit and backbone_mode in ("pretrained_lora", "frozen_llm") and (est_4bit_mib <= budget_mib):
            try:
                import bitsandbytes as _bnb  # noqa: F401
                quant_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
            except Exception:
                quant_cfg = None
            if quant_cfg is not None:
                load_kwargs["quantization_config"] = quant_cfg
                load_kwargs["device_map"] = {"": dev_target}
            else:
                gpu_cap = max(min(budget_mib, rem_mib - 220), 240)
                need_post_dispatch = True
        else:
            gpu_cap = max(min(budget_mib, rem_mib - 220), 240)
            if backbone_mode == "pretrained_lora" and lora_r > 0:
                # Materialize real BF16 weights on CPU first, attach LoRA (zero meta tensors!), then dispatch across GPU+CPU!
                load_kwargs["device_map"] = {"": "cpu"}
                need_post_dispatch = True
            else:
                load_kwargs["device_map"] = "auto"
                load_kwargs["max_memory"] = {dev_idx: f"{gpu_cap}MiB", "cpu": "110GiB"}

    llm = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    if "device_map" not in load_kwargs:
        llm = llm.to(dev_target)
    if dev_target.startswith("cuda"):
        torch.cuda.empty_cache()
        if safe_cap_mib < tot_mib:
            try:
                torch.cuda.set_per_process_memory_fraction(min(0.95, safe_cap_mib / float(tot_mib)), device=dev_idx)
            except Exception:
                pass

    for p in llm.parameters():
        p.requires_grad = False

    # Enable gradient checkpointing whenever gradients flow through the LLM (including frozen_llm prefix tuning / Time-LLM!)
    need_gc = not inference_only

    if need_gc and hasattr(llm, "gradient_checkpointing_enable"):
        try:
            llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except Exception:
            pass
    if need_gc and hasattr(llm, "enable_input_require_grads"):
        try:
            llm.enable_input_require_grads()
        except Exception:
            pass

    if backbone_mode == "pretrained_lora" and lora_r > 0:
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        llm = get_peft_model(llm, lora_cfg)

    if need_post_dispatch and dev_target.startswith("cuda"):
        from accelerate import dispatch_model, infer_auto_device_map
        no_split = getattr(llm, "_no_split_modules", None) or ["Qwen2DecoderLayer", "Qwen3DecoderLayer", "LlamaDecoderLayer"]
        dmap = infer_auto_device_map(
            llm,
            max_memory={dev_idx: f"{gpu_cap}MiB", "cpu": "110GiB"},
            no_split_module_classes=list(no_split),
        )
        llm = dispatch_model(llm, device_map=dmap)
    return llm, tokenizer


def _build_tier2_ctrl_tag(cls_name: str, lcs: dict[str, Any]) -> str:
    vc = lcs.get("validator_context", {}) or {}
    parts = [f"Tier1={cls_name}"]
    mp = vc.get("M_pseudo", np.nan)
    sp = vc.get("host_sep_arcsec", np.nan)
    gb = vc.get("gal_b_deg", np.nan)
    if mp is not None and not np.isnan(float(mp)):
        parts.append(f"M_pseudo={float(mp):.2f}")
    if sp is not None and not np.isnan(float(sp)):
        parts.append(f"host_offset={float(sp):.2f}arcsec")
    else:
        parts.append("host_offset=none")
    if gb is not None and not np.isnan(float(gb)):
        parts.append(f"abs_b={abs(float(gb)):.1f}deg")
    return "[" + "; ".join(parts) + "]"


def _tokenize_rationale_pairs(
    tokenizer: Any,
    bundle: TransientDatasetBundle,
    train_idx: np.ndarray,
    max_len: int = 96,
    use_observed_lead: bool = False,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    chosen_texts: list[str] = []
    rejected_texts: list[str] = []
    margins: list[float] = []
    eos_s = getattr(tokenizer, "eos_token", "") or ""
    for idx in train_idx:
        true_cls = bundle.classes[int(bundle.y[idx])]
        summ = bundle.lc_summaries[idx]
        vctx = summ.get("validator_context", {})
        c_txt, r_txt, _, m_val = build_counterfactual_preference_pair(
            true_cls, summ, vctx, rng, valid_classes=bundle.classes
        )
        if use_observed_lead:
            ctrl = _build_tier2_ctrl_tag(true_cls, summ)
            chosen_texts.append(f" {ctrl} {c_txt}{eos_s}")
            rejected_texts.append(f" {ctrl} {r_txt}{eos_s}")
        else:
            chosen_texts.append(" " + c_txt)
            rejected_texts.append(" " + r_txt)
        margins.append(m_val)

    prev_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "right"
    try:
        c_enc = tokenizer(chosen_texts, padding="max_length", truncation=True, max_length=max_len, add_special_tokens=False, return_tensors="np")
        r_enc = tokenizer(rejected_texts, padding="max_length", truncation=True, max_length=max_len, add_special_tokens=False, return_tensors="np")
    finally:
        tokenizer.padding_side = prev_side
    return (
        c_enc["input_ids"].astype(np.int64),
        c_enc["attention_mask"].astype(np.int64),
        r_enc["input_ids"].astype(np.int64),
        r_enc["attention_mask"].astype(np.int64),
        np.asarray(margins, dtype=np.float32),
    )


def train_and_evaluate_lustre(
    bundle: TransientDatasetBundle,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    eval_idx: np.ndarray,
    ood_idx: np.ndarray | None = None,
    extra_eval_bundles: dict[str, tuple[TransientDatasetBundle, np.ndarray]] | None = None,
    model_path: str | None = None,
    backbone_mode: str = "pretrained_lora",
    use_context: bool = True,
    use_continuous_stream: bool = True,
    use_physical_stream: bool = True,
    use_qr_orthogonal_gate: bool = True,
    use_lexical_prototypes: bool = True,
    use_logit_adjustment: bool = True,
    use_counterfactual_dpo: bool = True,
    conformal_mode: str = "max_mondrian",
    ood_use_latent: bool = True,
    ood_use_logit_conflict: bool = True,
    m_seq_tokens: int = 12,
    lora_r: int = 16,
    lambda_cpva: float = 0.35,
    cf_drop_prob: float = 0.35,
    epochs: int = 8,
    batch_size: int = 32,
    grad_accum: int = 2,
    lr: float = 4e-4,
    generate_eval_rationales: bool = False,
    use_observed_lead: bool = False,
    max_rationale_eval: int | None = None,
    seed: int = 42,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Train LUSTRE once and evaluate across primary + optional shifted test regimes."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev_str = _normalize_cuda_target(device)
    dev = torch.device(dev_str)

    scaler = TrainOnlyFeatureScaler.fit(bundle.lc_features[train_idx], bundle.ctx_features[train_idx])
    hierarchy = HierarchySpec.from_training_labels(
        bundle.y[train_idx],
        bundle.class_to_coarse,
        n_classes=len(bundle.classes),
        n_coarse=len(bundle.coarse_classes),
    )

    llm, tokenizer = None, None
    if backbone_mode != "standalone_transformer":
        assert model_path is not None, "model_path required for open-LLM backbone modes"
        llm, tokenizer = load_open_llm_backbone(
            model_path=model_path,
            backbone_mode=backbone_mode,
            lora_r=lora_r,
            use_4bit=True,
            device=dev_str,
        )

    model = LUSTREModel(
        seq_in_dim=bundle.seq_x.shape[-1],
        lc_feat_dim=bundle.lc_features.shape[-1],
        ctx_dim=bundle.ctx_features.shape[-1],
        hierarchy=hierarchy,
        class_names=bundle.classes,
        backbone_mode=backbone_mode,
        llm_model=llm,
        tokenizer=tokenizer,
        m_seq_tokens=m_seq_tokens,
        use_continuous_stream=use_continuous_stream,
        use_physical_stream=use_physical_stream,
        use_qr_orthogonal_gate=use_qr_orthogonal_gate,
        use_lexical_prototypes=use_lexical_prototypes,
        use_logit_adjustment=use_logit_adjustment,
    )
    model.pipt.to(dev)
    model.hla_head.to(dev)
    if model.standalone is not None:
        model.standalone.to(dev)
    if model.decision_prompt_ids is not None:
        model.decision_prompt_ids = model.decision_prompt_ids.to(dev)

    def _prep_arrays(target_b: TransientDatasetBundle, idx: np.ndarray) -> tuple[np.ndarray, ...]:
        lcn, lco = scaler.transform_lc(target_b.lc_features[idx])
        if use_context:
            ctxn, ctxo, m_cent = scaler.transform_ctx(target_b.ctx_features[idx])
        else:
            ctxn = np.zeros_like(target_b.ctx_features[idx], dtype=np.float32)
            ctxo = np.zeros_like(ctxn, dtype=np.float32)
            m_cent = -scaler.mask_mean[None, :].repeat(len(idx), axis=0)
        return target_b.seq_x[idx], target_b.seq_mask[idx], lcn, lco, ctxn, ctxo, m_cent

    tr_arrs = _prep_arrays(bundle, train_idx)
    dpo_arrays = (None, None, None, None, None)
    run_dpo = (
        use_counterfactual_dpo
        and (tokenizer is not None)
        and (backbone_mode not in ("frozen_llm", "standalone_transformer"))
        and hasattr(llm, "disable_adapter")
    )
    if run_dpo:
        dpo_maxlen = 136 if use_observed_lead else 68
        dpo_arrays = _tokenize_rationale_pairs(
            tokenizer, bundle, train_idx, max_len=dpo_maxlen, use_observed_lead=use_observed_lead, seed=seed
        )

    # Adapt physical micro-batch size to post-load free GPU VRAM while preserving exact effective batch size = 32!
    eff_target_bs = max(batch_size * max(grad_accum, 1), 32)
    phys_bs = batch_size
    if dev.type == "cuda" and model.llm is not None:
        dev_i = 0 if dev.index is None else dev.index
        free_after_mib = int(torch.cuda.mem_get_info(dev_i)[0] / (1024.0 ** 2))
        if free_after_mib < 850:
            phys_bs = min(phys_bs, 6)
        elif free_after_mib < 2500:
            phys_bs = min(phys_bs, 16)
        else:
            phys_bs = min(phys_bs, 32)
    eff_accum = max(1, eff_target_bs // max(phys_bs, 1))

    train_ds = _LUSTRETrainDataset(*tr_arrs, bundle.y[train_idx], *dpo_arrays)
    train_loader = DataLoader(train_ds, batch_size=phys_bs, shuffle=True, drop_last=False)

    enc_params = (
        [p for p in model.pipt.parameters() if p.requires_grad]
        + [p for p in model.hla_head.parameters() if p.requires_grad]
        + ([p for p in model.standalone.parameters() if p.requires_grad] if model.standalone is not None else [])
    )
    lora_params = [p for p in model.llm.parameters() if p.requires_grad] if model.llm is not None else []
    trainable_params = enc_params + lora_params
    n_trainable = sum(p.numel() for p in trainable_params)
    enc_lr = max(lr * 1.35, 5.2e-4) if model.llm is not None else lr
    param_groups = [{"params": enc_params, "lr": enc_lr, "weight_decay": 1e-2}]
    if lora_params:
        param_groups.append({"params": lora_params, "lr": lr, "weight_decay": 1e-2})
    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    block_col_tensors = [torch.tensor(cols, device=dev, dtype=torch.long) for cols in bundle.context_blocks.values()]
    mask_mean_t = torch.from_numpy(scaler.mask_mean).to(dev)

    @torch.no_grad()
    def _infer_split(target_b: TransientDatasetBundle, idx: np.ndarray, force_zero_context: bool = False) -> dict[str, Any]:
        model.eval()
        sx, sm, lcn, lco, ctxn, ctxo, m_cent = _prep_arrays(target_b, idx)
        if force_zero_context:
            ctxn = np.zeros_like(ctxn)
            ctxo = np.zeros_like(ctxo)
            m_cent = -scaler.mask_mean[None, :].repeat(len(idx), axis=0)

        probs_l, probs_g_l, ell_g_l, h_l, bl_l = [], [], [], [], []
        t0 = time.perf_counter()
        if dev.type == "cuda" and model.llm is not None:
            dev_i = 0 if dev.index is None else dev.index
            fa_m = int(torch.cuda.mem_get_info(dev_i)[0] / (1024.0 ** 2))
            eval_bs = 16 if fa_m < 420 else (32 if fa_m < 900 else 64)
        else:
            eval_bs = max(batch_size * 2, 64)
        for start in range(0, len(idx), eval_bs):
            sl = slice(start, min(start + eval_bs, len(idx)))
            hla_out, _, _ = model.forward_decision(
                torch.from_numpy(sx[sl]).to(dev),
                torch.from_numpy(sm[sl]).to(dev),
                torch.from_numpy(lcn[sl]).to(dev),
                torch.from_numpy(lco[sl]).to(dev),
                torch.from_numpy(ctxn[sl]).to(dev),
                torch.from_numpy(ctxo[sl]).to(dev),
                torch.from_numpy(mc[sl] if False else m_cent[sl]).to(dev),
            )
            probs_l.append(hla_out["probs"].cpu().numpy())
            probs_g_l.append(hla_out["probs_coarse"].cpu().numpy())
            ell_g_l.append(hla_out["ell_g"].cpu().numpy())
            h_l.append(hla_out["h_norm"].cpu().numpy())
            bl_l.append(hla_out["balanced_logits"].cpu().numpy())
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "probs": np.vstack(probs_l),
            "probs_coarse": np.vstack(probs_g_l),
            "ell_g": np.vstack(ell_g_l),
            "h_norm": np.vstack(h_l),
            "balanced_logits": np.vstack(bl_l),
            "ms_per_object": elapsed_ms / max(len(idx), 1),
        }

    best_val_f1 = -1.0
    best_pipt_state = {k: v.detach().cpu().clone() for k, v in model.pipt.state_dict().items()}
    best_hla_state = {k: v.detach().cpu().clone() for k, v in model.hla_head.state_dict().items()}
    best_lora_state = {
        k: v.detach().cpu().clone()
        for k, v in model.llm.named_parameters() if v.requires_grad and not v.is_meta
    } if model.llm is not None else {}
    best_standalone_state = {
        k: v.detach().cpu().clone() for k, v in model.standalone.state_dict().items()
    } if model.standalone is not None else {}

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    from sklearn.metrics import f1_score

    opt_step = 0
    for _ep in range(epochs):
        model.train()
        opt.zero_grad()
        for step_i, batch in enumerate(train_loader):
            sx = batch["seq_x"].to(dev)
            sm = batch["seq_mask"].to(dev)
            lcn = batch["lc_norm"].to(dev)
            lco = batch["lc_obs"].to(dev)
            ctxn = batch["ctx_norm"].to(dev)
            ctxo = batch["ctx_obs"].to(dev)
            mc = batch["m_centered"].to(dev)
            yb = batch["y"].to(dev)

            is_update_boundary = ((step_i + 1) % eff_accum == 0) or ((step_i + 1) == len(train_loader))
            hla_out, z_pipt, cov_loss = model.forward_decision(sx, sm, lcn, lco, ctxn, ctxo, mc, update_ema=is_update_boundary)
            loss_hla = model.hla_head.loss(hla_out, yb)
            loss = loss_hla + (0.5 * cov_loss if use_qr_orthogonal_gate else 0.0)

            if use_context and cf_drop_prob > 0.0 and len(block_col_tensors) > 0 and (opt_step % 2 == 0) and is_update_boundary:
                bs_cur = sx.size(0)
                ctxo_sub = ctxo.clone()
                eff_drop = min(cf_drop_prob, 0.22)
                for bcols in block_col_tensors:
                    drop_vec = (torch.rand((bs_cur, 1), device=dev) > eff_drop).float()
                    ctxo_sub[:, bcols] = ctxo_sub[:, bcols] * drop_vec
                ctxn_sub = ctxn * ctxo_sub
                mc_sub = ctxo_sub - mask_mean_t.unsqueeze(0)
                hla_sub, _, _ = model.forward_decision(sx, sm, lcn, lco, ctxn_sub, ctxo_sub, mc_sub, update_ema=False)
                # Coarse progenitor privileged distillation: aligns family inference under missing blocks without suppressing M_pseudo!
                loss_coarse_distill = F.kl_div(
                    torch.log(torch.clamp(hla_sub["probs_coarse"], min=1e-8)),
                    hla_out["probs_coarse"].detach(),
                    reduction="batchmean",
                )
                loss = loss + 0.12 * loss_coarse_distill

            if run_dpo and (opt_step % 3 == 0) and is_update_boundary:
                dpo_bs = min(4 if phys_bs >= 24 else 2, sx.size(0))
                loss_dpo = model.cpva_dpo_loss(
                    z_pipt[:dpo_bs],
                    batch["chosen_ids"][:dpo_bs].to(dev),
                    batch["chosen_mask"][:dpo_bs].to(dev),
                    batch["rejected_ids"][:dpo_bs].to(dev),
                    batch["rejected_mask"][:dpo_bs].to(dev),
                    batch["prv_margins"][:dpo_bs].to(dev),
                )
                loss = loss + lambda_cpva * loss_dpo

            (loss / eff_accum).backward()
            if is_update_boundary:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                opt.zero_grad()
                opt_step += 1

        sched.step()
        val_res = _infer_split(bundle, val_idx)
        vf1 = float(f1_score(bundle.y[val_idx], np.argmax(val_res["probs"], axis=1), average="macro", zero_division=0))
        if vf1 > best_val_f1:
            best_val_f1 = vf1
            best_pipt_state = {k: v.detach().cpu().clone() for k, v in model.pipt.state_dict().items()}
            best_hla_state = {k: v.detach().cpu().clone() for k, v in model.hla_head.state_dict().items()}
            if model.llm is not None and best_lora_state:
                for name_p, param_p in model.llm.named_parameters():
                    if name_p in best_lora_state:
                        best_lora_state[name_p] = param_p.detach().cpu().clone()
            if model.standalone is not None:
                best_standalone_state = {k: v.detach().cpu().clone() for k, v in model.standalone.state_dict().items()}

    model.pipt.load_state_dict(best_pipt_state)
    model.hla_head.load_state_dict(best_hla_state)
    if model.llm is not None and best_lora_state:
        with torch.no_grad():
            for name_p, param_p in model.llm.named_parameters():
                if name_p in best_lora_state:
                    param_p.copy_(best_lora_state[name_p].to(param_p.device))
    if model.standalone is not None and best_standalone_state:
        model.standalone.load_state_dict(best_standalone_state)

    peak_vram_mb = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)) if dev.type == "cuda" else 0.0

    # Calibrate post-hoc hierarchy temperature & prior tau strictly on val_idx (zero test leakage!)
    model.hla_head.eval_temp = 1.0
    model.hla_head.eval_tau_post = 0.0
    va_raw_inf = _infer_split(bundle, val_idx)
    model.hla_head.calibrate_on_val(va_raw_inf["balanced_logits"], bundle.y[val_idx])

    tr_inf = _infer_split(bundle, train_idx)
    va_inf = _infer_split(bundle, val_idx)
    ev_inf = _infer_split(bundle, eval_idx)
    ev_masked_inf = _infer_split(bundle, eval_idx, force_zero_context=True)

    all_strata = bundle.missingness_strata()
    calibrator = StandardizedMaxMondrianCalibrator(alpha=0.10, mode=conformal_mode).fit(
        cal_probs=va_inf["probs"],
        cal_y=bundle.y[val_idx],
        cal_strata=all_strata[val_idx],
        oof_train_probs=tr_inf["probs"],
        oof_train_y=bundle.y[train_idx],
        oof_train_strata=all_strata[train_idx],
    )
    pred_sets_ev = calibrator.predict_sets(ev_inf["probs"], all_strata[eval_idx])

    def _phys_vec(target_b: TransientDatasetBundle, idx: np.ndarray) -> np.ndarray:
        _, _, lcn_p, lco_p, ctxn_p, ctxo_p, _ = _prep_arrays(target_b, idx)
        return np.hstack([lcn_p * lco_p * 0.5, ctxn_p * ctxo_p, ctxo_p * 0.25])

    disguise = LatentLogitDisguiseDetector().fit(
        h_train=tr_inf["h_norm"],
        y_train=bundle.y[train_idx],
        ell_g_train=tr_inf["ell_g"],
        probs_g_train=tr_inf["probs_coarse"],
        n_classes=len(bundle.classes),
        phys_train=_phys_vec(bundle, train_idx),
    )
    id_disguise = disguise.score(
        ev_inf["h_norm"], ev_inf["ell_g"], ev_inf["probs_coarse"],
        use_latent=ood_use_latent, use_logit_conflict=ood_use_logit_conflict,
        phys_eval=_phys_vec(bundle, eval_idx),
    )

    out: dict[str, Any] = {
        "probs_train": tr_inf["probs"],
        "probs_val": va_inf["probs"],
        "probs_eval": ev_inf["probs"],
        "probs_eval_masked": ev_masked_inf["probs"],
        "pred_sets_eval": pred_sets_ev,
        "ood_score_id": id_disguise,
        "tier1_ms_per_alert": round(float(ev_inf["ms_per_object"]), 4),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "n_trainable_params": int(n_trainable),
    }

    if ood_idx is not None and len(ood_idx) > 0:
        ood_inf = _infer_split(bundle, ood_idx)
        out["probs_ood"] = ood_inf["probs"]
        out["ood_score_ood"] = disguise.score(
            ood_inf["h_norm"], ood_inf["ell_g"], ood_inf["probs_coarse"],
            use_latent=ood_use_latent, use_logit_conflict=ood_use_logit_conflict,
            phys_eval=_phys_vec(bundle, ood_idx),
        )

    if extra_eval_bundles:
        extra_res: dict[str, dict[str, Any]] = {}
        for r_key, (b_ext, ext_idx) in extra_eval_bundles.items():
            ext_inf = _infer_split(b_ext, ext_idx)
            ext_strata = b_ext.missingness_strata()[ext_idx]
            extra_res[r_key] = {
                "probs_eval": ext_inf["probs"],
                "pred_sets_eval": calibrator.predict_sets(ext_inf["probs"], ext_strata),
                "ood_score_id": disguise.score(
                    ext_inf["h_norm"], ext_inf["ell_g"], ext_inf["probs_coarse"],
                    use_latent=ood_use_latent, use_logit_conflict=ood_use_logit_conflict,
                    phys_eval=_phys_vec(b_ext, ext_idx),
                ),
            }
        out["extra_eval"] = extra_res

    if generate_eval_rationales and model.llm is not None:
        r_idx = eval_idx if max_rationale_eval is None else eval_idx[:max_rationale_eval]
        sx, sm, lcn, lco, ctxn, ctxo, mc = _prep_arrays(bundle, r_idx)
        rationales: list[str] = []
        t0_r = time.perf_counter()
        if dev.type == "cuda":
            dev_i = 0 if dev.index is None else dev.index
            fa_m = int(torch.cuda.mem_get_info(dev_i)[0] / (1024.0 ** 2))
            gen_bs = 8 if fa_m < 420 else (20 if fa_m < 900 else 48)
        else:
            gen_bs = 24
        def _build_obs_lead(tc_pred: str, lcs: dict[str, Any]) -> str:
            ctrl = _build_tier2_ctrl_tag(tc_pred, lcs)
            bands = ",".join(lcs.get("bands_present", ["g", "r"])) or "g,r"
            span = float(lcs.get("span_days", 15.0))
            n_det = int(lcs.get("n_det", 8))
            snr = float(lcs.get("median_snr", 8.0))
            g_r = lcs.get("g_minus_r", np.nan)
            rise = lcs.get("rise_days", np.nan)
            fade = lcs.get("fade_rate_mag_day", np.nan)
            gr_str = f"g-r={float(g_r):+.2f} mag" if (g_r is not None and not np.isnan(float(g_r))) else "sparse color pairing"
            rise_str = f"rise={float(rise):.1f}d" if (rise is not None and not np.isnan(float(rise))) else f"observed window={span:.1f}d"
            fade_str = f"decline={float(fade):.3f} mag/d" if (fade is not None and not np.isnan(float(fade))) else "ongoing flux evolution"
            return f" {ctrl} Observations record {n_det} detections in [{bands}] spanning {span:.1f} days (median SNR={snr:.1f}, {gr_str}, {rise_str}, {fade_str})."

        model.eval()
        with torch.no_grad():
            for start in range(0, len(r_idx), gen_bs):
                sl = slice(start, min(start + gen_bs, len(r_idx)))
                hla_b, z_b, _ = model.forward_decision(
                    torch.from_numpy(sx[sl]).to(dev),
                    torch.from_numpy(sm[sl]).to(dev),
                    torch.from_numpy(lcn[sl]).to(dev),
                    torch.from_numpy(lco[sl]).to(dev),
                    torch.from_numpy(ctxn[sl]).to(dev),
                    torch.from_numpy(ctxo[sl]).to(dev),
                    torch.from_numpy(mc[sl]).to(dev),
                )
                top_classes = [bundle.classes[int(c)] for c in torch.argmax(hla_b["probs"], dim=-1).cpu().numpy()]
                leads_b = [_build_obs_lead(tc, bundle.lc_summaries[int(i)]) for tc, i in zip(top_classes, r_idx[sl])] if use_observed_lead else None
                gen_max = 64 if use_observed_lead else 96
                gen_texts = model.generate_rationale(z_b, max_new_tokens=gen_max, prefix_leads=leads_b)
                for gt, tc in zip(gen_texts, top_classes):
                    if parse_predicted_class(gt, valid_classes=bundle.classes) is None:
                        gt = f"{gt}\nFinal Class: {tc}"
                    rationales.append(gt)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        out["rationales_eval"] = rationales
        out["rationale_eval_idx"] = r_idx
        out["tier2_ms_per_report"] = round((time.perf_counter() - t0_r) * 1000.0 / max(len(r_idx), 1), 2)

    return out
