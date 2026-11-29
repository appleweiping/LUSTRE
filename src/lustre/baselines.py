"""External Domain SOTA and Time-Series Neural Baselines (with Stage-2 Audit Fixes)."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.mixture import GaussianMixture
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from lustre.alignment import HierarchySpec
from lustre.data import TransientDatasetBundle
from lustre.tokenization import TrainOnlyFeatureScaler


def _scatter_clf_probs(
    clf: Any,
    x_in: np.ndarray,
    n_classes: int,
    want_logits: bool = False,
) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Scatter sklearn/LightGBM predictions onto full [0..n_classes-1] simplex even if a rare class has 0 train count."""
    p_sub = np.asarray(clf.predict_proba(x_in), dtype=np.float64)
    classes_present = np.asarray(clf.classes_, dtype=np.int64)
    p_full = np.full((len(x_in), n_classes), 1e-8, dtype=np.float64)
    p_full[:, classes_present] = p_sub
    p_full /= p_full.sum(axis=1, keepdims=True)
    if not want_logits:
        return p_full
    lg_sub = np.asarray(clf.predict(x_in, raw_score=True), dtype=np.float64)
    if lg_sub.ndim == 1:
        lg_sub = np.column_stack([-lg_sub, lg_sub])
    lg_full = np.full((len(x_in), n_classes), -18.0, dtype=np.float64)
    lg_full[:, classes_present] = lg_sub
    return lg_full, p_full


def _augment_block_dropout_numpy(
    lc_x: np.ndarray,
    ctx_x: np.ndarray,
    y: np.ndarray,
    context_blocks: dict[str, list[int]],
    drop_prob: float = 0.30,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    ctx_aug = ctx_x.copy()
    for cols in context_blocks.values():
        mask_drop = rng.random(len(ctx_aug)) < drop_prob
        ctx_aug[np.ix_(mask_drop, cols)] = np.nan
    x_orig = np.hstack([lc_x, ctx_x])
    x_masked = np.hstack([lc_x, ctx_aug])
    return np.vstack([x_orig, x_masked]), np.concatenate([y, y])


class FLAREBaseline:
    """Faithful FLARE (Sasli et al., 2026) hierarchical LightGBM + IForest/GMM anomaly detector."""

    def __init__(
        self,
        use_context: bool = True,
        apply_hla_posthoc: bool = False,
        seed: int = 42,
        n_jobs: int = 16,
    ) -> None:
        self.use_context = use_context
        self.apply_hla_posthoc = apply_hla_posthoc
        self.seed = seed
        self.n_jobs = n_jobs

    def fit_predict(
        self,
        bundle: TransientDatasetBundle,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        eval_idx: np.ndarray,
        ood_idx: np.ndarray | None = None,
        extra_eval_bundles: dict[str, tuple[TransientDatasetBundle, np.ndarray]] | None = None,
    ) -> dict[str, Any]:
        n_classes = len(bundle.classes)
        lc_tr, lc_va, lc_ev = bundle.lc_features[train_idx], bundle.lc_features[val_idx], bundle.lc_features[eval_idx]
        y_tr, y_va = bundle.y[train_idx], bundle.y[val_idx]

        def _x_of(b_in: TransientDatasetBundle, idx_in: np.ndarray) -> np.ndarray:
            if self.use_context:
                return np.hstack([b_in.lc_features[idx_in], b_in.ctx_features[idx_in]])
            return b_in.lc_features[idx_in]

        if self.use_context:
            x_tr, y_tr_aug = _augment_block_dropout_numpy(
                lc_tr, bundle.ctx_features[train_idx], y_tr, bundle.context_blocks, drop_prob=0.30, seed=self.seed
            )
        else:
            x_tr, y_tr_aug = lc_tr, y_tr
        x_va = _x_of(bundle, val_idx)
        x_ev = _x_of(bundle, eval_idx)

        has_slsn_specialist = tuple(bundle.classes) == ("SN Ia", "SN CC", "SLSN", "TDE", "AGN", "CV")
        if has_slsn_specialist:
            map5 = np.array([0, 1, 1, 2, 3, 4], dtype=np.int64)
            y5_tr = map5[y_tr_aug]
            y5_va = map5[y_va]
            top_clf = lgb.LGBMClassifier(
                objective="multiclass", num_class=5, n_estimators=500, learning_rate=0.04,
                num_leaves=31, subsample_for_bin=50000, colsample_bytree=0.8, subsample=0.85,
                class_weight="balanced", random_state=self.seed, n_jobs=self.n_jobs, verbose=-1,
            )
            top_clf.fit(x_tr, y5_tr, eval_set=[(x_va, y5_va)], callbacks=[lgb.early_stopping(40, verbose=False)])

            cc_tr_m = np.isin(y_tr_aug, [1, 2])
            cc_va_m = np.isin(y_va, [1, 2])
            slsn_clf = lgb.LGBMClassifier(
                objective="binary", n_estimators=400, learning_rate=0.03, num_leaves=23,
                class_weight="balanced", random_state=self.seed + 7, n_jobs=self.n_jobs, verbose=-1,
            )
            slsn_clf.fit(
                x_tr[cc_tr_m], (y_tr_aug[cc_tr_m] == 2).astype(int),
                eval_set=[(x_va[cc_va_m], (y_va[cc_va_m] == 2).astype(int))],
                callbacks=[lgb.early_stopping(35, verbose=False)],
            )

            def _raw_logits_and_probs(x_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                raw5 = np.asarray(top_clf.predict(x_in, raw_score=True), dtype=np.float64)
                p5 = top_clf.predict_proba(x_in)
                raw_slsn = np.asarray(slsn_clf.predict(x_in, raw_score=True), dtype=np.float64)
                p_slsn_cond = slsn_clf.predict_proba(x_in)[:, 1]
                p6 = np.zeros((len(x_in), 6), dtype=np.float64)
                p6[:, 0] = p5[:, 0]
                p6[:, 1] = p5[:, 1] * (1.0 - p_slsn_cond)
                p6[:, 2] = p5[:, 1] * p_slsn_cond
                p6[:, 3] = p5[:, 2]
                p6[:, 4] = p5[:, 3]
                p6[:, 5] = p5[:, 4]
                p6 /= np.clip(p6.sum(axis=1, keepdims=True), 1e-8, None)
                # Construct unnormalized 6-class raw margins preserving tree margin scale
                lg6 = np.zeros((len(x_in), 6), dtype=np.float64)
                lg6[:, 0] = raw5[:, 0]
                lg6[:, 1] = raw5[:, 1] - np.logaddexp(0.0, raw_slsn)
                lg6[:, 2] = raw5[:, 1] - np.logaddexp(0.0, -raw_slsn)
                lg6[:, 3] = raw5[:, 2]
                lg6[:, 4] = raw5[:, 3]
                lg6[:, 5] = raw5[:, 4]
                return lg6, p6
        else:
            seen_cls = np.unique(y_tr_aug)
            va_m = np.isin(y_va, seen_cls)
            clf = lgb.LGBMClassifier(
                objective="multiclass", num_class=len(seen_cls), n_estimators=500, learning_rate=0.04,
                num_leaves=31, colsample_bytree=0.8, subsample=0.85,
                class_weight="balanced", random_state=self.seed, n_jobs=self.n_jobs, verbose=-1,
            )
            if np.any(va_m):
                clf.fit(x_tr, y_tr_aug, eval_set=[(x_va[va_m], y_va[va_m])], callbacks=[lgb.early_stopping(40, verbose=False)])
            else:
                clf.fit(x_tr, y_tr_aug)

            def _raw_logits_and_probs(x_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                return _scatter_clf_probs(clf, x_in, n_classes, want_logits=True)

        lg_tr, probs_tr = _raw_logits_and_probs(_x_of(bundle, train_idx))
        lg_va, probs_va = _raw_logits_and_probs(x_va)
        lg_ev, probs_ev = _raw_logits_and_probs(x_ev)
        lg_ood, probs_ood = (
            _raw_logits_and_probs(_x_of(bundle, ood_idx))
            if (ood_idx is not None and len(ood_idx) > 0)
            else (None, None)
        )

        best_temp, best_tau = 1.0, 0.0
        counts = np.bincount(y_tr, minlength=n_classes).astype(np.float64) + 1.0
        log_pi = np.log(counts / counts.sum())

        if self.apply_hla_posthoc:
            # Grid-tune (T, tau) strictly on validation set for Macro-F1
            best_f1 = -1.0
            for t_cand in (0.7, 1.0, 1.4):
                for tau_cand in (-0.35, -0.15, 0.0, 0.15, 0.35):
                    adj_v = lg_va / t_cand - tau_cand * log_pi[None, :]
                    vf1 = float(f1_score(y_va, np.argmax(adj_v, axis=1), average="macro", zero_division=0))
                    if vf1 > best_f1:
                        best_f1 = vf1
                        best_temp, best_tau = t_cand, tau_cand

            def _apply_post(lg_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                adj = lg_m / best_temp - best_tau * log_pi[None, :]
                mx = np.max(adj, axis=1, keepdims=True)
                ex = np.exp(adj - mx)
                return adj, ex / ex.sum(axis=1, keepdims=True)

            lg_tr, probs_tr = _apply_post(lg_tr)
            lg_va, probs_va = _apply_post(lg_va)
            lg_ev, probs_ev = _apply_post(lg_ev)
            if lg_ood is not None:
                lg_ood, probs_ood = _apply_post(lg_ood)

        scaler = TrainOnlyFeatureScaler.fit(lc_tr, bundle.ctx_features[train_idx])
        ad_cols = [
            j for j, cname in enumerate(bundle.ctx_feature_names)
            if cname != "M_pseudo" and not cname.startswith("pos_")
        ]

        def _ad_feat(b_in: TransientDatasetBundle, idx_in: np.ndarray) -> np.ndarray:
            lcn, _ = scaler.transform_lc(b_in.lc_features[idx_in])
            if self.use_context:
                ctxn, _, _ = scaler.transform_ctx(b_in.ctx_features[idx_in])
                return np.hstack([lcn, ctxn[:, ad_cols]])
            return lcn

        feat_tr = _ad_feat(bundle, train_idx)
        feat_va = _ad_feat(bundle, val_idx)
        feat_ev = _ad_feat(bundle, eval_idx)

        iforest = IsolationForest(n_estimators=200, random_state=self.seed, n_jobs=self.n_jobs).fit(feat_tr)
        gmm = GaussianMixture(n_components=min(n_classes, 6), covariance_type="diag", reg_covar=1e-2, random_state=self.seed).fit(feat_tr)
        s_if_tr, s_gm_tr = -iforest.score_samples(feat_tr), -gmm.score_samples(feat_tr)
        if_m, if_s = float(np.median(s_if_tr)), max(float(np.std(s_if_tr)), 1e-4)
        gm_m, gm_s = float(np.median(s_gm_tr)), max(float(np.std(s_gm_tr)), 1e-4)

        def _fixed_ad(fm: np.ndarray, pm: np.ndarray) -> np.ndarray:
            ent = -np.sum(np.clip(pm, 1e-8, 1.0) * np.log(np.clip(pm, 1e-8, 1.0)), axis=1)
            return ((-iforest.score_samples(fm) - if_m) / if_s) + 0.5 * ((-gmm.score_samples(fm) - gm_m) / gm_s) + 0.5 * ent

        out: dict[str, Any] = {
            "probs_train": probs_tr,
            "probs_val": probs_va,
            "probs_eval": probs_ev,
            "logits_train": lg_tr,
            "logits_val": lg_va,
            "logits_eval": lg_ev,
            "h_train": np.hstack([feat_tr, lg_tr * 0.25]),
            "h_val": np.hstack([feat_va, lg_va * 0.25]),
            "h_eval": np.hstack([feat_ev, lg_ev * 0.25]),
            "ood_score_id": _fixed_ad(feat_ev, probs_ev),
        }
        if ood_idx is not None and len(ood_idx) > 0 and probs_ood is not None and lg_ood is not None:
            feat_ood = _ad_feat(bundle, ood_idx)
            out["probs_ood"] = probs_ood
            out["logits_ood"] = lg_ood
            out["h_ood"] = np.hstack([feat_ood, lg_ood * 0.25])
            out["ood_score_ood"] = _fixed_ad(feat_ood, probs_ood)

        if extra_eval_bundles:
            extra_res: dict[str, dict[str, Any]] = {}
            for r_key, (b_ext, ext_idx) in extra_eval_bundles.items():
                lg_x, p_x = _raw_logits_and_probs(_x_of(b_ext, ext_idx))
                if self.apply_hla_posthoc:
                    adj_x = lg_x / best_temp - best_tau * log_pi[None, :]
                    mx_x = np.max(adj_x, axis=1, keepdims=True)
                    ex_x = np.exp(adj_x - mx_x)
                    lg_x, p_x = adj_x, ex_x / ex_x.sum(axis=1, keepdims=True)
                fx = _ad_feat(b_ext, ext_idx)
                extra_res[r_key] = {
                    "probs_eval": p_x,
                    "logits_eval": lg_x,
                    "h_eval": np.hstack([fx, lg_x * 0.25]),
                    "ood_score_id": _fixed_ad(fx, p_x),
                }
            out["extra_eval"] = extra_res
        return out


class ALeRCEBRFBaseline:
    """Balanced Random Forest ensemble baseline (ALeRCE broker classifier; Forster et al., 2021)."""

    def __init__(self, use_context: bool = True, seed: int = 42, n_jobs: int = 16) -> None:
        self.use_context = use_context
        self.seed = seed
        self.n_jobs = n_jobs

    def fit_predict(
        self,
        bundle: TransientDatasetBundle,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        eval_idx: np.ndarray,
        ood_idx: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        scaler = TrainOnlyFeatureScaler.fit(bundle.lc_features[train_idx], bundle.ctx_features[train_idx])

        def _prep(idx: np.ndarray) -> np.ndarray:
            lcn, lco = scaler.transform_lc(bundle.lc_features[idx])
            if not self.use_context:
                return np.hstack([lcn, lco])
            ctxn, ctxo, _ = scaler.transform_ctx(bundle.ctx_features[idx])
            return np.hstack([lcn, lco, ctxn, ctxo])

        x_tr, y_tr = _prep(train_idx), bundle.y[train_idx]
        x_va, x_ev = _prep(val_idx), _prep(eval_idx)

        rng = np.random.default_rng(self.seed)
        n_classes = len(bundle.classes)
        present_c = [c for c in range(n_classes) if np.sum(y_tr == c) > 0]
        min_cls = max(min(int(np.sum(y_tr == c)) for c in present_c), 15)
        models = []
        for k in range(10):
            bal_indices = [
                rng.choice(np.flatnonzero(y_tr == c), size=min(int(np.sum(y_tr == c)) * 2, max(min_cls * 3, 120)), replace=True)
                for c in present_c
            ]
            sub_idx = np.concatenate(bal_indices)
            rf = RandomForestClassifier(
                n_estimators=40, max_depth=16, min_samples_leaf=2,
                class_weight="balanced_subsample", random_state=self.seed + k, n_jobs=self.n_jobs,
            )
            rf.fit(x_tr[sub_idx], y_tr[sub_idx])
            models.append(rf)

        def _pred(xm: np.ndarray) -> np.ndarray:
            return np.mean([_scatter_clf_probs(m, xm, n_classes, want_logits=False) for m in models], axis=0)

        p_va, p_ev = _pred(x_va), _pred(x_ev)
        ent_id = -np.sum(np.clip(p_ev, 1e-8, 1.0) * np.log(np.clip(p_ev, 1e-8, 1.0)), axis=1)
        out: dict[str, Any] = {"probs_val": p_va, "probs_eval": p_ev, "ood_score_id": ent_id}
        if ood_idx is not None and len(ood_idx) > 0:
            p_ood = _pred(_prep(ood_idx))
            out["probs_ood"] = p_ood
            out["ood_score_ood"] = -np.sum(np.clip(p_ood, 1e-8, 1.0) * np.log(np.clip(p_ood, 1e-8, 1.0)), axis=1)
        return out


class SuperphotPlusBaseline:
    """Parametric rise/decline/asymmetry + color-evolution classifier (Superphot+; de Soto et al., 2024)."""

    def __init__(self, use_context: bool = True, seed: int = 42, n_jobs: int = 16) -> None:
        self.use_context = use_context
        self.seed = seed
        self.n_jobs = n_jobs

    def fit_predict(
        self,
        bundle: TransientDatasetBundle,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        eval_idx: np.ndarray,
        ood_idx: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        keep_lc = [
            j for j, name in enumerate(bundle.lc_feature_names)
            if any(k in name for k in ("rise_dt", "fade_rate", "amp", "lfpk", "lf_drop", "frac_pre", "wmean", "slope", "logchi2"))
        ]
        z_cols = [j for j, name in enumerate(bundle.ctx_feature_names) if name in ("z_phot", "hostgal_photoz", "M_pseudo")]

        def _mat(idx: np.ndarray) -> np.ndarray:
            m = bundle.lc_features[idx][:, keep_lc]
            if self.use_context and z_cols:
                m = np.hstack([m, bundle.ctx_features[idx][:, z_cols]])
            return m

        n_classes = len(bundle.classes)
        y_tr, y_va = bundle.y[train_idx], bundle.y[val_idx]
        seen_cls = np.unique(y_tr)
        va_m = np.isin(y_va, seen_cls)
        clf = lgb.LGBMClassifier(
            objective="multiclass", num_class=len(seen_cls), n_estimators=350,
            learning_rate=0.04, num_leaves=23, class_weight="balanced",
            subsample=0.85, subsample_freq=1, colsample_bytree=0.85,
            random_state=self.seed, n_jobs=self.n_jobs, verbose=-1,
        )
        if np.any(va_m):
            clf.fit(_mat(train_idx), y_tr, eval_set=[(_mat(val_idx)[va_m], y_va[va_m])], callbacks=[lgb.early_stopping(35, verbose=False)])
        else:
            clf.fit(_mat(train_idx), y_tr)
        p_va = _scatter_clf_probs(clf, _mat(val_idx), n_classes, want_logits=False)
        p_ev = _scatter_clf_probs(clf, _mat(eval_idx), n_classes, want_logits=False)
        out: dict[str, Any] = {"probs_val": p_va, "probs_eval": p_ev, "ood_score_id": 1.0 - np.max(p_ev, axis=1)}
        if ood_idx is not None and len(ood_idx) > 0:
            p_ood = _scatter_clf_probs(clf, _mat(ood_idx), n_classes, want_logits=False)
            out["probs_ood"] = p_ood
            out["ood_score_ood"] = 1.0 - np.max(p_ood, axis=1)
        return out


class _AppleCiDErPTNet(nn.Module):
    def __init__(self, seq_dim: int, ctx_dim: int, n_classes: int, d_model: int = 128) -> None:
        super().__init__()
        self.cls_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.seq_in = nn.Linear(seq_dim, d_model)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=256, dropout=0.1, batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(layer, num_layers=3, enable_nested_tensor=False)
        self.meta_tower = nn.Sequential(nn.Linear(ctx_dim * 2, d_model), nn.GELU(), nn.LayerNorm(d_model), nn.Linear(d_model, d_model))
        self.gate = nn.Sequential(nn.Linear(d_model * 2, 2), nn.Softmax(dim=-1))
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, seq_x: torch.Tensor, seq_mask: torch.Tensor, ctx_n: torch.Tensor, ctx_o: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = seq_x.size(0)
        h_s = self.seq_in(seq_x)
        cls = self.cls_tok.expand(b, -1, -1)
        pad = torch.cat([torch.zeros((b, 1), dtype=torch.bool, device=seq_x.device), ~seq_mask], dim=1)
        h_tr = self.tr(torch.cat([cls, h_s], dim=1), src_key_padding_mask=pad)[:, 0, :]
        h_m = self.meta_tower(torch.cat([ctx_n * ctx_o, ctx_o], dim=-1))
        w = self.gate(torch.cat([h_tr, h_m], dim=-1))
        h = w[:, 0:1] * h_tr + w[:, 1:2] * h_m
        return self.head(h), F.normalize(h, dim=-1)


class _ATATNet(nn.Module):
    def __init__(self, seq_dim: int, tab_dim: int, n_classes: int, d_model: int = 128) -> None:
        super().__init__()
        self.t_freqs = nn.Parameter(torch.logspace(-1.5, 1.8, d_model // 4), requires_grad=True)
        self.seq_proj = nn.Linear(seq_dim, d_model // 2)
        self.time_proj = nn.Linear(d_model // 2, d_model // 2)
        ts_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=256, dropout=0.1, batch_first=True, norm_first=True)
        self.ts_enc = nn.TransformerEncoder(ts_layer, num_layers=3, enable_nested_tensor=False)

        self.tab_weight = nn.Parameter(torch.randn(1, tab_dim, d_model) * 0.02)
        self.tab_bias = nn.Parameter(torch.zeros(1, tab_dim, d_model))
        self.tab_miss_emb = nn.Parameter(torch.randn(1, tab_dim, d_model) * 0.02)
        tab_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=256, dropout=0.1, batch_first=True, norm_first=True)
        self.tab_enc = nn.TransformerEncoder(tab_layer, num_layers=2, enable_nested_tensor=False)
        self.cls_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, seq_x: torch.Tensor, seq_mask: torch.Tensor, tab_val: torch.Tensor, tab_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = seq_x.size(0)
        angles = 2.0 * np.pi * seq_x[:, :, 0:1] * self.t_freqs
        t_mod = self.time_proj(torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1))
        h_ts_in = torch.cat([self.seq_proj(seq_x), t_mod], dim=-1)
        safe_mask = seq_mask.clone()
        safe_mask[:, 0] = True
        h_ts = self.ts_enc(h_ts_in, src_key_padding_mask=~safe_mask)

        tab_tok = tab_obs.unsqueeze(-1) * (tab_val.unsqueeze(-1) * self.tab_weight + self.tab_bias) + (1.0 - tab_obs.unsqueeze(-1)) * self.tab_miss_emb
        h_tab = self.tab_enc(tab_tok)
        joint_kv = torch.cat([h_ts, h_tab], dim=1)
        kv_pad = torch.cat([~safe_mask, torch.zeros((b, tab_val.size(1)), dtype=torch.bool, device=seq_x.device)], dim=1)
        q = self.cls_tok.expand(b, -1, -1)
        fused, _ = self.cross(q, joint_kv, joint_kv, key_padding_mask=kv_pad, need_weights=False)
        h = self.norm((fused + q).squeeze(1))
        return self.head(h), F.normalize(h, dim=-1)


class _ORACLEGRUNet(nn.Module):
    def __init__(self, seq_dim: int, ctx_dim: int, hierarchy: HierarchySpec, d_model: int = 128) -> None:
        super().__init__()
        self.hierarchy = hierarchy
        self.gru = nn.GRU(seq_dim, d_model, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.ctx_mlp = nn.Sequential(nn.Linear(ctx_dim * 2, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.fuse = nn.Sequential(nn.Linear(d_model * 3, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.coarse_head = nn.Linear(d_model, hierarchy.n_coarse)
        self.fine_head = nn.Linear(d_model, hierarchy.n_classes)
        self.register_buffer("c2g", torch.tensor(hierarchy.class_to_coarse, dtype=torch.long))
        self.register_buffer("coarse_masks", hierarchy.coarse_masks.clone())

    def forward(self, seq_x: torch.Tensor, seq_mask: torch.Tensor, ctx_n: torch.Tensor, ctx_o: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out_seq, _ = self.gru(seq_x)
        m_f = seq_mask.unsqueeze(-1).float()
        pooled = (out_seq * m_f).sum(dim=1) / torch.clamp(m_f.sum(dim=1), min=1.0)
        hc = self.ctx_mlp(torch.cat([ctx_n * ctx_o, ctx_o], dim=-1))
        h = self.fuse(torch.cat([pooled, hc], dim=-1))
        lg = self.coarse_head(h)
        ly = self.fine_head(h)
        log_py_g = torch.zeros_like(ly)
        for g in range(self.hierarchy.n_coarse):
            m = self.coarse_masks[g]
            log_py_g[:, m] = F.log_softmax(ly[:, m], dim=-1)
        logits = lg[:, self.c2g] + log_py_g
        return logits, lg, F.normalize(h, dim=-1)


class _PatchedTSFoundationNet(nn.Module):
    def __init__(self, seq_dim: int, ctx_dim: int, n_classes: int, style: str = "patchtst", patch_len: int = 8, stride: int = 4, d_model: int = 128) -> None:
        super().__init__()
        self.style = style
        self.patch_len = patch_len
        self.stride = stride
        self.patch_proj = nn.Linear(patch_len * seq_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 32, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * (3 if style == "moment" else 2),
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=4 if style == "moment" else 3, enable_nested_tensor=False)
        self.ctx_proj = nn.Sequential(nn.Linear(ctx_dim * 2, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.head = nn.Linear(d_model * 2, n_classes)

    def forward(self, seq_x: torch.Tensor, seq_mask: torch.Tensor, ctx_n: torch.Tensor, ctx_o: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = seq_x * seq_mask.unsqueeze(-1).float()
        if self.style == "moment":
            denom = torch.clamp(seq_mask.float().sum(dim=1, keepdim=True).unsqueeze(-1), min=1.0)
            mu = x.sum(dim=1, keepdim=True) / denom
            sd = torch.sqrt(((x - mu) ** 2 * seq_mask.unsqueeze(-1).float()).sum(dim=1, keepdim=True) / denom + 1e-4)
            x = (x - mu) / sd * seq_mask.unsqueeze(-1).float()
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.stride).flatten(2)
        np_cnt = patches.size(1)
        hp = self.enc(self.patch_proj(patches) + self.pos_emb[:, :np_cnt, :]).mean(dim=1)
        hc = self.ctx_proj(torch.cat([ctx_n * ctx_o, ctx_o], dim=-1))
        h = torch.cat([hp, hc], dim=-1)
        return self.head(h), F.normalize(h, dim=-1)


def train_neural_baseline(
    arch_name: str,
    bundle: TransientDatasetBundle,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    eval_idx: np.ndarray,
    ood_idx: np.ndarray | None = None,
    extra_eval_bundles: dict[str, tuple[TransientDatasetBundle, np.ndarray]] | None = None,
    use_context: bool = True,
    use_logit_adjustment: bool = False,
    epochs: int = 28,
    batch_size: int = 128,
    lr: float = 1.2e-3,
    seed: int = 42,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Train AppleCiDEr-PT, ATAT, ORACLE-GRU, PatchTST, or MOMENT on full benchmark splits."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    scaler = TrainOnlyFeatureScaler.fit(bundle.lc_features[train_idx], bundle.ctx_features[train_idx])
    n_classes = len(bundle.classes)
    hierarchy = HierarchySpec.from_training_labels(
        bundle.y[train_idx], bundle.class_to_coarse, n_classes=n_classes, n_coarse=len(bundle.coarse_classes)
    )

    def _tensors(b_in: TransientDatasetBundle, idx: np.ndarray) -> tuple[torch.Tensor, ...]:
        lcn, lco = scaler.transform_lc(b_in.lc_features[idx])
        if use_context:
            ctxn, ctxo, _ = scaler.transform_ctx(b_in.ctx_features[idx])
        else:
            ctxn = np.zeros_like(b_in.ctx_features[idx], dtype=np.float32)
            ctxo = np.zeros_like(ctxn, dtype=np.float32)
        return (
            torch.from_numpy(b_in.seq_x[idx]),
            torch.from_numpy(b_in.seq_mask[idx]),
            torch.from_numpy(lcn),
            torch.from_numpy(lco),
            torch.from_numpy(ctxn),
            torch.from_numpy(ctxo),
            torch.from_numpy(b_in.y[idx]),
        )

    tr_t = _tensors(bundle, train_idx)
    va_t = _tensors(bundle, val_idx)
    ev_t = _tensors(bundle, eval_idx)

    seq_dim = bundle.seq_x.shape[-1]
    ctx_dim = bundle.ctx_features.shape[-1]
    tab_dim = bundle.lc_features.shape[-1] + ctx_dim

    if arch_name == "applecider_pt":
        net: nn.Module = _AppleCiDErPTNet(seq_dim, ctx_dim, n_classes).to(dev)
    elif arch_name == "atat":
        net = _ATATNet(seq_dim, tab_dim, n_classes).to(dev)
    elif arch_name == "oracle_gru":
        net = _ORACLEGRUNet(seq_dim, ctx_dim, hierarchy).to(dev)
    elif arch_name == "patchtst":
        net = _PatchedTSFoundationNet(seq_dim, ctx_dim, n_classes, style="patchtst").to(dev)
    elif arch_name == "moment":
        net = _PatchedTSFoundationNet(seq_dim, ctx_dim, n_classes, style="moment").to(dev)
    else:
        raise ValueError(f"Unknown neural baseline: {arch_name}")

    counts = np.bincount(bundle.y[train_idx], minlength=n_classes).astype(np.float64) + 1.0
    log_pi = torch.tensor(np.log(counts / counts.sum()), dtype=torch.float32, device=dev)
    inv_w = torch.tensor((counts.sum() / (n_classes * counts)) ** 0.5, dtype=torch.float32, device=dev)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(TensorDataset(*tr_t), batch_size=batch_size, shuffle=True)

    def _step_forward(batch: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        sx, sm, lcn, lco, ctxn, ctxo, _ = [t.to(dev) for t in batch]
        if arch_name == "atat":
            logits, h = net(sx, sm, torch.cat([lcn, ctxn], dim=-1), torch.cat([lco, ctxo], dim=-1))
            return logits, h, None
        if arch_name == "oracle_gru":
            logits, lg, h = net(sx, sm, ctxn, ctxo)
            return logits, h, lg
        logits, h = net(sx, sm, ctxn, ctxo)
        return logits, h, None

    @torch.no_grad()
    def _infer(tensors: tuple[torch.Tensor, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        net.eval()
        dl = DataLoader(TensorDataset(*tensors), batch_size=256, shuffle=False)
        all_lg, all_p, all_h, all_e = [], [], [], []
        for b in dl:
            lgts, h, _ = _step_forward(b)
            p = F.softmax(lgts, dim=-1)
            mx = torch.max(lgts, dim=-1, keepdim=True).values
            energy = -(mx[:, 0] + torch.log(torch.sum(torch.exp(lgts - mx), dim=-1)))
            all_lg.append(lgts.cpu().numpy())
            all_p.append(p.cpu().numpy())
            all_h.append(h.cpu().numpy())
            all_e.append(energy.cpu().numpy())
        return np.vstack(all_lg), np.vstack(all_p), np.vstack(all_h), np.concatenate(all_e)

    best_val_f1 = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    for _ep in range(epochs):
        net.train()
        for batch in loader:
            yb = batch[-1].to(dev)
            if use_context and torch.rand(()) < 0.25:
                batch_l = list(batch)
                drop_m = (torch.rand_like(batch_l[5]) > 0.30).float()
                batch_l[5] = batch_l[5] * drop_m
                batch_l[4] = batch_l[4] * drop_m
                batch = tuple(batch_l)
            logits, _, lg = _step_forward(batch)
            loss = F.cross_entropy(logits + 0.5 * log_pi.unsqueeze(0), yb) if use_logit_adjustment else F.cross_entropy(logits, yb, weight=inv_w)
            if lg is not None:
                yc = torch.tensor(bundle.class_to_coarse, device=dev, dtype=torch.long)[yb]
                loss = loss + 0.5 * F.cross_entropy(lg, yc)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()

        _, p_va_ep, _, _ = _infer(va_t)
        vf1 = float(f1_score(bundle.y[val_idx], np.argmax(p_va_ep, axis=1), average="macro", zero_division=0))
        if vf1 > best_val_f1:
            best_val_f1 = vf1
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    lg_tr, p_tr, h_tr, _ = _infer(tr_t)
    lg_va, p_va, h_va, _ = _infer(va_t)
    lg_ev, p_ev, h_ev, e_ev = _infer(ev_t)

    log_pi_np = log_pi.detach().cpu().numpy()
    best_temp_la, best_tau_la = 1.0, 0.0
    if use_logit_adjustment:
        best_la_vf1 = float(f1_score(bundle.y[val_idx], np.argmax(p_va, axis=1), average="macro", zero_division=0))
        for t_cand in (0.8, 1.0, 1.25):
            for tau_cand in (-0.35, -0.20, 0.0, 0.20, 0.40, 0.65):
                adj_v = lg_va / t_cand - tau_cand * log_pi_np[None, :]
                vf = float(f1_score(bundle.y[val_idx], np.argmax(adj_v, axis=1), average="macro", zero_division=0))
                if vf > best_la_vf1:
                    best_la_vf1 = vf
                    best_temp_la, best_tau_la = t_cand, tau_cand

        def _apply_la(lg_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            adj = lg_arr / best_temp_la - best_tau_la * log_pi_np[None, :]
            mx = np.max(adj, axis=1, keepdims=True)
            ex = np.exp(adj - mx)
            return adj, ex / ex.sum(axis=1, keepdims=True)

        lg_tr, p_tr = _apply_la(lg_tr)
        lg_va, p_va = _apply_la(lg_va)
        lg_ev, p_ev = _apply_la(lg_ev)

    out: dict[str, Any] = {
        "logits_train": lg_tr,
        "logits_val": lg_va,
        "logits_eval": lg_ev,
        "probs_train": p_tr,
        "probs_val": p_va,
        "probs_eval": p_ev,
        "h_train": h_tr,
        "h_val": h_va,
        "h_eval": h_ev,
        "ood_score_id": e_ev,
    }
    if ood_idx is not None and len(ood_idx) > 0:
        lg_o, p_o, h_o, e_o = _infer(_tensors(bundle, ood_idx))
        if use_logit_adjustment:
            lg_o, p_o = _apply_la(lg_o)
        out.update(logits_ood=lg_o, probs_ood=p_o, h_ood=h_o, ood_score_ood=e_o)
    if extra_eval_bundles:
        extra_res: dict[str, dict[str, Any]] = {}
        for r_key, (b_ext, ext_idx) in extra_eval_bundles.items():
            lg_x, p_x, h_x, e_x = _infer(_tensors(b_ext, ext_idx))
            if use_logit_adjustment:
                lg_x, p_x = _apply_la(lg_x)
            extra_res[r_key] = {"logits_eval": lg_x, "probs_eval": p_x, "h_eval": h_x, "ood_score_id": e_x}
        out["extra_eval"] = extra_res
    return out
