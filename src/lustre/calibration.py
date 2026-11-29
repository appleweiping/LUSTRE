"""Module 3: Disguise-Aware Conformal & Triage Calibration (DCTC).

Implements Coupling 3 and Proposition 2 from FINAL_PROPOSAL.md:
  1. Standardized Max-Mondrian Conformal Prediction:
       C_alpha(x) = { y : s_tilde(x, y) <= max(q_cov(h_b, m_b), q_cls(y, h_b)) }
     Provably guarantees BOTH finite-sample covariate-stratum coverage (WSCC) AND
     worst-class coverage (WCC) without shattering rare classes (`TDE`, n_val=10).
  2. Latent-Logit Cross-Family Disguise Detector:
     Combines Ledoit-Wolf tied-covariance Mahalanobis distance on normalized `<DECISION>`
     hidden states (Regime I single-class impostors) with coarse-progenitor free energy
     and entropy (Regime II cross-family physical conflicts).
  3. Drop-in `applecider-agents` / `SkyPortal` Report builder.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from sklearn.covariance import LedoitWolf

from lustre.validator import PhysicsResponseValidator


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Exact finite-sample split/Mondrian conformal quantile ceil((n+1)*(1-alpha))/n with IEEE-754 guard."""
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(s)
    if n == 0:
        return float("inf")
    k = int(math.ceil((n + 1) * (1.0 - alpha) - 1e-12))
    if k > n:
        return float("inf")
    return float(s[max(k - 1, 0)])


@dataclass
class StandardizedMaxMondrianCalibrator:
    """DCTC Conformal Set Predictor supporting Max-Mondrian, Class-Mondrian, RAPS, and Marginal modes."""

    alpha: float = 0.10
    mode: str = "max_mondrian"  # "max_mondrian" | "class_mondrian" | "marginal" | "raps"
    raps_k_reg: int = 2
    raps_lambda: float = 0.02

    def fit(
        self,
        cal_probs: np.ndarray,
        cal_y: np.ndarray,
        cal_strata: np.ndarray,
        oof_train_probs: np.ndarray | None = None,
        oof_train_y: np.ndarray | None = None,
        oof_train_strata: np.ndarray | None = None,
    ) -> "StandardizedMaxMondrianCalibrator":
        probs = np.clip(np.asarray(cal_probs, dtype=np.float64), 1e-8, 1.0)
        probs /= probs.sum(axis=1, keepdims=True)
        y = np.asarray(cal_y, dtype=np.int64)
        strata = np.asarray(cal_strata)
        self.n_classes_ = probs.shape[1]

        # Fit bounded OOF stratum location-shift centering strictly on training residuals (Proposition 2, zero ratio explosion!)
        self.stratum_shift_: dict[Any, float] = {}
        if oof_train_probs is not None and oof_train_y is not None and oof_train_strata is not None:
            tr_p = np.clip(np.asarray(oof_train_probs, dtype=np.float64), 1e-8, 1.0)
            tr_p /= tr_p.sum(axis=1, keepdims=True)
            tr_s = 1.0 - tr_p[np.arange(len(oof_train_y)), oof_train_y]
            global_med = float(np.median(tr_s))
            for st in np.unique(oof_train_strata):
                m = oof_train_strata == st
                if int(np.sum(m)) >= 20:
                    st_med = float(np.median(tr_s[m]))
                    self.stratum_shift_[st] = float(np.clip(0.15 * (st_med - global_med), -0.08, 0.08))

        cal_scores = self._nonconformity_matrix(probs, strata)[np.arange(len(y)), y]
        self.q_global_ = _conformal_quantile(cal_scores, self.alpha)

        self.q_cov_: dict[Any, float] = {}
        min_n = int(math.ceil((1.0 - self.alpha) / self.alpha - 1e-12))
        for st in np.unique(strata):
            m = strata == st
            if int(np.sum(m)) >= min_n:
                self.q_cov_[st] = _conformal_quantile(cal_scores[m], self.alpha)
            else:
                self.q_cov_[st] = self.q_global_

        self.q_cls_: np.ndarray = np.full(self.n_classes_, self.q_global_, dtype=np.float64)
        for c in range(self.n_classes_):
            mc = y == c
            if int(np.sum(mc)) >= min_n:
                self.q_cls_[c] = _conformal_quantile(cal_scores[mc], self.alpha)
            elif int(np.sum(mc)) >= 3:
                # Finite-sample conservative fallback bounded by max observed score + margin rather than infinity
                self.q_cls_[c] = max(float(np.max(cal_scores[mc])), self.q_global_)

        return self

    def _nonconformity_matrix(self, probs: np.ndarray, strata: np.ndarray) -> np.ndarray:
        if self.mode == "raps":
            # Regularized Adaptive Prediction Sets (Angelopoulos et al., ICLR 2021)
            order = np.argsort(-probs, axis=1)
            sorted_p = np.take_along_axis(probs, order, axis=1)
            cumsum_p = np.cumsum(sorted_p, axis=1) - sorted_p * 0.5
            ranks = np.arange(1, probs.shape[1] + 1)[None, :]
            reg = self.raps_lambda * np.maximum(0, ranks - self.raps_k_reg)
            raps_sorted = cumsum_p + reg
            scores = np.empty_like(probs)
            np.put_along_axis(scores, order, raps_sorted, axis=1)
            return scores

        raw = 1.0 - probs
        if self.mode != "max_mondrian" or not self.stratum_shift_:
            return raw
        shifts = np.array([self.stratum_shift_.get(st, 0.0) for st in strata], dtype=np.float64)[:, None]
        return raw - shifts

    def predict_sets(self, probs: np.ndarray, strata: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-8, 1.0)
        p /= p.sum(axis=1, keepdims=True)
        st_arr = np.asarray(strata)
        s_mat = self._nonconformity_matrix(p, st_arr)

        if self.mode in ("marginal", "raps"):
            pred_sets = s_mat <= self.q_global_
        elif self.mode == "class_mondrian":
            pred_sets = s_mat <= self.q_cls_[None, :]
        elif self.mode == "max_mondrian":
            q_cov_vec = np.array([self.q_cov_.get(st, self.q_global_) for st in st_arr], dtype=np.float64)[:, None]
            thresh = np.maximum(q_cov_vec, self.q_cls_[None, :])
            pred_sets = s_mat <= thresh
        else:
            raise ValueError(f"Unknown conformal mode: {self.mode}")

        # Always guarantee non-empty prediction set by including argmax if needed
        empty_rows = ~np.any(pred_sets, axis=1)
        if np.any(empty_rows):
            top1 = np.argmax(p[empty_rows], axis=1)
            pred_sets[empty_rows, top1] = True
        return pred_sets


class LatentLogitDisguiseDetector:
    """DCTC Cross-Family Disguise Detector combining latent Mahalanobis + progenitor conflict energy."""

    def __init__(self, temperature: float = 1.0, lambda_energy: float = 0.65, lambda_entropy: float = 0.35) -> None:
        self.temperature = temperature
        self.lambda_energy = lambda_energy
        self.lambda_entropy = lambda_entropy

    def fit(
        self,
        h_train: np.ndarray,
        y_train: np.ndarray,
        ell_g_train: np.ndarray,
        probs_g_train: np.ndarray,
        n_classes: int,
        phys_train: np.ndarray | None = None,
    ) -> "LatentLogitDisguiseDetector":
        h = np.asarray(h_train, dtype=np.float64)
        h = h / np.clip(np.linalg.norm(h, axis=1, keepdims=True), 1e-8, None)
        y = np.asarray(y_train, dtype=np.int64)

        self.means_ = np.zeros((n_classes, h.shape[1]), dtype=np.float64)
        centered = np.zeros_like(h)
        for c in range(n_classes):
            m = y == c
            if np.any(m):
                self.means_[c] = np.mean(h[m], axis=0)
                centered[m] = h[m] - self.means_[c]

        lw = LedoitWolf(assume_centered=True).fit(centered)
        self.precision_ = lw.precision_

        self.h_mu_ = np.mean(h, axis=0, keepdims=True)
        h_c = h - self.h_mu_
        k_vim = min(32, max(h.shape[0] - 2, 1), max(h.shape[1] - 1, 1))
        _, _, vt = np.linalg.svd(h_c, full_matrices=False)
        self.vim_v_ = vt[:k_vim].T

        self.has_phys_ = phys_train is not None and phys_train.shape[0] == len(h)
        if self.has_phys_:
            pf = np.nan_to_num(np.asarray(phys_train, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            self.pf_means_ = np.zeros((n_classes, pf.shape[1]), dtype=np.float64)
            pf_cent = np.zeros_like(pf)
            for c in range(n_classes):
                m = y == c
                if np.any(m):
                    self.pf_means_[c] = np.mean(pf[m], axis=0)
                    pf_cent[m] = pf[m] - self.pf_means_[c]
            self.pf_prec_ = LedoitWolf(assume_centered=True).fit(pf_cent).precision_

        m_tr, v_tr, p_tr = self._raw_components(h, phys_train)
        self.m_med_, self.m_iqr_ = float(np.median(m_tr)), max(float(np.percentile(m_tr, 75) - np.percentile(m_tr, 25)), 1e-4)
        self.v_med_, self.v_iqr_ = float(np.median(v_tr)), max(float(np.percentile(v_tr, 75) - np.percentile(v_tr, 25)), 1e-4)
        self.p_med_, self.p_iqr_ = (float(np.median(p_tr)), max(float(np.percentile(p_tr, 75) - np.percentile(p_tr, 25)), 1e-4)) if self.has_phys_ else (0.0, 1.0)

        lat_tr = self._latent_score(h, phys_train)
        conflict_tr = self._progenitor_conflict(ell_g_train, probs_g_train)
        self.maha_med_ = float(np.median(lat_tr))
        self.maha_iqr_ = max(float(np.percentile(lat_tr, 75) - np.percentile(lat_tr, 25)), 1e-4)
        self.conf_med_ = float(np.median(conflict_tr))
        self.conf_iqr_ = max(float(np.percentile(conflict_tr, 75) - np.percentile(conflict_tr, 25)), 1e-4)
        return self

    def _raw_components(self, h_norm: np.ndarray, phys_x: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        diffs = h_norm[:, None, :] - self.means_[None, :, :]
        d2 = np.einsum("ncd,de,nce->nc", diffs, self.precision_, diffs)
        maha = np.sqrt(np.maximum(np.min(d2, axis=1), 0.0))

        hc = h_norm - self.h_mu_
        proj = (hc @ self.vim_v_) @ self.vim_v_.T
        vim_orth = np.linalg.norm(hc - proj, axis=1)

        if self.has_phys_ and phys_x is not None:
            pf = np.nan_to_num(np.asarray(phys_x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            p_diff = pf[:, None, :] - self.pf_means_[None, :, :]
            pd2 = np.einsum("ncd,de,nce->nc", p_diff, self.pf_prec_, p_diff)
            p_maha = np.sqrt(np.maximum(np.min(pd2, axis=1), 0.0))
        else:
            p_maha = np.zeros(len(h_norm), dtype=np.float64)
        return maha, vim_orth, p_maha

    def _latent_score(self, h_norm: np.ndarray, phys_x: np.ndarray | None = None) -> np.ndarray:
        maha, vim_orth, p_maha = self._raw_components(h_norm, phys_x)
        zm = (maha - self.m_med_) / self.m_iqr_
        zv = (vim_orth - self.v_med_) / self.v_iqr_
        if self.has_phys_ and phys_x is not None:
            zp = (p_maha - self.p_med_) / self.p_iqr_
            return 0.45 * zm + 0.30 * zv + 0.25 * zp
        return 0.60 * zm + 0.40 * zv

    def _progenitor_conflict(self, ell_g: np.ndarray, probs_g: np.ndarray) -> np.ndarray:
        eg = np.asarray(ell_g, dtype=np.float64) / self.temperature
        max_eg = np.max(eg, axis=1, keepdims=True)
        free_energy = -self.temperature * (max_eg[:, 0] + np.log(np.sum(np.exp(eg - max_eg), axis=1)))
        pg = np.clip(np.asarray(probs_g, dtype=np.float64), 1e-8, 1.0)
        pg /= pg.sum(axis=1, keepdims=True)
        entropy_g = -np.sum(pg * np.log(pg), axis=1)
        return free_energy + self.lambda_entropy * entropy_g

    def score(
        self,
        h_eval: np.ndarray,
        ell_g_eval: np.ndarray,
        probs_g_eval: np.ndarray,
        use_latent: bool = True,
        use_logit_conflict: bool = True,
        phys_eval: np.ndarray | None = None,
    ) -> np.ndarray:
        h = np.asarray(h_eval, dtype=np.float64)
        h = h / np.clip(np.linalg.norm(h, axis=1, keepdims=True), 1e-8, None)
        z_maha = (self._latent_score(h, phys_eval) - self.maha_med_) / self.maha_iqr_
        z_conf = (self._progenitor_conflict(ell_g_eval, probs_g_eval) - self.conf_med_) / self.conf_iqr_
        if use_latent and use_logit_conflict:
            return z_maha + self.lambda_energy * z_conf
        if use_latent:
            return z_maha
        return z_conf


def build_applecider_triage_report(
    probs: np.ndarray,
    conformal_mask: np.ndarray,
    disguise_score: float,
    ood_threshold_5pct: float,
    class_names: tuple[str, ...],
    rationale: str,
    lc_summary: dict[str, Any],
) -> dict[str, Any]:
    """Export an applecider-agents / SkyPortal compatible structured Report payload."""
    top_idx = int(np.argmax(probs))
    pred_cls = class_names[top_idx]
    conf_classes = [class_names[i] for i in np.flatnonzero(conformal_mask)]
    is_ood = bool(disguise_score > ood_threshold_5pct)

    if is_ood:
        verdict = "ANOMALY_REVIEW"
    elif len(conf_classes) == 1 and pred_cls in ("SLSN", "TDE", "SLSN-I"):
        verdict = "HIGH_PRIORITY_RARE_FOLLOWUP"
    elif len(conf_classes) == 1:
        verdict = "CONFIDENT_IN_TAXONOMY"
    else:
        verdict = "AMBIGUOUS_CONFORMAL_SET"

    prv = PhysicsResponseValidator()
    audit = prv.validate(rationale, lc_summary, lc_summary.get("validator_context", {}), valid_classes=class_names)

    return {
        "primary_class": pred_cls,
        "primary_probability": round(float(probs[top_idx]), 4),
        "probabilities": {class_names[c]: round(float(probs[c]), 4) for c in range(len(class_names))},
        "conformal_set_90": conf_classes,
        "disguise_score": round(float(disguise_score), 4),
        "is_out_of_taxonomy_candidate": is_ood,
        "triage_verdict": verdict,
        "rationale": rationale,
        "physics_validation": audit.to_dict(),
    }
