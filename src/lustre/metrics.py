"""Evaluation metrics, conformal diagnostics, OOD discovery curves, and paired bootstrap tests."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """Compute top-label Expected Calibration Error (ECE) over equal-width confidence bins."""
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(y_true), 1)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        m = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(acc[m]) - np.mean(conf[m])))
    return float(ece)


def multiclass_brier_score(probs: np.ndarray, y_true: np.ndarray, n_classes: int) -> float:
    """Compute multiclass Brier score sum_c (p_c - y_c)^2 averaged over objects."""
    onehot = np.eye(n_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def plasticc_weighted_logloss(
    probs: np.ndarray,
    y_true: np.ndarray,
    class_weights: tuple[float, ...] | list[float],
) -> float:
    """Official PLAsTiCC class-weighted multi-class logarithmic loss (Malz et al., 2019)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-15, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    y = np.asarray(y_true, dtype=np.int64)
    n_classes = len(class_weights)
    per_cls_loss: list[float] = []
    per_cls_w: list[float] = []
    for c in range(n_classes):
        m = y == c
        if np.any(m):
            per_cls_loss.append(float(-np.mean(np.log(p[m, c]))))
            per_cls_w.append(float(class_weights[c]))
    if not per_cls_loss:
        return 0.0
    w_arr = np.asarray(per_cls_w, dtype=np.float64)
    return float(np.sum(w_arr * np.asarray(per_cls_loss)) / np.sum(w_arr))


def evaluate_classification(
    probs: np.ndarray,
    y_true: np.ndarray,
    class_names: tuple[str, ...],
    plasticc_weights: tuple[float, ...] | None = None,
) -> dict[str, Any]:
    """Compute all primary & per-class classification and calibration metrics."""
    probs = np.asarray(probs, dtype=np.float64)
    probs = np.clip(probs, 1e-8, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.argmax(probs, axis=1)
    n_classes = len(class_names)
    present_classes = [c for c in range(n_classes) if np.any(y_true == c)]

    macro_f1 = float(f1_score(y_true, y_pred, labels=present_classes, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    acc = float(accuracy_score(y_true, y_pred))
    per_cls_f1 = f1_score(y_true, y_pred, labels=list(range(n_classes)), average=None, zero_division=0)

    auprcs: list[float] = []
    for c in range(n_classes):
        yc = (y_true == c).astype(np.int64)
        if yc.sum() > 0:
            auprcs.append(float(average_precision_score(yc, probs[:, c])))
    macro_auprc = float(np.mean(auprcs)) if auprcs else 0.0

    ece = expected_calibration_error(probs, y_true)
    brier = multiclass_brier_score(probs, y_true, n_classes=n_classes)

    per_class_dict = {class_names[c]: round(float(per_cls_f1[c]), 4) for c in range(n_classes)}
    rare_indices = [c for c, name in enumerate(class_names) if name in ("SLSN", "TDE", "SLSN-I", "SNIa-91bg", "SNIax")]
    rare_macro_f1 = float(np.mean([per_cls_f1[c] for c in rare_indices])) if rare_indices else macro_f1

    out: dict[str, Any] = {
        "macro_f1": round(macro_f1, 4),
        "balanced_acc": round(bal_acc, 4),
        "accuracy": round(acc, 4),
        "rare_macro_f1": round(rare_macro_f1, 4),
        "macro_auprc": round(macro_auprc, 4),
        "ece": round(ece, 4),
        "brier": round(brier, 4),
        "per_class_f1": per_class_dict,
    }
    if plasticc_weights is not None and len(plasticc_weights) == n_classes:
        out["plasticc_wlogloss"] = round(plasticc_weighted_logloss(probs, y_true, plasticc_weights), 4)
    return out


def evaluate_conformal_sets(
    pred_sets: np.ndarray,
    y_true: np.ndarray,
    class_names: tuple[str, ...],
    strata: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate conformal prediction set mask `pred_sets` of shape (N, C) bool (WCC & WSCC)."""
    covered = pred_sets[np.arange(len(y_true)), y_true]
    marginal_cov = float(np.mean(covered))
    set_sizes = np.sum(pred_sets, axis=1).astype(np.float64)
    mean_size = float(np.mean(set_sizes))
    singleton_rate = float(np.mean(set_sizes == 1.0))

    per_cls_cov: dict[str, float] = {}
    for c, cname in enumerate(class_names):
        m = y_true == c
        if np.any(m):
            per_cls_cov[cname] = round(float(np.mean(covered[m])), 4)
    worst_cls_cov = min(per_cls_cov.values()) if per_cls_cov else marginal_cov

    per_stratum_cov: dict[str, float] = {}
    if strata is not None:
        for s_val in np.unique(strata):
            ms = strata == s_val
            if int(np.sum(ms)) >= 5:
                per_stratum_cov[str(s_val)] = round(float(np.mean(covered[ms])), 4)
    worst_stratum_cov = min(per_stratum_cov.values()) if per_stratum_cov else marginal_cov

    return {
        "marginal_coverage": round(marginal_cov, 4),
        "worst_class_coverage": round(worst_cls_cov, 4),
        "worst_stratum_coverage": round(worst_stratum_cov, 4),
        "mean_set_size": round(mean_size, 4),
        "singleton_rate": round(singleton_rate, 4),
        "per_class_coverage": per_cls_cov,
        "per_stratum_coverage": per_stratum_cov,
    }


def evaluate_ood_detection(
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
    budgets: tuple[int, ...] = (25, 50, 100, 150, 250),
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate out-of-taxonomy anomaly scores with bootstrap 95% CIs (higher = more anomalous)."""
    id_s = np.asarray(id_scores, dtype=np.float64)
    ood_s = np.asarray(ood_scores, dtype=np.float64)
    labels = np.concatenate([np.zeros(len(id_s), dtype=np.int64), np.ones(len(ood_s), dtype=np.int64)])
    scores = np.concatenate([id_s, ood_s])

    auroc = float(roc_auc_score(labels, scores))
    auprc = float(average_precision_score(labels, scores))

    rng = np.random.default_rng(seed)
    boot_aurocs = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        i_id = rng.integers(0, len(id_s), size=len(id_s))
        i_ood = rng.integers(0, len(ood_s), size=len(ood_s))
        b_lbl = np.concatenate([np.zeros(len(id_s), dtype=np.int64), np.ones(len(ood_s), dtype=np.int64)])
        b_scr = np.concatenate([id_s[i_id], ood_s[i_ood]])
        boot_aurocs[k] = roc_auc_score(b_lbl, b_scr)
    ci_lo, ci_hi = np.percentile(boot_aurocs, [2.5, 97.5])

    tpr_at_far: dict[str, float] = {}
    for far in (0.01, 0.05, 0.10):
        thresh = float(np.quantile(id_s, 1.0 - far))
        tpr = float(np.mean(ood_s > thresh))
        tpr_at_far[f"tpr_at_{int(far * 100)}pct_far"] = round(tpr, 4)

    order = np.argsort(-scores)
    sorted_is_ood = labels[order]
    n_ood = max(len(ood_s), 1)
    discovery_curve: dict[str, dict[str, float]] = {}
    for b in budgets:
        b_eff = min(b, len(sorted_is_ood))
        found = int(np.sum(sorted_is_ood[:b_eff]))
        discovery_curve[f"B{b}"] = {
            "found": found,
            "recall": round(found / n_ood, 4),
            "purity": round(found / max(b_eff, 1), 4),
        }

    return {
        "n_id": int(len(id_s)),
        "n_ood": int(len(ood_s)),
        "auroc": round(auroc, 4),
        "auroc_ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "auprc": round(auprc, 4),
        **tpr_at_far,
        "active_discovery": discovery_curve,
    }


def paired_bootstrap_pvalue(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Two-sided paired bootstrap test comparing Macro-F1 of model A vs model B."""
    rng = np.random.default_rng(seed)
    pred_a = np.argmax(probs_a, axis=1)
    pred_b = np.argmax(probs_b, axis=1)
    obs_diff = float(
        f1_score(y_true, pred_a, average="macro", zero_division=0)
        - f1_score(y_true, pred_b, average="macro", zero_division=0)
    )
    n = len(y_true)
    diffs = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[k] = f1_score(y_true[idx], pred_a[idx], average="macro", zero_division=0) - f1_score(
            y_true[idx], pred_b[idx], average="macro", zero_division=0
        )
    centered = diffs - np.mean(diffs)
    pval = float(np.mean(np.abs(centered) >= abs(obs_diff)))
    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "macro_f1_diff": round(obs_diff, 4),
        "ci95_low": round(float(ci_lo), 4),
        "ci95_high": round(float(ci_hi), 4),
        "p_value": round(pval, 6),
    }


def holm_bonferroni_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Apply Holm-Bonferroni family-wise error correction to a dict of p-values."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for idx, (name, p) in enumerate(items):
        adj = min(1.0, p * (m - idx))
        running_max = max(running_max, adj)
        adjusted[name] = round(running_max, 6)
    return adjusted
