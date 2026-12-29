"""Leak-free causal dataset loaders, prefix color/context recomputation, and LLM serialization.

Supports all four frozen benchmarks:
  1. ZTF-BTS (10,497 in-taxonomy across 6 classes + 53 OOD; official split + 5-fold CV; h in {5,10,20,50,100}d)
  2. ZTF-BTS-LC (pure photometry, Survey-Block Missingness 0..4 blocks, & Adversarial Shortcut Inversion
     with strict plain-text prompt & validator_context synchronization!)
  3. PLAsTiCC-DDF (LSST 6-band Deep Drilling Fields unblinded Parquet/CSV, 12 classes + exotic OOD)
  4. PLAsTiCC-WFD (Selection-bias transfer: spectroscopically biased PLAsTiCC-Train -> unbiased WFD)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import StratifiedKFold
try:
    from flare.data import (
        COLOR_WINDOW_DAYS,
        load_events as flare_load_events,
        recompute_colors as flare_recompute_colors,
    )
    from flare.fetch import to_events as flare_to_events
    _HAS_FLARE = True
except ImportError:
    COLOR_WINDOW_DAYS = 1.5
    _HAS_FLARE = False

    def flare_load_events(filepath: str | Path, horizon_days: float = 100.0) -> np.ndarray:
        z = np.load(filepath, allow_pickle=True)
        arr = np.asarray(z["data"], dtype=np.float32)
        if arr.ndim == 2 and len(arr) > 0:
            arr = arr[arr[:, 0] <= float(horizon_days)]
        return arr

    def flare_recompute_colors(events: np.ndarray) -> np.ndarray:
        return recompute_colors(events, color_window_days=COLOR_WINDOW_DAYS)[:, :15]

    def flare_to_events(rows: list[tuple[float, int, float, float]], horizon_days: float = 100.0) -> np.ndarray:
        if not rows:
            return np.empty((0, 15), dtype=np.float32)
        pts = sorted(rows, key=lambda r: float(r[0]))
        t0 = float(pts[0][0])
        kept = [r for r in pts if 0.0 <= float(r[0]) - t0 <= float(horizon_days)]
        if not kept:
            return np.empty((0, 15), dtype=np.float32)
        out = np.zeros((len(kept), 15), dtype=np.float32)
        prev_t = 0.0
        for idx, (mjd, fid, mag, magerr) in enumerate(kept):
            dt = float(mjd) - t0
            b = max(0, min(2, int(fid) - 1))
            out[idx, 0] = dt
            out[idx, 1] = dt - prev_t if idx > 0 else 0.0
            out[idx, 2] = float(b)
            out[idx, 3] = (23.9 - float(mag)) / 2.5
            out[idx, 4] = max(float(magerr) / 2.5, 1e-4)
            out[idx, 5 + b] = 1.0
            prev_t = dt
        return recompute_colors(out, color_window_days=COLOR_WINDOW_DAYS)[:, :15]

from lustre.blind import leak_scan
from lustre.taxonomy import (
    PLASTICC_CLASSES,
    PLASTICC_CLASS_TO_COARSE,
    PLASTICC_COARSE_FAMILIES,
    PLASTICC_OOD_ID_TO_NAME,
    PLASTICC_TARGET_TO_IDX,
    PLASTICC_TRUE_CLASS99_OOD,
    ZTF_CLASSES,
    ZTF_CLASS_TO_COARSE,
    ZTF_CLASS_TO_IDX,
)

LOG_CONST = 1.0 / np.log(10.0)
LSST_WAVELENGTHS = np.array([3670.69, 4826.85, 6223.24, 7545.98, 8590.90, 9710.28], dtype=np.float64)

COL = {
    name: idx
    for idx, name in enumerate(
        [
            "dt",
            "dt_prev",
            "band_id",
            "logflux",
            "logflux_err",
            "band_ztfg",
            "band_ztfr",
            "band_ztfi",
            "g_r",
            "g_r_err",
            "r_i",
            "r_i_err",
            "has_g_r",
            "has_r_i",
            "label",
            "signed_flux_ujy",
        ]
    )
}

HOST_COLS = [
    "host_sep",
    "host_r",
    "host_i",
    "host_gr",
    "host_ri",
    "host_iz",
    "host_ext",
    "n_ext_30",
    "near_sep",
    "near_ext",
    "abs_gal_b",
    "mw_av",
]
PZ_COLS = ["M_pseudo", "z_phot", "z_phot_std"]
GW_COLS = [
    "gaia_sep",
    "parallax",
    "parallax_over_error",
    "pm",
    "pm_over_error",
    "gaia_g",
    "ruwe",
    "wise_sep",
    "w1",
    "w1w2",
    "w2w3",
]
POS_COLS = [
    "pos_sep",
    "pos_g",
    "pos_r",
    "pos_i",
    "pos_gr",
    "pos_ri",
    "pos_star",
    "pos_ndet",
]
ZTF_CONTEXT_COLS = HOST_COLS + PZ_COLS + GW_COLS + POS_COLS
ZTF_CONTEXT_BLOCKS: dict[str, list[str]] = {
    "host": HOST_COLS,
    "photoz": PZ_COLS,
    "gaia_wise": GW_COLS,
    "ps1_pos": POS_COLS,
}

PLASTICC_CONTEXT_COLS = [
    "hostgal_photoz",
    "hostgal_photoz_err",
    "M_pseudo",
    "ddf_bool",
]
PLASTICC_CONTEXT_BLOCKS: dict[str, list[str]] = {
    "photoz": ["hostgal_photoz", "hostgal_photoz_err", "M_pseudo"],
    "survey": ["ddf_bool"],
}

_SPLIT_CLS_MAP = {
    "SN_Ia": "SN Ia",
    "SN Ia": "SN Ia",
    "SN_CC": "SN CC",
    "SN CC": "SN CC",
    "SLSN": "SLSN",
    "TDE": "TDE",
    "AGN": "AGN",
    "CV": "CV",
}

_PARQUET_LC_WHITELIST_RE = re.compile(r"^(?:g_|r_|i_|g_r_|r_i_)[A-Za-z0-9_]+$")

_PROMPT_CTX_LABELS: tuple[tuple[str, str], ...] = (
    ("host_sep", "host_offset_arcsec"),
    ("host_r", "host_r_mag"),
    ("host_gr", "host_g-r"),
    ("abs_gal_b", "abs_gal_b_deg"),
    ("mw_av", "mw_Av_mag"),
    ("z_phot", "host_z_phot"),
    ("hostgal_photoz", "host_z_phot"),
    ("z_phot_std", "host_z_phot_err"),
    ("hostgal_photoz_err", "host_z_phot_err"),
    ("M_pseudo", "M_pseudo"),
    ("gaia_sep", "gaia_sep_arcsec"),
    ("parallax_over_error", "gaia_plx_snr"),
    ("pm_over_error", "gaia_pm_snr"),
    ("w1w2", "wise_W1-W2"),
    ("pos_star", "ps1_star_flag"),
)


def _format_context_line(context: dict[str, Any] | None) -> str:
    ctx_bits: list[str] = []
    seen_labels: set[str] = set()
    if context:
        for key, label in _PROMPT_CTX_LABELS:
            if label in seen_labels:
                continue
            val = context.get(key, np.nan)
            if val is not None and np.isfinite(float(val)):
                ctx_bits.append(f"{label}={float(val):.3f}")
                seen_labels.add(label)
    return "External Context: " + (", ".join(ctx_bits) if ctx_bits else "none (external catalog context unavailable)")


def _build_validator_ctx_from_row(ctx_row: np.ndarray, col_names: list[str]) -> tuple[dict[str, float], dict[str, float]]:
    cdict = {cname: float(ctx_row[j]) for j, cname in enumerate(col_names)}
    vctx = dict(cdict)
    vctx["z_phot"] = cdict.get("z_phot", cdict.get("hostgal_photoz", np.nan))
    vctx["z_phot_err"] = cdict.get("z_phot_std", cdict.get("hostgal_photoz_err", np.nan))
    vctx["host_sep_arcsec"] = cdict.get("host_sep", np.nan)
    vctx["w1_minus_w2"] = cdict.get("w1w2", np.nan)
    vctx["gal_b_deg"] = cdict.get("abs_gal_b", np.nan)
    vctx["sgscore1"] = cdict.get("pos_star", np.nan)
    return cdict, vctx


def lumdist_mpc(z: np.ndarray | float) -> np.ndarray:
    """Vectorized flat LambdaCDM luminosity distance in Mpc (H0=70, Omega_m=0.3)."""
    z_arr = np.atleast_1d(np.asarray(z, dtype=np.float64))
    out = np.full(z_arr.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(z_arr) & (z_arr > 1e-5) & (z_arr < 6.0)
    if np.any(ok):
        zv = z_arr[ok]
        u = np.linspace(0.0, 1.0, 65, dtype=np.float64)[None, :]
        zz = zv[:, None] * u
        inv_ez = 1.0 / np.sqrt(0.3 * (1.0 + zz) ** 3 + 0.7)
        w = np.ones(65, dtype=np.float64)
        w[1:-1:2] = 4.0
        w[2:-2:2] = 2.0
        integral = (zv / 64.0 / 3.0) * np.sum(inv_ez * w[None, :], axis=1)
        out[ok] = (1.0 + zv) * (299792.458 / 70.0) * integral
    return out


def compute_m_pseudo(m_peak_ab: np.ndarray | float, z_phot: np.ndarray | float) -> np.ndarray:
    """Compute causal prefix pseudo-absolute magnitude M_pseudo = m_peak - 5 log10(d_L / 10 pc)."""
    dl_mpc = lumdist_mpc(z_phot)
    m_arr = np.atleast_1d(np.asarray(m_peak_ab, dtype=np.float64))
    out = np.full(np.broadcast_shapes(m_arr.shape, dl_mpc.shape), np.nan, dtype=np.float64)
    ok = np.isfinite(m_arr) & np.isfinite(dl_mpc) & (dl_mpc > 0.0)
    out[ok] = m_arr[ok] - (5.0 * np.log10(dl_mpc[ok]) + 25.0)
    return out


def _ensure_16col(events: np.ndarray) -> np.ndarray:
    a = np.asarray(events, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError("events must be 2D")
    if a.shape[1] == 15:
        sflux = (10.0 ** np.clip(a[:, COL["logflux"]], -10.0, 10.0)).astype(np.float32)
        return np.column_stack([a, sflux])
    return a.copy()


def recompute_colors(
    events: np.ndarray,
    color_window_days: float = COLOR_WINDOW_DAYS,
    band_pairs: tuple[tuple[str, int, int], ...] = (("g_r", 0, 1), ("r_i", 1, 2)),
) -> np.ndarray:
    """Delegate 3-band ZTF 1.5 d prefix color pairing directly to `flare.data.recompute_colors`;
    generalizes to 6-band signed-flux LSST PLAsTiCC arrays when needed."""
    raw = np.asarray(events)
    if raw.ndim == 2 and len(raw) == 0:
        return _ensure_16col(raw)
    is_standard_ztf = (
        _HAS_FLARE
        and band_pairs == (("g_r", 0, 1), ("r_i", 1, 2))
        and abs(color_window_days - float(COLOR_WINDOW_DAYS)) < 1e-9
        and (raw.shape[1] == 15 or np.all(raw[:, COL["signed_flux_ujy"]] > 0.0))
    )
    if is_standard_ztf:
        c15 = np.asarray(flare_recompute_colors(raw[:, :15]), dtype=np.float32)
        if raw.shape[1] == 15:
            return _ensure_16col(c15)
        out16 = raw.astype(np.float32).copy()
        out16[:, :15] = c15
        return out16

    a = _ensure_16col(events)
    if len(a) == 0:
        return a
    dt = a[:, COL["dt"]]
    band = a[:, COL["band_id"]].astype(np.int64)
    lf = a[:, COL["logflux"]]
    lfe = np.clip(a[:, COL["logflux_err"]], 1e-4, None)
    sflux = a[:, COL["signed_flux_ujy"]]
    pos_3sig = (sflux > 0.0) & ((LOG_CONST / lfe) >= 2.5)

    for name, first, second in band_pairs:
        c_val, c_err, c_has = COL[name], COL[name + "_err"], COL["has_" + name]
        a[:, [c_val, c_err, c_has]] = 0.0
        idx_first = np.flatnonzero((band == first) & pos_3sig)
        idx_second = np.flatnonzero((band == second) & pos_3sig)
        if len(idx_first) == 0 or len(idx_second) == 0:
            continue
        for i in range(len(a)):
            if not pos_3sig[i]:
                continue
            bi = band[i]
            if bi == first:
                other = idx_second
            elif bi == second:
                other = idx_first
            else:
                continue
            j = other[int(np.argmin(np.abs(dt[other] - dt[i])))]
            if abs(float(dt[j] - dt[i])) > color_window_days:
                continue
            lf_1 = lf[i] if bi == first else lf[j]
            lf_2 = lf[j] if bi == first else lf[i]
            a[i, c_val] = -2.5 * (lf_1 - lf_2)
            a[i, c_err] = 2.5 * float(np.hypot(lfe[i], lfe[j]))
            a[i, c_has] = 1.0
    return a


def extract_causal_lc_features_and_summary(
    arr: np.ndarray,
    n_bands: int = 3,
    band_names: tuple[str, ...] = ("g", "r", "i"),
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Extract strictly causal physical functionals (16 * n_bands + 16 dims) + PRV summary dict."""
    arr = _ensure_16col(arr)
    if len(arr) == 0:
        dummy_names = [f"f_{k}" for k in range(16 * n_bands + 16)]
        return np.full(len(dummy_names), np.nan, dtype=np.float32), dummy_names, {
            "span_days": 0.0, "n_det": 0, "bands_present": [], "median_snr": 0.0,
            "m_peak_ab": np.nan, "g_minus_r": np.nan, "rise_days": np.nan,
            "fade_rate_mag_day": np.nan, "beyond_1std": np.nan, "n_peaks": 0, "amplitude_mag": np.nan,
        }

    dt_all = arr[:, COL["dt"]].astype(np.float64)
    band_all = arr[:, COL["band_id"]].astype(np.int64)
    lf_all = arr[:, COL["logflux"]].astype(np.float64)
    lfe_all = np.clip(arr[:, COL["logflux_err"]].astype(np.float64), 1e-4, None)
    sflux_all = arr[:, COL["signed_flux_ujy"]].astype(np.float64)
    flux_err_ujy = np.maximum(lfe_all * np.maximum(np.abs(sflux_all), 1e-2) / LOG_CONST, 1e-3)
    signed_snr_all = sflux_all / flux_err_ujy
    is_det_all = (sflux_all > 0.0) & (signed_snr_all >= 3.0)
    if not np.any(is_det_all):
        is_det_all = sflux_all > 0.0

    feat_names: list[str] = []
    feats: list[float] = []
    bands_present: list[str] = []
    best_rise = np.nan
    best_fade = np.nan
    best_beyond1 = np.nan
    max_peaks = 1
    max_amp_mag = np.nan
    g_band_idx = 0 if n_bands == 3 else 1
    r_band_idx = 1 if n_bands == 3 else 2

    for b_idx in range(n_bands):
        b_name = band_names[b_idx]
        mb_all = band_all == b_idx
        mb_det = mb_all & is_det_all
        n_b_all = int(mb_all.sum())
        n_b = int(mb_det.sum())
        frac_ul = float(1.0 - (n_b / n_b_all)) if n_b_all > 0 else np.nan
        if n_b > 0:
            bands_present.append(b_name)

        t = dt_all[mb_det]
        lf = lf_all[mb_det]
        lfe = lfe_all[mb_det]
        mag = 23.9 - 2.5 * lf
        mag_err = 2.5 * lfe
        w = 1.0 / np.clip(mag_err, 1e-3, None) ** 2

        if n_b >= 1:
            span_b = float(t[-1] - t[0]) if n_b > 1 else 0.0
            ipk = int(np.argmax(lf))
            t_pk = float(t[ipk])
            lf_pk = float(lf[ipk])
            lf_last_diff = float(lf[-1] - lf_pk)
            tb_all = dt_all[mb_all]
            frac_pre = float(np.mean(tb_all < t_pk)) if len(tb_all) > 0 else 0.0
            snr_med = float(np.median(LOG_CONST / lfe))
            wmean_mag = float(np.average(mag, weights=w))
            amp_mag = float(0.5 * (np.max(mag) - np.min(mag))) if n_b >= 2 else 0.0
            if np.isnan(max_amp_mag) or amp_mag > max_amp_mag:
                max_amp_mag = amp_mag
        else:
            span_b = t_pk = lf_pk = lf_last_diff = frac_pre = snr_med = wmean_mag = amp_mag = np.nan

        if n_b >= 3:
            std_mag = float(np.std(mag, ddof=1))
            mad_mag = float(np.median(np.abs(mag - np.median(mag))))
            b1std = float(np.mean(np.abs(mag - wmean_mag) > max(std_mag, 1e-4)))
            chi2_red = float(np.sum(w * (mag - wmean_mag) ** 2) / max(n_b - 1, 1))
            ipk = int(np.argmax(lf))
            t_earliest = float(dt_all[mb_all][0])
            rise_dt = float(t[ipk] - t_earliest) if t[ipk] > t_earliest + 0.1 else np.nan
            fade_dt = float(t[-1] - t[ipk]) if ipk < n_b - 1 else np.nan
            fade_rate = float((mag[-1] - mag[ipk]) / max(fade_dt, 0.25)) if (ipk < n_b - 1 and fade_dt > 0.2) else np.nan
            if n_b >= 5:
                interior = (lf[1:-1] > lf[:-2] + 0.04) & (lf[1:-1] > lf[2:] + 0.04)
                max_peaks = max(max_peaks, max(1, int(np.sum(interior))))
            if b_idx in (g_band_idx, r_band_idx):
                if not np.isnan(rise_dt) and (np.isnan(best_rise) or n_b >= 6):
                    best_rise = rise_dt
                if not np.isnan(fade_rate) and np.isnan(best_fade):
                    best_fade = fade_rate
                if np.isnan(best_beyond1) or b_idx == r_band_idx:
                    best_beyond1 = b1std
        else:
            std_mag = mad_mag = b1std = chi2_red = rise_dt = fade_rate = np.nan

        feats.extend([
            float(n_b), frac_ul, span_b, t_pk, lf_pk, lf_last_diff, frac_pre, snr_med,
            wmean_mag, amp_mag, std_mag, mad_mag, b1std,
            np.log1p(max(chi2_red, 0.0)) if np.isfinite(chi2_red) else np.nan,
            rise_dt, fade_rate,
        ])
        feat_names.extend([
            f"{b_name}_n", f"{b_name}_frac_ul", f"{b_name}_span", f"{b_name}_tpk", f"{b_name}_lfpk",
            f"{b_name}_lf_drop", f"{b_name}_frac_pre", f"{b_name}_snr",
            f"{b_name}_wmag", f"{b_name}_amp", f"{b_name}_std", f"{b_name}_mad", f"{b_name}_b1std",
            f"{b_name}_logchi2", f"{b_name}_rise_dt", f"{b_name}_fade_rate",
        ])

    gr_wmean = np.nan
    for cname in ("g_r", "r_i"):
        has_c = arr[:, COL["has_" + cname]] > 0.5
        n_c = int(np.sum(has_c))
        if n_c >= 1:
            tc = dt_all[has_c]
            vc = arr[has_c, COL[cname]].astype(np.float64)
            ec = np.clip(arr[has_c, COL[cname + "_err"]].astype(np.float64), 1e-3, None)
            wc = 1.0 / ec ** 2
            c_wm = float(np.average(vc, weights=wc))
            c_std = float(np.std(vc)) if n_c >= 2 else np.nan
            c_slope = float(np.polyfit(tc, vc, 1)[0]) if (n_c >= 3 and np.ptp(tc) > 0.5) else np.nan
            if cname == "g_r":
                gr_wmean = c_wm
        else:
            c_wm = c_std = c_slope = np.nan
        feats.extend([float(n_c), c_wm, c_std, c_slope])
        feat_names.extend([f"{cname}_n", f"{cname}_wmean", f"{cname}_std", f"{cname}_slope"])

    det_lf = lf_all[is_det_all] if np.any(is_det_all) else lf_all
    det_dt = dt_all[is_det_all] if np.any(is_det_all) else dt_all
    det_snr = (LOG_CONST / lfe_all[is_det_all]) if np.any(is_det_all) else np.abs(signed_snr_all)
    span_det = float(det_dt[-1] - det_dt[0]) if len(det_dt) > 1 else 0.0
    span_total = float(dt_all[-1] - dt_all[0]) if len(dt_all) > 1 else 0.0
    m_peak_ab = float(23.9 - 2.5 * np.max(det_lf)) if len(det_lf) > 0 else np.nan
    frac_nondet_total = float(1.0 - np.mean(is_det_all))
    min_signed_snr = float(np.min(signed_snr_all))

    feats.extend([
        float(np.sum(is_det_all)), span_det, span_total, frac_nondet_total, min_signed_snr,
        m_peak_ab, float(np.median(det_snr)), float(max_peaks),
    ])
    feat_names.extend([
        "all_n_det", "all_span_det", "all_span_total", "all_frac_ul", "all_min_ssnr",
        "m_peak_ab", "all_snr_med", "all_max_peaks",
    ])

    summary = {
        "span_days": span_det if span_det > 0.0 else span_total,
        "n_det": int(np.sum(is_det_all)),
        "bands_present": bands_present,
        "median_snr": float(np.median(det_snr)) if len(det_snr) > 0 else 0.0,
        "m_peak_ab": m_peak_ab,
        "g_minus_r": gr_wmean,
        "rise_days": best_rise,
        "fade_rate_mag_day": best_fade,
        "beyond_1std": best_beyond1,
        "n_peaks": max_peaks,
        "amplitude_mag": max_amp_mag,
    }
    return np.asarray(feats, dtype=np.float32), feat_names, summary


def build_sequence_tensor(
    arr: np.ndarray,
    max_len: int = 96,
    n_bands: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Build continuous irregular sequence tensor (max_len, 10 + n_bands) preserving pre-subsample & same-band dt."""
    arr = _ensure_16col(arr)
    feat_dim = 10 + n_bands
    seq = np.zeros((max_len, feat_dim), dtype=np.float32)
    mask = np.zeros(max_len, dtype=bool)
    n = len(arr)
    if n == 0:
        return seq, mask

    dt_full = arr[:, COL["dt"]].astype(np.float32)
    band_full = np.clip(arr[:, COL["band_id"]].astype(np.int64), 0, n_bands - 1)
    dt_prev_global = np.r_[0.0, np.maximum(np.diff(dt_full), 0.0)].astype(np.float32)
    dt_prev_band = np.zeros(n, dtype=np.float32)
    last_t_per_band: dict[int, float] = {}
    for idx_k in range(n):
        bk = int(band_full[idx_k])
        tk = float(dt_full[idx_k])
        if bk in last_t_per_band:
            dt_prev_band[idx_k] = max(0.0, tk - last_t_per_band[bk])
        last_t_per_band[bk] = tk

    if n > max_len:
        ipk = int(np.argmax(arr[:, COL["signed_flux_ujy"]]))
        idx = np.unique(np.round(np.linspace(0, n - 1, max_len)).astype(int))
        if ipk not in idx:
            idx[np.argmin(np.abs(idx - ipk))] = ipk
            idx = np.sort(idx)
    else:
        idx = np.arange(n, dtype=int)

    sub = arr[idx]
    m = len(sub)
    dt = sub[:, COL["dt"]].astype(np.float32)
    dt_g = dt_prev_global[idx]
    dt_b = dt_prev_band[idx]
    lf = sub[:, COL["logflux"]].astype(np.float32)
    lfe = np.clip(sub[:, COL["logflux_err"]].astype(np.float32), 1e-4, 5.0)
    sflux = sub[:, COL["signed_flux_ujy"]].astype(np.float32)
    ferr_ujy = np.maximum(lfe * np.maximum(np.abs(sflux), 1e-2) / float(LOG_CONST), 1e-3)
    signed_snr = sflux / ferr_ujy
    asinh_lupt = np.arcsinh(signed_snr / 2.0) / 4.0
    is_ul = (signed_snr < 3.0).astype(np.float32)

    pos_mask = sflux > 0.0
    lf_peak = float(np.max(lf[pos_mask])) if np.any(pos_mask) else float(np.max(lf))
    band = band_full[idx]
    gr = np.clip(np.nan_to_num(sub[:, COL["g_r"]], nan=0.0), -3.0, 5.0)
    has_gr = np.nan_to_num(sub[:, COL["has_g_r"]], nan=0.0)

    seq[:m, 0] = dt / 100.0
    seq[:m, 1] = np.log1p(dt_g) / 4.0
    seq[:m, 2] = np.log1p(dt_b) / 4.0
    seq[:m, 3] = np.where(pos_mask, lf - lf_peak, -2.5)
    seq[:m, 4] = (lf - 2.0) / 1.5
    seq[:m, 5] = asinh_lupt
    seq[:m, 6] = np.log1p(lfe * 10.0)
    seq[:m, 7] = is_ul
    seq[:m, 8] = gr / 2.0
    seq[:m, 9] = has_gr
    for b in range(n_bands):
        seq[:m, 10 + b] = (band == b).astype(np.float32)
    mask[:m] = True
    return seq, mask


def serialize_transient_for_llm(
    arr: np.ndarray,
    lc_summary: dict[str, Any],
    context: dict[str, Any] | None,
    valid_classes: tuple[str, ...] = ZTF_CLASSES,
    band_names: tuple[str, ...] = ("g", "r", "i"),
    max_serialized_points: int = 24,
    include_causal_summary: bool = False,
) -> str:
    """Serialize an anonymized causal light curve into a leak-free open-LLM prompt."""
    arr = _ensure_16col(arr)
    n = len(arr)
    if n > max_serialized_points:
        ipk = int(np.argmax(arr[:, COL["signed_flux_ujy"]]))
        idx = np.unique(np.round(np.linspace(0, n - 1, max_serialized_points)).astype(int))
        if ipk not in idx:
            idx[np.argmin(np.abs(idx - ipk))] = ipk
            idx = np.sort(idx)
        sub = arr[idx]
    else:
        sub = arr

    pts_str: list[str] = []
    for row in sub:
        dt = float(row[COL["dt"]])
        b_idx = int(row[COL["band_id"]])
        b_lbl = band_names[b_idx] if 0 <= b_idx < len(band_names) else f"b{b_idx}"
        sflux = float(row[COL["signed_flux_ujy"]])
        lfe = max(float(row[COL["logflux_err"]]), 1e-4)
        if sflux > 0.0 and (LOG_CONST / lfe) >= 2.5:
            mag = float(23.9 - 2.5 * row[COL["logflux"]])
            merr = float(2.5 * lfe)
            pts_str.append(f"(+{dt:.1f}d,{b_lbl},{mag:.2f}+/-{merr:.2f})")
        else:
            pts_str.append(f"(+{dt:.1f}d,{b_lbl},non-det)")

    ctx_line = _format_context_line(context)

    summary_line = ""
    if include_causal_summary:
        gr = lc_summary.get("g_minus_r", np.nan)
        rise = lc_summary.get("rise_days", np.nan)
        fade = lc_summary.get("fade_rate_mag_day", np.nan)
        stats_bits = [
            f"n_det={int(lc_summary.get('n_det', n))}",
            f"span={float(lc_summary.get('span_days', 0.0)):.1f}d",
            f"bands={','.join(lc_summary.get('bands_present', [])) or 'none'}",
            f"median_SNR={float(lc_summary.get('median_snr', 0.0)):.1f}",
            f"m_peak={float(lc_summary.get('m_peak_ab', np.nan)):.2f}",
        ]
        if gr is not None and np.isfinite(float(gr)):
            stats_bits.append(f"g-r={float(gr):+.2f}")
        if rise is not None and np.isfinite(float(rise)):
            stats_bits.append(f"rise={float(rise):.1f}d")
        if fade is not None and np.isfinite(float(fade)):
            stats_bits.append(f"decline={float(fade):.3f}mag/d")
        summary_line = f"Causal Summary: {'; '.join(stats_bits)}\n"

    prompt = (
        f"Classify this anonymized astronomical transient into one of [{', '.join(valid_classes)}].\n"
        f"{summary_line}"
        f"{ctx_line}\n"
        f"Photometry (dt_days,band,AB_mag+/-err): {' '.join(pts_str)}\n"
        f"Cite observed detection span/SNR and timescale/color morphology while avoiding photo-z or missingness shortcuts, "
        f"ending with 'Final Class: <CLASS>'."
    )
    leaks = leak_scan(prompt)
    if leaks:
        raise RuntimeError(f"Leakage detected in serialized prompt: {leaks}")
    return prompt


@dataclass
class TransientDatasetBundle:
    """Unified multi-modal dataset container for a causal observation horizon."""

    name: str
    horizon_days: float
    classes: tuple[str, ...]
    coarse_classes: tuple[str, ...]
    class_to_coarse: list[int]
    obj_ids: np.ndarray
    splits: np.ndarray
    folds: np.ndarray
    y: np.ndarray
    y_coarse: np.ndarray
    ood_subtypes: np.ndarray
    ood_roles: np.ndarray
    seq_x: np.ndarray
    seq_mask: np.ndarray
    lc_features: np.ndarray
    lc_feature_names: list[str]
    ctx_features: np.ndarray
    ctx_feature_names: list[str]
    context_blocks: dict[str, list[int]]
    lc_summaries: list[dict[str, Any]]
    raw_prompts: list[str]
    prompts: list[str]

    def missingness_strata(self) -> np.ndarray:
        obs_blocks = np.zeros(len(self.ctx_features), dtype=np.int64)
        for cols in self.context_blocks.values():
            obs_blocks += np.any(np.isfinite(self.ctx_features[:, cols]), axis=1).astype(np.int64)
        n_blocks = max(len(self.context_blocks), 1)
        return np.where(obs_blocks == 0, 0, np.where(obs_blocks < n_blocks, 1, 2))

    def manifest_sha256(self) -> str:
        payload = json.dumps(
            {
                "name": self.name,
                "horizon_days": self.horizon_days,
                "n_total": int(len(self.obj_ids)),
                "splits": {sp: int(np.sum(self.splits == sp)) for sp in ("train", "val", "test", "ood")},
                "ids_digest": hashlib.sha256(",".join(map(str, self.obj_ids)).encode("utf-8")).hexdigest(),
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _sync_context_to_prompts_and_summaries(
    bundle: TransientDatasetBundle,
    new_ctx: np.ndarray,
    new_name: str,
) -> TransientDatasetBundle:
    """Synchronize plain-text `raw_prompts`, `prompts`, and `validator_context` with `new_ctx`."""
    new_summaries = copy.deepcopy(bundle.lc_summaries)
    new_raw_p: list[str] = []
    new_full_p: list[str] = []
    for i in range(len(new_ctx)):
        cdict, vctx = _build_validator_ctx_from_row(new_ctx[i], bundle.ctx_feature_names)
        new_summaries[i]["validator_context"] = vctx
        new_ctx_line = _format_context_line(cdict)
        new_raw_p.append(
            "\n".join(new_ctx_line if ln.startswith("External Context:") else ln for ln in bundle.raw_prompts[i].splitlines())
        )
        new_full_p.append(
            "\n".join(new_ctx_line if ln.startswith("External Context:") else ln for ln in bundle.prompts[i].splitlines())
        )
    return replace(
        bundle,
        name=new_name,
        ctx_features=new_ctx,
        lc_summaries=new_summaries,
        raw_prompts=new_raw_p,
        prompts=new_full_p,
    )


def apply_survey_block_missingness(
    bundle: TransientDatasetBundle,
    n_dropped_blocks: int,
    seed: int = 42,
    target_splits: tuple[str, ...] | None = None,
) -> TransientDatasetBundle:
    """Deterministically drop `n_dropped_blocks` semantic catalog blocks and synchronize text prompts!"""
    block_list = list(bundle.context_blocks.values())
    total_blocks = len(block_list)
    k_drop = int(np.clip(n_dropped_blocks, 0, total_blocks))
    if k_drop == 0:
        return bundle
    new_ctx = bundle.ctx_features.copy()
    rng = np.random.default_rng(seed + 101 * k_drop)
    for i in range(len(new_ctx)):
        if target_splits is not None and str(bundle.splits[i]) not in target_splits:
            continue
        chosen = rng.choice(total_blocks, size=k_drop, replace=False)
        for b_idx in chosen:
            new_ctx[i, block_list[int(b_idx)]] = np.nan
    return _sync_context_to_prompts_and_summaries(bundle, new_ctx, f"{bundle.name}_drop{k_drop}blk")


def apply_adversarial_missingness_inversion(
    bundle: TransientDatasetBundle,
    seed: int = 42,
    target_splits: tuple[str, ...] = ("test",),
) -> TransientDatasetBundle:
    """Adversarial interventional shift Q = P_{do(M)} on target_splits (default: strictly `test`!)."""
    new_ctx = bundle.ctx_features.copy()
    rng = np.random.default_rng(seed + 997)
    sn_indices = {i for i, c in enumerate(bundle.classes) if "SN" in c or "SLSN" in c}
    host_pz_cols: list[int] = []
    for bname in ("host", "photoz"):
        host_pz_cols.extend(bundle.context_blocks.get(bname, []))
    for i in range(len(new_ctx)):
        if target_splits and str(bundle.splits[i]) not in target_splits:
            continue
        yi = int(bundle.y[i])
        if yi in sn_indices and rng.random() < 0.85:
            new_ctx[i, host_pz_cols] = np.nan
    return _sync_context_to_prompts_and_summaries(bundle, new_ctx, f"{bundle.name}_adv_shift")


def load_ztf_bts_bundle(
    bench_dir: str | Path,
    horizon_days: float = 100.0,
    max_seq_len: int = 96,
    include_full_parquet_at_100d: bool = False,
) -> TransientDatasetBundle:
    """Load all 10,550 ZTF-BTS objects with strict causal prefix truncation and whitelisted CSV columns."""
    bdir = Path(bench_dir)
    dfs = []
    for sp in ("train", "val", "test"):
        df = pd.read_csv(bdir / "splits" / f"{sp}.csv", usecols=["obj_id", "filepath", "bts_type", "cls"])
        df["split_role"] = sp
        df["ood_role"] = ""
        dfs.append(df)
    anom = pd.read_csv(bdir / "splits" / "anomaly.csv", usecols=["obj_id", "filepath", "bts_type", "cls", "role"])
    anom["split_role"] = "ood"
    anom["ood_role"] = anom["role"].fillna("novel").astype(str)
    dfs.append(anom)
    manifest = pd.concat(dfs, ignore_index=True)

    host_raw_cols = [c for c in HOST_COLS if c not in ("abs_gal_b", "mw_av")]
    hosts = pd.read_csv(bdir / "hosts.csv", usecols=["obj_id"] + host_raw_cols).drop_duplicates("obj_id")
    pz = pd.read_csv(bdir / "hosts_photoz.csv", usecols=["obj_id", "z_phot", "z_phot_std"]).drop_duplicates("obj_id")
    gw = pd.read_csv(bdir / "context_gaia_wise.csv", usecols=["obj_id"] + GW_COLS).drop_duplicates("obj_id")
    pos = pd.read_csv(bdir / "ps1_position.csv", usecols=["obj_id"] + POS_COLS).drop_duplicates("obj_id")

    gal_df = pd.DataFrame({"obj_id": manifest["obj_id"]})
    bts_cat_path = bdir / "bts_catalog.csv"
    if bts_cat_path.exists():
        cat_raw = pd.read_csv(bts_cat_path, skiprows=1, usecols=["ZTFID", "b", "A_V"]).drop_duplicates("ZTFID")
        cat_raw["obj_id"] = cat_raw["ZTFID"].astype(str)
        cat_raw["abs_gal_b"] = np.round(np.abs(pd.to_numeric(cat_raw["b"], errors="coerce")), 1)
        cat_raw["mw_av"] = np.round(pd.to_numeric(cat_raw["A_V"], errors="coerce"), 2)
        gal_df = cat_raw[["obj_id", "abs_gal_b", "mw_av"]]
    else:
        gal_df["abs_gal_b"] = np.nan
        gal_df["mw_av"] = np.nan

    merged = (
        manifest.merge(hosts, on="obj_id", how="left")
        .merge(gal_df, on="obj_id", how="left")
        .merge(pz, on="obj_id", how="left")
        .merge(gw, on="obj_id", how="left")
        .merge(pos, on="obj_id", how="left")
    )
    for forbidden_col in ("z_spec", "redshift", "RA", "Dec", "IAUID", "peakabs"):
        assert forbidden_col not in merged.columns, f"CRITICAL LEAKAGE GUARD: {forbidden_col} found!"

    parquet_feats: pd.DataFrame | None = None
    parquet_cols: list[str] = []
    if include_full_parquet_at_100d and abs(horizon_days - 100.0) < 1e-6 and (bdir / "features_all.parquet").exists():
        pf = pd.read_parquet(bdir / "features_all.parquet").drop_duplicates("obj_id")
        parquet_cols = [c for c in pf.columns if _PARQUET_LC_WHITELIST_RE.match(c)]
        parquet_feats = merged[["obj_id"]].merge(pf[["obj_id"] + parquet_cols], on="obj_id", how="left")

    n_total = len(merged)
    obj_ids = merged["obj_id"].astype(str).to_numpy()
    splits = merged["split_role"].astype(str).to_numpy()
    ood_roles = merged["ood_role"].astype(str).to_numpy()
    ood_subtypes = np.where(splits == "ood", merged["bts_type"].fillna("unknown").astype(str).to_numpy(), "")

    y = np.full(n_total, -1, dtype=np.int64)
    y_coarse = np.full(n_total, -1, dtype=np.int64)
    for idx_row, (sp, raw_cls) in enumerate(zip(splits, merged["cls"])):
        if sp != "ood":
            cname = _SPLIT_CLS_MAP[str(raw_cls)]
            y[idx_row] = ZTF_CLASS_TO_IDX[cname]
            y_coarse[idx_row] = ZTF_CLASS_TO_COARSE[cname]

    folds = np.full(n_total, -1, dtype=np.int64)
    in_tax = np.flatnonzero(splits != "ood")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold_k, (_, te_idx) in enumerate(skf.split(np.zeros(len(in_tax)), y[in_tax])):
        folds[in_tax[te_idx]] = fold_k

    seq_x = np.zeros((n_total, max_seq_len, 13), dtype=np.float32)
    seq_mask = np.zeros((n_total, max_seq_len), dtype=bool)
    lc_rows: list[np.ndarray] = []
    lc_feat_names: list[str] = []
    ctx_mat = np.full((n_total, len(ZTF_CONTEXT_COLS)), np.nan, dtype=np.float32)
    lc_summaries: list[dict[str, Any]] = []
    raw_prompts: list[str] = []
    prompts: list[str] = []

    z_phot_arr = pd.to_numeric(merged["z_phot"], errors="coerce").to_numpy(dtype=np.float64)
    m_peaks = np.full(n_total, np.nan, dtype=np.float64)
    raw_arrays: list[np.ndarray] = []

    for i in range(n_total):
        fpath = bdir / str(merged.filepath.iloc[i])
        arr_loaded = flare_load_events(str(fpath), horizon_days=horizon_days)
        arr_trunc = arr_loaded[arr_loaded[:, 0] >= 0.0]
        arr_causal = recompute_colors(arr_trunc) if len(arr_trunc) > 0 else _ensure_16col(arr_trunc)
        raw_arrays.append(arr_causal)

        sx, sm = build_sequence_tensor(arr_causal, max_len=max_seq_len, n_bands=3)
        seq_x[i] = sx
        seq_mask[i] = sm

        f_vec, f_names, summ = extract_causal_lc_features_and_summary(arr_causal, n_bands=3, band_names=("g", "r", "i"))
        if not lc_feat_names:
            lc_feat_names = f_names
        lc_rows.append(f_vec)
        lc_summaries.append(summ)
        m_peaks[i] = summ["m_peak_ab"]

    merged["M_pseudo"] = compute_m_pseudo(m_peaks, z_phot_arr)
    for col_j, cname in enumerate(ZTF_CONTEXT_COLS):
        ctx_mat[:, col_j] = pd.to_numeric(merged[cname], errors="coerce").to_numpy(dtype=np.float32)

    for i in range(n_total):
        ctx_dict, vctx = _build_validator_ctx_from_row(ctx_mat[i], ZTF_CONTEXT_COLS)
        lc_summaries[i]["validator_context"] = vctx
        raw_prompts.append(
            serialize_transient_for_llm(
                raw_arrays[i], lc_summaries[i], ctx_dict, valid_classes=ZTF_CLASSES, include_causal_summary=False
            )
        )
        prompts.append(
            serialize_transient_for_llm(
                raw_arrays[i], lc_summaries[i], ctx_dict, valid_classes=ZTF_CLASSES, include_causal_summary=True
            )
        )

    lc_mat = np.vstack(lc_rows).astype(np.float32)
    if parquet_feats is not None and len(parquet_cols) > 0:
        p_mat = parquet_feats[parquet_cols].to_numpy(dtype=np.float32)
        lc_mat = np.hstack([lc_mat, p_mat])
        lc_feat_names = lc_feat_names + [f"pq_{c}" for c in parquet_cols]

    ctx_blocks_idx = {bname: [ZTF_CONTEXT_COLS.index(c) for c in cols] for bname, cols in ZTF_CONTEXT_BLOCKS.items()}
    class_to_coarse = [ZTF_CLASS_TO_COARSE[c] for c in ZTF_CLASSES]
    return TransientDatasetBundle(
        name=f"ztf_bts_h{int(horizon_days)}",
        horizon_days=float(horizon_days),
        classes=ZTF_CLASSES,
        coarse_classes=("Explosive Supernova", "Nuclear Accretion", "Galactic Compact Binary"),
        class_to_coarse=class_to_coarse,
        obj_ids=obj_ids,
        splits=splits,
        folds=folds,
        y=y,
        y_coarse=y_coarse,
        ood_subtypes=ood_subtypes,
        ood_roles=ood_roles,
        seq_x=seq_x,
        seq_mask=seq_mask,
        lc_features=lc_mat,
        lc_feature_names=lc_feat_names,
        ctx_features=ctx_mat,
        ctx_feature_names=list(ZTF_CONTEXT_COLS),
        context_blocks=ctx_blocks_idx,
        lc_summaries=lc_summaries,
        raw_prompts=raw_prompts,
        prompts=prompts,
    )


def _plasticc_arrays_to_events(
    mjd: np.ndarray,
    pb: np.ndarray,
    flux_cal: np.ndarray,
    flux_err_cal: np.ndarray,
    horizon_days: float = 100.0,
) -> np.ndarray | None:
    """Convert raw PLAsTiCC arrays (MJD, passband 0..5, signed FLUXCAL, flux_err) into causal 16-col events."""
    if len(mjd) == 0:
        return None
    order = np.argsort(mjd, kind="stable")
    mjd = mjd[order]
    pb = pb[order]
    flux_cal = flux_cal[order]
    flux_err_cal = np.maximum(flux_err_cal[order], 1e-3)

    is_det = (flux_cal > 0.0) & ((flux_cal / flux_err_cal) >= 3.0)
    if not np.any(is_det):
        return None
    det_idx = np.flatnonzero(is_det)
    mjd_first_det = float(mjd[det_idx[0]])
    dt_det = mjd[det_idx] - mjd_first_det
    det100_pb = pb[det_idx[dt_det <= 100.0]]
    if len(det100_pb) < 8 or int(np.sum(det100_pb == 1)) < 2 or int(np.sum(det100_pb == 2)) < 2:
        return None

    rel_t = mjd - mjd_first_det
    keep = (rel_t >= -15.0) & (rel_t <= horizon_days)
    if not np.any(keep):
        keep_idx = det_idx[:1]
    else:
        keep_idx = np.flatnonzero(keep)

    t_raw = rel_t[keep_idx]
    t = (t_raw - min(0.0, float(t_raw[0]))).astype(np.float32)
    pb_h = pb[keep_idx]
    scale_ujy = 10.0 ** (-1.44)  # FLUXCAL (ZP=27.5) -> microJansky (ZP=23.9)
    sflux_ujy = (flux_cal[keep_idx] * scale_ujy).astype(np.float32)
    ferr_ujy = (flux_err_cal[keep_idx] * scale_ujy).astype(np.float32)
    pos_clip = np.maximum(sflux_ujy, 1e-3)

    arr = np.zeros((len(keep_idx), len(COL)), dtype=np.float32)
    arr[:, COL["dt"]] = t
    arr[:, COL["dt_prev"]] = np.r_[0.0, np.maximum(np.diff(t), 0.0)].astype(np.float32)
    arr[:, COL["band_id"]] = pb_h.astype(np.float32)
    arr[:, COL["logflux"]] = np.log10(pos_clip).astype(np.float32)
    arr[:, COL["logflux_err"]] = (ferr_ujy / (pos_clip * np.log(10.0))).astype(np.float32)
    arr[:, COL["signed_flux_ujy"]] = sflux_ujy
    return recompute_colors(arr, band_pairs=(("g_r", 1, 2), ("r_i", 2, 3)))


def _read_brachiolab_parquet_shards(parquet_files: list[Path], ddf_filter: int | None = None) -> list[dict[str, Any]]:
    """Read BrachioLab/PLAsTiCC Parquet files strictly excluding `redshift` and `hostgal_specz`!"""
    cols = ["object_id", "times_wv", "lightcurve", "label", "hostgal_photoz", "hostgal_photoz_err", "ddf_bool"]
    records: list[dict[str, Any]] = []
    for pf in parquet_files:
        tbl = pq.read_table(pf, columns=cols)
        d = tbl.to_pydict()
        n = len(d["object_id"])
        for i in range(n):
            ddf_v = int(d["ddf_bool"][i])
            if ddf_filter is not None and ddf_v != ddf_filter:
                continue
            tw = np.asarray(d["times_wv"][i], dtype=np.float64)
            lc = np.asarray(d["lightcurve"][i], dtype=np.float64)
            if tw.ndim != 2 or lc.ndim != 2 or len(tw) == 0:
                continue
            # Map central wavelengths [3670.69, 4826.85, 6223.24, 7545.98, 8590.9, 9710.28] -> passband 0..5
            pb = np.argmin(np.abs(tw[:, 1:2] - LSST_WAVELENGTHS[None, :]), axis=1).astype(np.int64)
            records.append({
                "object_id": int(d["object_id"][i]),
                "target_id": int(d["label"][i]),
                "ddf_bool": ddf_v,
                "hostgal_photoz": float(d["hostgal_photoz"][i]),
                "hostgal_photoz_err": float(d["hostgal_photoz_err"][i]),
                "mjd": tw[:, 0],
                "pb": pb,
                "flux": lc[:, 0],
                "flux_err": lc[:, 1],
            })
    return records


def load_plasticc_bundle(
    plasticc_dir: str | Path,
    mode: str = "ddf",
    horizon_days: float = 100.0,
    max_seq_len: int = 96,
) -> TransientDatasetBundle:
    """Load full frozen PLAsTiCC benchmarks (`mode='ddf'` or `mode='wfd_transfer'`) from HF Parquet shards."""
    pdir = Path(plasticc_dir)
    lsst_bands = ("u", "g", "r", "i", "z", "y")
    hf_data_dir = pdir / "data" if (pdir / "data").exists() else pdir

    if mode == "ddf":
        te_shards = sorted(hf_data_dir.glob("test-*.parquet"))
        if not te_shards:
            te_shards = sorted(hf_data_dir.glob("*.parquet"))
        raw_recs = _read_brachiolab_parquet_shards(te_shards, ddf_filter=1)
        for r in raw_recs:
            r["source_survey"] = "ddf"
    elif mode == "wfd_transfer":
        tr_shards = sorted(list(hf_data_dir.glob("train-*.parquet")) + list(hf_data_dir.glob("validation-*.parquet")))
        te_shards = sorted(hf_data_dir.glob("test-*.parquet"))[:8]  # Frozen deterministic WFD evaluation shards 00000..00007
        tr_recs = _read_brachiolab_parquet_shards(tr_shards, ddf_filter=None)
        for r in tr_recs:
            r["source_survey"] = "train_biased"
        te_recs = _read_brachiolab_parquet_shards(te_shards, ddf_filter=0)
        for r in te_recs:
            r["source_survey"] = "wfd_unbiased"
        raw_recs = tr_recs + te_recs
    else:
        raise ValueError(f"Unsupported PLAsTiCC mode: {mode}")

    kept_recs: list[dict[str, Any]] = []
    events_list: list[np.ndarray] = []
    for rec in raw_recs:
        tid = rec["target_id"]
        if tid not in PLASTICC_TARGET_TO_IDX and tid not in PLASTICC_OOD_ID_TO_NAME:
            continue
        arr = _plasticc_arrays_to_events(rec["mjd"], rec["pb"], rec["flux"], rec["flux_err"], horizon_days=horizon_days)
        if arr is None:
            continue
        kept_recs.append(rec)
        events_list.append(arr)

    n_total = len(kept_recs)
    if n_total == 0:
        raise RuntimeError(f"No valid PLAsTiCC objects loaded from {pdir} in mode={mode}")

    obj_ids = np.array([f"PLASTICC_{r['object_id']}" for r in kept_recs], dtype=object)
    y = np.full(n_total, -1, dtype=np.int64)
    y_coarse = np.full(n_total, -1, dtype=np.int64)
    ood_subtypes = np.full(n_total, "", dtype=object)
    ood_roles = np.full(n_total, "", dtype=object)
    is_ood = np.zeros(n_total, dtype=bool)

    for i, r in enumerate(kept_recs):
        tid = r["target_id"]
        if tid in PLASTICC_TARGET_TO_IDX:
            c_idx = PLASTICC_TARGET_TO_IDX[tid]
            y[i] = c_idx
            y_coarse[i] = PLASTICC_CLASS_TO_COARSE[PLASTICC_CLASSES[c_idx]]
        else:
            is_ood[i] = True
            ood_subtypes[i] = PLASTICC_OOD_ID_TO_NAME[tid]
            ood_roles[i] = "true_class99" if tid in PLASTICC_TRUE_CLASS99_OOD else "held_out_rare"

    splits = np.full(n_total, "train", dtype=object)
    folds = np.full(n_total, -1, dtype=np.int64)
    splits[is_ood] = "ood"

    if mode == "ddf":
        in_idx = np.flatnonzero(~is_ood)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for fk, (_, te_k) in enumerate(skf.split(np.zeros(len(in_idx)), y[in_idx])):
            folds[in_idx[te_k]] = fk
        skf20 = StratifiedKFold(n_splits=20, shuffle=True, random_state=42)
        for b_k, (_, b_idx) in enumerate(skf20.split(np.zeros(len(in_idx)), y[in_idx])):
            if b_k in (0, 1, 2):
                splits[in_idx[b_idx]] = "test"
            elif b_k in (3, 4, 5):
                splits[in_idx[b_idx]] = "val"
            else:
                splits[in_idx[b_idx]] = "train"
    else:
        src = np.array([r["source_survey"] for r in kept_recs], dtype=str)
        tr_pool = np.flatnonzero((~is_ood) & (src == "train_biased"))
        te_pool = np.flatnonzero((~is_ood) & (src == "wfd_unbiased"))
        splits[te_pool] = "test"
        skf_val = StratifiedKFold(n_splits=6, shuffle=True, random_state=42)
        _, val_rel = next(skf_val.split(np.zeros(len(tr_pool)), y[tr_pool]))
        splits[tr_pool] = "train"
        splits[tr_pool[val_rel]] = "val"
        skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for fk, (_, fk_rel) in enumerate(skf5.split(np.zeros(len(tr_pool)), y[tr_pool])):
            folds[tr_pool[fk_rel]] = fk

    seq_x = np.zeros((n_total, max_seq_len, 16), dtype=np.float32)
    seq_mask = np.zeros((n_total, max_seq_len), dtype=bool)
    lc_rows: list[np.ndarray] = []
    lc_feat_names: list[str] = []
    lc_summaries: list[dict[str, Any]] = []
    m_peaks = np.full(n_total, np.nan, dtype=np.float64)

    for i, arr_c in enumerate(events_list):
        sx, sm = build_sequence_tensor(arr_c, max_len=max_seq_len, n_bands=6)
        seq_x[i] = sx
        seq_mask[i] = sm
        f_vec, f_names, summ = extract_causal_lc_features_and_summary(arr_c, n_bands=6, band_names=lsst_bands)
        if not lc_feat_names:
            lc_feat_names = f_names
        lc_rows.append(f_vec)
        lc_summaries.append(summ)
        m_peaks[i] = summ["m_peak_ab"]

    z_phot_arr = np.array([r["hostgal_photoz"] for r in kept_recs], dtype=np.float64)
    z_err_arr = np.array([r["hostgal_photoz_err"] for r in kept_recs], dtype=np.float64)
    ddf_arr = np.array([r["ddf_bool"] for r in kept_recs], dtype=np.float32)
    z_phot_clean = np.where(np.isfinite(z_phot_arr) & (z_phot_arr > 1e-4), z_phot_arr, np.nan)
    z_err_clean = np.where(np.isfinite(z_phot_clean), z_err_arr, np.nan)
    m_pseudo_arr = compute_m_pseudo(m_peaks, z_phot_clean)

    ctx_mat = np.column_stack([
        z_phot_clean.astype(np.float32),
        z_err_clean.astype(np.float32),
        m_pseudo_arr.astype(np.float32),
        ddf_arr,
    ])

    raw_prompts: list[str] = []
    prompts: list[str] = []
    for i in range(n_total):
        cdict, vctx = _build_validator_ctx_from_row(ctx_mat[i], PLASTICC_CONTEXT_COLS)
        lc_summaries[i]["validator_context"] = vctx
        raw_prompts.append(
            serialize_transient_for_llm(
                events_list[i], lc_summaries[i], cdict, valid_classes=PLASTICC_CLASSES,
                band_names=lsst_bands, include_causal_summary=False,
            )
        )
        prompts.append(
            serialize_transient_for_llm(
                events_list[i], lc_summaries[i], cdict, valid_classes=PLASTICC_CLASSES,
                band_names=lsst_bands, include_causal_summary=True,
            )
        )

    ctx_blocks_idx = {
        bname: [PLASTICC_CONTEXT_COLS.index(c) for c in cols]
        for bname, cols in PLASTICC_CONTEXT_BLOCKS.items()
    }
    class_to_coarse = [PLASTICC_CLASS_TO_COARSE[c] for c in PLASTICC_CLASSES]
    return TransientDatasetBundle(
        name=f"plasticc_{mode}_h{int(horizon_days)}",
        horizon_days=float(horizon_days),
        classes=PLASTICC_CLASSES,
        coarse_classes=PLASTICC_COARSE_FAMILIES,
        class_to_coarse=class_to_coarse,
        obj_ids=obj_ids,
        splits=splits,
        folds=folds,
        y=y,
        y_coarse=y_coarse,
        ood_subtypes=ood_subtypes,
        ood_roles=ood_roles,
        seq_x=seq_x,
        seq_mask=seq_mask,
        lc_features=np.vstack(lc_rows).astype(np.float32),
        lc_feature_names=lc_feat_names,
        ctx_features=ctx_mat,
        ctx_feature_names=list(PLASTICC_CONTEXT_COLS),
        context_blocks=ctx_blocks_idx,
        lc_summaries=lc_summaries,
        raw_prompts=raw_prompts,
        prompts=prompts,
    )
