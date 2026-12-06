"""Standalone open-model light-curve serialization and validator-in-the-loop evaluation.

Imports causal truncation and 1.5 d paired-color recomputation directly from `flare`
(`flare.fetch.to_events`, `flare.data.load_events`, `flare.data.recompute_colors`)
and identifier/epoch leak scanning from `applecider_agents.core.blind` via `lustre.blind`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence
import urllib.request

import numpy as np
from flare.data import (
    HORIZON_DAYS,
    load_events as flare_load_events,
    recompute_colors as flare_recompute_colors,
)
from flare.fetch import to_events as flare_to_events

from lustre.blind import blind_context_dict, leak_scan
from lustre.taxonomy import ZTF_CLASSES
from lustre.validator import PhysicsResponseValidator, ValidationReport

LOG_CONST = 1.0 / math.log(10.0)
BAND_NAMES = {0: "g", 1: "r", 2: "i"}


def load_causal_ztf_events(filepath: str | Path, horizon_days: float = HORIZON_DAYS) -> np.ndarray:
    """Load stored ZTF event file via `flare.data.load_events` and recompute prefix colors via `flare.data.recompute_colors`."""
    arr = flare_load_events(str(filepath), horizon_days=horizon_days)
    arr = arr[arr[:, 0] >= 0.0]
    if len(arr) == 0:
        return np.empty((0, arr.shape[1]), dtype=np.float32)
    return np.asarray(flare_recompute_colors(arr), dtype=np.float32)


def fetched_rows_to_causal_events(
    rows: Sequence[tuple[float, int, float, float]],
    horizon_days: float = HORIZON_DAYS,
) -> np.ndarray:
    """Convert fetched `(mjd, fid, mag, magerr)` photometry via `flare.fetch.to_events` (1.5 d color pairing)."""
    arr = flare_to_events(list(rows), horizon_days=horizon_days)
    if arr is None or len(arr) == 0:
        return np.empty((0, 15), dtype=np.float32)
    return arr


def summarize_causal_prefix(
    events: np.ndarray | str | Path | Sequence[tuple[float, int, float, float]],
    horizon_days: float = HORIZON_DAYS,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Truncate photometry strictly to `[0, horizon_days]`, recompute colors via FLARE, and summarize.

    When no detection falls inside `[0, horizon_days]`, returns an empty `(0, C)` array
    rather than keeping an out-of-window row.
    """
    if isinstance(events, (str, Path)):
        arr = load_causal_ztf_events(events, horizon_days=horizon_days)
    elif isinstance(events, np.ndarray):
        raw = np.asarray(events, dtype=np.float64)
        if raw.ndim != 2 or len(raw) == 0:
            ncols = raw.shape[1] if raw.ndim == 2 else 15
            arr = np.empty((0, ncols), dtype=np.float64)
        else:
            trunc = raw[(raw[:, 0] >= 0.0) & (raw[:, 0] <= horizon_days)]
            if len(trunc) == 0:
                arr = np.empty((0, raw.shape[1]), dtype=np.float64)
            elif trunc.shape[1] >= 14:
                arr = flare_recompute_colors(trunc[:, :15]) if trunc.shape[1] > 15 else flare_recompute_colors(trunc)
            else:
                arr = trunc.copy()
    else:
        arr = fetched_rows_to_causal_events(events, horizon_days=horizon_days)

    if len(arr) == 0:
        return arr, dict(
            span_days=0.0,
            n_det=0,
            bands_present=[],
            median_snr=0.0,
            m_peak_ab=None,
            g_minus_r=None,
            rise_days=None,
            fade_rate_mag_day=None,
        )

    dt = arr[:, 0].astype(np.float64)
    band = arr[:, 2].astype(int)
    lf = arr[:, 3].astype(np.float64)
    lfe = np.clip(arr[:, 4].astype(np.float64), 1e-4, None)
    snr = LOG_CONST / lfe
    bands_present = [BAND_NAMES[b] for b in (0, 1, 2) if np.any(band == b)]
    m_peak = float(23.9 - 2.5 * np.max(lf))

    rise_d, fade_r = None, None
    for b in (0, 1):
        mb = band == b
        if int(np.sum(mb)) >= 3:
            tb, magb = dt[mb], 23.9 - 2.5 * lf[mb]
            ipk = int(np.argmin(magb))
            if ipk > 0 and (tb[ipk] - tb[0]) > 0.1 and rise_d is None:
                rise_d = round(float(tb[ipk] - tb[0]), 2)
            if ipk < len(tb) - 1 and (tb[-1] - tb[ipk]) > 0.2 and fade_r is None:
                fade_r = round(float((magb[-1] - magb[ipk]) / max(tb[-1] - tb[ipk], 0.25)), 4)

    g_r = None
    if arr.shape[1] >= 13 and np.any(arr[:, 12] > 0.5):
        m_gr = arr[:, 12] > 0.5
        w = 1.0 / np.clip(arr[m_gr, 9], 1e-3, None) ** 2
        g_r = round(float(np.average(arr[m_gr, 8], weights=w)), 3)

    summary = dict(
        span_days=round(float(dt[-1] - dt[0]) if len(dt) > 1 else 0.0, 2),
        n_det=int(len(dt)),
        bands_present=bands_present,
        median_snr=round(float(np.median(snr)), 2),
        m_peak_ab=round(m_peak, 2),
        g_minus_r=g_r,
        rise_days=rise_d,
        fade_rate_mag_day=fade_r,
    )
    return arr, summary


def serialize_blind_lightcurve(
    events: np.ndarray | str | Path | Sequence[tuple[float, int, float, float]],
    context: dict[str, Any] | None = None,
    horizon_days: float = HORIZON_DAYS,
    include_causal_summary: bool = False,
    max_points: int = 24,
) -> tuple[str, dict[str, Any]]:
    """Build a leak-free (`leak_scan == []`) light-curve prompt for open-weight LLM evaluation."""
    arr, summary = summarize_causal_prefix(events, horizon_days=horizon_days)
    if len(arr) > max_points:
        ipk = int(np.argmax(arr[:, 3]))
        idx = np.unique(np.round(np.linspace(0, len(arr) - 1, max_points)).astype(int))
        if ipk not in idx:
            idx[np.argmin(np.abs(idx - ipk))] = ipk
            idx = np.sort(idx)
        sub = arr[idx]
    else:
        sub = arr

    pts = [
        f"(+{float(r[0]):.1f}d,{BAND_NAMES.get(int(r[2]), '?')},{23.9 - 2.5 * float(r[3]):.2f}+/-{2.5 * float(r[4]):.2f})"
        for r in sub
    ]
    clean_ctx = blind_context_dict(context or {})
    ctx_items = [
        f"{k}={float(v):.3f}"
        for k, v in clean_ctx.items()
        if isinstance(v, (int, float, np.floating)) and math.isfinite(float(v))
    ]
    lines = [
        f"Photometry ([0, {horizon_days:.0f}d], n={summary['n_det']}): " + (" ".join(pts) if pts else "none"),
        "External Context: " + (", ".join(ctx_items) if ctx_items else "none"),
    ]
    if include_causal_summary and summary["n_det"] > 0:
        lines.append(
            f"Causal Summary: span={summary['span_days']}d, bands={summary['bands_present']}, "
            f"median_SNR={summary['median_snr']}, m_peak={summary['m_peak_ab']}, g_r={summary['g_minus_r']}"
        )
    lines.append(f"Allowed Classes: {', '.join(ZTF_CLASSES)}. Provide grounded physical reasoning and end with 'Final Class: <CLASS>'.")
    prompt = "\n".join(lines)
    leaks = leak_scan(prompt)
    if leaks:
        raise ValueError(f"Leak detected in serialized light-curve prompt: {leaks}")
    return prompt, summary


def ask_and_validate_open_model(
    events: np.ndarray | str | Path | Sequence[tuple[float, int, float, float]],
    context: dict[str, Any] | None = None,
    *,
    horizon_days: float = HORIZON_DAYS,
    base_url: str = "http://localhost:8000/v1",
    model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    api_key: str = "EMPTY",
    max_tokens: int = 256,
) -> dict[str, Any]:
    """Query an OpenAI-compatible open-weight model endpoint on a light curve and validate via `PRV`."""
    prompt, summary = serialize_blind_lightcurve(events, context=context, horizon_days=horizon_days, include_causal_summary=True)
    prv = PhysicsResponseValidator(valid_classes=ZTF_CLASSES)

    def _chat(messages: list[dict[str, str]]) -> str:
        payload = json.dumps({"model": model, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens}).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return str(body["choices"][0]["message"]["content"])

    msgs = [{"role": "user", "content": prompt}]
    reply = _chat(msgs)
    val: ValidationReport = prv.validate(reply, summary, blind_context_dict(context or {}))
    if not val.passed and val.violations:
        msgs.append({"role": "assistant", "content": reply})
        msgs.append({
            "role": "user",
            "content": f"Physics validation flagged: {', '.join(val.violations)}. Revise strictly using only the observed prefix measurements.",
        })
        reply = _chat(msgs)
        val = prv.validate(reply, summary, blind_context_dict(context or {}))
    return {"prompt": prompt, "summary": summary, "response": reply, "predicted_class": val.predicted_class, "validation": val}
