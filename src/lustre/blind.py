"""Standalone zero-leakage anonymization and identifier/epoch audit utilities."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Iterable

NAME_PATTERNS: tuple[str, ...] = (
    r"\bZTF\d{2}[a-z]{7}\b",
    r"\b(?:AT|SN)\s?\d{4}[a-zA-Z]{1,4}\b",
)

SAFE_HISTORY_KEYS: frozenset[str] = frozenset(
    {
        "dt",
        "band",
        "mag",
        "magerr",
        "span_days",
        "n_det",
        "bands_present",
        "median_snr",
        "m_peak_ab",
        "g_minus_r",
        "rise_days",
        "fade_rate_mag_day",
    }
)

_CORE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (f"CORE_BLIND_{i}", re.compile(pat)) for i, pat in enumerate(NAME_PATTERNS)
)
_EXTRA_ID_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("TNS_ID", re.compile(r"\bTNS\s?\d{4}[a-zA-Z]{1,5}\b")),
    ("LSST_OBJ_ID", re.compile(r"\bPLASTICC_\d{4,12}\b")),
    ("GAIA_ID", re.compile(r"\bGaia\s+DR[123]\s+\d{8,22}\b", re.IGNORECASE)),
    ("WISE_ID", re.compile(r"\bWISEA?\s*J\d{4,10}[+-]\d{4,10}\b", re.IGNORECASE)),
    ("PS1_ID", re.compile(r"\bPSO\s*J\d{3,10}[+-]\d{3,10}\b", re.IGNORECASE)),
    ("SURVEY_ID", re.compile(r"\b(?:ASASSN|OGLE|ATLAS|MASTER|CRTS|PTF|iPTF)[-\s]?\d{2}[a-zA-Z0-9\-]{2,10}\b")),
    ("J2000_NAME", re.compile(r"\bJ\d{6}(?:\.\d+)?[+-]\d{6}(?:\.\d+)?\b")),
)
_ALL_ID_PATTERNS = _CORE_PATTERNS + _EXTRA_ID_PATTERNS

_MJD_PATTERN = re.compile(r"(?<![\d.])(-?\d+\.\d+|\b\d{5}\b)(?![\d])")

_RADEC_PATTERN = re.compile(
    r"(?:\b(?:RA|Dec|right\s+ascension|declination)\s*[:=]\s*[-+]?\d{1,3}\.\d+"
    r"|\b\d{2}:\d{2}:\d{2}(?:\.\d+)?\s+[+-]\d{2}:\d{2}:\d{2}(?:\.\d+)?)",
    re.IGNORECASE,
)


def anonymous_ids(obj_ids: Iterable[str], seed: int = 0) -> dict[str, str]:
    """Deterministically map real survey object IDs to anonymized `obj_<hex>` tokens."""
    out: dict[str, str] = {}
    for oid in obj_ids:
        digest = hashlib.sha256(f"{seed}:{oid}".encode("utf-8")).hexdigest()[:10]
        out[str(oid)] = f"obj_{digest}"
    return out


def model_metadata_dates() -> dict[str, str]:
    """Return neutral placeholder cutoff dates for offline blinded evaluations."""
    return {}


def register(mapping: dict[str, str]) -> dict[str, str]:
    """Return a shallow copy of an anonymization mapping."""
    return dict(mapping)


def sanitise_history(record: dict[str, Any]) -> dict[str, Any]:
    """Retain only safe causal summary keys from an alert history dictionary."""
    return {k: v for k, v in record.items() if k in SAFE_HISTORY_KEYS}


def leak_scan(
    text: str,
    *,
    real_id: str | None = None,
    ra: float | None = None,
    dec: float | None = None,
    allowed: set[str] | None = None,
) -> list[str]:
    """Scan serialized prompt or rationale text for survey IDs, MJDs, and sky coordinates."""
    allowed_set = allowed or set()
    leaks: list[str] = []
    if real_id and real_id in text:
        leaks.append("REAL_ID:real_id")
    for tag, pat in _ALL_ID_PATTERNS:
        for m in pat.finditer(text):
            hit = m.group(0)
            if hit not in allowed_set:
                leaks.append(f"{tag}:{hit}")
    for m in _MJD_PATTERN.finditer(text):
        val = float(m.group(1))
        if 40000.0 < abs(val) < 70000.0:
            leaks.append(f"MJD:{m.group(1)}")
    for label, v in (("ra", ra), ("dec", dec)):
        if v is not None and re.search(re.escape(f"{v:.3f}"), text):
            leaks.append(f"COORD:{label}:{v:.3f}")
    for m in _RADEC_PATTERN.finditer(text):
        leaks.append(f"COORD:{m.group(0)}")
    return leaks


agent_tool_leak_scan = leak_scan


def blind_text(text: str, placeholder: str = "OBJ-ANON") -> str:
    """Strip survey identifiers, calendar MJDs, and equatorial coordinates from text."""
    out = text
    for _, pat in _ALL_ID_PATTERNS:
        out = pat.sub(placeholder, out)
    out = _RADEC_PATTERN.sub("[COORD_REDACTED]", out)

    def _replace_mjd(match: re.Match[str]) -> str:
        val = float(match.group(1))
        if 40000.0 < abs(val) < 70000.0:
            return "[MJD_REDACTED]"
        return match.group(0)

    out = _MJD_PATTERN.sub(_replace_mjd, out)
    return out


def blind_context_dict(ctx: dict[str, Any]) -> dict[str, Any]:
    """Remove forbidden identity, coordinate, and spectroscopic-redshift keys from metadata."""
    forbidden = {
        "ztf_id", "ztfid", "obj_id", "object_id", "tns_name", "iauid",
        "ra", "dec", "host_ra", "host_dec", "ramean", "decmean",
        "z_spec", "host_z_spec", "spec_z", "redshift_spec", "redshift", "hostgal_specz",
        "mjd_start", "peak_mjd", "first_mjd", "last_mjd", "peakt",
    }
    clean: dict[str, Any] = {}
    for k, v in ctx.items():
        if k.lower() in forbidden or k.startswith("_"):
            continue
        clean[k] = blind_text(v) if isinstance(v, str) else v
    return clean


__all__ = [
    "NAME_PATTERNS",
    "SAFE_HISTORY_KEYS",
    "agent_tool_leak_scan",
    "anonymous_ids",
    "blind_context_dict",
    "blind_text",
    "leak_scan",
    "model_metadata_dates",
    "register",
    "sanitise_history",
]
