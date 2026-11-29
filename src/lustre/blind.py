"""Zero-leakage anonymization and audit utilities compatible with applecider-agents."""

from __future__ import annotations

import re
from typing import Any

_ID_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ZTF_ID", re.compile(r"\bZTF\d{2}[a-zA-Z]{5,9}\b")),
    ("AT_SN_ID", re.compile(r"\b(?:AT|SN)\s?\d{4}[a-zA-Z]{1,5}\b")),
    ("TNS_ID", re.compile(r"\bTNS\s?\d{4}[a-zA-Z]{1,5}\b")),
    ("LSST_OBJ_ID", re.compile(r"\bPLASTICC_\d{4,12}\b")),
    ("GAIA_ID", re.compile(r"\bGaia\s+DR[123]\s+\d{8,22}\b", re.IGNORECASE)),
    ("WISE_ID", re.compile(r"\bWISEA?\s*J\d{4,10}[+-]\d{4,10}\b", re.IGNORECASE)),
    ("PS1_ID", re.compile(r"\bPSO\s*J\d{3,10}[+-]\d{3,10}\b", re.IGNORECASE)),
    ("SURVEY_ID", re.compile(r"\b(?:ASASSN|OGLE|ATLAS|MASTER|CRTS|PTF|iPTF)[-\s]?\d{2}[a-zA-Z0-9\-]{2,10}\b")),
    ("J2000_NAME", re.compile(r"\bJ\d{6}(?:\.\d+)?[+-]\d{6}(?:\.\d+)?\b")),
)

# Calendar Modified Julian Dates (1968--2058 span roughly MJD 40000--70000)
_MJD_PATTERN = re.compile(r"(?<![\d.])([456]\d{4}(?:\.\d+)?)(?![\d])")

# Explicit equatorial coordinate markers & sexagesimal pairs
_RADEC_PATTERN = re.compile(
    r"(?:\b(?:RA|Dec|right\s+ascension|declination)\s*[:=]\s*[-+]?\d{1,3}\.\d+"
    r"|\b\d{2}:\d{2}:\d{2}(?:\.\d+)?\s+[+-]\d{2}:\d{2}:\d{2}(?:\.\d+)?)",
    re.IGNORECASE,
)


def leak_scan(text: str) -> list[str]:
    """Scan serialized prompt or generated rationale for Memorization/ID/MJD/Coord leaks."""
    leaks: list[str] = []
    for tag, pat in _ID_PATTERNS:
        for m in pat.finditer(text):
            leaks.append(f"{tag}:{m.group(0)}")
    for m in _MJD_PATTERN.finditer(text):
        val = float(m.group(1))
        if 40000.0 < abs(val) < 70000.0:
            leaks.append(f"MJD:{m.group(1)}")
    for m in _RADEC_PATTERN.finditer(text):
        leaks.append(f"COORD:{m.group(0)}")
    return leaks


def blind_text(text: str, placeholder: str = "OBJ-ANON") -> str:
    """Strip survey identifiers, calendar MJDs, and equatorial coordinates from text."""
    out = text
    for _, pat in _ID_PATTERNS:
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
        if k.lower() in forbidden:
            continue
        clean[k] = blind_text(v) if isinstance(v, str) else v
    return clean
