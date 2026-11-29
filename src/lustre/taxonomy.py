"""Frozen astronomical transient taxonomies and physical progenitor hierarchies."""

from __future__ import annotations

# Official 6-class ZTF Bright Transient Survey taxonomy (Sasli et al., 2026; FLARE)
ZTF_CLASSES: tuple[str, ...] = (
    "SN Ia",
    "SN CC",
    "SLSN",
    "TDE",
    "AGN",
    "CV",
)

ZTF_CLASS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(ZTF_CLASSES)}
ZTF_IDX_TO_CLASS: dict[int, str] = {i: c for i, c in enumerate(ZTF_CLASSES)}

# Physically grounded 3-family progenitor hierarchy:
#   0: Explosive Stellar Supernovae (SN Ia, SN CC, SLSN)
#   1: Nuclear Accretion & Tidal Transients (TDE, AGN)
#   2: Galactic Accreting Compact Binaries (CV)
ZTF_COARSE_FAMILIES: tuple[str, ...] = (
    "Explosive Supernova",
    "Nuclear Accretion",
    "Galactic Compact Binary",
)

ZTF_CLASS_TO_COARSE: dict[str, int] = {
    "SN Ia": 0,
    "SN CC": 0,
    "SLSN": 0,
    "TDE": 1,
    "AGN": 1,
    "CV": 2,
}

ZTF_COARSE_TO_FINE_INDICES: dict[int, list[int]] = {
    0: [0, 1, 2],
    1: [3, 4],
    2: [5],
}

# Out-of-taxonomy hold-out subtypes in ZTF-BTS (53 objects: 37 novae + 16 novel transients)
ZTF_OOD_SUBTYPES: tuple[str, ...] = (
    "nova",
    "LBV",
    "LRN",
    "ILRT",
    "Ca-rich",
    "FBOT",
)

# Official PLAsTiCC (LSST) 12 distinct training classes (preserving all 4 Galactic classes!)
PLASTICC_ID_TO_NAME: dict[int, str] = {
    90: "SNIa",
    67: "SNIa-91bg",
    52: "SNIax",
    42: "SNII",
    62: "SNIbc",
    95: "SLSN-I",
    15: "TDE",
    88: "AGN",
    65: "M-dwarf",
    16: "EB",
    53: "Mira",
    92: "RRL",
}

PLASTICC_CLASSES: tuple[str, ...] = (
    "SNIa",
    "SNIa-91bg",
    "SNIax",
    "SNII",
    "SNIbc",
    "SLSN-I",
    "TDE",
    "AGN",
    "M-dwarf",
    "EB",
    "Mira",
    "RRL",
)

PLASTICC_TARGET_TO_IDX: dict[int, int] = {
    90: 0,
    67: 1,
    52: 2,
    42: 3,
    62: 4,
    95: 5,
    15: 6,
    88: 7,
    65: 8,
    16: 9,
    53: 10,
    92: 11,
}

# Official PLAsTiCC metric weights (Malz et al., 2019; Hlozek et al., 2023: rare TDE/SLSN/SNIax/91bg weighted 2x)
PLASTICC_CLASS_WEIGHTS: tuple[float, ...] = (
    1.0,  # SNIa
    1.0,  # SNIa-91bg
    1.0,  # SNIax
    1.0,  # SNII
    1.0,  # SNIbc
    2.0,  # SLSN-I (high-priority rare science target)
    2.0,  # TDE (high-priority rare science target)
    1.0,  # AGN
    1.0,  # M-dwarf
    1.0,  # EB
    1.0,  # Mira
    1.0,  # RRL
)

PLASTICC_COARSE_FAMILIES: tuple[str, ...] = (
    "Thermonuclear SN",
    "Core-Collapse / Superluminous SN",
    "Nuclear Accretion / TDE",
    "Galactic Stellar Variable",
)

PLASTICC_CLASS_TO_COARSE: dict[str, int] = {
    "SNIa": 0,
    "SNIa-91bg": 0,
    "SNIax": 0,
    "SNII": 1,
    "SNIbc": 1,
    "SLSN-I": 1,
    "TDE": 2,
    "AGN": 2,
    "M-dwarf": 3,
    "EB": 3,
    "Mira": 3,
    "RRL": 3,
}

# Separated OOD tiers: Held-Out Rare Training Classes (64, 6) vs True Unseen Class-99 (991--995)
PLASTICC_HELD_OUT_RARE_OOD: dict[int, str] = {
    64: "Kilonova",
    6: "uLens-Single",
}

PLASTICC_TRUE_CLASS99_OOD: dict[int, str] = {
    991: "uLens-Binary",
    992: "ILOT",
    993: "CaRT",
    994: "PISN",
    995: "uLens-String",
}

PLASTICC_OOD_ID_TO_NAME: dict[int, str] = {
    **PLASTICC_HELD_OUT_RARE_OOD,
    **PLASTICC_TRUE_CLASS99_OOD,
}

PLASTICC_OOD_CLASSES: tuple[str, ...] = tuple(PLASTICC_OOD_ID_TO_NAME.values())
