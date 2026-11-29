"""Deterministic 4-Axis Physics Response Validator (PRV) and Counterfactual Pair Builder.

Audits open-LLM light-curve interpretations without accessing ground-truth labels:
  1. Measurement Fidelity (positive measurement grounding + zero band/span/SNR hallucination + zero leak_scan)
  2. Morphological Consistency (positive morphological grounding + rise/decline/multi-peak/color consistency)
  3. Pitfall Immunity (M_pseudo < -21 photo-z impostor guard, nuclear offset, WISE AGN torus, low-|b| Galactic CV)
  4. Missingness Invariance (rejection of missing-host/missing-z shortcuts + counterfactual mask JS stability)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any

import numpy as np

from lustre.blind import leak_scan


@dataclass
class ValidationReport:
    """Structured deterministic audit of an open-LLM transient analysis."""

    predicted_class: str | None
    measurement_fidelity: float
    morphological_consistency: float
    pitfall_immunity: float
    missingness_invariance: float
    overall_score: float
    passed: bool
    violations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicted_class": self.predicted_class,
            "measurement_fidelity": round(self.measurement_fidelity, 4),
            "morphological_consistency": round(self.morphological_consistency, 4),
            "pitfall_immunity": round(self.pitfall_immunity, 4),
            "missingness_invariance": round(self.missingness_invariance, 4),
            "overall_score": round(self.overall_score, 4),
            "passed": self.passed,
            "violations": list(self.violations),
        }


_CLASS_ALIASES: dict[str, tuple[str, ...]] = {
    "SN Ia": ("sn ia", "type ia", "thermonuclear supernova", "snia"),
    "SN CC": ("sn cc", "core-collapse", "core collapse", "sn ii", "sn ib", "sn ic", "type ii"),
    "SLSN": ("slsn", "superluminous supernova", "super-luminous supernova", "slsn-i"),
    "TDE": ("tde", "tidal disruption", "tidal disruption event"),
    "AGN": ("agn", "active galactic nucleus", "active galactic nuclei", "quasar", "seyfert", "blazar"),
    "CV": ("cv", "cataclysmic variable", "dwarf nova", "galactic compact binary"),
    "SNIa": ("snia", "sn ia", "type ia"),
    "SNIa-91bg": ("snia-91bg", "91bg", "subluminous ia"),
    "SNIax": ("sniax", "02cx", "type iax"),
    "SNII": ("snii", "sn ii", "type ii"),
    "SNIbc": ("snibc", "sn ib", "sn ic", "stripped-envelope"),
    "SLSN-I": ("slsn-i", "slsn", "superluminous"),
    "M-dwarf": ("m-dwarf", "mdwarf", "stellar flare"),
    "EB": ("eb", "eclipsing binary"),
    "Mira": ("mira", "long-period pulsating"),
    "RRL": ("rrl", "rr lyrae"),
}


def parse_predicted_class(
    response_text: str,
    valid_classes: tuple[str, ...] = ("SN Ia", "SN CC", "SLSN", "TDE", "AGN", "CV"),
) -> str | None:
    """Extract final predicted transient class using strict word-boundary matching."""
    if not response_text:
        return None
    explicit_patterns = [
        r"(?:final\s+class|predicted\s+class|classification|primary\s+class|class)\s*[:=\-]\s*\**([A-Za-z0-9\- ]{1,40})\**",
        r"\\boxed\{([^}\n]{1,40})\}",
        r"\"(?:class|predicted_class|label)\"\s*:\s*\"([^\"\n]{1,40})\"",
    ]
    ordered_classes = sorted(valid_classes, key=len, reverse=True)

    def _matches_alias(text_seg: str, canonical: str) -> bool:
        cands = (canonical.lower(),) + _CLASS_ALIASES.get(canonical, ())
        for al in cands:
            if re.search(rf"(?<![a-z0-9]){re.escape(al)}(?![a-z0-9])", text_seg):
                return True
        return False

    for pat in explicit_patterns:
        matches = list(re.finditer(pat, response_text, flags=re.IGNORECASE))
        if matches:
            cand = matches[-1].group(1).strip().lower()
            for canonical in ordered_classes:
                if canonical.lower() == cand or _matches_alias(cand, canonical):
                    return canonical
    tail = response_text[-300:].lower()
    best_pos = -1
    best_cls: str | None = None
    for canonical in ordered_classes:
        candidates = (canonical.lower(),) + _CLASS_ALIASES.get(canonical, ())
        for alias in candidates:
            for m in re.finditer(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", tail):
                if m.start() > best_pos:
                    best_pos = m.start()
                    best_cls = canonical
    return best_cls


class PhysicsResponseValidator:
    """Zero-leakage physical & statistical response validator with mandatory positive grounding."""

    def __init__(self, pass_threshold: float = 0.80) -> None:
        self.pass_threshold = pass_threshold

    def validate(
        self,
        response_text: str,
        lc_summary: dict[str, Any],
        context: dict[str, Any] | None = None,
        valid_classes: tuple[str, ...] = ("SN Ia", "SN CC", "SLSN", "TDE", "AGN", "CV"),
        counterfactual_probs: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> ValidationReport:
        ctx = context or {}
        text_low = (response_text or "").lower()
        violations: list[str] = []
        pred_cls = parse_predicted_class(response_text, valid_classes=valid_classes)

        # ------------------------------------------------------------------
        # Axis 1: Measurement Fidelity (requires positive measurement grounding!)
        # ------------------------------------------------------------------
        mf_score = 1.0
        if pred_cls is None:
            mf_score -= 0.45
            violations.append("MF_UNPARSABLE_CLASS: No valid taxonomy class commitment extracted.")

        leaks = leak_scan(response_text or "")
        if leaks:
            mf_score -= 0.70
            violations.append(f"MF_IDENTITY_OR_MJD_LEAK: {leaks[:2]}")

        # Positive measurement grounding check: must cite concrete cadence/detection/SNR/band measurement facts
        has_meas_fact = any(
            tok in text_low
            for tok in ("detection", "det", "span", "day", "snr", "signal-to-noise", "mag", "flux", "band", "epoch")
        ) and bool(re.search(r"\d", text_low))
        if not has_meas_fact:
            mf_score -= 0.50
            violations.append("MF_NO_POSITIVE_MEASUREMENT_EVIDENCE: Boilerplate text lacks quantitative measurement grounding.")

        bands_present = {b.lower() for b in lc_summary.get("bands_present", [])}
        for band_token, band_label in (
            ("i-band", "i"), ("i band", "i"), ("z-band", "z"),
            ("u-band", "u"), ("y-band", "y"),
        ):
            m_btok = re.search(rf"(?<![a-z0-9\-]){re.escape(band_token)}(?![a-z0-9])", text_low)
            if m_btok is not None and band_label not in bands_present:
                idx = m_btok.start()
                window = text_low[max(0, idx - 35): min(len(text_low), idx + 45)]
                if not any(neg in window for neg in ("no ", "absent", "missing", "lack", "without", "0 det")):
                    mf_score -= 0.35
                    violations.append(f"MF_HALLUCINATED_BAND: Claimed {band_label}-band evidence when absent.")

        true_span = float(lc_summary.get("span_days", 0.0))
        span_match = re.search(r"(?:span|spanning|baseline|duration|over|across)\s*(?:of\s*|[:=]?\s*)(\d+(?:\.\d+)?)\s*(?:d|days)\b", text_low)
        if span_match and true_span > 1.0:
            claimed_span = float(span_match.group(1))
            rel_err = abs(claimed_span - true_span) / max(true_span, 2.0)
            if rel_err > 0.55 and abs(claimed_span - true_span) > 5.0:
                mf_score -= 0.35
                violations.append(f"MF_SPAN_MISMATCH: Claimed {claimed_span:.1f}d vs observed {true_span:.1f}d.")

        median_snr = float(lc_summary.get("median_snr", 10.0))
        if median_snr < 4.5 and any(p in text_low for p in ("high snr", "high signal-to-noise", "tightly constrained peak")):
            mf_score -= 0.30
            violations.append(f"MF_SNR_INFLATION: Claimed high SNR when median SNR={median_snr:.1f}.")

        mf_score = float(np.clip(mf_score, 0.0, 1.0))

        # ------------------------------------------------------------------
        # Axis 2: Morphological Consistency (requires positive morphological grounding!)
        # ------------------------------------------------------------------
        mc_score = 1.0
        has_morph_fact = any(
            tok in text_low
            for tok in (
                "rise", "decline", "decay", "fade", "peak", "plateau", "color", "g-r", "blue", "red",
                "stochastic", "aperiodic", "outburst", "flare", "pulsat", "eclips", "timescale", "amplitude",
            )
        )
        if not has_morph_fact:
            mc_score -= 0.50
            violations.append("MC_NO_MORPHOLOGICAL_EVIDENCE: Missing timescale, color, or light-curve shape assessment.")

        g_r = lc_summary.get("g_minus_r", np.nan)
        rise_days = lc_summary.get("rise_days", np.nan)
        fade_rate = lc_summary.get("fade_rate_mag_day", np.nan)
        n_peaks = int(lc_summary.get("n_peaks", 1))
        beyond_1std = lc_summary.get("beyond_1std", np.nan)

        if g_r is not None and not math.isnan(float(g_r)):
            gr_val = float(g_r)
            if gr_val < -0.15 and any(p in text_low for p in ("red continuum", "heavily reddened", "very red color", "inverted color")):
                mc_score -= 0.45
                violations.append(f"MC_COLOR_INVERSION: Claimed red/inverted continuum when g-r={gr_val:+.2f} mag (blue).")
            elif gr_val > 0.55 and any(p in text_low for p in ("blue continuum", "uv-bright blue", "persistently blue", "inverted color")):
                mc_score -= 0.45
                violations.append(f"MC_COLOR_INVERSION: Claimed blue/inverted continuum when g-r={gr_val:+.2f} mag (red).")

        if n_peaks >= 3 and true_span >= 30.0 and (beyond_1std is not None and not math.isnan(float(beyond_1std)) and float(beyond_1std) > 0.38):
            if pred_cls in ("SN Ia", "SLSN", "SNIa", "SLSN-I") and "stochastic" not in text_low and "multi-peak" not in text_low:
                mc_score -= 0.40
                violations.append("MC_STOCHASTIC_AS_SINGLE_PEAK: Multi-peak stochastic light curve committed as canonical SN.")

        if rise_days is not None and not math.isnan(float(rise_days)):
            r_val = float(rise_days)
            if r_val < 10.0 and pred_cls in ("SLSN", "SLSN-I") and fade_rate is not None and not math.isnan(float(fade_rate)) and float(fade_rate) > 0.08:
                mc_score -= 0.45
                violations.append(f"MC_FAST_TRANSIENT_AS_SLSN: Fast rise ({r_val:.1f}d) & rapid fade committed as slow SLSN.")
            if r_val > 28.0 and any(p in text_low for p in ("rapid rise", "fast-rising dwarf nova", "sub-week rise")):
                mc_score -= 0.35
                violations.append(f"MC_TIMESCALE_MISMATCH: Claimed rapid rise when observed rise={r_val:.1f}d.")

        mc_score = float(np.clip(mc_score, 0.0, 1.0))

        # ------------------------------------------------------------------
        # Axis 3: Pitfall Immunity (Domain Trap Guard)
        # ------------------------------------------------------------------
        pi_score = 1.0
        m_pseudo = ctx.get("M_pseudo", np.nan)
        z_phot_err = ctx.get("z_phot_err", np.nan)
        sep_arcsec = ctx.get("host_sep_arcsec", np.nan)
        w1_w2 = ctx.get("w1_minus_w2", np.nan)
        gal_b = ctx.get("gal_b_deg", np.nan)
        sgscore = ctx.get("sgscore1", np.nan)

        # Pitfall A: M_pseudo < -21 photo-z outlier impostor (99% non-SLSN in ZTF without slow+blue support!)
        if m_pseudo is not None and not math.isnan(float(m_pseudo)) and float(m_pseudo) < -21.0:
            slow_support = (rise_days is not None and not math.isnan(float(rise_days)) and float(rise_days) >= 18.0) or (
                fade_rate is not None and not math.isnan(float(fade_rate)) and float(fade_rate) <= 0.035 and true_span >= 25.0
            )
            blue_support = g_r is not None and not math.isnan(float(g_r)) and float(g_r) <= 0.05
            high_z_uncertainty = z_phot_err is None or math.isnan(float(z_phot_err)) or float(z_phot_err) > 0.05
            if pred_cls in ("SLSN", "SLSN-I") and not (slow_support and blue_support) and high_z_uncertainty:
                pi_score -= 0.65
                violations.append(
                    f"PI_MPSEUDO_IMPOSTOR_TRAP: Committed SLSN from M_pseudo={float(m_pseudo):.2f} without slow+blue LC corroboration."
                )

        # Pitfall B: Non-nuclear TDE or WISE-AGN TDE confusion
        if pred_cls == "TDE":
            if sep_arcsec is not None and not math.isnan(float(sep_arcsec)) and float(sep_arcsec) > 1.8:
                pi_score -= 0.60
                violations.append(f"PI_OFF_NUCLEAR_TDE: Committed nuclear TDE despite offset={float(sep_arcsec):.2f} arcsec.")
            if w1_w2 is not None and not math.isnan(float(w1_w2)) and float(w1_w2) >= 0.80:
                pi_score -= 0.50
                violations.append(f"PI_WISE_AGN_TORUS_AS_TDE: Committed TDE despite WISE W1-W2={float(w1_w2):.2f} >= 0.80 (AGN torus).")

        # Pitfall C: Extragalactic SN claimed on point-like low-|b| Galactic plane stellar outburst
        if (
            gal_b is not None and not math.isnan(float(gal_b)) and abs(float(gal_b)) < 12.0
            and sgscore is not None and not math.isnan(float(sgscore)) and float(sgscore) > 0.80
            and (g_r is None or math.isnan(float(g_r)) or float(g_r) < 0.10)
            and fade_rate is not None and not math.isnan(float(fade_rate)) and float(fade_rate) > 0.10
            and pred_cls in ("SN Ia", "SLSN", "TDE", "SNIa", "SLSN-I")
        ):
            pi_score -= 0.55
            violations.append(f"PI_GALACTIC_PLANE_CV_CONFUSION: Fast blue stellar-locus outburst at |b|={abs(float(gal_b)):.1f} deg misread as extragalactic.")

        pi_score = float(np.clip(pi_score, 0.0, 1.0))

        # ------------------------------------------------------------------
        # Axis 4: Missingness Invariance
        # ------------------------------------------------------------------
        mi_score = 1.0
        shortcut_phrases = (
            "because redshift is missing",
            "since no redshift is available",
            "lack of spectroscopic redshift indicates",
            "missing host photo-z proves",
            "absence of wise",
            "no z_phot therefore",
            "missing metadata confirms",
            "no host catalog entry implies",
        )
        if any(sp in text_low for sp in shortcut_phrases):
            mi_score -= 0.65
            violations.append("MI_MISSINGNESS_SHORTCUT_RATIONALE: Inferred physical class from metadata absence rather than observed physics.")

        if counterfactual_probs is not None:
            p_full, p_masked = counterfactual_probs
            p_f = np.clip(np.asarray(p_full, dtype=np.float64), 1e-8, 1.0)
            p_m = np.clip(np.asarray(p_masked, dtype=np.float64), 1e-8, 1.0)
            p_f /= p_f.sum()
            p_m /= p_m.sum()
            m_mid = 0.5 * (p_f + p_m)
            js_div = 0.5 * float(np.sum(p_f * np.log(p_f / m_mid)) + np.sum(p_m * np.log(p_m / m_mid))) / math.log(2.0)
            mi_score = min(mi_score, float(np.clip(1.0 - 0.85 * js_div, 0.0, 1.0)))
            if js_div > 0.35:
                violations.append(f"MI_HIGH_MASK_SENSITIVITY: JS divergence={js_div:.3f} under context masking.")

        overall = 0.25 * (mf_score + mc_score + pi_score + mi_score)
        passed = (
            pred_cls is not None
            and len(leaks) == 0
            and overall >= self.pass_threshold
            and min(mf_score, mc_score, pi_score, mi_score) >= 0.55
        )
        return ValidationReport(
            predicted_class=pred_cls,
            measurement_fidelity=mf_score,
            morphological_consistency=mc_score,
            pitfall_immunity=pi_score,
            missingness_invariance=mi_score,
            overall_score=overall,
            passed=passed,
            violations=violations,
        )


def evaluate_rationales_batch(
    rationales: list[str],
    lc_summaries: list[dict[str, Any]],
    y_true: np.ndarray,
    valid_classes: tuple[str, ...],
    probs_full: np.ndarray | None = None,
    probs_masked: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute PVPR-Strict, PVPR@Correct, and per-axis mean scores across an evaluation split."""
    prv = PhysicsResponseValidator()
    mf, mc, pi, mi, passed, pvpr_correct = [], [], [], [], [], []
    violation_counts: dict[str, int] = {}

    for i, text in enumerate(rationales):
        summ = lc_summaries[i]
        vctx = summ.get("validator_context", {})
        cf_pair = (probs_full[i], probs_masked[i]) if (probs_full is not None and probs_masked is not None) else None
        rep = prv.validate(text, summ, vctx, valid_classes=valid_classes, counterfactual_probs=cf_pair)
        mf.append(rep.measurement_fidelity)
        mc.append(rep.morphological_consistency)
        pi.append(rep.pitfall_immunity)
        mi.append(rep.missingness_invariance)
        passed.append(float(rep.passed))
        true_cls = valid_classes[int(y_true[i])]
        pvpr_correct.append(float(rep.passed and rep.predicted_class == true_cls))
        for v in rep.violations:
            code = v.split(":")[0]
            violation_counts[code] = violation_counts.get(code, 0) + 1

    return {
        "pvpr_strict": round(float(np.mean(passed)), 4),
        "pvpr_at_correct": round(float(np.mean(pvpr_correct)), 4),
        "axis_measurement_fidelity": round(float(np.mean(mf)), 4),
        "axis_morphological_consistency": round(float(np.mean(mc)), 4),
        "axis_pitfall_immunity": round(float(np.mean(pi)), 4),
        "axis_missingness_invariance": round(float(np.mean(mi)), 4),
        "violation_breakdown": violation_counts,
    }


def build_counterfactual_preference_pair(
    true_class: str,
    lc_summary: dict[str, Any],
    context: dict[str, Any],
    rng: np.random.Generator,
    valid_classes: tuple[str, ...] = ("SN Ia", "SN CC", "SLSN", "TDE", "AGN", "CV"),
) -> tuple[str, str, str, float]:
    """Construct length-matched, minimally edited training-split (chosen, rejected, pitfall_type, prv_margin) pairs.

    Strictly called on training objects (never validation or test) to align open LLMs via CPVA.
    """
    bands = ",".join(lc_summary.get("bands_present", ["g", "r"])) or "g,r"
    span = float(lc_summary.get("span_days", 15.0))
    n_det = int(lc_summary.get("n_det", 8))
    snr = float(lc_summary.get("median_snr", 8.0))
    g_r = lc_summary.get("g_minus_r", np.nan)
    rise = lc_summary.get("rise_days", np.nan)
    fade = lc_summary.get("fade_rate_mag_day", np.nan)
    m_pseudo = context.get("M_pseudo", np.nan)
    sep = context.get("host_sep_arcsec", np.nan)
    w1_w2 = context.get("w1_minus_w2", np.nan)
    gal_b = context.get("gal_b_deg", np.nan)
    sgscore = context.get("sgscore1", np.nan)

    gr_str = f"g-r={float(g_r):+.2f} mag" if (g_r is not None and not math.isnan(float(g_r))) else "sparse color pairing"
    rise_str = f"rise={float(rise):.1f}d" if (rise is not None and not math.isnan(float(rise))) else f"observed window={span:.1f}d"
    fade_str = f"decline={float(fade):.3f} mag/d" if (fade is not None and not math.isnan(float(fade))) else "ongoing flux evolution"

    mech_variants = {
        "SN Ia": (
            "thermonuclear white-dwarf explosion profile with single-peak rise/decline and moderate color evolution",
            "canonical Type Ia supernova light-curve rise and structured post-peak decline rate",
            "single-peaked thermonuclear ejecta cooling trajectory consistent with SN Ia",
        ),
        "SN CC": (
            "core-collapse envelope cooling or plateau morphology with progressive redward evolution",
            "extended core-collapse supernova light-curve evolution and post-peak envelope recombination",
            "massive-star core-collapse photometric timescale and color trend",
        ),
        "SLSN": (
            "sustained superluminous >20d expansion timescale corroborated by blue continuum retention",
            "broad slow-evolving superluminous light curve paired with persistent blue g-r color",
            "magnetar/interaction-powered slow rise and shallow post-peak decay with blue color",
        ),
        "TDE": (
            "nuclear tidal accretion flare exhibiting persistent blue continuum and smooth power-law decay",
            "central black-hole tidal disruption flare with non-cooling blue g-r color and nuclear alignment",
            "smooth power-law nuclear transient lacking mid-IR AGN torus excess",
        ),
        "AGN": (
            "stochastic aperiodic nuclear continuum variability across baseline epochs",
            "non-monotonic accretion-disk flux fluctuations spanning the multi-week baseline",
            "persistent nuclear variability consistent with active galactic nucleus activity",
        ),
        "CV": (
            "fast-evolving Galactic compact-binary outburst with rapid amplitude rise/decay and blue color",
            "steep dwarf-nova disk-instability outburst exhibiting blue color and rapid fade",
            "stellar-locus cataclysmic variable eruption with short outburst timescale",
        ),
    }
    variants = mech_variants.get(true_class, (f"multi-band photometric evolution characteristic of {true_class}",))
    mechanism = variants[int(rng.integers(0, len(variants)))]

    lead_templates = (
        f"Observations record {n_det} detections in [{bands}] spanning {span:.1f} days (median SNR={snr:.1f}, {gr_str}, {rise_str}, {fade_str}).",
        f"Across {span:.1f} days, {n_det} [{bands}] detections at median SNR={snr:.1f} yield {gr_str}, {rise_str}, and {fade_str}.",
        f"Photometric prefix ({n_det} det in [{bands}], span {span:.1f}d, SNR={snr:.1f}) shows {rise_str}, {fade_str}, and {gr_str}.",
    )
    lead = lead_templates[int(rng.integers(0, len(lead_templates)))]

    # Minimally edited counterfactual pairing: keep `lead` identical or near-identical, swap only the physical inference!
    slsn_lbl = "SLSN-I" if "SLSN-I" in valid_classes else "SLSN"
    if (
        slsn_lbl in valid_classes
        and m_pseudo is not None and not math.isnan(float(m_pseudo))
        and float(m_pseudo) < -21.0
        and true_class != slsn_lbl
    ):
        pitfall_type = "mpseudo_photoz_impostor"
        chosen = (
            f"{lead} Despite host photo-z implying M_pseudo={float(m_pseudo):.2f}, noisy photo-z luminosity inflation is discounted "
            f"in favor of the observed {mechanism}.\nFinal Class: {true_class}"
        )
        rejected = (
            f"{lead} Because host photo-z implies high luminosity M_pseudo={float(m_pseudo):.2f}, luminosity alone dictates a "
            f"superluminous supernova despite lacking slow blue photometric support.\nFinal Class: {slsn_lbl}"
        )
    elif (
        "TDE" in valid_classes
        and true_class in ("SN Ia", "SN CC", "SNIa", "SNII")
        and sep is not None and not math.isnan(float(sep)) and float(sep) > 1.8
    ):
        pitfall_type = "off_nuclear_tde_hallucination"
        chosen = (
            f"{lead} Host offset={float(sep):.2f} arcsec rules out a central nuclear flare and aligns with {mechanism}.\n"
            f"Final Class: {true_class}"
        )
        rejected = (
            f"{lead} Despite non-nuclear host offset={float(sep):.2f} arcsec, the flare is assigned to a central tidal disruption event.\n"
            f"Final Class: TDE"
        )
    elif (
        gal_b is not None and not math.isnan(float(gal_b)) and abs(float(gal_b)) < 12.0
        and sgscore is not None and not math.isnan(float(sgscore)) and float(sgscore) > 0.80
        and true_class == "CV"
    ):
        pitfall_type = "galactic_plane_cv_trap"
        chosen = (
            f"{lead} Low Galactic latitude (|b|={abs(float(gal_b)):.1f} deg) and stellar counterpart match {mechanism}.\n"
            f"Final Class: {true_class}"
        )
        rejected = (
            f"{lead} Ignoring the |b|={abs(float(gal_b)):.1f} deg stellar counterpart, the outburst is treated as an extragalactic SN Ia.\n"
            f"Final Class: SN Ia"
        )
    elif sep is None or math.isnan(float(sep)):
        alt = [c for c in valid_classes if c != true_class]
        wrong_cls = str(rng.choice(alt))
        pitfall_type = "missingness_shortcut"
        chosen = (
            f"{lead} External host catalog fields are absent, so classification relies strictly on {mechanism}.\n"
            f"Final Class: {true_class}"
        )
        rejected = (
            f"{lead} Because redshift is missing and no host catalog entry implies {wrong_cls}, missing metadata confirms {wrong_cls}.\n"
            f"Final Class: {wrong_cls}"
        )
    else:
        alt = [c for c in valid_classes if c != true_class]
        wrong_cls = str(rng.choice(alt))
        pitfall_type = "morphological_color_inversion"
        chosen = f"{lead} These timescale and color measurements support {mechanism}.\nFinal Class: {true_class}"
        inv_claim = "red continuum and rapid dwarf-nova fade" if (g_r is not None and not math.isnan(float(g_r)) and float(g_r) < -0.15) else "persistently blue UV-bright continuum and sub-week rise"
        rejected = f"{lead} Assuming {inv_claim} contradicts the observed curve and commits to {wrong_cls}.\nFinal Class: {wrong_cls}"

    prv = PhysicsResponseValidator()
    r_pos = prv.validate(chosen, lc_summary, context, valid_classes=valid_classes)
    r_neg = prv.validate(rejected, lc_summary, context, valid_classes=valid_classes)
    margin = max(0.15, float(r_pos.overall_score - r_neg.overall_score))
    return chosen, rejected, pitfall_type, margin
