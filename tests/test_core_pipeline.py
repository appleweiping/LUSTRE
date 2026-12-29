"""Comprehensive CPU unit tests verifying causal preprocessing, PIPT, HLA, PRV, and DCTC."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from lustre.alignment import HierarchySpec, LUSTREModel
from lustre.blind import blind_text, leak_scan
from lustre.calibration import LatentLogitDisguiseDetector, StandardizedMaxMondrianCalibrator
from lustre.data import (
    COL,
    TransientDatasetBundle,
    _read_brachiolab_parquet_shards,
    apply_survey_block_missingness,
    build_sequence_tensor,
    compute_m_pseudo,
    extract_causal_lc_features_and_summary,
    recompute_colors,
    serialize_transient_for_llm,
)
from lustre.metrics import evaluate_conformal_sets
from lustre.taxonomy import PLASTICC_CLASSES, ZTF_CLASSES, ZTF_CLASS_TO_COARSE
from lustre.tokenization import TrainOnlyFeatureScaler
from lustre.validator import (
    PhysicsResponseValidator,
    build_counterfactual_preference_pair,
    parse_predicted_class,
)


def test_expanded_leak_scan_and_word_boundary_parser() -> None:
    dirty = (
        "Object ZTF22abzhahz (AT2022xyz, Gaia DR3 123456789012345, WISEA J123456+654321, "
        "ASASSN-24ab, J011913+314626) at MJD 59812.43 with 01:19:13.43 +31:46:26.1 and RA: 184.221."
    )
    assert len(leak_scan(dirty)) >= 7
    assert leak_scan(blind_text(dirty)) == []
    # Ensure 'tidal debris' does NOT match 'EB' on PLAsTiCC!
    txt = "Nuclear flare from tidal debris around black hole. Final Class: TDE"
    assert parse_predicted_class(txt, valid_classes=PLASTICC_CLASSES) == "TDE"


def test_causal_recompute_colors_and_prompt_missingness_sync() -> None:
    arr = np.zeros((5, 15), dtype=np.float32)
    arr[:, COL["dt"]] = np.array([0.0, 1.0, 1.8, 9.0, 9.2], dtype=np.float32)
    arr[:, COL["band_id"]] = np.array([0, 0, 1, 0, 1], dtype=np.float32)
    arr[:, COL["logflux"]] = np.array([1.8, 2.0, 1.86, 1.95, 1.80], dtype=np.float32)
    arr[:, COL["logflux_err"]] = 0.04
    arr[1, COL["g_r"]] = -0.35
    arr[1, COL["has_g_r"]] = 1.0

    trunc = recompute_colors(arr[arr[:, 0] <= 1.2])
    assert trunc[1, COL["has_g_r"]] == 0.0

    full_c = recompute_colors(arr)
    seq, mask = build_sequence_tensor(full_c, max_len=3, n_bands=3)
    fvec, fnames, summ = extract_causal_lc_features_and_summary(full_c)
    ctx_d = {"host_sep": 1.2, "z_phot": 0.08, "M_pseudo": -19.1}
    summ["validator_context"] = dict(ctx_d)
    p0 = serialize_transient_for_llm(full_c, summ, ctx_d, include_causal_summary=False)
    p1 = serialize_transient_for_llm(full_c, summ, ctx_d, include_causal_summary=True)
    assert "host_offset_arcsec=1.200" in p0

    # Verify causal context synchronization: dropping context blocks strips plain-text External Context from prompts!
    b_tiny = TransientDatasetBundle(
        name="tiny", horizon_days=100.0, classes=ZTF_CLASSES,
        coarse_classes=("E", "N", "G"), class_to_coarse=[ZTF_CLASS_TO_COARSE[c] for c in ZTF_CLASSES],
        obj_ids=np.array(["OBJ1"]), splits=np.array(["test"]), folds=np.array([0]),
        y=np.array([0]), y_coarse=np.array([0]), ood_subtypes=np.array([""]), ood_roles=np.array([""]),
        seq_x=seq[None, :, :], seq_mask=mask[None, :], lc_features=fvec[None, :], lc_feature_names=fnames,
        ctx_features=np.array([[1.2, 0.08, -19.1]], dtype=np.float32),
        ctx_feature_names=["host_sep", "z_phot", "M_pseudo"],
        context_blocks={"host": [0], "photoz": [1, 2]},
        lc_summaries=[summ], raw_prompts=[p0], prompts=[p1],
    )
    b_occluded = apply_survey_block_missingness(b_tiny, n_dropped_blocks=2, seed=42)
    assert "host_offset_arcsec" not in b_occluded.raw_prompts[0]
    assert "External Context: none (external catalog context unavailable)" in b_occluded.raw_prompts[0]
    assert np.isnan(b_occluded.lc_summaries[0]["validator_context"]["M_pseudo"])


def test_validator_rejects_boilerplate_and_catches_pitfalls_a_and_c() -> None:
    prv = PhysicsResponseValidator()
    arr = np.zeros((10, 15), dtype=np.float32)
    arr[:, COL["dt"]] = np.linspace(0.0, 12.0, 10)
    arr[:, COL["band_id"]] = np.array([0, 1] * 5)
    arr[:, COL["logflux"]] = np.array([1.7, 1.78, 2.3, 2.34, 2.0, 2.02, 1.75, 1.76, 1.50, 1.52], dtype=np.float32)
    arr[:, COL["logflux_err"]] = 0.03
    arr = recompute_colors(arr)
    _, _, summ = extract_causal_lc_features_and_summary(arr)

    assert prv.validate("Consistent with transient evolution. Final Class: SN Ia", summ, {}).passed is False

    ctx_a = {"z_phot": 0.42, "z_phot_err": 0.19, "M_pseudo": -21.8, "host_sep_arcsec": 2.4}
    chosen, rejected, ptype, margin = build_counterfactual_preference_pair("SN Ia", summ, ctx_a, np.random.default_rng(7))
    assert ptype == "mpseudo_photoz_impostor" and margin >= 0.15
    assert prv.validate(chosen, summ, ctx_a).passed is True
    assert prv.validate(rejected, summ, ctx_a).passed is False

    ctx_c = {"gal_b_deg": 4.5, "sgscore1": 0.95}
    bad_cv = (
        "Observations record 10 detections in [g,r] spanning 12.0 days (median SNR=14.5, g-r=-0.12 mag, "
        "rise=2.5d, decline=0.18 mag/d). Committed as thermonuclear supernova.\nFinal Class: SN Ia"
    )
    assert prv.validate(bad_cv, summ, ctx_c).passed is False
    # Regression check: "multi-band" must NOT trigger false-positive "i-band" hallucination when i-band is absent!
    multiband_ia = (
        "Observations record 10 detections in [g,r] spanning 12.0 days (median SNR=14.5, g-r=-0.12 mag, "
        "rise=2.5d, decline=0.18 mag/d), supporting multi-band thermonuclear SN Ia evolution.\nFinal Class: SN Ia"
    )
    rep_mb = prv.validate(multiband_ia, summ, {})
    assert rep_mb.passed is True and not any("MF_HALLUCINATED_BAND" in v for v in rep_mb.violations)
    _ = compute_m_pseudo(19.0, 0.1)


def test_hla_exact_balanced_posterior_and_pipt_eval_batch_invariance() -> None:
    rng = np.random.default_rng(42)
    n, seq_len, seq_dim, lc_dim, ctx_dim = 32, 24, 13, 56, 12
    seq_x = rng.normal(size=(n, seq_len, seq_dim)).astype(np.float32)
    seq_mask = np.ones((n, seq_len), dtype=bool)
    lc_f = rng.normal(size=(n, lc_dim)).astype(np.float32)
    ctx_f = rng.normal(size=(n, ctx_dim)).astype(np.float32)
    ctx_f[rng.random(ctx_f.shape) < 0.35] = np.nan
    # Skewed 100:1-style training counts
    y = np.array([0] * 18 + [1] * 6 + [2] * 2 + [3] * 2 + [4] * 2 + [5] * 2, dtype=np.int64)

    scaler = TrainOnlyFeatureScaler.fit(lc_f, ctx_f)
    lcn, lco = scaler.transform_lc(lc_f)
    ctxn, ctxo, mc = scaler.transform_ctx(ctx_f)

    hier = HierarchySpec.from_training_labels(
        y, [ZTF_CLASS_TO_COARSE[c] for c in ZTF_CLASSES], n_classes=6, n_coarse=3
    )
    model = LUSTREModel(
        seq_in_dim=seq_dim, lc_feat_dim=lc_dim, ctx_dim=ctx_dim,
        hierarchy=hier, class_names=ZTF_CLASSES, backbone_mode="standalone_transformer",
    )

    # Regression check: when coarse & fine weights/biases are zero and log_pi=0 (or equal raw likelihoods),
    # let's verify exact uniform [1/6..1/6] when ell_y_raw == -tau * log_pi_y_g and ell_g == 0!
    with torch.no_grad():
        model.hla_head.coarse_proj.weight.zero_()
        model.hla_head.coarse_proj.bias.zero_()
        model.hla_head.fine_proj.weight.zero_()
        model.hla_head.fine_proj.bias.copy_(-model.hla_head.tau_fine * model.hla_head.log_pi_y_g)
        # No: when likelihood P(x|y) is equal across all y, optimal ell_y_raw = 0 and optimal ell_g = 0!
        #Wait: let's check! If P(x|y) = c for all y, then P_train(G=g|x) = pi_g -> optimal ell_g + log pi_g = log pi_g => ell_g = 0!
        # And P_train(Y=y|G=g, x) = pi_{y|g} -> optimal ell_y_raw + log pi_{y|g} = log pi_{y|g} => ell_y_raw = 0!
        # Then adj_y = log pi_{y|g} -> logsumexp_{y' in Y_g}(log pi_{y'|g}) = log(1) = 0!!
        # So balanced_logits = 0 + 0 - 0 = 0 -> probs_hla == [1/6, 1/6, 1/6, 1/6, 1/6, 1/6]!!
        model.hla_head.fine_proj.bias.zero_()
        zero_out = model.hla_head(torch.zeros((2, 384)))
        assert np.allclose(zero_out["probs"].numpy(), np.full((2, 6), 1.0 / 6.0), atol=1e-6)

    # Regression check: train 1 step to populate EMA cross-cov, then verify B=1 == B=16 at eval()!
    model.train()
    hla_tr, _, cov_loss = model.forward_decision(
        torch.from_numpy(seq_x), torch.from_numpy(seq_mask),
        torch.from_numpy(lcn), torch.from_numpy(lco),
        torch.from_numpy(ctxn), torch.from_numpy(ctxo), torch.from_numpy(mc),
    )
    (model.hla_head.loss(hla_tr, torch.from_numpy(y)) + cov_loss).backward()

    model.eval()
    with torch.no_grad():
        out_b16, _, _ = model.forward_decision(
            torch.from_numpy(seq_x[:16]), torch.from_numpy(seq_mask[:16]),
            torch.from_numpy(lcn[:16]), torch.from_numpy(lco[:16]),
            torch.from_numpy(ctxn[:16]), torch.from_numpy(ctxo[:16]), torch.from_numpy(mc[:16]),
        )
        out_b1, _, _ = model.forward_decision(
            torch.from_numpy(seq_x[:1]), torch.from_numpy(seq_mask[:1]),
            torch.from_numpy(lcn[:1]), torch.from_numpy(lco[:1]),
            torch.from_numpy(ctxn[:1]), torch.from_numpy(ctxo[:1]), torch.from_numpy(mc[:1]),
        )
        assert np.allclose(out_b16["probs"][0].numpy(), out_b1["probs"][0].numpy(), atol=1e-5)

    # Real PLAsTiCC Parquet shard smoke check if present locally
    sample_pq = Path(
        os.environ.get(
            "PLASTICC_SAMPLE_PARQUET",
            Path(__file__).resolve().parents[1] / "data" / "plasticc_val_sample.parquet",
        )
    )
    if sample_pq.exists():
        recs = _read_brachiolab_parquet_shards([sample_pq])
        assert len(recs) > 1000
        assert set(recs[0].keys()) >= {"object_id", "target_id", "mjd", "pb", "flux", "flux_err"}

    cal_y = np.array([0] * 120 + [1] * 50 + [2] * 15 + [3] * 10 + [4] * 15 + [5] * 15, dtype=np.int64)
    cal_strata = rng.integers(0, 3, size=len(cal_y))
    raw_logits = rng.normal(scale=0.8, size=(len(cal_y), 6))
    raw_logits[np.arange(len(cal_y)), cal_y] += 1.6
    cal_probs = np.exp(raw_logits) / np.exp(raw_logits).sum(axis=1, keepdims=True)
    cal = StandardizedMaxMondrianCalibrator(alpha=0.10, mode="max_mondrian").fit(cal_probs, cal_y, cal_strata)
    stats = evaluate_conformal_sets(cal.predict_sets(cal_probs, cal_strata), cal_y, ZTF_CLASSES, strata=cal_strata)
    assert stats["worst_class_coverage"] >= 0.90 and stats["worst_stratum_coverage"] >= 0.90

    det = LatentLogitDisguiseDetector().fit(
        hla_tr["h_norm"].detach().numpy(), y,
        hla_tr["ell_g"].detach().numpy(), hla_tr["probs_coarse"].detach().numpy(), n_classes=6,
    )
    assert det.score(hla_tr["h_norm"].detach().numpy(), hla_tr["ell_g"].detach().numpy(), hla_tr["probs_coarse"].detach().numpy()).shape == (n,)


def test_flare_and_blind_imports_and_empty_causal_prefix() -> None:
    from lustre import (
        anonymous_ids,
        fetched_rows_to_causal_events,
        load_causal_ztf_events,
        serialize_blind_lightcurve,
        summarize_causal_prefix,
    )
    from lustre.blind import NAME_PATTERNS

    assert len(NAME_PATTERNS) >= 2
    anon = anonymous_ids(["ZTF22aaigqsr", "ZTF20aavpnlv"], seed=7)
    assert len(anon) == 2 and all(v.startswith("obj_") for v in anon.values())

    # Empty-prefix bug regression test: detections outside [0, horizon] MUST return an empty prefix (never raw[:1])
    out_of_window = np.zeros((3, 15), dtype=np.float32)
    out_of_window[:, COL["dt"]] = np.array([12.5, 18.0, 24.0], dtype=np.float32)
    out_of_window[:, COL["band_id"]] = np.array([0, 1, 0], dtype=np.float32)
    out_of_window[:, COL["logflux"]] = 2.1
    out_of_window[:, COL["logflux_err"]] = 0.04
    empty_arr, empty_summ = summarize_causal_prefix(out_of_window, horizon_days=5.0)
    assert empty_arr.shape == (0, 15) and empty_summ["n_det"] == 0 and empty_summ["m_peak_ab"] is None

    neg_window = out_of_window.copy()
    neg_window[:, COL["dt"]] = np.array([-4.0, -1.5, 15.0], dtype=np.float32)
    empty_arr2, empty_summ2 = summarize_causal_prefix(neg_window, horizon_days=10.0)
    assert len(empty_arr2) == 0 and empty_summ2["n_det"] == 0
    empty_prompt, _ = serialize_blind_lightcurve(neg_window, horizon_days=10.0)
    assert "n=0): none" in empty_prompt and leak_scan(empty_prompt) == []

    # Verify direct delegation to `flare.fetch.to_events` and `flare.data.load_events` + `recompute_colors`
    rows = [(60000.0, 1, 18.5, 0.05), (60001.1, 2, 18.3, 0.04), (60030.0, 1, 19.2, 0.08)]
    ev_fetched = fetched_rows_to_causal_events(rows, horizon_days=10.0)
    assert ev_fetched.shape == (2, 15) and ev_fetched[0, COL["has_g_r"]] == 1.0

    sample_npz = Path(__file__).resolve().parents[1] / "data" / "sample_ztf_events" / "ZTF22aaigqsr.npz"
    if sample_npz.exists():
        ev_stored = load_causal_ztf_events(sample_npz, horizon_days=20.0)
        assert len(ev_stored) > 0 and np.all(ev_stored[:, 0] <= 20.0)

