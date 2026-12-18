from __future__ import annotations

import math

import pytest

from alphajudge.meta_score import (
    BENCHMARK_QUANTILES,
    BIOPHYSICAL_META_FEATURES,
    CONTACT_PROB_FEATURE,
    DEFAULT_POSTERIOR_PRIOR,
    FEATURE_DIRECTIONS,
    FISHER_FPR_GRID,
    FISHER_LEVELS,
    FISHER_NEG_QUANTILES,
    META_SCORE_FEATURES,
    POSTERIOR_LOGIT_BY_FEATURES,
    calibrated_feature_fisher_level,
    calibrated_feature_percentile,
    calibration_parameter_status,
    interface_meta_posterior,
    interface_meta_score,
    meta_score_components,
    meta_score_weights,
)


def _legacy_partial_row() -> dict[str, float]:
    return {
        "interface_LIS": 0.30,
        "interface_ipSAE": 0.45,
        "interface_pDockQ2": 0.06,
        "iptm": 0.55,
        "confidence_score": 0.62,
        "average_interface_pae": 10.0,
        "pDockQ/mpDockQ": 0.40,
        "interface_sc": 0.50,
        "interface_area": 2300.0,
        "interface_solv_en": -32.0,
    }


def _full_11_row() -> dict[str, float]:
    return {
        "interface_LIS": 0.30,
        "interface_ipSAE": 0.45,
        "interface_pDockQ2": 0.15,
        "iptm": 0.55,
        "confidence_score": 0.62,
        "average_interface_pae": 10.0,
        "pDockQ/mpDockQ": 0.40,
        "interface_sc": 0.55,
        "interface_hb": 8.0,
        "interface_solv_en": -12.0,
        "interface_contact_prob_top10_mean": 0.70,
    }


def test_meta_score_is_bounded_for_complete_row() -> None:
    score = interface_meta_score(_full_11_row())
    assert 0.0 <= score <= 1.0


def test_meta_score_ignores_missing_or_nan_inputs() -> None:
    row = {feature: float("nan") for feature in META_SCORE_FEATURES}
    row["interface_LIS"] = 0.30

    assert interface_meta_score(row) == pytest.approx(
        calibrated_feature_fisher_level("interface_LIS", 0.30)
    )
    # Single-feature partial row is not one of the calibrated posterior regimes -> NaN
    assert math.isnan(interface_meta_posterior(row))


def test_meta_score_returns_nan_when_all_inputs_missing() -> None:
    assert math.isnan(interface_meta_score({}))
    assert math.isnan(interface_meta_posterior({}))


def test_inverted_features_score_in_the_expected_direction() -> None:
    for fn in (calibrated_feature_percentile, calibrated_feature_fisher_level):
        low_pae = fn("average_interface_pae", 4.0)
        high_pae = fn("average_interface_pae", 30.0)
        strong_solvation = fn("interface_solv_en", -50.0)
        weak_solvation = fn("interface_solv_en", -5.0)

        assert low_pae is not None and high_pae is not None
        assert strong_solvation is not None and weak_solvation is not None
        assert low_pae > high_pae
        assert strong_solvation > weak_solvation


def test_feature_percentiles_and_fisher_levels_clamp_to_unit_interval() -> None:
    assert calibrated_feature_percentile("interface_LIS", -1.0) == 0.0
    assert calibrated_feature_percentile("interface_LIS", 10.0) == 1.0
    assert calibrated_feature_fisher_level("interface_LIS", -1.0) == 0.0
    assert calibrated_feature_fisher_level("interface_LIS", 10.0) == pytest.approx(1.0)


def test_metascore_components_exclude_missing_and_incompatible_features() -> None:
    row = {**_legacy_partial_row(), "global_confidence_scope": "includes_excluded_tokens",
           "iptm_scope": "global", "interface_hb": float("nan")}
    parts = meta_score_components(row)
    weights = meta_score_weights(row)
    assert set(parts) == set(_legacy_partial_row()) - {"interface_area", "iptm", "confidence_score"}
    assert set(weights) == set(parts)
    assert sum(weights.values()) == pytest.approx(1.0)
    assert interface_meta_score(row) == pytest.approx(sum(weights[f] * parts[f] for f in parts))
    # Partial biophysical subset (missing interface_hb while sc/solv_en present) refuses posterior
    assert math.isnan(interface_meta_posterior(row))


def test_weights_and_posteriors_cover_all_four_regimes_and_global_scopes() -> None:
    base = _full_11_row()
    for backend in ("af2", "af3", None):
        b_key = backend or "pooled"
        seen_calibrations = {}
        for skip_biophys in (False, True):
            for with_cp in (True, False):
                for drop_globals in (set(), {"confidence_score"}, {"iptm"}, {"iptm", "confidence_score"}):
                    row = {
                        f: base[f] for f in META_SCORE_FEATURES
                        if (not skip_biophys or f not in BIOPHYSICAL_META_FEATURES)
                        and (with_cp or f != CONTACT_PROB_FEATURE)
                        and (f not in drop_globals)
                    }
                    if backend is not None:
                        row["backend"] = backend
                    sig = ";".join(meta_score_components(row))
                    assert sig in POSTERIOR_LOGIT_BY_FEATURES[b_key]
                    p = interface_meta_posterior(row)
                    assert 0.0 < p < 1.0
                    seen_calibrations[(skip_biophys, with_cp, tuple(sorted(drop_globals)))] = (
                        POSTERIOR_LOGIT_BY_FEATURES[b_key][sig]
                    )
        # Full vs --skip_biophysical_scores use distinct fitted posterior calibrations
        assert seen_calibrations[(False, True, ())] != seen_calibrations[(True, True, ())]
        assert seen_calibrations[(False, False, ())] != seen_calibrations[(True, False, ())]


def test_strict_monotonicity_across_all_regimes_and_backends() -> None:
    assert len(FISHER_FPR_GRID) == len(FISHER_LEVELS) == 27
    base = _full_11_row()
    for backend in ("af2", "af3", None):
        for skip_biophys in (False, True):
            for with_cp in (True, False):
                active_feats = [
                    f for f in META_SCORE_FEATURES
                    if (not skip_biophys or f not in BIOPHYSICAL_META_FEATURES)
                    and (with_cp or f != CONTACT_PROB_FEATURE)
                ]
                for feat in active_feats:
                    direction = FEATURE_DIRECTIONS[feat]
                    q = FISHER_NEG_QUANTILES[feat]
                    lo = (q[0] - 2.0) * direction
                    hi = (q[-1] + 2.0) * direction
                    grid = [lo + (hi - lo) * k / 19.0 for k in range(20)]
                    grid.sort(reverse=(direction < 0))
                    prev_s, prev_p = -1.0, -1.0
                    for val in grid:
                        r = {f: base[f] for f in active_feats}
                        if backend is not None:
                            r["backend"] = backend
                        r[feat] = val
                        s = interface_meta_score(r)
                        p = interface_meta_posterior(r)
                        assert 0.0 <= s <= 1.0 + 1e-12
                        assert 0.0 < p < 1.0
                        assert s + 1e-13 >= prev_s
                        assert p + 1e-13 >= prev_p
                        prev_s, prev_p = s, p


def test_posterior_respects_prior_prevalence_custom_cutoffs_and_invalid_priors() -> None:
    row = {**_full_11_row(), "backend": "af3"}
    p_default = interface_meta_posterior(row)
    p_01 = interface_meta_posterior(row, prior=DEFAULT_POSTERIOR_PRIOR)
    p_10 = interface_meta_posterior(row, prior=0.10)
    p_50 = interface_meta_posterior(row, prior=0.50)
    assert p_default == pytest.approx(p_01)
    assert 0.0 < p_01 < p_10 < p_50 < 1.0

    # Custom cutoffs suppress posterior calibration
    custom = {**row, "contact_thresh": 12.0, "pae_filter": 100.0, "ipsae_pae_cutoff": 10.0}
    assert math.isnan(interface_meta_posterior(custom))

    for bad in (0.0, 1.0, -0.2, 1.5, float("nan"), True):
        with pytest.raises(ValueError, match="prior"):
            interface_meta_posterior(row, prior=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("parameters,status", [
    ({}, "unknown"),
    ({"contact_thresh": 8., "pae_filter": 100., "ipsae_pae_cutoff": 10.}, "default"),
    ({"contact_thresh": "8", "pae_filter": "100", "ipsae_pae_cutoff": "10"}, "default"),
    ({"contact_thresh": 8., "pae_filter": 100., "ipsae_pae_cutoff": 15.}, "custom"),
    ({"contact_thresh": 8., "pae_filter": 100., "ipsae_pae_cutoff": "nan"}, "unknown"),
])
def test_calibration_parameter_status(parameters, status) -> None:
    assert calibration_parameter_status(parameters) == status


def test_percentile_and_fisher_registries_only_list_supported_features() -> None:
    assert set(FEATURE_DIRECTIONS) == set(BENCHMARK_QUANTILES) == set(FISHER_NEG_QUANTILES)
