"""AlphaJudge Metascore v4 — MIT-clean pruned Fisher negative-tail & static-JSON Monotonic GBDT scorer.

Drop-in compatible with ``alphajudge.meta_score`` while incorporating the pruned v4
orthogonality tracks across three operational regimes:
  1. ``with_cp``    : Full predictor outputs with distogram contact probabilities (AF2 / AF3)
  2. ``without_cp`` : Confidence + 3D structure without distograms (Boltz-2 / ColabFold / stripped AF2)
  3. ``coord_only`` : 3D coordinates (+ optional MSA / Foldseek / VoroIF) with zero predictor confidence

Runtime dependencies: Python standard library + NumPy only (zero scikit-learn, zero GOAP).
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping, Sequence
import gzip
import json
import math
from pathlib import Path
from typing import Any

from .confidence import IPTM_SCOPE_CHAIN_PAIR, SCOPE_INCLUDES_EXCLUDED_TOKENS


def _load_params() -> dict[str, Any]:
    pkg_dir = Path(__file__).resolve().parent
    gz_path = pkg_dir / "meta_score_v4_params.json.gz"
    json_path = pkg_dir / "meta_score_v4_params.json"
    if gz_path.is_file():
        with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    if json_path.is_file():
        return json.loads(json_path.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Missing frozen Meta v4 parameter file: {gz_path}")


_PARAMS = _load_params()

CALIBRATION_ID: str = str(_PARAMS["calibration_id"])
DEFAULT_POSTERIOR_PRIOR: float = 0.01

CALIBRATION_LEVELS: tuple[float, ...] = tuple(float(x) for x in _PARAMS["pos_decile_levels"])
FISHER_FPR_GRID: tuple[float, ...] = tuple(float(x) for x in _PARAMS["fpr_grid"])
FISHER_LEVELS: tuple[float, ...] = tuple(float(x) for x in _PARAMS["fisher_levels"])
FEATURE_DIRECTIONS: dict[str, float] = {
    k: float(v) for k, v in _PARAMS["feature_directions"].items()
}
KEPT_NEW_FEATURES_BY_BACKEND: dict[str, dict[str, list[str]]] = _PARAMS["kept_new_features"]

FEATURE_ALIASES: dict[str, tuple[str, ...]] = {
    "interface_actifptm_pgated": ("interface_actifptm_pgated", "actifptm_pgated"),
    "interface_bayesian_prior_cp": (
        "interface_bayesian_prior_cp",
        "bayesian_prior_cp",
        "bayesian_prior_cp8_only",
    ),
    "interface_naive_bayes_top10_cp": (
        "interface_naive_bayes_top10_cp",
        "naive_bayes_top10_cp",
        "oof_naive_bayes_top10_cp",
    ),
    "interface_consurf_evo_score": (
        "interface_consurf_evo_score",
        "s6_sig44_lowpack_3dcore_1dslim",
    ),
    "interface_henikoff_jsd_score": (
        "interface_henikoff_jsd_score",
        "zerotree_jsd_blosum_oring",
    ),
    "interface_foldseek_remote_cotm": (
        "interface_foldseek_remote_cotm",
        "fs_multimer_remote_cotm",
    ),
    "interface_voroif_top30_pcad": (
        "interface_voroif_top30_pcad",
        "voroif_top30_pcad",
    ),
    "interface_neff_min": ("interface_neff_min", "neff_min_AB"),
}

_ALIAS_TO_CANONICAL: dict[str, str] = {
    alias: canon for canon, aliases in FEATURE_ALIASES.items() for alias in aliases
}

DISTOGRAM_COLS: tuple[str, ...] = (
    "interface_contact_prob_top10_mean",
    "interface_actifptm_pgated",
    "interface_bayesian_prior_cp",
    "interface_naive_bayes_top10_cp",
)

NON_CP_CONF_COLS: tuple[str, ...] = (
    "interface_LIS",
    "interface_ipSAE",
    "interface_pDockQ2",
    "iptm",
    "confidence_score",
    "average_interface_pae",
    "pDockQ/mpDockQ",
)

_REFERENCE_PARAMETERS = {"contact_thresh": 8.0, "pae_filter": 100.0, "ipsae_pae_cutoff": 10.0}

AA20 = "ACDEFGHIKLMNPQRSTVWY"
_PAIR_IDX_21: list[list[int]] = [[210] * 21 for _ in range(21)]
_k = 0
for _i in range(20):
    for _j in range(_i, 20):
        _PAIR_IDX_21[_i][_j] = _k
        _PAIR_IDX_21[_j][_i] = _k
        _k += 1


def normalize_feature_name(feature: str) -> str:
    return _ALIAS_TO_CANONICAL.get(feature, feature)


def _safe_float(value: Any) -> float:
    if value is None or value == "" or isinstance(value, bool):
        return float("nan")
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return parsed if math.isfinite(parsed) else float("nan")


def calibration_parameter_status(row: Mapping[str, Any]) -> str:
    """Flag custom or unknown scoring cutoffs relative to the frozen reference set."""
    values = {key: _safe_float(row.get(key)) for key in _REFERENCE_PARAMETERS}
    if any(
        math.isfinite(value) and value != _REFERENCE_PARAMETERS[key]
        for key, value in values.items()
    ):
        return "custom"
    if any(not math.isfinite(value) for value in values.values()):
        return "unknown"
    return "default"


def infer_backend(row: Mapping[str, Any]) -> str | None:
    """Best-effort backend tag for a scored row ("af2" / "af3", else None -> pooled)."""
    backend = str(row.get("backend") or "").strip().lower()
    if backend:
        if "af2" in backend or "alphafold2" in backend or "multimer" in backend:
            return "af2"
        if "af3" in backend or "alphafold3" in backend:
            return "af3"
        return None
    src = str(row.get("interface_contact_prob_source") or "")
    if src.startswith("af2"):
        return "af2"
    if src.startswith("af3"):
        return "af3"
    model = str(row.get("model_used") or "")
    if model.startswith("seed-"):
        return "af3"
    if "multimer" in model or model.startswith("model_"):
        return "af2"
    return None


def feature_is_comparable(row: Mapping[str, Any], feature: str) -> bool:
    """Exclude global confidences when AF3/AF3x also scored discarded non-polymer tokens."""
    canon = normalize_feature_name(feature)
    if row.get("global_confidence_scope") != SCOPE_INCLUDES_EXCLUDED_TOKENS:
        return True
    if canon in {"confidence_score", "ptm", "iptm_ptm"}:
        return False
    return canon != "iptm" or row.get("iptm_scope") == IPTM_SCOPE_CHAIN_PAIR


def compute_naive_bayes_top10_cp_from_top_pairs(
    top_aa1: Sequence[int],
    top_aa2: Sequence[int],
    top_p_lt8: Sequence[float],
    backend: str | None = None,
) -> float:
    """Score ``interface_naive_bayes_top10_cp`` directly from top-K distogram pairs."""
    b_key = backend if backend in _PARAMS["frozen_models"] else "pooled"
    llr = _PARAMS["frozen_models"][b_key].get("naive_bayes_top10_llr_211")
    if not llr or not top_p_lt8:
        return float("nan")
    post: list[float] = []
    n = min(len(top_aa1), len(top_aa2), len(top_p_lt8))
    for i in range(n):
        p8 = _safe_float(top_p_lt8[i])
        if not math.isfinite(p8):
            return float("nan")
        a1 = int(top_aa1[i])
        a2 = int(top_aa2[i])
        pidx = _PAIR_IDX_21[a1][a2] if (0 <= a1 <= 20 and 0 <= a2 <= 20) else 210
        lr_c = math.exp(float(llr[pidx]))
        p8_c = max(0.0, min(1.0 - 1e-6, p8))
        post.append((lr_c * p8_c) / (lr_c * p8_c + (1.0 - p8_c)))
    if not post:
        return float("nan")
    post.sort(reverse=True)
    top10 = post[:10]
    return sum(top10) / len(top10)


def _extract_raw_feature(row: Mapping[str, Any], canonical_feature: str, b_key: str) -> float:
    aliases = FEATURE_ALIASES.get(canonical_feature, (canonical_feature,))
    for key in aliases:
        if key in row:
            v = _safe_float(row.get(key))
            if math.isfinite(v):
                return v
    if (
        canonical_feature == "interface_naive_bayes_top10_cp"
        and "top_aa1" in row
        and "top_aa2" in row
        and "top_p_lt8" in row
    ):
        return compute_naive_bayes_top10_cp_from_top_pairs(
            row["top_aa1"],
            row["top_aa2"],
            row["top_p_lt8"],
            b_key,
        )
    return float("nan")


def _interpolate_ladder(
    oriented: float, quantiles: Sequence[float], levels: Sequence[float]
) -> float:
    if oriented <= quantiles[0]:
        return float(levels[0])
    if oriented >= quantiles[-1]:
        return float(levels[-1])
    idx = max(0, min(bisect_right(quantiles, oriented) - 1, len(quantiles) - 2))
    q0, q1 = float(quantiles[idx]), float(quantiles[idx + 1])
    p0, p1 = float(levels[idx]), float(levels[idx + 1])
    if q1 <= q0:
        return p0
    return p0 + ((oriented - q0) / (q1 - q0)) * (p1 - p0)


def calibrated_feature_percentile(
    feature: str, value: Any, backend: str | None = None
) -> float | None:
    """Map a raw feature value onto the frozen positive-reference [0, 1] percentile scale."""
    canon = normalize_feature_name(feature)
    if canon not in FEATURE_DIRECTIONS:
        raise KeyError(f"unknown metascore v4 feature: {feature}")
    raw = _safe_float(value)
    if math.isnan(raw):
        return None
    b_key = backend if backend in _PARAMS["frozen_models"] else "pooled"
    deciles = _PARAMS["frozen_models"][b_key]["positive_deciles"].get(canon)
    if deciles is None:
        return None
    oriented = raw * FEATURE_DIRECTIONS[canon]
    return _interpolate_ladder(oriented, deciles, CALIBRATION_LEVELS)


def calibrated_feature_fisher_level(
    feature: str, value: Any, backend: str | None = None
) -> float | None:
    """Map a raw feature value onto the [0, 1] Fisher negative-tail surprise scale."""
    canon = normalize_feature_name(feature)
    if canon not in FEATURE_DIRECTIONS:
        raise KeyError(f"unknown metascore v4 feature: {feature}")
    raw = _safe_float(value)
    if math.isnan(raw):
        return None
    b_key = backend if backend in _PARAMS["frozen_models"] else "pooled"
    knots = _PARAMS["frozen_models"][b_key]["knots"].get(canon)
    if knots is None:
        return None
    oriented = raw * FEATURE_DIRECTIONS[canon]
    return _interpolate_ladder(oriented, knots, FISHER_LEVELS)


def calibrated_fisher_surprise(feature: str, raw_value: Any, backend: str | None = "pooled") -> float:
    """Compatibility helper returning ``NaN`` (float) when ``raw_value`` is missing."""
    canon = normalize_feature_name(feature)
    if canon not in FEATURE_DIRECTIONS:
        return float("nan")
    lvl = calibrated_feature_fisher_level(canon, raw_value, backend)
    return float(lvl) if lvl is not None else float("nan")


def select_regime(row: Mapping[str, Any]) -> str:
    """Select ``with_cp``, ``without_cp``, or ``coord_only`` from row feature availability."""
    b_key = infer_backend(row) or "pooled"
    if any(math.isfinite(_extract_raw_feature(row, col, b_key)) for col in DISTOGRAM_COLS):
        return "with_cp"
    if any(
        feature_is_comparable(row, col) and math.isfinite(_extract_raw_feature(row, col, b_key))
        for col in NON_CP_CONF_COLS
    ):
        return "without_cp"
    return "coord_only"


def meta_score_components(row: Mapping[str, Any]) -> dict[str, float]:
    """
    Active, scope-compatible [0, 1] Fisher negative-tail feature levels for ``row``.

    Automatically resolves the evolutionary conservation slot to Rate4Site
    ``interface_consurf_evo_score`` when available and falls back seamlessly to
    pure-NumPy ``interface_henikoff_jsd_score`` (using its own negative-tail knots)
    when ``rate4site`` was not used.
    """
    backend = infer_backend(row)
    b_key = backend or "pooled"
    regime = select_regime(row)
    reg_spec = _PARAMS["frozen_models"][b_key]["regimes"][regime]
    levels: dict[str, float] = {}

    for feat in reg_spec["features"]:
        if feat == "interface_consurf_evo_score":
            v_r4s = _extract_raw_feature(row, "interface_consurf_evo_score", b_key)
            if math.isfinite(v_r4s):
                lvl = calibrated_feature_fisher_level("interface_consurf_evo_score", v_r4s, backend)
                if lvl is not None:
                    levels["interface_consurf_evo_score"] = lvl
                continue
            v_jsd = _extract_raw_feature(row, "interface_henikoff_jsd_score", b_key)
            if math.isfinite(v_jsd):
                lvl = calibrated_feature_fisher_level("interface_henikoff_jsd_score", v_jsd, backend)
                if lvl is not None:
                    levels["interface_henikoff_jsd_score"] = lvl
            continue

        if not feature_is_comparable(row, feat):
            continue
        val = _extract_raw_feature(row, feat, b_key)
        if math.isfinite(val):
            lvl = calibrated_feature_fisher_level(feat, val, backend)
            if lvl is not None:
                levels[feat] = lvl

    return levels


def meta_score_weights(row: Mapping[str, Any]) -> dict[str, float]:
    """Normalized strictly positive Fisher weights across the row's active components."""
    levels = meta_score_components(row)
    if not levels:
        return {}
    b_key = infer_backend(row) or "pooled"
    regime = select_regime(row)
    raw_weights: dict[str, float] = _PARAMS["frozen_models"][b_key]["regimes"][regime]["weights"]

    active: dict[str, float] = {}
    for feat in levels:
        w_key = "interface_consurf_evo_score" if feat == "interface_henikoff_jsd_score" else feat
        active[feat] = float(raw_weights.get(w_key, 0.0))

    total = sum(active.values())
    if total <= 0.0:
        uniform = 1.0 / len(levels)
        return {f: uniform for f in levels}
    return {f: w / total for f, w in active.items()}


def interface_meta_score(row: Mapping[str, Any]) -> float:
    """Pruned MIT-clean Fisher negative-tail Metascore v4 in [0.0, 1.0]."""
    levels = meta_score_components(row)
    if not levels:
        return float("nan")
    weights = meta_score_weights(row)
    score = sum(weights[f] * levels[f] for f in levels)
    return float(max(0.0, min(1.0, score)))


def _validate_prior(prior: float) -> None:
    if not (
        isinstance(prior, (int, float))
        and not isinstance(prior, bool)
        and math.isfinite(prior)
        and 0.0 < prior < 1.0
    ):
        raise ValueError(f"prior must lie strictly in (0, 1), got {prior!r}")


def interface_meta_posterior(
    row: Mapping[str, Any], prior: float = DEFAULT_POSTERIOR_PRIOR
) -> float:
    """Bayes-calibrated Metascore v4 interaction posterior probability at ``prior`` prevalence."""
    _validate_prior(prior)
    if calibration_parameter_status(row) == "custom":
        return float("nan")
    levels = meta_score_components(row)
    if not levels:
        return float("nan")

    b_key = infer_backend(row) or "pooled"
    regime = select_regime(row)
    reg_spec = _PARAMS["frozen_models"][b_key]["regimes"][regime]
    sig = ";".join(levels)

    by_sig = reg_spec.get("posterior_by_signature", {})
    if sig in by_sig:
        scale, intercept = float(by_sig[sig][0]), float(by_sig[sig][1])
    elif len(levels) >= 3:
        cal = reg_spec["posterior_logit_1to1"]
        scale, intercept = float(cal["scale"]), float(cal["intercept"])
    else:
        return float("nan")

    weights = meta_score_weights(row)
    u_score = sum(weights[f] * levels[f] for f in levels)
    logit = scale * u_score + intercept + math.log(float(prior) / (1.0 - float(prior)))
    return float(1.0 / (1.0 + math.exp(-logit)) if logit >= 0.0 else math.exp(logit) / (1.0 + math.exp(logit)))


def _select_gbdt_spec(row: Mapping[str, Any], b_key: str, regime: str) -> dict[str, Any] | None:
    reg_gbdts = _PARAMS["frozen_models"][b_key].get("gbdt", {}).get(regime, {})
    if not reg_gbdts:
        return None
    has_fs = math.isfinite(_extract_raw_feature(row, "interface_foldseek_remote_cotm", b_key))
    has_vo = math.isfinite(_extract_raw_feature(row, "interface_voroif_top30_pcad", b_key))
    has_r4s = math.isfinite(_extract_raw_feature(row, "interface_consurf_evo_score", b_key))
    has_jsd = math.isfinite(_extract_raw_feature(row, "interface_henikoff_jsd_score", b_key))

    if has_fs or has_vo:
        if has_r4s and "full_ext_r4s" in reg_gbdts:
            return reg_gbdts["full_ext_r4s"]
        if "full_ext" in reg_gbdts:
            return reg_gbdts["full_ext"]
    if has_r4s and "core_r4s" in reg_gbdts:
        return reg_gbdts["core_r4s"]
    if has_jsd and "core_jsd" in reg_gbdts:
        return reg_gbdts["core_jsd"]
    if "core_nomsa" in reg_gbdts:
        return reg_gbdts["core_nomsa"]
    return next(iter(reg_gbdts.values()), None)


def _eval_gbdt_single_row(spec: Mapping[str, Any], x_vec: Sequence[float]) -> float:
    raw = float(spec["baseline"])
    for tr in spec["trees"]:
        f_arr = tr["f"]
        t_arr = tr["t"]
        l_arr = tr["l"]
        r_arr = tr["r"]
        m_arr = tr["m"]
        i_arr = tr["i"]
        v_arr = tr["v"]
        nd = 0
        while not i_arr[nd]:
            xv = x_vec[f_arr[nd]]
            if math.isnan(xv):
                nd = l_arr[nd] if m_arr[nd] else r_arr[nd]
            elif xv <= t_arr[nd]:
                nd = l_arr[nd]
            else:
                nd = r_arr[nd]
        raw += float(v_arr[nd])
    return float(1.0 / (1.0 + math.exp(-raw)) if raw >= 0.0 else math.exp(raw) / (1.0 + math.exp(raw)))


def interface_meta_score_gbdt(row: Mapping[str, Any]) -> float:
    """
    Pure-NumPy / pure-Python static-JSON Monotonic GBDT Metascore v4 in (0.0, 1.0).

    Evaluates the frozen monotonic HistGradientBoostingClassifier tree ensemble
    corresponding to the row's active backend, regime, and optional tool availability
    with zero scikit-learn runtime dependency.
    """
    b_key = infer_backend(row) or "pooled"
    regime = select_regime(row)
    spec = _select_gbdt_spec(row, b_key, regime)
    if spec is None:
        return float("nan")

    x_vec: list[float] = []
    n_finite_monotone = 0
    for fn in spec["features"]:
        if fn == "log1p_interface_neff_min":
            neff = _extract_raw_feature(row, "interface_neff_min", b_key)
            neff_c = max(0.0, neff) if math.isfinite(neff) else 1.0
            x_vec.append(math.log1p(neff_c))
            continue
        if not feature_is_comparable(row, fn):
            x_vec.append(float("nan"))
            continue
        raw = _extract_raw_feature(row, fn, b_key)
        if math.isfinite(raw):
            x_vec.append(raw * FEATURE_DIRECTIONS[fn])
            n_finite_monotone += 1
        elif fn in {"interface_foldseek_remote_cotm", "interface_voroif_top30_pcad"}:
            # Neutral zero-hit / zero-contact baseline when only one external tool was run
            x_vec.append(0.0)
        else:
            x_vec.append(float("nan"))

    if n_finite_monotone == 0:
        return float("nan")
    return _eval_gbdt_single_row(spec, x_vec)


def interface_meta_posterior_gbdt(
    row: Mapping[str, Any], prior: float = DEFAULT_POSTERIOR_PRIOR
) -> float:
    """Bayes-calibrated interaction posterior from ``interface_meta_score_gbdt`` at ``prior``."""
    _validate_prior(prior)
    if calibration_parameter_status(row) == "custom":
        return float("nan")
    b_key = infer_backend(row) or "pooled"
    regime = select_regime(row)
    spec = _select_gbdt_spec(row, b_key, regime)
    if spec is None:
        return float("nan")
    p_raw = interface_meta_score_gbdt(row)
    if not math.isfinite(p_raw):
        return float("nan")
    p_clip = max(1e-6, min(1.0 - 1e-6, p_raw))
    lo = math.log(p_clip / (1.0 - p_clip))
    cal = spec.get("posterior_logit_1to1")
    if not cal:
        return float("nan")
    logit = float(cal["scale"]) * lo + float(cal["intercept"]) + math.log(float(prior) / (1.0 - float(prior)))
    return float(1.0 / (1.0 + math.exp(-logit)) if logit >= 0.0 else math.exp(logit) / (1.0 + math.exp(logit)))
