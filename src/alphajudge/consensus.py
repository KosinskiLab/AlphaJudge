"""Zero-parameter multi-model, multi-seed, and cross-version consensus, calibration & triage.

Implements empirically verified, parameter-free multi-prediction primitives:
1. Within-run multi-model aggregation (`aggregate_within_run_scores`, `summarize_within_run_scores`),
   zero-parameter mixed-regime `Hybrid H1` consensus (`hybrid_within_run_meta_v4`), and
   Bayesian Model Averaging (`within_run_bma_posterior`): pads non-contacting loaded models
   with `0.0` (or `zero_score_posterior`) while ignoring `NaN` from models that failed to load,
   without clipping arbitrary unbounded scores unless `clip_unit=True`.
2. Cross-version consensus (`cross_version_consensus` defaulting to `method="mean"`,
   `pose_damped_consensus` with graceful `NaN` fallback, and variance-preserving `1/sqrt(K)`
   log-odds posterior pooling `consensus_log_odds_posterior`).
3. Fault-tolerant, sequence-aligned 3D C-beta (`< 8.0 A`; C-alpha for Gly) contact-map Jaccard
   similarity (`extract_cb_contact_map`, `extract_cb_contact_pairs`, `contact_map_jaccard`,
   `structure_contact_jaccard`, `needleman_wunsch_align`), handling explicit interface chain IDs
   (e.g. `"9_A"`), N/C-terminal crops/tags, Met1 clipping, modified residues, swapped `B+A`
   heterodimers, and homo-dimer (`A+A`) chain-swap symmetry (`max(J_direct, J_swapped)`).
4. Two-stage adaptive screening (`needs_second_stage_verification`, `select_adaptive_followup`,
   `select_top_fraction_followup`, `adaptive_cascade_score` with `high_certainty_cutoff=None`
   default so top hits are never skipped) plus `canonicalize_job_id` and
   `pair_consensus_summaries` (`build_consensus_rows`) for cross-run `--consensus-with`.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
import gzip
import io
import lzma
import math
from pathlib import Path
import re
from typing import Any

from Bio.PDB import Chain, MMCIFParser, Model, PDBParser, Structure
import numpy as np
from scipy.spatial.distance import cdist

from .biophysics.conservation import AA3_TO_1, MSE_MAP


# Common modified amino-acid / PTM 3-letter codes mapped to parent 1-letter residues
# so AF3x/PDB modified residues (e.g. SEP/TPO/PTR/MSE) align cleanly with unmodified chains.
_MODIFIED_AA3_TO_1: dict[str, str] = {
    **{k: AA3_TO_1[v] for k, v in MSE_MAP.items() if v in AA3_TO_1},
    "SEP": "S",
    "SVA": "S",
    "TPO": "T",
    "PTR": "Y",
    "TYS": "Y",
    "CSO": "C",
    "CSD": "C",
    "CME": "C",
    "CSS": "C",
    "OCS": "C",
    "SCY": "C",
    "CAF": "C",
    "CAS": "C",
    "HYP": "P",
    "MLY": "K",
    "M3L": "K",
    "ALY": "K",
    "MLZ": "K",
    "KCX": "K",
    "LLP": "K",
    "PCA": "E",
    "CGU": "E",
    "FME": "M",
    "MHO": "M",
    "SME": "M",
    "HIP": "H",
    "HID": "H",
    "HIE": "H",
    "HSD": "H",
    "HSE": "H",
    "HSP": "H",
    "NEP": "H",
    "IAS": "D",
    "PHD": "D",
}

_KNOWN_JOB_SUFFIXES: tuple[str, ...] = (
    ".mmcif.gz",
    ".mmcif.xz",
    ".cif.gz",
    ".cif.xz",
    ".pdb.gz",
    ".pdb.xz",
    ".json.gz",
    ".json.xz",
    ".csv.gz",
    ".tsv.gz",
    ".mmcif",
    ".cif",
    ".pdb",
    ".json",
    ".csv",
    ".tsv",
)

_SEED_REP_SUFFIX_RE = re.compile(
    r"(?i)(?:[_-]seed[-_]?\d+|[_-]rep[-_]?\d+|[_-]run[-_]?\d+|[_-]sample[-_]?\d+)+$"
)
_MULTI_SEP_RE = re.compile(r"(?i)(?:_and_|\s+and\s+|__)")
_LEGACY_TWO_UNIPROT_RE = re.compile(
    r"^([A-Za-z][0-9][A-Za-z0-9]{3}[0-9](?:[A-Za-z0-9]{4})?(?:_\d+[-_]\d+)?)"
    r"_([A-Za-z][0-9][A-Za-z0-9]{3}[0-9](?:[A-Za-z0-9]{4})?(?:_\d+[-_]\d+)?)$"
)
_RESIDUE_RANGE_UNDERSCORE_RE = re.compile(r"_(\d+)_(\d+)$")

_SCORE_COLUMN_CANDIDATES: tuple[str, ...] = (
    "interface_meta_score_v4_run_mean",
    "run_hybrid_meta_score_v4",
    "run_mean_meta_score_v4",
    "within_run_meta_score_v4",
    "interface_meta_score_v4",
    "interface_meta_score",
    "consensus_meta_score_v4",
    "consensus_score",
    "score",
    "iptm",
)
_MODEL_SCORE_COLUMN_CANDIDATES: tuple[str, ...] = (
    "interface_meta_score_v4",
    "interface_meta_score",
    "score",
    "iptm",
)
_POSTERIOR_COLUMN_CANDIDATES: tuple[str, ...] = (
    "interface_meta_posterior_v4_run",
    "run_bma_posterior_v4",
    "run_mean_meta_posterior_v4",
    "within_run_meta_posterior_v4",
    "interface_meta_posterior_v4",
    "interface_meta_posterior",
    "consensus_meta_posterior_v4",
    "consensus_posterior",
    "posterior",
)
_MODEL_POSTERIOR_COLUMN_CANDIDATES: tuple[str, ...] = (
    "interface_meta_posterior_v4",
    "interface_meta_posterior",
    "posterior",
)


@dataclass(frozen=True)
class WithinRunSummary:
    mean_score: float
    median_score: float
    max_score: float
    min_score: float
    std_score: float
    n_present: int
    n_expected: int
    interface_fraction: float


@dataclass(frozen=True)
class MultiRunConsensus:
    pose_damped_score: float
    mean_score: float
    min_score: float
    max_score: float
    score_spread: float
    mean_contact_jaccard: float
    n_runs: int


def _safe_float(value: Any) -> float:
    if value is None or isinstance(value, bool):
        return float("nan")
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return float("nan")
        value = s
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def _safe_positive_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        value = s
    try:
        iv = int(float(value))
    except (TypeError, ValueError):
        return None
    return iv if iv > 0 else None


def _logit_clipped(prob: float, eps: float = 1e-12) -> float:
    p = min(1.0 - eps, max(eps, float(prob)))
    return math.log(p / (1.0 - p))


def _sigmoid(logit_val: float) -> float:
    if logit_val >= 0.0:
        return 1.0 / (1.0 + math.exp(-logit_val))
    ez = math.exp(logit_val)
    return ez / (1.0 + ez)


def _validate_prior(prior: float) -> float:
    if (
        isinstance(prior, bool)
        or not isinstance(prior, (int, float, np.floating, np.integer))
        or not math.isfinite(float(prior))
        or not (0.0 < float(prior) < 1.0)
    ):
        raise ValueError(f"prior must lie strictly in (0, 1), got {prior!r}")
    return float(prior)


# ---------------------------------------------------------------------------
# 1. Within-run multi-model aggregation, Hybrid H1, and BMA posterior
# ---------------------------------------------------------------------------


def summarize_within_run_scores(
    scores: Sequence[float | None],
    total_models: int | None = None,
    *,
    clip_unit: bool = False,
    expected_models: int | None = None,
) -> WithinRunSummary:
    """Summarize interface scores across `total_models` loaded models within one run.

    - `NaN` / `None` entries (from models that failed to load) are ignored.
    - When `total_models` (or alias `expected_models`) specifies `M` loaded models,
      the `M - len(valid_scores)` non-contacting loaded models are padded with `0.0`.
    - Scores are NOT clipped to `[0, 1]` unless `clip_unit=True`.
    """
    eff_total = total_models if total_models is not None else expected_models
    if eff_total is not None:
        if isinstance(eff_total, bool) or int(eff_total) < 0:
            raise ValueError(f"total_models must be a non-negative integer, got {eff_total!r}")
        eff_total = int(eff_total)

    valid = [_safe_float(s) for s in scores]
    finite = [v for v in valid if math.isfinite(v)]
    if clip_unit and finite:
        finite = [min(1.0, max(0.0, v)) for v in finite]

    n_pres = len(finite)
    n_exp = max(n_pres, eff_total) if eff_total is not None else n_pres
    if n_exp == 0:
        nan = float("nan")
        return WithinRunSummary(nan, nan, nan, nan, nan, 0, 0, 0.0)

    padded = np.zeros(n_exp, dtype=np.float64)
    if n_pres:
        padded[:n_pres] = np.asarray(finite, dtype=np.float64)
    return WithinRunSummary(
        mean_score=float(np.mean(padded)),
        median_score=float(np.median(padded)),
        max_score=float(np.max(padded)),
        min_score=float(np.min(padded)),
        std_score=float(np.std(padded)),
        n_present=n_pres,
        n_expected=n_exp,
        interface_fraction=float(n_pres / n_exp),
    )


def aggregate_within_run_scores(
    scores: Sequence[float | None],
    total_models: int | None = None,
    method: str = "mean",
    *,
    clip_unit: bool = False,
    expected_models: int | None = None,
) -> float | WithinRunSummary:
    """Aggregate interface scores across `total_models` loaded models within one folding run.

    `NaN` / `None` entries are ignored (for models that failed to load); `total_models`
    specifies `M` loaded models so non-contacting loaded models (`M - len(valid_scores)`)
    are padded with `0.0`. Arbitrary unbounded scores are never clipped to `[0, 1]`
    unless `clip_unit=True`.

    Supported `method` values: `"mean"` (default), `"median"`, `"max"`, `"min"`,
    `"std"`, `"interface_fraction"` (or `"fraction"`), and `"summary"` (returns
    `WithinRunSummary`).
    """
    summary = summarize_within_run_scores(
        scores,
        total_models=total_models,
        clip_unit=clip_unit,
        expected_models=expected_models,
    )
    norm_method = (method or "mean").strip().lower()
    if norm_method == "mean":
        return summary.mean_score
    if norm_method == "median":
        return summary.median_score
    if norm_method == "max":
        return summary.max_score
    if norm_method == "min":
        return summary.min_score
    if norm_method == "std":
        return summary.std_score
    if norm_method in {"interface_fraction", "fraction"}:
        return summary.interface_fraction
    if norm_method == "summary":
        return summary
    raise ValueError(
        f"Unsupported within-run aggregation method {method!r}; "
        "expected 'mean', 'median', 'max', 'min', 'std', 'interface_fraction', or 'summary'."
    )


def hybrid_within_run_meta_v4(
    best_score: float,
    all_model_common_scores: Sequence[float],
    best_common_score: float,
    total_models: int,
) -> float:
    """Zero-parameter Hybrid H1 within-run multi-model Meta v4 consensus.

    Computes:
        `clip(best_score + mean_padded(all_model_common_scores, total_models) - best_common_score, 0.0, 1.0)`

    When all `M` loaded models share the exact same regime as `best`
    (`best_score == best_common_score`), this algebraically equals
    `mean_padded(all_model_common_scores, total_models)`. When `best` uses a richer
    regime (`with_cp` distogram or `+Foldseek`/`+VoroIF`) while models `1..M-1` are
    scored on the common PAE/Core regime, it applies the exact `M`-model consensus
    shift without mixing incompatible feature scales.
    """
    if total_models is None or isinstance(total_models, bool) or int(total_models) <= 0:
        return float("nan")
    b_score = _safe_float(best_score)
    b_common = _safe_float(best_common_score)
    if not (math.isfinite(b_score) and math.isfinite(b_common)):
        return float("nan")
    mean_common = float(
        aggregate_within_run_scores(
            all_model_common_scores,
            total_models=int(total_models),
            method="mean",
            clip_unit=False,
        )
    )
    if not math.isfinite(mean_common):
        return float("nan")
    return float(min(1.0, max(0.0, b_score + mean_common - b_common)))


def within_run_bma_posterior(
    per_model_posteriors: Sequence[float],
    total_models: int,
    zero_score_posterior: float = 0.0,
    *,
    best_posterior: float | None = None,
    best_common_posterior: float | None = None,
) -> float:
    """Bayesian Model Averaging (BMA) posterior across `total_models` loaded models.

    Computes:
        `(sum(valid_posteriors) + (total_models - len(valid_posteriors)) * zero_score_posterior) / total_models`

    Optional mixed-regime adjustment:
    - When both `best_posterior` (richer regime on `best`, e.g. `with_cp` or `+Foldseek`/`+VoroIF`)
      and `best_common_posterior` (`best` evaluated on the common regime shared by
      `per_model_posteriors`) are provided, each contacting model's common-regime log-odds
      is shifted by `logit(best_posterior) - logit(best_common_posterior)` before BMA
      averaging, reducing identically to pure BMA when `best_posterior == best_common_posterior`.
    - When `best_posterior` is provided alone (`best_common_posterior is None`), `best_posterior`
      is combined directly with `per_model_posteriors` (models `1..M-1`) and padded to `total_models`.
    """
    if total_models is None or isinstance(total_models, bool):
        raise ValueError(f"total_models must be a positive integer, got {total_models!r}")
    m_req = int(total_models)
    if m_req < 0:
        raise ValueError(f"total_models must be >= 0, got {total_models!r}")

    z_post = _safe_float(zero_score_posterior)
    if not math.isfinite(z_post):
        return float("nan")
    z_post = min(1.0, max(0.0, z_post))

    valid = [
        min(1.0, max(0.0, v))
        for v in (_safe_float(p) for p in per_model_posteriors)
        if math.isfinite(v)
    ]

    if best_posterior is not None and best_common_posterior is not None:
        bp = _safe_float(best_posterior)
        bcp = _safe_float(best_common_posterior)
        if not (math.isfinite(bp) and math.isfinite(bcp)):
            return float("nan")
        bp = min(1.0, max(0.0, bp))
        bcp = min(1.0, max(0.0, bcp))
        if valid and not math.isclose(bp, bcp, rel_tol=0.0, abs_tol=1e-15):
            delta_logit = _logit_clipped(bp) - _logit_clipped(bcp)
            valid = [_sigmoid(_logit_clipped(p) + delta_logit) for p in valid]
    elif best_posterior is not None:
        bp = _safe_float(best_posterior)
        if not math.isfinite(bp):
            return float("nan")
        valid = [min(1.0, max(0.0, bp)), *valid]

    m_eff = max(len(valid), m_req)
    if m_eff == 0:
        return float("nan")

    n_pad = m_eff - len(valid)
    bma = (sum(valid) + n_pad * z_post) / float(m_eff)
    return float(min(1.0, max(0.0, bma)))


def hybrid_within_run_bma_posterior(
    best_posterior: float,
    all_model_common_posteriors: Sequence[float],
    best_common_posterior: float,
    total_models: int,
    zero_score_posterior: float = 0.0,
) -> float:
    """Convenience wrapper for mixed-regime log-odds-adjusted within-run BMA posterior."""
    return within_run_bma_posterior(
        all_model_common_posteriors,
        total_models=total_models,
        zero_score_posterior=zero_score_posterior,
        best_posterior=best_posterior,
        best_common_posterior=best_common_posterior,
    )


# ---------------------------------------------------------------------------
# 2. Cross-version consensus & variance-preserving sqrt(K) log-odds posterior
# ---------------------------------------------------------------------------


def _scalar_pose_damped_consensus(
    score_a: float,
    score_b: float,
    jaccard_3d: float | None = float("nan"),
) -> float:
    sa = _safe_float(score_a)
    sb = _safe_float(score_b)
    if not (math.isfinite(sa) and math.isfinite(sb)):
        return float("nan")
    mean_s = 0.5 * (sa + sb)
    jv = _safe_float(jaccard_3d)
    if not math.isfinite(jv):
        return float(mean_s)
    j_clamped = min(1.0, max(0.0, jv))
    return float(mean_s * math.sqrt(0.5 * (1.0 + j_clamped)))


def pose_damped_consensus(
    scores_or_a: Sequence[float] | float,
    contact_maps_or_b: Sequence[tuple[str, str, frozenset[tuple[int, int]]]] | float | None = None,
    jaccard_3d: float | None = float("nan"),
) -> MultiRunConsensus | float:
    """Parameter-free continuous pose-damped consensus: `mean(S) * sqrt((1 + Jaccard) / 2)`.

    Supports both calling conventions without hard `[0, 1]` clipping on input scores:
    - Pairwise scalar call: `pose_damped_consensus(score_a, score_b, jaccard_3d=...) -> float`
      (falls back cleanly to `0.5 * (score_a + score_b)` when `jaccard_3d` is `NaN`/`None`).
    - Multi-run summary call: `pose_damped_consensus(scores, contact_maps=None) -> MultiRunConsensus`
      (falls back cleanly to `mean_score` when `contact_maps` is `None`, `< 2` runs, or `NaN` Jaccard).
    """
    if isinstance(scores_or_a, (int, float, np.floating, np.integer)) or scores_or_a is None:
        if isinstance(scores_or_a, bool):
            return float("nan")
        return _scalar_pose_damped_consensus(
            float("nan") if scores_or_a is None else float(scores_or_a),
            float("nan") if contact_maps_or_b is None else _safe_float(contact_maps_or_b),
            jaccard_3d,
        )

    vals = [_safe_float(s) for s in scores_or_a]
    finite_vals = [v for v in vals if math.isfinite(v)]
    if not finite_vals:
        nan = float("nan")
        return MultiRunConsensus(nan, nan, nan, nan, nan, nan, 0)

    arr = np.asarray(finite_vals, dtype=np.float64)
    mean_s = float(np.mean(arr))
    min_s = float(np.min(arr))
    max_s = float(np.max(arr))
    spread = float(max_s - min_s)

    contact_maps = (
        contact_maps_or_b
        if isinstance(contact_maps_or_b, Sequence) and not isinstance(contact_maps_or_b, (str, bytes))
        else None
    )

    explicit_j = _safe_float(jaccard_3d)
    if math.isfinite(explicit_j):
        mean_j = explicit_j
    elif contact_maps is None or len(contact_maps) < 2:
        return MultiRunConsensus(mean_s, mean_s, min_s, max_s, spread, float("nan"), len(finite_vals))
    else:
        j_vals: list[float] = []
        n_m = len(contact_maps)
        for i in range(n_m):
            for j in range(i + 1, n_m):
                jv = contact_map_jaccard(contact_maps[i], contact_maps[j])
                if math.isfinite(jv):
                    j_vals.append(jv)
        if not j_vals:
            return MultiRunConsensus(mean_s, mean_s, min_s, max_s, spread, float("nan"), len(finite_vals))
        mean_j = float(np.mean(j_vals))

    j_clamped = min(1.0, max(0.0, mean_j))
    damped = float(mean_s * math.sqrt(0.5 * (1.0 + j_clamped)))
    return MultiRunConsensus(
        pose_damped_score=damped,
        mean_score=mean_s,
        min_score=min_s,
        max_score=max_s,
        score_spread=spread,
        mean_contact_jaccard=mean_j,
        n_runs=len(finite_vals),
    )


def cross_version_consensus(
    score_a: float,
    score_b: float,
    jaccard_3d: float = float("nan"),
    *,
    method: str = "mean",
) -> float:
    """Combine scores across independent predictor architectures (e.g. AF2 + AF3).

    - `method="mean"` (default): `0.5 * (score_a + score_b)` (`plain_mean`).
    - `method="pose_damped"`: `pose_damped_consensus(score_a, score_b, jaccard_3d)`,
      falling back to `0.5 * (score_a + score_b)` when `jaccard_3d` is `NaN`.
    """
    norm_method = (method or "mean").strip().lower()
    if norm_method in {"mean", "plain_mean"}:
        sa = _safe_float(score_a)
        sb = _safe_float(score_b)
        if not (math.isfinite(sa) and math.isfinite(sb)):
            return float("nan")
        return float(0.5 * (sa + sb))
    if norm_method in {"pose_damped", "pose_damped_consensus"}:
        return _scalar_pose_damped_consensus(score_a, score_b, jaccard_3d)
    raise ValueError(
        f"Unsupported cross_version_consensus method {method!r}; expected 'mean' or 'pose_damped'."
    )


def consensus_log_odds_posterior(
    posteriors: Sequence[float],
    *,
    prior: float = 0.01,
) -> float:
    """Parameter-free variance-preserving `1 / sqrt(K)` log-odds posterior pooling.

    For `K` independent architecture posteriors (`K = 2` for `AF2 + AF3`):
        `LLR_v = logit(clip(P_v, 1e-12, 1 - 1e-12)) - logit(prior)`
        `P_cons = sigmoid(logit(prior) + sum(LLR_v) / sqrt(K))`
    """
    pr = _validate_prior(prior)
    valid = [v for v in (_safe_float(p) for p in posteriors) if math.isfinite(v)]
    if not valid:
        return float("nan")
    logit_prior = math.log(pr / (1.0 - pr))
    llr_sum = sum(_logit_clipped(p, eps=1e-12) - logit_prior for p in valid)
    combined_logit = logit_prior + llr_sum / math.sqrt(float(len(valid)))
    return float(_sigmoid(combined_logit))


# ---------------------------------------------------------------------------
# 3. Sequence-aligned, symmetry-aware 3D C-beta contact Jaccard
# ---------------------------------------------------------------------------


def parse_interface_chains(
    interface: str | Sequence[str] | None,
) -> tuple[str, str] | None:
    """Parse an interface chain specification like `("9", "A")` or `"9_A"` -> `("9", "A")`."""
    if interface is None:
        return None
    if isinstance(interface, str):
        s = interface.strip()
        if not s:
            return None
        parts = s.split("_")
        if len(parts) == 2 and parts[0].strip() and parts[1].strip():
            return parts[0].strip(), parts[1].strip()
        return None
    if isinstance(interface, Sequence):
        items = [str(x).strip() for x in interface if x is not None and str(x).strip()]
        if len(items) == 2:
            return items[0], items[1]
    return None


@lru_cache(maxsize=512)
def _align_columns(seq1: str, seq2: str) -> tuple[tuple[int, ...], tuple[int, ...], float]:
    """Affine-gap Needleman-Wunsch (Gotoh) global aligner with gentle terminal overhang costs.

    Returns `(col_indices_seq1, col_indices_seq2, global_identity)` where `col_indices_seq1[i] ==
    col_indices_seq2[j]` iff residue `i` of `seq1` aligns to residue `j` of `seq2`, and
    `global_identity = matches / alignment_length`.
    """
    n = len(seq1)
    m = len(seq2)
    if n == 0 or m == 0:
        return (), (), 0.0
    if seq1 == seq2:
        rng = tuple(range(n))
        return rng, rng, 1.0

    # Provably optimal O(L) fast path when one sequence is an exact contiguous crop of the other
    if n <= m:
        pos = seq2.find(seq1)
        if pos >= 0:
            return tuple(range(pos, pos + n)), tuple(range(m)), float(n / m)
    else:
        pos = seq1.find(seq2)
        if pos >= 0:
            return tuple(range(n)), tuple(range(pos, pos + m)), float(m / n)

    # Gotoh 3-state affine DP (2x scaled integers):
    # match = +4, mismatch = -2, internal gap = -6 - 2*k, terminal overhang = -1*k.
    # Lower terminal overhang cost prevents N-terminal His-tags ("MGSSH...") from splitting Met1.
    neg_inf = -10**9
    tb = bytearray((n + 1) * (m + 1))
    stride = m + 1

    m_prev = [neg_inf] * stride
    ix_prev = [neg_inf] * stride
    iy_prev = [neg_inf] * stride
    m_prev[0] = 0
    for j in range(1, stride):
        iy_prev[j] = -j
        tb[j] = 2 << 4

    for i in range(1, n + 1):
        c1 = seq1[i - 1]
        row_off = i * stride
        m_curr = [neg_inf] * stride
        ix_curr = [neg_inf] * stride
        iy_curr = [neg_inf] * stride
        ix_curr[0] = -i
        tb[row_off] = 1 << 2

        is_last_row = i == n
        open_y = 0 if is_last_row else -6
        ext_y = -1 if is_last_row else -2

        for j in range(1, stride):
            is_last_col = j == m
            open_x = 0 if is_last_col else -6
            ext_x = -1 if is_last_col else -2

            # 1. Ix[i, j]: advance seq1[i-1] against gap in seq2
            xm = m_prev[j] + open_x + ext_x
            xx = ix_prev[j] + ext_x
            xy = iy_prev[j] + open_x + ext_x
            if xx >= xm and xx >= xy:
                ix_val = xx
                ptr_ix = 1
            elif xm >= xy:
                ix_val = xm
                ptr_ix = 0
            else:
                ix_val = xy
                ptr_ix = 2
            ix_curr[j] = ix_val

            # 2. Iy[i, j]: advance seq2[j-1] against gap in seq1
            ym = m_curr[j - 1] + open_y + ext_y
            yx = ix_curr[j - 1] + open_y + ext_y
            yy = iy_curr[j - 1] + ext_y
            if yy >= ym and yy >= yx:
                iy_val = yy
                ptr_iy = 2
            elif ym >= yx:
                iy_val = ym
                ptr_iy = 0
            else:
                iy_val = yx
                ptr_iy = 1
            iy_curr[j] = iy_val

            # 3. M[i, j]: align seq1[i-1] with seq2[j-1]
            pm = m_prev[j - 1]
            px = ix_prev[j - 1]
            py = iy_prev[j - 1]
            if pm >= px and pm >= py:
                prev_best = pm
                ptr_m = 0
            elif px >= py:
                prev_best = px
                ptr_m = 1
            else:
                prev_best = py
                ptr_m = 2
            m_curr[j] = prev_best + (4 if c1 == seq2[j - 1] else -2)

            tb[row_off + j] = ptr_m | (ptr_ix << 2) | (ptr_iy << 4)

        m_prev = m_curr
        ix_prev = ix_curr
        iy_prev = iy_curr

    end_m, end_x, end_y = m_prev[m], ix_prev[m], iy_prev[m]
    if end_m >= end_x and end_m >= end_y:
        state = 0
    elif end_x >= end_y:
        state = 1
    else:
        state = 2

    steps: list[tuple[int | None, int | None]] = []
    matches = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i == 0:
            j -= 1
            steps.append((None, j))
            continue
        if j == 0:
            i -= 1
            steps.append((i, None))
            continue
        cell = tb[i * stride + j]
        if state == 0:
            next_state = cell & 3
            i -= 1
            j -= 1
            if seq1[i] == seq2[j]:
                matches += 1
            steps.append((i, j))
            state = next_state
        elif state == 1:
            next_state = (cell >> 2) & 3
            i -= 1
            steps.append((i, None))
            state = next_state
        else:
            next_state = (cell >> 4) & 3
            j -= 1
            steps.append((None, j))
            state = next_state

    steps.reverse()
    aln_len = len(steps)
    col1 = [0] * n
    col2 = [0] * m
    for col_idx, (idx1, idx2) in enumerate(steps):
        if idx1 is not None:
            col1[idx1] = col_idx
        if idx2 is not None:
            col2[idx2] = col_idx
    identity = float(matches / aln_len) if aln_len > 0 else 0.0
    return tuple(col1), tuple(col2), identity


def needleman_wunsch_align(seq1: str, seq2: str) -> tuple[dict[int, int], float]:
    """Global sequence alignment returning `({idx_seq1: idx_seq2}, sequence_identity)`."""
    s1 = (seq1 or "").strip().upper()
    s2 = (seq2 or "").strip().upper()
    col1, col2, identity = _align_columns(s1, s2)
    if not col1 or not col2:
        return {}, 0.0
    col_to_j = {c: j for j, c in enumerate(col2)}
    mapping = {i: col_to_j[c] for i, c in enumerate(col1) if c in col_to_j}
    return mapping, identity


def _extract_residue_seq_and_cb_coords(residues: Iterable) -> tuple[str, np.ndarray | None]:
    pts: list[np.ndarray] = []
    chars: list[str] = []
    for res in residues:
        hetflag = res.id[0].strip()
        rname = res.get_resname().strip().upper()
        if rname in _MODIFIED_AA3_TO_1:
            aa1 = _MODIFIED_AA3_TO_1[rname]
        elif hetflag == "" and rname in AA3_TO_1:
            aa1 = AA3_TO_1[rname]
        else:
            continue

        ca_xyz = None
        cb_xyz = None
        for atom in res:
            if getattr(atom, "altloc", " ") not in (" ", "", "A"):
                continue
            aname = atom.id.strip().upper()
            if aname == "CA":
                ca_xyz = np.asarray(atom.coord, dtype=np.float32)
            elif aname == "CB":
                cb_xyz = np.asarray(atom.coord, dtype=np.float32)
        pt = cb_xyz if (cb_xyz is not None and aa1 != "G") else (ca_xyz if ca_xyz is not None else cb_xyz)
        if pt is not None:
            pts.append(pt)
            chars.append(aa1)
    if not pts:
        return "", None
    return "".join(chars), np.vstack(pts)


def extract_cb_contact_map(
    chain1_residues: Sequence,
    chain2_residues: Sequence,
    *,
    cutoff_angstrom: float = 8.0,
) -> tuple[str, str, frozenset[tuple[int, int]]]:
    """Return `(seq1, seq2, frozenset_of_0based_contact_pairs)` at `CB < cutoff` (`CA` for Gly)."""
    seq1, coords1 = _extract_residue_seq_and_cb_coords(chain1_residues)
    seq2, coords2 = _extract_residue_seq_and_cb_coords(chain2_residues)
    if coords1 is None or coords2 is None:
        return "", "", frozenset()
    dmat = cdist(coords1, coords2)
    ia, ib = np.where(dmat < float(cutoff_angstrom))
    return seq1, seq2, frozenset(zip(ia.tolist(), ib.tolist()))


def _load_structure_model(source: str | Path | Structure.Structure | Model.Model) -> Model.Model | None:
    if isinstance(source, Model.Model):
        return source
    if isinstance(source, Structure.Structure):
        return next(source.get_models(), None)
    if not isinstance(source, (str, Path)):
        return None

    path = Path(source)
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return None
        with path.open("rb") as fh:
            head = fh.read(6)
        lower_name = path.name.lower()
        for comp_ext in (".gz", ".xz"):
            if lower_name.endswith(comp_ext):
                lower_name = lower_name[: -len(comp_ext)]
                break
        is_cif = lower_name.endswith((".cif", ".mmcif"))

        if head.startswith(b"\xfd7zXZ\x00"):
            with lzma.open(path, "rt", errors="replace") as fh:
                text = fh.read()
            if not is_cif and text.lstrip().startswith(("data_", "loop_", "_")):
                is_cif = True
            parser = MMCIFParser(QUIET=True) if is_cif else PDBParser(QUIET=True)
            struct = parser.get_structure("complex", io.StringIO(text))
        elif head.startswith(b"\x1f\x8b"):
            with gzip.open(path, "rt", errors="replace") as fh:
                text = fh.read()
            if not is_cif and text.lstrip().startswith(("data_", "loop_", "_")):
                is_cif = True
            parser = MMCIFParser(QUIET=True) if is_cif else PDBParser(QUIET=True)
            struct = parser.get_structure("complex", io.StringIO(text))
        else:
            parser = MMCIFParser(QUIET=True) if is_cif else PDBParser(QUIET=True)
            struct = parser.get_structure("complex", str(path))
        return next(struct.get_models(), None)
    except Exception:
        return None


def extract_cb_contact_pairs(
    structure_or_chains: str | Path | Structure.Structure | Model.Model | Sequence,
    chains: tuple[str, str] | str | Sequence | None = None,
    *,
    cutoff_angstrom: float = 8.0,
) -> tuple[str, str, frozenset[tuple[int, int]]]:
    """Extract `(seq_a, seq_b, frozenset_of_0based_cb_contacts)` from a structure file/object.

    - `chains` accepts explicit chain IDs `("9", "A")`, an interface label `"9_A"`, or `None`
      (falling back to the first two polymer protein chains).
    - Also accepts `(chain1_residues, chain2_residues)` directly for drop-in parity with
      `extract_cb_contact_map`.
    - Returns `("", "", frozenset())` cleanly without raising if files or chains are missing.
    """
    if not isinstance(structure_or_chains, (str, Path, Structure.Structure, Model.Model)):
        if isinstance(chains, Chain.Chain) or (
            isinstance(chains, Sequence)
            and not isinstance(chains, (str, bytes))
            and (len(chains) == 0 or hasattr(chains[0], "get_resname"))
        ):
            return extract_cb_contact_map(
                structure_or_chains,
                chains,
                cutoff_angstrom=cutoff_angstrom,
            )

    model = _load_structure_model(structure_or_chains)  # type: ignore[arg-type]
    if model is None:
        return "", "", frozenset()

    polymer_chains: list[tuple[str, str, np.ndarray]] = []
    by_id: dict[str, tuple[str, np.ndarray]] = {}
    for ch in model.get_chains():
        seq, coords = _extract_residue_seq_and_cb_coords(ch)
        if seq and coords is not None:
            cid = str(ch.id)
            polymer_chains.append((cid, seq, coords))
            if cid not in by_id:
                by_id[cid] = (seq, coords)

    requested = parse_interface_chains(chains)  # type: ignore[arg-type]
    if requested is None:
        if len(polymer_chains) < 2:
            return "", "", frozenset()
        _, seq1, coords1 = polymer_chains[0]
        _, seq2, coords2 = polymer_chains[1]
    else:
        cid1, cid2 = requested
        if cid1 == cid2 or cid1 not in by_id or cid2 not in by_id:
            return "", "", frozenset()
        seq1, coords1 = by_id[cid1]
        seq2, coords2 = by_id[cid2]

    dmat = cdist(coords1, coords2)
    ia, ib = np.where(dmat < float(cutoff_angstrom))
    return seq1, seq2, frozenset(zip(ia.tolist(), ib.tolist()))


def _aligned_contact_jaccard(
    c1: frozenset[tuple[int, int]],
    c2: frozenset[tuple[int, int]],
    col_1a: tuple[int, ...],
    col_2a: tuple[int, ...],
    col_1b: tuple[int, ...],
    col_2b: tuple[int, ...],
    *,
    transpose_c2: bool = False,
) -> float:
    if not c1 or not c2:
        return 0.0
    n_1a, n_1b = len(col_1a), len(col_1b)
    n_2a, n_2b = len(col_2a), len(col_2b)
    shared_a = frozenset(col_1a) & frozenset(col_2a)
    shared_b = frozenset(col_1b) & frozenset(col_2b)
    if not shared_a or not shared_b:
        return 0.0

    proj1 = {
        (col_1a[i], col_1b[j])
        for (i, j) in c1
        if 0 <= i < n_1a and 0 <= j < n_1b and col_1a[i] in shared_a and col_1b[j] in shared_b
    }
    if transpose_c2:
        # c2 holds (idx_in_struct2_chainA, idx_in_struct2_chainB); under swapped pairing
        # struct1_chainA <-> struct2_chainB (col_2a) and struct1_chainB <-> struct2_chainA (col_2b).
        proj2 = {
            (col_2a[j], col_2b[i])
            for (i, j) in c2
            if 0 <= i < n_2b and 0 <= j < n_2a and col_2a[j] in shared_a and col_2b[i] in shared_b
        }
    else:
        proj2 = {
            (col_2a[i], col_2b[j])
            for (i, j) in c2
            if 0 <= i < n_2a and 0 <= j < n_2b and col_2a[i] in shared_a and col_2b[j] in shared_b
        }
    union = len(proj1 | proj2)
    return float(len(proj1 & proj2) / union) if union > 0 else 0.0


def contact_map_jaccard(
    cmap1: tuple[str, str, frozenset[tuple[int, int]]],
    cmap2: tuple[str, str, frozenset[tuple[int, int]]],
    *,
    min_seq_identity: float = 0.50,
    homodimer_identity: float = 0.90,
) -> float:
    """Sequence-aligned, symmetry-aware residue-pair 3D contact Jaccard in `[0, 1]` (or `NaN`).

    - Uses global Needleman-Wunsch alignment so N/C-terminal crops, Met1 clipping, tags,
      and modified residues map exact corresponding residues without raising `ValueError`.
    - Returns `float("nan")` cleanly when chains are missing or sequence identity `< min_seq_identity`.
    - Evaluates BOTH direct `(A->A, B->B)` and swapped `(A->B, B->A)` mappings and returns
      `max(J_direct, J_swapped)` for homo-dimers (`seq_a == seq_b` or `>= 0.90` cross-chain
      identity) and selects the matching orientation automatically for swapped `B+A` heterodimers.
    """
    s1a, s1b, c1 = cmap1
    s2a, s2b, c2 = cmap2
    if not s1a or not s1b or not s2a or not s2b:
        return float("nan")

    col_1a_2a, col_2a_1a, id_aa = _align_columns(s1a, s2a)
    col_1b_2b, col_2b_1b, id_bb = _align_columns(s1b, s2b)
    direct_valid = id_aa >= min_seq_identity and id_bb >= min_seq_identity
    mean_id_direct = 0.5 * (id_aa + id_bb)

    col_1a_2b, col_2b_1a, id_ab = _align_columns(s1a, s2b)
    col_1b_2a, col_2a_1b, id_ba = _align_columns(s1b, s2a)
    swapped_valid = id_ab >= min_seq_identity and id_ba >= min_seq_identity
    mean_id_swapped = 0.5 * (id_ab + id_ba)

    if not direct_valid and not swapped_valid:
        return float("nan")

    is_homodimer_like = (
        s1a == s1b
        or s2a == s2b
        or (id_aa >= homodimer_identity and id_ab >= homodimer_identity)
        or (
            direct_valid
            and swapped_valid
            and math.isclose(mean_id_direct, mean_id_swapped, rel_tol=0.0, abs_tol=1e-6)
        )
    )

    if direct_valid and swapped_valid and is_homodimer_like:
        j_dir = _aligned_contact_jaccard(
            c1, c2, col_1a_2a, col_2a_1a, col_1b_2b, col_2b_1b, transpose_c2=False
        )
        j_swp = _aligned_contact_jaccard(
            c1, c2, col_1a_2b, col_2b_1a, col_1b_2a, col_2a_1b, transpose_c2=True
        )
        return max(j_dir, j_swp)

    if direct_valid and (not swapped_valid or mean_id_direct >= mean_id_swapped):
        return _aligned_contact_jaccard(
            c1, c2, col_1a_2a, col_2a_1a, col_1b_2b, col_2b_1b, transpose_c2=False
        )
    return _aligned_contact_jaccard(
        c1, c2, col_1a_2b, col_2b_1a, col_1b_2a, col_2a_1b, transpose_c2=True
    )


def structure_contact_jaccard(
    structure_1: str | Path | Structure.Structure | Model.Model,
    structure_2: str | Path | Structure.Structure | Model.Model,
    chains_1: tuple[str, str] | str | None = None,
    chains_2: tuple[str, str] | str | None = None,
    *,
    cutoff_angstrom: float = 8.0,
    min_seq_identity: float = 0.50,
) -> float:
    """Fault-tolerant 3D C-beta contact Jaccard between two structure files or Bio.PDB models.

    - `chains_1` and `chains_2` accept `("9", "A")`, an interface string `"9_A"`, or `None`
      (falling back to the first two polymer chains).
    - Returns `float("nan")` cleanly without raising when files/chains are missing or
      chain sequence identity `< min_seq_identity` (`0.50`).
    """
    cmap1 = extract_cb_contact_pairs(structure_1, chains_1, cutoff_angstrom=cutoff_angstrom)
    if not cmap1[0] or not cmap1[1]:
        return float("nan")
    cmap2 = extract_cb_contact_pairs(structure_2, chains_2, cutoff_angstrom=cutoff_angstrom)
    if not cmap2[0] or not cmap2[1]:
        return float("nan")
    return contact_map_jaccard(cmap1, cmap2, min_seq_identity=min_seq_identity)


# ---------------------------------------------------------------------------
# 4. Two-stage adaptive screening, job-ID canonicalization, & summary pairing
# ---------------------------------------------------------------------------


def needs_second_stage_verification(
    stage1_score: float,
    *,
    low_cutoff: float = 0.18,
    high_certainty_cutoff: float | None = None,
    within_run_std: float = 0.0,
    conflict_std_cutoff: float = 0.08,
) -> bool:
    """Determine whether a Stage-1 screen prediction warrants Stage-2 verification.

    `high_certainty_cutoff` defaults to `None` so top Stage-1 hits are NEVER skipped
    by default (preserving Stage-2 cross-version pose/score verification on top decoys).
    """
    s1 = _safe_float(stage1_score)
    if not math.isfinite(s1) or s1 < low_cutoff:
        return False
    if high_certainty_cutoff is not None and s1 > high_certainty_cutoff:
        std_v = _safe_float(within_run_std)
        return bool(math.isfinite(std_v) and std_v > conflict_std_cutoff)
    return True


def _extract_row_metric(
    row: Mapping[str, Any],
    explicit_key: str | None,
    candidates: Sequence[str],
) -> float:
    if explicit_key:
        return _safe_float(row.get(explicit_key))
    for key in candidates:
        if key in row:
            v = _safe_float(row.get(key))
            if math.isfinite(v):
                return v
    return float("nan")


def select_top_fraction_followup(
    scores: Sequence[float] | Sequence[Mapping[str, Any]] | Mapping[Any, float] | np.ndarray,
    top_fraction: float = 0.15,
    *,
    min_score: float | None = None,
    high_certainty_cutoff: float | None = None,
    within_run_stds: Sequence[float] | None = None,
    conflict_std_cutoff: float = 0.08,
    score_key: str | None = None,
    std_key: str = "run_std_meta_score_v4",
    return_indices: bool = False,
) -> np.ndarray | list[Any]:
    """Select the top `top_fraction` (default `0.15` = top 15%) Stage-1 candidates for Stage 2.

    `high_certainty_cutoff` defaults to `None` so top-15% verification NEVER skips the
    top 4% Stage-1 hits by default.

    Input dispatch:
    - 1D `Sequence[float]` / `np.ndarray`: returns a boolean `np.ndarray` mask of shape `(N,)`
      (or ranked 0-based `list[int]` indices when `return_indices=True`).
    - `Mapping[key, score]`: returns `list[key]` of selected keys ordered by score descending.
    - `Sequence[Mapping]` (CSV rows): returns `list[dict]` of selected rows ordered by score descending.
    """
    q = _safe_float(top_fraction)
    if not math.isfinite(q) or not (0.0 <= q <= 1.0):
        raise ValueError(f"top_fraction must lie in [0.0, 1.0], got {top_fraction!r}")

    if isinstance(scores, Mapping):
        items = list(scores.items())
        n_total = len(items)
        if n_total == 0 or q == 0.0:
            return []
        k_keep = max(1, int(math.ceil(q * n_total - 1e-12)))
        stds_list = list(within_run_stds) if within_run_stds is not None else None
        eligible: list[tuple[float, int, Any]] = []
        for idx, (k, raw_v) in enumerate(items):
            sv = _safe_float(raw_v)
            if not math.isfinite(sv):
                continue
            if min_score is not None and sv < min_score:
                continue
            std_v = _safe_float(stds_list[idx]) if stds_list is not None and idx < len(stds_list) else 0.0
            if (
                high_certainty_cutoff is not None
                and sv > high_certainty_cutoff
                and not (math.isfinite(std_v) and std_v > conflict_std_cutoff)
            ):
                continue
            eligible.append((sv, idx, k))
        eligible.sort(key=lambda t: (-t[0], t[1]))
        return [t[2] for t in eligible[:k_keep]]

    seq_items = list(scores)
    n_total = len(seq_items)
    if n_total > 0 and isinstance(seq_items[0], Mapping):
        if q == 0.0:
            return []
        k_keep = max(1, int(math.ceil(q * n_total - 1e-12)))
        stds_list = list(within_run_stds) if within_run_stds is not None else None
        eligible_rows: list[tuple[float, int, dict]] = []
        for idx, row in enumerate(seq_items):
            rmap = row  # type: ignore[assignment]
            sv = _extract_row_metric(rmap, score_key, _SCORE_COLUMN_CANDIDATES)
            if not math.isfinite(sv):
                continue
            if min_score is not None and sv < min_score:
                continue
            std_v = (
                _safe_float(stds_list[idx])
                if stds_list is not None and idx < len(stds_list)
                else _safe_float(rmap.get(std_key, 0.0))
            )
            if (
                high_certainty_cutoff is not None
                and sv > high_certainty_cutoff
                and not (math.isfinite(std_v) and std_v > conflict_std_cutoff)
            ):
                continue
            eligible_rows.append((sv, idx, dict(rmap)))
        eligible_rows.sort(key=lambda t: (-t[0], t[1]))
        return [t[2] for t in eligible_rows[:k_keep]]

    mask = np.zeros(n_total, dtype=bool)
    if n_total == 0 or q == 0.0:
        return [] if return_indices else mask

    k_keep = max(1, int(math.ceil(q * n_total - 1e-12)))
    stds_list = list(within_run_stds) if within_run_stds is not None else None
    eligible_idx: list[tuple[float, int]] = []
    for idx, raw_v in enumerate(seq_items):
        sv = _safe_float(raw_v)
        if not math.isfinite(sv):
            continue
        if min_score is not None and sv < min_score:
            continue
        std_v = _safe_float(stds_list[idx]) if stds_list is not None and idx < len(stds_list) else 0.0
        if (
            high_certainty_cutoff is not None
            and sv > high_certainty_cutoff
            and not (math.isfinite(std_v) and std_v > conflict_std_cutoff)
        ):
            continue
        eligible_idx.append((sv, idx))

    eligible_idx.sort(key=lambda t: (-t[0], t[1]))
    chosen = [idx for _, idx in eligible_idx[:k_keep]]
    if return_indices:
        return chosen
    if chosen:
        mask[chosen] = True
    return mask


def select_adaptive_followup(
    scores: Sequence[float] | Sequence[Mapping[str, Any]] | Mapping[Any, float] | np.ndarray | float,
    *,
    low_cutoff: float = 0.18,
    high_certainty_cutoff: float | None = None,
    within_run_stds: Sequence[float] | None = None,
    within_run_std: float = 0.0,
    conflict_std_cutoff: float = 0.08,
    top_fraction: float | None = None,
    score_key: str | None = None,
    std_key: str = "run_std_meta_score_v4",
    return_indices: bool = False,
) -> bool | np.ndarray | list[Any]:
    """Select Stage-1 predictions for Stage-2 follow-up (`high_certainty_cutoff=None` default).

    - When `top_fraction` is provided (e.g. `0.15`), delegates to `select_top_fraction_followup`.
    - Otherwise selects every candidate with `score >= low_cutoff` (and, only when
      `high_certainty_cutoff` is explicitly set, skips `score > high_certainty_cutoff`
      unless internal model dispersion exceeds `conflict_std_cutoff`).
    """
    if isinstance(scores, (int, float, np.floating, np.integer)) and not isinstance(scores, bool):
        return needs_second_stage_verification(
            float(scores),
            low_cutoff=low_cutoff,
            high_certainty_cutoff=high_certainty_cutoff,
            within_run_std=within_run_std,
            conflict_std_cutoff=conflict_std_cutoff,
        )

    if top_fraction is not None:
        return select_top_fraction_followup(
            scores,  # type: ignore[arg-type]
            top_fraction=top_fraction,
            high_certainty_cutoff=high_certainty_cutoff,
            within_run_stds=within_run_stds,
            conflict_std_cutoff=conflict_std_cutoff,
            score_key=score_key,
            std_key=std_key,
            return_indices=return_indices,
        )

    if isinstance(scores, Mapping):
        stds_list = list(within_run_stds) if within_run_stds is not None else None
        kept: list[tuple[float, int, Any]] = []
        for idx, (k, raw_v) in enumerate(scores.items()):
            sv = _safe_float(raw_v)
            std_v = (
                _safe_float(stds_list[idx])
                if stds_list is not None and idx < len(stds_list)
                else within_run_std
            )
            if needs_second_stage_verification(
                sv,
                low_cutoff=low_cutoff,
                high_certainty_cutoff=high_certainty_cutoff,
                within_run_std=std_v,
                conflict_std_cutoff=conflict_std_cutoff,
            ):
                kept.append((sv, idx, k))
        kept.sort(key=lambda t: (-t[0], t[1]))
        return [t[2] for t in kept]

    seq_items = list(scores)  # type: ignore[arg-type]
    n_total = len(seq_items)
    if n_total > 0 and isinstance(seq_items[0], Mapping):
        stds_list = list(within_run_stds) if within_run_stds is not None else None
        kept_rows: list[tuple[float, int, dict]] = []
        for idx, row in enumerate(seq_items):
            rmap = row  # type: ignore[assignment]
            sv = _extract_row_metric(rmap, score_key, _SCORE_COLUMN_CANDIDATES)
            std_v = (
                _safe_float(stds_list[idx])
                if stds_list is not None and idx < len(stds_list)
                else _safe_float(rmap.get(std_key, within_run_std))
            )
            if needs_second_stage_verification(
                sv,
                low_cutoff=low_cutoff,
                high_certainty_cutoff=high_certainty_cutoff,
                within_run_std=std_v if math.isfinite(std_v) else 0.0,
                conflict_std_cutoff=conflict_std_cutoff,
            ):
                kept_rows.append((sv, idx, dict(rmap)))
        kept_rows.sort(key=lambda t: (-t[0], t[1]))
        return [t[2] for t in kept_rows]

    mask = np.zeros(n_total, dtype=bool)
    stds_list = list(within_run_stds) if within_run_stds is not None else None
    chosen: list[tuple[float, int]] = []
    for idx, raw_v in enumerate(seq_items):
        sv = _safe_float(raw_v)
        std_v = (
            _safe_float(stds_list[idx])
            if stds_list is not None and idx < len(stds_list)
            else within_run_std
        )
        if needs_second_stage_verification(
            sv,
            low_cutoff=low_cutoff,
            high_certainty_cutoff=high_certainty_cutoff,
            within_run_std=std_v if math.isfinite(std_v) else 0.0,
            conflict_std_cutoff=conflict_std_cutoff,
        ):
            mask[idx] = True
            chosen.append((sv, idx))
    if return_indices:
        chosen.sort(key=lambda t: (-t[0], t[1]))
        return [idx for _, idx in chosen]
    return mask


def adaptive_cascade_score(
    stage1_score: float,
    stage2_score: float | None = None,
    *,
    low_cutoff: float = 0.18,
    high_certainty_cutoff: float | None = None,
    contact_jaccard: float | None = None,
) -> float:
    """Monotonic two-stage cascade score without boundary rank inversions.

    - Untriggered low-scoring pairs (`stage2_score is None` and `stage1_score < low_cutoff`)
      receive `0.5 * stage1_score`, ensuring any verified Stage-2 pair (`>= 0.5 * low_cutoff`)
      cannot be inverted below an unverified Stage-1 candidate.
    - Untriggered high-certainty hits (`stage2_score is None` and `stage1_score > high_certainty_cutoff`,
      when `high_certainty_cutoff` is explicitly set) retain `stage1_score`.
    - Verified pairs combine `(stage1_score, stage2_score)` via `0.5 * (s1 + s2)` (with optional
      continuous pose damping when finite `contact_jaccard` is provided).
    """
    s1_raw = _safe_float(stage1_score)
    if not math.isfinite(s1_raw):
        return float("nan")
    s1 = min(1.0, max(0.0, s1_raw))
    s2_raw = _safe_float(stage2_score)
    if stage2_score is None or not math.isfinite(s2_raw):
        if high_certainty_cutoff is not None and s1 > high_certainty_cutoff:
            return float(s1)
        return float(0.5 * s1)
    s2 = min(1.0, max(0.0, s2_raw))
    mean_s = 0.5 * (s1 + s2)
    jv = _safe_float(contact_jaccard)
    if contact_jaccard is not None and math.isfinite(jv):
        j = min(1.0, max(0.0, jv))
        return float(mean_s * math.sqrt(0.5 * (1.0 + j)))
    return float(mean_s)


def canonicalize_job_id(job: str, *, sort_tokens: bool = True) -> tuple[str, ...]:
    """Canonicalize an AF2 / AlphaPulldown / AF3 / Boltz-2 job ID into a tuple of tokens.

    Normalizes case, strips whitespace, directory prefixes, file suffixes, and replicate/seed
    suffixes (`_seed-1`, `_rep2`, `_run3`), unwraps `sp|ACC|ID` / `tr|ACC|ID`, normalizes
    sanitized AF3 residue ranges (`_1_200` -> `_1-200`), splits on `+`, `_and_`, `__`, `[,:;]`,
    and legacy 2-UniProt single-underscore pairs (`P00579_P09372`), and returns a sorted
    canonical tuple so `P00579+P09372`, `p00579_and_p09372`, and `P09372+P00579` map
    deterministically to `("P00579", "P09372")`.
    """
    if job is None:
        return ()
    s = str(job).strip()
    if not s:
        return ()

    if "/" in s or "\\" in s:
        s = s.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].strip()
    lower_s = s.lower()
    for sfx in _KNOWN_JOB_SUFFIXES:
        if lower_s.endswith(sfx) and len(s) > len(sfx):
            s = s[: -len(sfx)].strip()
            break

    s = _SEED_REP_SUFFIX_RE.sub("", s).strip()
    if not s:
        return ()

    s_sep = _MULTI_SEP_RE.sub("+", s)
    parts = [p.strip() for p in re.split(r"[+:;,]+", s_sep) if p.strip()]

    if len(parts) == 1:
        m_uni = _LEGACY_TWO_UNIPROT_RE.match(parts[0])
        if m_uni:
            parts = [m_uni.group(1), m_uni.group(2)]

    norm_tokens: list[str] = []
    for tok in parts:
        if "|" in tok:
            sp_parts = [x.strip() for x in tok.split("|") if x.strip()]
            if len(sp_parts) >= 2 and sp_parts[0].lower() in {"sp", "tr"}:
                tok = sp_parts[1]
        tok = _RESIDUE_RANGE_UNDERSCORE_RE.sub(r"_\1-\2", tok)
        tok_up = tok.strip().upper()
        if tok_up:
            norm_tokens.append(tok_up)

    if sort_tokens and len(norm_tokens) > 1:
        return tuple(sorted(norm_tokens))
    return tuple(norm_tokens)


def _shift_posterior_to_prior(posterior: float, row_prior: float, target_prior: float) -> float:
    if not math.isfinite(posterior):
        return float("nan")
    if not (math.isfinite(row_prior) and 0.0 < row_prior < 1.0):
        return min(1.0, max(0.0, posterior))
    if math.isclose(row_prior, target_prior, rel_tol=0.0, abs_tol=1e-12):
        return min(1.0, max(0.0, posterior))
    llr = _logit_clipped(posterior, eps=1e-12) - math.log(row_prior / (1.0 - row_prior))
    return _sigmoid(math.log(target_prior / (1.0 - target_prior)) + llr)


def _resolve_row_structure_path(row: Mapping[str, Any]) -> Path | None:
    sf = str(row.get("structure_file") or "").strip()
    if not sf:
        return None
    p = Path(sf)
    if p.is_file():
        return p
    src_dir = str(row.get("source_dir") or "").strip()
    if src_dir:
        cand = Path(src_dir) / sf
        if cand.is_file():
            return cand
    return p


def _resolve_interface_token_pair(
    ordered_tokens: tuple[str, ...],
    slot_key: str,
    iface_label: str,
) -> tuple[str, str] | None:
    """Map a positional slot ('0_2') or simple chain pair ('A_C') onto sorted subunit tokens."""
    n_tok = len(ordered_tokens)
    if n_tok < 2:
        return None
    if n_tok == 2:
        return tuple(sorted((ordered_tokens[0], ordered_tokens[1])))  # type: ignore[return-value]
    parts = [p.strip() for p in slot_key.split("_") if p.strip()]
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        i, j = int(parts[0]), int(parts[1])
        if 0 <= i < n_tok and 0 <= j < n_tok and i != j:
            return tuple(sorted((ordered_tokens[i], ordered_tokens[j])))  # type: ignore[return-value]
    lparts = [p.strip() for p in (iface_label or slot_key).split("_") if p.strip()]
    if len(lparts) == 2 and len(lparts[0]) == 1 and len(lparts[1]) == 1:
        c0, c1 = lparts[0].upper(), lparts[1].upper()
        if "A" <= c0 <= "Z" and "A" <= c1 <= "Z":
            i, j = ord(c0) - ord("A"), ord(c1) - ord("A")
            if 0 <= i < n_tok and 0 <= j < n_tok and i != j:
                return tuple(sorted((ordered_tokens[i], ordered_tokens[j])))  # type: ignore[return-value]
    return None


@dataclass
class _SummarizedRunEntry:
    canon_tokens: tuple[str, ...]
    slot_key: str
    raw_job: str
    backend: str
    best_model: str
    interface_label: str
    score: float
    posterior: float
    structure_path: Path | None
    zero_contacts: bool
    ordered_tokens: tuple[str, ...] = ()
    iface_token_pair: tuple[str, str] | None = None


def _collapse_side_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    target_prior: float,
) -> dict[tuple[tuple[str, ...], str], _SummarizedRunEntry]:
    grouped: dict[tuple[tuple[str, ...], str], list[Mapping[str, Any]]] = {}
    for row in rows:
        raw_job = str(
            row.get("jobs")
            or row.get("job")
            or row.get("pair")
            or (Path(str(row.get("source_dir", ""))).name if row.get("source_dir") else "")
        ).strip()
        canon = canonicalize_job_id(raw_job)
        if not canon:
            continue
        slot_raw = str(row.get("interface_slot") or "").strip()
        if slot_raw:
            slot_key = slot_raw
        elif len(canon) <= 2:
            slot_key = "0_1"
        else:
            slot_key = str(row.get("interface") or "0_1").strip() or "0_1"
        grouped.setdefault((canon, slot_key), []).append(row)

    summarized: dict[tuple[tuple[str, ...], str], _SummarizedRunEntry] = {}
    for (canon, slot_key), grp in grouped.items():
        # Choose best model row by per-model or run-level score
        def _row_rank(r: Mapping[str, Any]) -> float:
            v = _extract_row_metric(r, None, _MODEL_SCORE_COLUMN_CANDIDATES)
            if math.isfinite(v):
                return v
            v2 = _extract_row_metric(r, None, _SCORE_COLUMN_CANDIDATES)
            return v2 if math.isfinite(v2) else float("-inf")

        best_row = max(grp, key=_row_rank)
        raw_job = str(
            best_row.get("jobs")
            or best_row.get("job")
            or best_row.get("pair")
            or "+".join(canon)
        ).strip()
        backend = str(best_row.get("backend") or "").strip()
        best_model = str(best_row.get("model_used") or "").strip()
        iface_label = str(best_row.get("interface") or "").strip()
        struct_path = _resolve_row_structure_path(best_row)

        n_analysed = _safe_positive_int(
            best_row.get("run_models_loaded")
            or best_row.get("run_models_analysed")
            or best_row.get("n_models_loaded")
        )
        contacting_raw = best_row.get("run_models_contacting")
        zero_contacts = (
            (contacting_raw is not None and str(contacting_raw).strip() == "0")
            or str(best_row.get("status") or "").strip().lower() == "ok_zero_contacts"
        )

        # Resolve side score: prefer precomputed run-level aggregate, else within-run padded mean
        pre_run_score = _extract_row_metric(
            best_row,
            None,
            (
                "interface_meta_score_v4_run_mean",
                "run_hybrid_meta_score_v4",
                "run_mean_meta_score_v4",
                "within_run_meta_score_v4",
            ),
        )
        if math.isfinite(pre_run_score):
            side_score = pre_run_score
        elif zero_contacts and (n_analysed is None or n_analysed > 0):
            side_score = 0.0
        else:
            m_scores = [_extract_row_metric(r, None, _MODEL_SCORE_COLUMN_CANDIDATES) for r in grp]
            fin_m = [x for x in m_scores if math.isfinite(x)]
            if fin_m:
                tot = max(len(fin_m), n_analysed) if n_analysed is not None else len(fin_m)
                side_score = float(
                    aggregate_within_run_scores(fin_m, total_models=tot, method="mean")
                )
            else:
                side_score = _extract_row_metric(best_row, None, _SCORE_COLUMN_CANDIDATES)

        # Resolve side posterior at target_prior
        row_prior = _safe_float(best_row.get("metascore_prior"))
        if not (math.isfinite(row_prior) and 0.0 < row_prior < 1.0):
            row_prior = target_prior

        pre_run_post = _extract_row_metric(
            best_row,
            None,
            (
                "interface_meta_posterior_v4_run",
                "run_bma_posterior_v4",
                "run_mean_meta_posterior_v4",
                "within_run_meta_posterior_v4",
            ),
        )
        if math.isfinite(pre_run_post):
            side_post = _shift_posterior_to_prior(pre_run_post, row_prior, target_prior)
        elif zero_contacts and (n_analysed is None or n_analysed > 0):
            side_post = 0.0
        else:
            m_posts = []
            for r in grp:
                pv = _extract_row_metric(r, None, _MODEL_POSTERIOR_COLUMN_CANDIDATES)
                if math.isfinite(pv):
                    rp = _safe_float(r.get("metascore_prior"))
                    rp_eff = rp if (math.isfinite(rp) and 0.0 < rp < 1.0) else row_prior
                    m_posts.append(_shift_posterior_to_prior(pv, rp_eff, target_prior))
            if m_posts:
                tot = max(len(m_posts), n_analysed) if n_analysed is not None else len(m_posts)
                side_post = within_run_bma_posterior(m_posts, total_models=tot, zero_score_posterior=0.0)
            else:
                fallback_p = _extract_row_metric(best_row, None, _POSTERIOR_COLUMN_CANDIDATES)
                side_post = _shift_posterior_to_prior(fallback_p, row_prior, target_prior)

        ord_toks = canonicalize_job_id(raw_job, sort_tokens=False)
        tok_pair = _resolve_interface_token_pair(ord_toks, slot_key, iface_label)
        summarized[(canon, slot_key)] = _SummarizedRunEntry(
            canon_tokens=canon,
            slot_key=slot_key,
            raw_job=raw_job,
            backend=backend,
            best_model=best_model,
            interface_label=iface_label,
            score=side_score,
            posterior=side_post,
            structure_path=struct_path,
            zero_contacts=zero_contacts,
            ordered_tokens=ord_toks,
            iface_token_pair=tok_pair,
        )
    return summarized


def pair_consensus_summaries(
    primary_rows: Sequence[dict],
    partner_rows: Sequence[dict],
    *,
    prior: float = 0.01,
    method: str = "mean",
    compute_jaccard: bool = True,
    include_unpaired: bool = False,
) -> list[dict]:
    """Pair two summary/interface row collections via `canonicalize_job_id` for `--consensus-with`.

    - Matches complexes across `AF2`, `AF3`, and `Boltz-2` naming conventions (`P00579+P09372`,
      `p00579_and_p09372_seed-1`, swapped `P09372+P00579`, residue ranges, etc.).
    - Collapses multi-model rows per side using zero-padded within-run averaging / BMA when
      per-model `interfaces.csv` / `summary.csv` rows are passed directly.
    - Computes sequence-aligned, homo-dimer-safe 3D `contact_jaccard` when `compute_jaccard=True`
      and structure paths exist (falling back cleanly to `NaN` on CSV-only summaries).
    - Combines scores via `cross_version_consensus(..., method=method)` (default `"mean"`) and
      posteriors via `consensus_log_odds_posterior([post_a, post_b], prior=prior)`.
    """
    pr = _validate_prior(prior)
    norm_method = (method or "mean").strip().lower()
    if norm_method not in {"mean", "plain_mean", "pose_damped", "pose_damped_consensus"}:
        raise ValueError(
            f"Unsupported consensus method {method!r}; expected 'mean' or 'pose_damped'."
        )
    canonical_method = "mean" if norm_method in {"mean", "plain_mean"} else "pose_damped"

    left_map = _collapse_side_rows(primary_rows, target_prior=pr)
    right_map = _collapse_side_rows(partner_rows, target_prior=pr)

    # Pair keys: exact (canon_tokens, slot_key), with sequence-aligned fallback for >2-chain oligomers
    paired_keys: list[tuple[tuple[tuple[str, ...], str], tuple[tuple[str, ...], str] | None]] = []
    matched_right: set[tuple[tuple[str, ...], str]] = set()

    right_by_canon: dict[tuple[str, ...], list[tuple[tuple[str, ...], str]]] = {}
    for rk in right_map:
        right_by_canon.setdefault(rk[0], []).append(rk)

    for lk, l_entry in left_map.items():
        is_binary = len(lk[0]) <= 2
        if is_binary and lk in right_map and lk not in matched_right:
            paired_keys.append((lk, lk))
            matched_right.add(lk)
            continue
        cands = [rk for rk in right_by_canon.get(lk[0], ()) if rk not in matched_right]
        if is_binary and len(cands) == 1:
            paired_keys.append((lk, cands[0]))
            matched_right.add(cands[0])
            continue

        # >= 3-chain oligomers: validate chain-pair identity (via 3D sequence alignment when
        # structures exist, and/or mapped subunit token pairs) before trusting positional slots.
        best_rk = None
        best_j = -1.0
        have_both_structs = False
        if cands and l_entry.structure_path is not None:
            for rk in cands:
                r_entry = right_map[rk]
                if r_entry.structure_path is None:
                    continue
                have_both_structs = True
                if (
                    l_entry.iface_token_pair is not None
                    and r_entry.iface_token_pair is not None
                    and l_entry.iface_token_pair != r_entry.iface_token_pair
                ):
                    continue
                jv = structure_contact_jaccard(
                    l_entry.structure_path,
                    r_entry.structure_path,
                    chains_1=l_entry.interface_label or None,
                    chains_2=r_entry.interface_label or None,
                )
                if math.isfinite(jv):
                    # Prefer exact positional match on ties when ordered_tokens also match
                    tie_bonus = (
                        1e-6
                        if (rk == lk and l_entry.ordered_tokens == r_entry.ordered_tokens)
                        else 0.0
                    )
                    if jv + tie_bonus > best_j:
                        best_j = jv + tie_bonus
                        best_rk = rk

        if best_rk is None and not have_both_structs and cands:
            if l_entry.iface_token_pair is not None:
                tok_matches = [
                    rk for rk in cands if right_map[rk].iface_token_pair == l_entry.iface_token_pair
                ]
                if len(tok_matches) == 1:
                    best_rk = tok_matches[0]
                elif (
                    lk in tok_matches
                    and l_entry.ordered_tokens
                    and l_entry.ordered_tokens == right_map[lk].ordered_tokens
                ):
                    best_rk = lk
            elif (
                lk in cands
                and l_entry.ordered_tokens
                and l_entry.ordered_tokens == right_map[lk].ordered_tokens
            ):
                best_rk = lk

        if best_rk is not None:
            paired_keys.append((lk, best_rk))
            matched_right.add(best_rk)
        elif include_unpaired:
            paired_keys.append((lk, None))

    out_rows: list[dict] = []
    for lk, rk in paired_keys:
        l_ent = left_map[lk]
        r_ent = right_map[rk] if rk is not None else None

        canon_job = "+".join(l_ent.canon_tokens)
        if r_ent is None:
            out_rows.append({
                "jobs": canon_job,
                "canonical_job": canon_job,
                "interface_slot": l_ent.slot_key,
                "primary_job": l_ent.raw_job,
                "partner_job": "",
                "primary_backend": l_ent.backend,
                "partner_backend": "",
                "primary_model": l_ent.best_model,
                "partner_model": "",
                "primary_interface": l_ent.interface_label,
                "partner_interface": "",
                "primary_score": l_ent.score,
                "partner_score": float("nan"),
                "primary_posterior": l_ent.posterior,
                "partner_posterior": float("nan"),
                "contact_jaccard": float("nan"),
                "plain_mean_score": l_ent.score,
                "pose_damped_score": l_ent.score,
                "consensus_meta_score_v4": l_ent.score,
                "consensus_meta_posterior_v4": l_ent.posterior,
                "consensus_score": l_ent.score,
                "consensus_posterior": l_ent.posterior,
                "consensus_method": "single_unpaired",
                "metascore_prior": pr,
            })
            continue

        jaccard_3d = float("nan")
        if compute_jaccard:
            if l_ent.zero_contacts or r_ent.zero_contacts:
                if math.isfinite(l_ent.score) and math.isfinite(r_ent.score):
                    jaccard_3d = 0.0
            elif l_ent.structure_path is not None and r_ent.structure_path is not None:
                jaccard_3d = structure_contact_jaccard(
                    l_ent.structure_path,
                    r_ent.structure_path,
                    chains_1=l_ent.interface_label or None,
                    chains_2=r_ent.interface_label or None,
                )

        plain_mean = cross_version_consensus(l_ent.score, r_ent.score, method="mean")
        pose_damped = cross_version_consensus(
            l_ent.score, r_ent.score, jaccard_3d, method="pose_damped"
        )
        cons_score = plain_mean if canonical_method == "mean" else pose_damped
        cons_post = consensus_log_odds_posterior(
            [l_ent.posterior, r_ent.posterior],
            prior=pr,
        )

        out_rows.append({
            "jobs": canon_job,
            "canonical_job": canon_job,
            "interface_slot": l_ent.slot_key,
            "primary_job": l_ent.raw_job,
            "partner_job": r_ent.raw_job,
            "primary_backend": l_ent.backend,
            "partner_backend": r_ent.backend,
            "primary_model": l_ent.best_model,
            "partner_model": r_ent.best_model,
            "primary_interface": l_ent.interface_label,
            "partner_interface": r_ent.interface_label,
            "primary_score": l_ent.score,
            "partner_score": r_ent.score,
            "primary_posterior": l_ent.posterior,
            "partner_posterior": r_ent.posterior,
            "contact_jaccard": jaccard_3d,
            "plain_mean_score": plain_mean,
            "pose_damped_score": pose_damped,
            "consensus_meta_score_v4": cons_score,
            "consensus_meta_posterior_v4": cons_post,
            "consensus_score": cons_score,
            "consensus_posterior": cons_post,
            "consensus_method": canonical_method,
            "metascore_prior": pr,
        })

    if include_unpaired:
        for rk, r_ent in right_map.items():
            if rk in matched_right:
                continue
            canon_job = "+".join(r_ent.canon_tokens)
            out_rows.append({
                "jobs": canon_job,
                "canonical_job": canon_job,
                "interface_slot": r_ent.slot_key,
                "primary_job": "",
                "partner_job": r_ent.raw_job,
                "primary_backend": "",
                "partner_backend": r_ent.backend,
                "primary_model": "",
                "partner_model": r_ent.best_model,
                "primary_interface": "",
                "partner_interface": r_ent.interface_label,
                "primary_score": float("nan"),
                "partner_score": r_ent.score,
                "primary_posterior": float("nan"),
                "partner_posterior": r_ent.posterior,
                "contact_jaccard": float("nan"),
                "plain_mean_score": r_ent.score,
                "pose_damped_score": r_ent.score,
                "consensus_meta_score_v4": r_ent.score,
                "consensus_meta_posterior_v4": r_ent.posterior,
                "consensus_score": r_ent.score,
                "consensus_posterior": r_ent.posterior,
                "consensus_method": "single_unpaired",
                "metascore_prior": pr,
            })

    out_rows.sort(
        key=lambda r: (
            -(r["consensus_score"] if math.isfinite(r["consensus_score"]) else float("-inf")),
            r["canonical_job"],
            r["interface_slot"],
        ),
    )
    return out_rows


build_consensus_rows = pair_consensus_summaries


__all__ = [
    "MultiRunConsensus",
    "WithinRunSummary",
    "adaptive_cascade_score",
    "aggregate_within_run_scores",
    "build_consensus_rows",
    "canonicalize_job_id",
    "consensus_log_odds_posterior",
    "contact_map_jaccard",
    "cross_version_consensus",
    "extract_cb_contact_map",
    "extract_cb_contact_pairs",
    "hybrid_within_run_bma_posterior",
    "hybrid_within_run_meta_v4",
    "needleman_wunsch_align",
    "needs_second_stage_verification",
    "pair_consensus_summaries",
    "parse_interface_chains",
    "pose_damped_consensus",
    "select_adaptive_followup",
    "select_top_fraction_followup",
    "structure_contact_jaccard",
    "summarize_within_run_scores",
    "within_run_bma_posterior",
]
