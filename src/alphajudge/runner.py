from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import dataclass
from functools import partial
import logging
import math
import os
from pathlib import Path
import shutil

from . import cache
from .biophysics.conservation import (
    InterfaceConservationResult,
    discover_run_chain_msas,
    resolve_chain_msa,
    resolve_rate4site_binaries,
    score_interface_conservation,
)
from .biophysics.sc import ccp4_shape_complementarity
from .complex import Complex
from .confidence import Confidence, IPTM_SCOPE_CHAIN_PAIR, IPTM_SCOPE_GLOBAL
from .consensus import (
    aggregate_within_run_scores,
    hybrid_within_run_bma_posterior,
    hybrid_within_run_meta_v4,
    pair_consensus_summaries,
    select_adaptive_followup,
    summarize_within_run_scores,
    within_run_bma_posterior,
)
from .external_scores import (
    resolve_foldseek_binary,
    resolve_foldseek_db_prefix,
    resolve_voroif_app_dir,
    score_foldseek_multimer_interfaces,
    score_voroif_gnn_interfaces,
    voroif_runtime_available,
)
from .geometry import chain_boundaries
from .meta_score import (
    CALIBRATION_ID,
    DEFAULT_POSTERIOR_PRIOR,
    calibration_parameter_status,
    interface_meta_posterior,
    interface_meta_score,
    meta_score_components,
)
from . import meta_score_v4
from .parsers import AF3Parser, BaseParser, ParseOptions, Run, pick_parser
from .report import generate_per_run_report, render_pae_png

logger = logging.getLogger(__name__)


# Schema validation supplements the provenance manifest.
_REQUIRED_CACHE_COLUMNS = frozenset({
    "interface_ccc", "interface_expected_contacts", "global_confidence_scope", "iptm_scope",
    "backend", "structure_file",
    "contact_thresh", "pae_filter", "ipsae_pae_cutoff",
    "interface_meta_posterior", "metascore_prior", "metascore_calibration",
    "metascore_calibration_status", "metascore_features", "metascore_feature_count",
    "interface_actifptm_pgated",
    "interface_henikoff_jsd_score", "interface_consurf_evo_score",
    "interface_meta_score_v4", "interface_meta_posterior_v4",
    "run_models_loaded", "run_models_contacting",
    "interface_meta_score_v4_run_mean", "interface_meta_posterior_v4_run",
})

_OPTIONAL_V4_RAW_COLS: tuple[str, ...] = (
    "interface_contact_prob_top10_mean",
    "interface_actifptm_pgated",
    "interface_sc",
    "interface_hb",
    "interface_solv_en",
    "interface_consurf_evo_score",
    "interface_henikoff_jsd_score",
    "interface_foldseek_remote_cotm",
    "interface_voroif_top30_pcad",
)

_RUN_SUMMARY_FIELDNAMES: tuple[str, ...] = (
    "jobs",
    "source_dir",
    "backend",
    "interface_slot",
    "interface",
    "model_used",
    "structure_file",
    "run_models_loaded",
    "run_models_contacting",
    "interface_fraction",
    "interface_meta_score_v4_run_mean",
    "interface_meta_posterior_v4_run",
    "interface_meta_score_v4_best",
    "interface_meta_score_v4_max",
    "interface_meta_score_v4_std",
    "metascore_prior",
    "status",
)

_CONSENSUS_EMPTY_FIELDNAMES: tuple[str, ...] = (
    "jobs",
    "canonical_job",
    "interface_slot",
    "primary_job",
    "partner_job",
    "primary_backend",
    "partner_backend",
    "primary_model",
    "partner_model",
    "primary_interface",
    "partner_interface",
    "primary_score",
    "partner_score",
    "primary_posterior",
    "partner_posterior",
    "contact_jaccard",
    "plain_mean_score",
    "pose_damped_score",
    "consensus_meta_score_v4",
    "consensus_meta_posterior_v4",
    "consensus_score",
    "consensus_posterior",
    "consensus_method",
    "metascore_prior",
)


@dataclass(frozen=True)
class ResolvedModeOptions:
    mode: str
    models_to_analyse: str
    af2_structure: str
    sc_backend: str
    skip_biophysical_scores: bool
    skip_conservation: bool
    skip_pae_png: bool
    rate4site_mode: str
    foldseek_pdb_db: str | Path | None
    voroif_mode: str
    external_models: str


def normalize_scoring_mode(mode: str | None) -> str:
    norm = (mode or "standard").strip().lower()
    if norm == "thorough":
        norm = "slow"
    if norm not in {"fast", "standard", "slow"}:
        raise ValueError(
            f"mode must be 'fast', 'standard', 'slow', or 'thorough', got {mode!r}"
        )
    return norm


def resolve_mode_options(
    *,
    mode: str | None = "standard",
    models_to_analyse: str | None = "best",
    af2_structure: str | None = None,
    sc_backend: str | None = None,
    skip_biophysical_scores: bool | None = None,
    skip_conservation: bool | None = None,
    skip_pae_png: bool | None = None,
    rate4site_mode: str | None = None,
    rate4site_bin: str | Path | None = None,
    foldseek_pdb_db: str | Path | None = None,
    voroif_mode: str | None = None,
    voroif_dir: str | Path | None = None,
    with_voroif: bool = False,
    external_models: str | None = None,
    log_auto_fallbacks: bool = False,
) -> ResolvedModeOptions:
    """Resolve mode defaults with ``None``-sentinel explicit-flag override precedence."""
    norm_mode = normalize_scoring_mode(mode)
    norm_models = (models_to_analyse or "best").strip().lower()
    if norm_models not in {"auto", "best", "all"}:
        raise ValueError(
            f"models_to_analyse must be 'auto', 'best', or 'all', got {models_to_analyse!r}"
        )

    eff_af2_structure = (
        af2_structure
        if af2_structure is not None
        else ("prefer-relaxed" if norm_models == "auto" else "relaxed")
    )
    eff_sc_backend = sc_backend if sc_backend is not None else "scasa"

    if rate4site_mode is not None:
        eff_r4s_mode = rate4site_mode.strip().lower()
    else:
        eff_r4s_mode = "on" if rate4site_bin else "off"

    if skip_biophysical_scores is not None:
        eff_skip_biophys = bool(skip_biophysical_scores)
    elif sc_backend is not None:
        eff_skip_biophys = False
    else:
        eff_skip_biophys = norm_mode == "fast"

    if skip_conservation is not None:
        eff_skip_cons = bool(skip_conservation)
    elif (rate4site_mode is not None and eff_r4s_mode != "off") or bool(rate4site_bin):
        eff_skip_cons = False
    else:
        eff_skip_cons = norm_mode == "fast"

    if skip_pae_png is not None:
        eff_skip_png = bool(skip_pae_png)
    else:
        eff_skip_png = norm_mode == "fast"

    if foldseek_pdb_db is not None:
        eff_fs_db = foldseek_pdb_db if str(foldseek_pdb_db).strip() else None
    elif norm_mode == "slow":
        env_fs = os.environ.get("ALPHAJUDGE_FOLDSEEK_PDB_DB", "").strip()
        eff_fs_db = env_fs if env_fs else None
    else:
        eff_fs_db = None

    if with_voroif:
        eff_voroif_mode = "on"
    elif voroif_mode is not None:
        eff_voroif_mode = voroif_mode.strip().lower()
    elif norm_mode == "slow":
        if voroif_runtime_available(voroif_dir):
            eff_voroif_mode = "on"
        else:
            if log_auto_fallbacks:
                logger.info(
                    "VoroIF-GNN-v2 runtime not available; leaving voroif_mode='off' in slow/thorough mode."
                )
            eff_voroif_mode = "off"
    else:
        eff_voroif_mode = "off"

    eff_ext_models = (external_models or "best").strip().lower()
    if eff_ext_models not in {"best", "all"}:
        raise ValueError(
            f"external_models must be 'best' or 'all', got {external_models!r}"
        )

    return ResolvedModeOptions(
        mode=norm_mode,
        models_to_analyse=norm_models,
        af2_structure=eff_af2_structure,
        sc_backend=eff_sc_backend,
        skip_biophysical_scores=eff_skip_biophys,
        skip_conservation=eff_skip_cons,
        skip_pae_png=eff_skip_png,
        rate4site_mode=eff_r4s_mode,
        foldseek_pdb_db=eff_fs_db,
        voroif_mode=eff_voroif_mode,
        external_models=eff_ext_models,
    )


def _select_models_for_run(run: Run, models_to_analyse: str) -> list[str]:
    norm = (models_to_analyse or "best").strip().lower()
    if norm == "best":
        return list(run.order[:1])
    if norm == "all":
        return list(run.order)
    if norm == "auto":
        if run.source == "af2":
            return list(run.order)
        if run.source == "af3":
            if getattr(run, "n_distinct_seeds", 1) > 1 and getattr(run, "best_per_seed", None):
                return list(run.best_per_seed)
            return list(run.order[:1])
        return list(run.order[:1])
    raise ValueError(
        f"models_to_analyse must be 'auto', 'best', or 'all', got {models_to_analyse!r}"
    )


def _float_or_nan(value) -> float:
    if value is None or isinstance(value, bool):
        return float("nan")
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def _normalize_msa_dirs(msa_dirs: Sequence[str | Path] | None) -> tuple[str, ...]:
    if not msa_dirs:
        return ()
    out: list[str] = []
    for entry in msa_dirs:
        if entry:
            rp = str(Path(entry).expanduser().resolve())
            if rp not in out:
                out.append(rp)
    return tuple(out)


def _resolve_executable_identity(bin_spec: str | Path | None, *, default_name: str = "") -> str:
    cand = str(bin_spec or default_name).strip()
    if not cand:
        return ""
    p = Path(cand).expanduser()
    if p.is_file():
        return str(p.resolve())
    found = shutil.which(cand)
    if found:
        return str(Path(found).resolve())
    return cand


def _build_scoring_settings(
    parser: BaseParser,
    options: ParseOptions,
    *,
    contact_thresh: float,
    pae_filter: float,
    models_to_analyse: str,
    ipsae_pae_cutoff: float,
    skip_biophysical_scores: bool,
    metascore_prior: float,
    sc_backend: str = "scasa",
    ccp4_sc_bin: str | Path = "sc",
    msa_dirs: Sequence[str | Path] | None = None,
    auto_features: bool = True,
    rate4site_mode: str = "off",
    rate4site_bin: str | Path | None = None,
    foldseek_pdb_db: str | Path | None = None,
    foldseek_bin: str | Path | None = None,
    voroif_mode: str = "off",
    voroif_dir: str | Path | None = None,
    mode: str = "standard",
    skip_conservation: bool = False,
    external_models: str = "best",
) -> cache.ScoringSettings:
    norm_mode = normalize_scoring_mode(mode)
    r4s_resolved = (
        None
        if skip_conservation
        else resolve_rate4site_binaries(rate4site_bin, mode=rate4site_mode)
    )
    r4s_str = str(r4s_resolved[0]) if r4s_resolved is not None else ""
    fs_str = str(resolve_foldseek_db_prefix(foldseek_pdb_db)) if foldseek_pdb_db else ""
    if fs_str:
        try:
            fs_bin_str = str(resolve_foldseek_binary(foldseek_bin))
        except FileNotFoundError:
            fs_bin_str = _resolve_executable_identity(
                foldseek_bin or os.environ.get("ALPHAJUDGE_FOLDSEEK_BIN"),
                default_name="foldseek",
            )
    else:
        fs_bin_str = ""
    ccp4_sc_str = (
        _resolve_executable_identity(ccp4_sc_bin, default_name="sc")
        if sc_backend == "ccp4" and not skip_biophysical_scores
        else ""
    )
    norm_vmode = (voroif_mode or "off").strip().lower()
    if norm_vmode not in {"off", "auto", "on"}:
        raise ValueError(f"voroif_mode must be 'off', 'auto', or 'on', got {voroif_mode!r}")
    voroif_on = (
        True
        if norm_vmode == "on"
        else (norm_vmode == "auto" and parser.name == "boltz2" and voroif_runtime_available(voroif_dir))
    )
    if voroif_on:
        resolved_vo = resolve_voroif_app_dir(voroif_dir)
        if resolved_vo is not None:
            voroif_dir_str = str(resolved_vo)
        elif voroif_dir:
            voroif_dir_str = str(Path(voroif_dir).expanduser().resolve())
        else:
            voroif_dir_str = os.environ.get("ALPHAJUDGE_VOROIF_DIR", "").strip()
    else:
        voroif_dir_str = ""
    return cache.ScoringSettings(
        contact_thresh=contact_thresh,
        pae_filter=pae_filter,
        models_to_analyse=models_to_analyse,
        ipsae_pae_cutoff=ipsae_pae_cutoff,
        skip_biophysical_scores=skip_biophysical_scores,
        metascore_prior=metascore_prior,
        parser_options=parser.cache_options(options),
        sc_backend=sc_backend,
        msa_dirs=() if skip_conservation else _normalize_msa_dirs(msa_dirs),
        rate4site_bin=r4s_str,
        foldseek_pdb_db=fs_str,
        voroif_enabled=voroif_on,
        ccp4_sc_bin=ccp4_sc_str,
        foldseek_bin=fs_bin_str,
        voroif_dir=voroif_dir_str,
        auto_features=False if skip_conservation else auto_features,
        mode=norm_mode,
        skip_conservation=skip_conservation,
        external_models=external_models,
    )


_PAE_PNG_UNAVAILABLE = "unavailable"


def _fails_pae_filter(avg_pae: float, pae_filter: float) -> bool:
    """Interfaces without PAE pass the default 100 A no-op cutoff, but fail restrictive cutoffs."""
    if math.isnan(avg_pae):
        return pae_filter < 100.0
    return avg_pae > pae_filter


def _write_pae_png(path: Path, confidence, chain_boundaries: list[float]) -> dict | None:
    """Rendering is optional output and must never invalidate scored rows."""
    if confidence.pae_matrix is None:
        path.unlink(missing_ok=True)
        return {"status": _PAE_PNG_UNAVAILABLE}
    try:
        result = render_pae_png(path, confidence.pae_matrix,
                                chain_boundaries=chain_boundaries, figsize=(8, 8))
        if result is None:
            logger.warning("PAE renderer produced no output for %s", path)
            return None
        fingerprint = cache.file_fingerprint(path)
        logger.info("wrote %s", path)
        return fingerprint
    except Exception:
        logger.exception("Could not create PAE heatmap %s", path)
        return None


def _png_is_current(path: Path, fingerprint: dict | None) -> bool:
    if isinstance(fingerprint, dict) and fingerprint.get("status") == _PAE_PNG_UNAVAILABLE:
        return not path.exists()
    try:
        return fingerprint == cache.file_fingerprint(path)
    except OSError:
        return False


def _render_model_pae(directory: Path, run: Run, model: str) -> dict | None:
    try:
        structure, confidence = run.load_model(model)
        _, _, indices = BaseParser._maps(structure)
        return _write_pae_png(directory / f"pae_{model}.png", confidence, chain_boundaries(indices))
    except Exception:
        logger.exception("Could not load PAE for %s in %s", model, directory)
        return None


def _ensure_pae_pngs(directory: Path, csv_path: Path, request: dict, *, af2_structure: str) -> None:
    """Repair optional plots; every failure leaves the scoring cache usable."""
    try:
        manifest = cache.read_manifest(csv_path)
        if manifest.get("request") != request:
            return  # A concurrent scoring run replaced the manifest.
        pngs = manifest.get("pae_pngs", {}).copy()
        missing = [model for model in manifest["models"]
                   if not _png_is_current(directory / f"pae_{model}.png", pngs.get(model))]
        if not missing:
            return
        run = pick_parser(directory).parse_run(directory, options=ParseOptions(af2_structure))
        for model in missing:
            pngs.pop(model, None)  # A failed repair must remain eligible for retry.
            fingerprint = _render_model_pae(directory, run, model)
            if fingerprint is not None:
                pngs[model] = fingerprint
        cache.update_pae_pngs(csv_path, request, pngs)
    except Exception:
        logger.exception("Could not refresh PAE heatmaps in %s; cached scores remain usable", directory)


def _interface_row(
    job: str,
    model: str,
    iface,
    confidence,
    global_score: float,
    skip_biophysical_scores: bool,
    *,
    backend: str = "",
    structure_file: str = "",
    interface_slot: str = "0_1",
    metascore_prior: float = DEFAULT_POSTERIOR_PRIOR,
    sc_backend: str = "scasa",
    ccp4_sc_bin: str | Path = "sc",
    conservation: InterfaceConservationResult | None = None,
    foldseek_remote_cotm: float = float("nan"),
    voroif_top30_pcad: float = float("nan"),
) -> dict:
    """One output CSV row for a scored interface."""
    pd2, _ = iface.pDockQ2()
    pair_iptm = iface.iptm_chainpair
    evo = conservation or InterfaceConservationResult(float("nan"), float("nan"), float("nan"))

    row = {
        "jobs": job,
        "model_used": model,
        "backend": backend,
        "structure_file": structure_file,
        "contact_thresh": iface.c.contact_thresh,
        "pae_filter": iface.c.pae_filter,
        "ipsae_pae_cutoff": iface.c.ipsae_pae_cutoff,
        "interface": iface.label,
        "interface_slot": interface_slot,
        "global_confidence_scope": confidence.global_confidence_scope,
        "iptm_scope": IPTM_SCOPE_CHAIN_PAIR if pair_iptm is not None else IPTM_SCOPE_GLOBAL,
        "iptm_ptm": _float_or_nan(confidence.iptm_ptm),
        "iptm": _float_or_nan(pair_iptm if pair_iptm is not None else confidence.iptm),
        "ptm": _float_or_nan(confidence.ptm),
        "confidence_score": _float_or_nan(confidence.confidence_score),
        "pDockQ/mpDockQ": global_score,
        "average_interface_pae": iface.average_interface_pae,
        "interface_average_plddt": iface.average_interface_plddt,
        "interface_num_intf_residues": iface.num_intf_residues,
        "interface_polar": iface.polar,
        "interface_hydrophobic": iface.hydrophobic,
        "interface_charged": iface.charged,
        "interface_contact_pairs": iface.contact_pairs,
        "interface_contact_prob_source": confidence.contact_prob_source or "",
        "interface_contact_prob_max": iface.contact_prob_max,
        "interface_contact_prob_top10_mean": iface.contact_prob_top10_mean,
        "interface_expected_contacts": iface.expected_contacts,
        "interface_actifptm_pgated": iface.actifptm_pgated,
        "interface_ccc": iface.ccc,
        "interface_score": iface.score_complex,
        "interface_pDockQ2": pd2,
        "interface_ipSAE": iface.ipsae(),
        "interface_LIS": iface.lis(),
        "interface_cLIS": iface.clis(),
        "interface_iLIS": iface.ilis(),
        "interface_henikoff_jsd_score": evo.henikoff_jsd_score,
        "interface_consurf_evo_score": evo.consurf_evo_score,
        "interface_neff_min": evo.neff_min,
        "interface_foldseek_remote_cotm": float(foldseek_remote_cotm),
        "interface_voroif_top30_pcad": float(voroif_top30_pcad),
    }
    if not skip_biophysical_scores:
        sc_val = (
            ccp4_shape_complementarity(iface.chain1, iface.chain2, sc_bin=ccp4_sc_bin)
            if sc_backend == "ccp4"
            else iface.sc
        )
        row.update({
            "interface_hb": iface.hb,
            "interface_sb": iface.sb,
            "interface_ss": iface.ss,
            "interface_sc": sc_val,
            "interface_area": iface.int_area,
            "interface_solv_en": iface.int_solv_en,
        })

    # Fisher v2 provenance & scores
    row["interface_meta_score"] = interface_meta_score(row)
    row["interface_meta_posterior"] = interface_meta_posterior(row, prior=metascore_prior)
    row["metascore_prior"] = metascore_prior
    components = meta_score_components(row)
    row["metascore_calibration"] = CALIBRATION_ID
    row["metascore_calibration_status"] = calibration_parameter_status(row)
    row["metascore_features"] = ";".join(components)
    row["metascore_feature_count"] = len(components)

    # MIT-clean Fisher negative-tail Metascore v4
    v4_components = meta_score_v4.meta_score_components(row)
    row["interface_meta_score_v4"] = meta_score_v4.interface_meta_score(row)
    row["interface_meta_posterior_v4"] = meta_score_v4.interface_meta_posterior(row, prior=metascore_prior)
    row["metascore_v4_regime"] = meta_score_v4.select_regime(row)
    row["metascore_v4_calibration"] = meta_score_v4.CALIBRATION_ID
    row["metascore_v4_features"] = ";".join(v4_components)
    row["metascore_v4_feature_count"] = len(v4_components)
    return row


def _annotate_within_run_consensus_columns(
    rows: list[dict],
    *,
    models_loaded: int,
    metascore_prior: float,
) -> None:
    """Group multi-model rows by canonical polymer chain slot and append 0.0-padded Hybrid H1 & BMA columns."""
    if not rows:
        return
    by_slot: dict[str, list[dict]] = {}
    for row in rows:
        slot_key = str(row.get("interface_slot") or "0_1")
        by_slot.setdefault(slot_key, []).append(row)

    total_m = max(1, int(models_loaded))
    for slot_key, slot_rows in by_slot.items():
        k_contacting = len(slot_rows)
        m_eff = max(total_m, k_contacting)
        sigs = {str(r.get("metascore_v4_features") or "") for r in slot_rows}
        raw_scores = [_float_or_nan(r.get("interface_meta_score_v4")) for r in slot_rows]
        raw_posts = [_float_or_nan(r.get("interface_meta_posterior_v4")) for r in slot_rows]

        if len(sigs) <= 1:
            if any(math.isfinite(s) for s in raw_scores):
                first_fin = next(s for s in raw_scores if math.isfinite(s))
                run_mean = hybrid_within_run_meta_v4(first_fin, raw_scores, first_fin, total_models=m_eff)
            else:
                run_mean = float("nan")
            if any(math.isfinite(p) for p in raw_posts):
                run_post = within_run_bma_posterior(raw_posts, total_models=m_eff, zero_score_posterior=0.0)
            else:
                run_post = float("nan")
        else:
            # Mixed-regime consensus (e.g. ranked_0 has +Foldseek/+VoroIF or +distogram while models 1..M-1 use Core)
            anchor_idx = max(
                range(k_contacting),
                key=lambda idx: (int(slot_rows[idx].get("metascore_v4_feature_count") or 0), -idx),
            )
            anchor_row = slot_rows[anchor_idx]
            missing_in_some = {
                col
                for col in _OPTIONAL_V4_RAW_COLS
                if not all(math.isfinite(_float_or_nan(r.get(col))) for r in slot_rows)
            }
            common_scores: list[float] = []
            common_posts: list[float] = []
            for r in slot_rows:
                r_common = {**r, **{col: float("nan") for col in missing_in_some}}
                common_scores.append(meta_score_v4.interface_meta_score(r_common))
                common_posts.append(
                    meta_score_v4.interface_meta_posterior(r_common, prior=metascore_prior)
                )

            best_score = _float_or_nan(anchor_row.get("interface_meta_score_v4"))
            best_common_score = common_scores[anchor_idx]
            if (
                math.isfinite(best_score)
                and math.isfinite(best_common_score)
                and all(math.isfinite(x) for x in common_scores)
            ):
                run_mean = hybrid_within_run_meta_v4(
                    best_score, common_scores, best_common_score, total_models=m_eff
                )
            else:
                run_mean = float(
                    aggregate_within_run_scores(raw_scores, total_models=m_eff, method="mean")
                )

            best_post = _float_or_nan(anchor_row.get("interface_meta_posterior_v4"))
            best_common_post = common_posts[anchor_idx]
            if (
                math.isfinite(best_post)
                and math.isfinite(best_common_post)
                and any(math.isfinite(x) for x in common_posts)
            ):
                run_post = hybrid_within_run_bma_posterior(
                    best_post,
                    common_posts,
                    best_common_post,
                    total_models=m_eff,
                    zero_score_posterior=0.0,
                )
            elif any(math.isfinite(p) for p in raw_posts):
                run_post = within_run_bma_posterior(
                    raw_posts, total_models=m_eff, zero_score_posterior=0.0
                )
            else:
                run_post = float("nan")

        for r in slot_rows:
            r["interface_slot"] = slot_key
            r["run_models_loaded"] = m_eff
            r["run_models_contacting"] = k_contacting
            r["interface_meta_score_v4_run_mean"] = run_mean
            r["interface_meta_posterior_v4_run"] = run_post


@dataclass
class _ScoredRun:
    rows: list[dict]
    models: list[str]
    complete: bool
    pae_pngs: dict
    models_loaded: int = 0
    chain_pair_slots: list[dict[str, str]] | None = None


def _score_run(
    d: Path,
    run: Run,
    settings: cache.ScoringSettings,
    *,
    skip_pae_png: bool,
    ccp4_sc_bin: str | Path = "sc",
    foldseek_bin: str | Path | None = None,
    voroif_dir: str | Path | None = None,
    external_threads: int = 1,
    precomputed_foldseek: dict[str, float] | None = None,
    precomputed_voroif: dict[str, float] | None = None,
) -> _ScoredRun:
    contact_thresh, pae_filter = settings.contact_thresh, settings.pae_filter
    ipsae_pae_cutoff = settings.ipsae_pae_cutoff
    skip_biophysical_scores = settings.skip_biophysical_scores
    models = _select_models_for_run(run, settings.models_to_analyse)
    ext_model_set = set(models[:1] if settings.external_models == "best" else models)
    job = d.resolve().name
    run_key_prefix = str(d.resolve())

    rows_by_model_idx: dict[int, list[dict]] = {}
    models_processed = 0
    total_interfaces = 0
    dropped_by_pae = 0
    complete = True
    pae_pngs = {}
    chain_msas: dict | None = None
    slot_default_labels: dict[tuple[int, int], str] = {}
    saw_polymer_chains = False

    fs_scores: dict[str, float] = dict(precomputed_foldseek) if precomputed_foldseek else {}
    vo_scores: dict[str, float] = dict(precomputed_voroif) if precomputed_voroif else {}
    r4s_mode = "on" if settings.rate4site_bin else "off"
    r4s_bin = settings.rate4site_bin or None

    def _build_model_rows(
        m: str,
        confidence,
        global_score: float,
        surviving: list[tuple[str, object, str]],
        *,
        run_ext_for_model: bool,
    ) -> list[dict]:
        nonlocal complete
        model_rows = []
        for ikey, iface, slot_str in surviving:
            evo_res = None
            if not settings.skip_conservation and chain_msas:
                msa1 = resolve_chain_msa(iface.chain1, chain_msas)
                msa2 = resolve_chain_msa(iface.chain2, chain_msas)
                if msa1 is not None and msa2 is not None:
                    evo_res = score_interface_conservation(
                        iface.chain1,
                        iface.chain2,
                        msa1,
                        msa2,
                        rate4site_bin=r4s_bin,
                        rate4site_mode=r4s_mode,
                    )
                    if evo_res.rate4site_failed:
                        complete = False
            fs_val = fs_scores.get(ikey, float("nan")) if run_ext_for_model else float("nan")
            vo_val = vo_scores.get(ikey, float("nan")) if run_ext_for_model else float("nan")
            if run_ext_for_model and settings.foldseek_pdb_db and math.isnan(fs_val):
                complete = False
            if run_ext_for_model and settings.voroif_enabled and math.isnan(vo_val):
                complete = False
            model_rows.append(
                _interface_row(
                    job,
                    m,
                    iface,
                    confidence,
                    global_score,
                    skip_biophysical_scores,
                    backend=run.source,
                    structure_file=run.structure_files.get(m, ""),
                    interface_slot=slot_str,
                    metascore_prior=settings.metascore_prior,
                    sc_backend=settings.sc_backend,
                    ccp4_sc_bin=ccp4_sc_bin,
                    conservation=evo_res,
                    foldseek_remote_cotm=fs_val,
                    voroif_top30_pcad=vo_val,
                )
            )
        return model_rows

    # Stream models immediately whenever no on-the-fly Foldseek/VoroIF batching is required;
    # only retain staged models when they still need a local external tool batch.
    staged_models: list[tuple[int, str, object, float, list[tuple[str, object, str]], bool]] = []
    ext_items_fs: list[tuple[str, list, list]] = []
    ext_items_vo: list[tuple[str, list, list]] = []

    for model_idx, m in enumerate(models):
        try:
            structure, confidence = run.load_model(m)
            comp = Complex(structure, confidence, contact_thresh, pae_filter, ipsae_pae_cutoff)
            total_interfaces += len(comp.interfaces)
            saw_polymer_chains = True

            cid_to_slot = {ch.id: idx for idx, ch in enumerate(comp._chains)}
            for i in range(len(comp._chains)):
                for j in range(i + 1, len(comp._chains)):
                    slot_default_labels.setdefault(
                        (i, j), f"{comp._chains[i].id}_{comp._chains[j].id}"
                    )

            if not settings.skip_conservation and chain_msas is None:
                chain_msas = discover_run_chain_msas(
                    d,
                    comp._chains,
                    msa_dirs=settings.msa_dirs,
                    auto_features=settings.auto_features,
                )

            global_score = (
                comp.mpDockQ
                if comp.num_chains > 2
                else (comp.interfaces[0].pDockQ if comp.interfaces else float("nan"))
            )

            run_ext_for_model = m in ext_model_set
            surviving: list[tuple[str, object, str]] = []
            needs_local_ext = False
            for iface in comp.interfaces:
                if iface.num_intf_residues == 0:
                    continue
                if _fails_pae_filter(iface.average_interface_pae, pae_filter):
                    dropped_by_pae += 1
                    continue
                s1 = cid_to_slot.get(iface._cid1_id, 0)
                s2 = cid_to_slot.get(iface._cid2_id, 1)
                slot_str = f"{min(s1, s2)}_{max(s1, s2)}"
                ikey = f"{run_key_prefix}::{m}::{iface.label}"
                surviving.append((ikey, iface, slot_str))
                if run_ext_for_model and settings.foldseek_pdb_db and ikey not in fs_scores:
                    ext_items_fs.append((ikey, iface.chain1, iface.chain2))
                    needs_local_ext = True
                if run_ext_for_model and settings.voroif_enabled and ikey not in vo_scores:
                    ext_items_vo.append((ikey, iface.chain1, iface.chain2))
                    needs_local_ext = True

            if not skip_pae_png:
                fingerprint = _write_pae_png(d / f"pae_{m}.png", confidence, comp.chain_boundaries)
                if fingerprint is not None:
                    pae_pngs[m] = fingerprint

            if needs_local_ext:
                staged_models.append(
                    (model_idx, m, confidence, global_score, surviving, run_ext_for_model)
                )
            else:
                rows_by_model_idx[model_idx] = _build_model_rows(
                    m,
                    confidence,
                    global_score,
                    surviving,
                    run_ext_for_model=run_ext_for_model,
                )
                models_processed += 1
                logger.info("processed model: %s via %s", m, run.source)
        except Exception:
            complete = False
            logger.exception("error processing model %s in %s", m, d)

    if ext_items_fs and settings.foldseek_pdb_db:
        try:
            fs_scores.update(
                score_foldseek_multimer_interfaces(
                    ext_items_fs,
                    settings.foldseek_pdb_db,
                    foldseek_bin=foldseek_bin,
                    threads=external_threads,
                )
            )
        except Exception:
            complete = False
            logger.exception("Foldseek-Multimer scoring failed in %s; leaving external column NaN", d)
    if ext_items_vo and settings.voroif_enabled:
        try:
            vo_scores.update(
                score_voroif_gnn_interfaces(
                    ext_items_vo,
                    voroif_dir=voroif_dir,
                    threads=external_threads,
                )
            )
        except Exception:
            complete = False
            logger.exception("VoroIF-GNN-v2 scoring failed in %s; leaving external column NaN", d)

    for model_idx, m, confidence, global_score, surviving, run_ext_for_model in staged_models:
        try:
            rows_by_model_idx[model_idx] = _build_model_rows(
                m,
                confidence,
                global_score,
                surviving,
                run_ext_for_model=run_ext_for_model,
            )
            models_processed += 1
            logger.info("processed model: %s via %s", m, run.source)
        except Exception:
            complete = False
            logger.exception("error scoring staged interfaces for model %s in %s", m, d)

    rows: list[dict] = []
    for idx in sorted(rows_by_model_idx):
        rows.extend(rows_by_model_idx[idx])

    _annotate_within_run_consensus_columns(
        rows,
        models_loaded=models_processed,
        metascore_prior=settings.metascore_prior,
    )

    if not rows:
        if models_processed == 0:
            reason = "no model could be loaded/processed"
        elif total_interfaces == 0:
            reason = (
                f"no inter-chain contacts within contact_thresh={contact_thresh} A "
                f"(chains have no detectable interface); try a larger --contact_thresh "
                f"or check that the model is actually a complex"
            )
        elif dropped_by_pae:
            reason = (
                f"all {dropped_by_pae} detected interface(s) were filtered out by "
                f"pae_filter={pae_filter}; try a larger --pae_filter"
            )
        else:
            reason = "all detected interfaces had zero interface residues"
        logger.warning("no interface rows for %s: %s", job, reason)

    chain_pair_slots = (
        [
            {"slot": f"{s[0]}_{s[1]}", "interface": lbl}
            for s, lbl in sorted(slot_default_labels.items())
        ]
        if saw_polymer_chains
        else None
    )
    return _ScoredRun(
        rows=rows,
        models=list(models),
        complete=complete,
        pae_pngs=pae_pngs,
        models_loaded=models_processed,
        chain_pair_slots=chain_pair_slots,
    )


def _publish_scores(
    d: Path,
    out: Path,
    run: Run,
    result: _ScoredRun,
    request: dict,
    settings: cache.ScoringSettings,
    cache_validation: str,
) -> None:
    """Publish rows and provenance without certifying another writer's CSV."""
    with cache.atomic_text(out) as f:
        if result.rows:
            w = csv.DictWriter(f, fieldnames=list(result.rows[0]))
            w.writeheader()
            w.writerows(result.rows)
        f.flush()
        csv_sha256 = cache.file_digest(Path(f.name))
    unchanged = request == cache.request_identity(
        d, out, cache_validation=cache_validation, settings=settings
    )
    cache.write_manifest(
        out,
        request,
        csv_sha256=csv_sha256,
        complete=result.complete and unchanged,
        backend=run.source,
        models=result.models,
        structure_files={m: run.structure_files[m] for m in result.models if m in run.structure_files},
        pae_pngs=result.pae_pngs,
        models_loaded=result.models_loaded,
        chain_pair_slots=result.chain_pair_slots,
    )
    logger.info("wrote %s", out)


def process(
    directory: str,
    contact_thresh: float,
    pae_filter: float,
    models_to_analyse: str = "best",
    ipsae_pae_cutoff: float = 10.0,
    *,
    mode: str = "standard",
    per_run_csv_name: str = "interfaces.csv",
    skip_pae_png: bool | None = None,
    skip_biophysical_scores: bool | None = None,
    skip_conservation: bool | None = None,
    external_models: str = "best",
    cache_validation: str = "stat",
    af2_structure: str | None = None,
    metascore_prior: float = DEFAULT_POSTERIOR_PRIOR,
    sc_backend: str | None = None,
    ccp4_sc_bin: str | Path = "sc",
    msa_dirs: Sequence[str | Path] | None = None,
    auto_features: bool = True,
    rate4site_mode: str | None = None,
    rate4site_bin: str | Path | None = None,
    foldseek_pdb_db: str | Path | None = None,
    foldseek_bin: str | Path | None = None,
    voroif_mode: str | None = None,
    voroif_dir: str | Path | None = None,
    external_threads: int = 1,
    precomputed_foldseek: dict[str, float] | None = None,
    precomputed_voroif: dict[str, float] | None = None,
    precomputed_request: dict | None = None,
) -> Path:
    resolved = resolve_mode_options(
        mode=mode,
        models_to_analyse=models_to_analyse,
        af2_structure=af2_structure,
        sc_backend=sc_backend,
        skip_biophysical_scores=skip_biophysical_scores,
        skip_conservation=skip_conservation,
        skip_pae_png=skip_pae_png,
        rate4site_mode=rate4site_mode,
        rate4site_bin=rate4site_bin,
        foldseek_pdb_db=foldseek_pdb_db,
        voroif_mode=voroif_mode,
        voroif_dir=voroif_dir,
        external_models=external_models,
        log_auto_fallbacks=True,
    )
    d = Path(directory)
    out = d / per_run_csv_name
    cache.manifest_path(out).unlink(missing_ok=True)
    parser = pick_parser(d)
    options = ParseOptions(resolved.af2_structure)
    settings = _build_scoring_settings(
        parser,
        options,
        contact_thresh=contact_thresh,
        pae_filter=pae_filter,
        models_to_analyse=resolved.models_to_analyse,
        ipsae_pae_cutoff=ipsae_pae_cutoff,
        skip_biophysical_scores=resolved.skip_biophysical_scores,
        metascore_prior=metascore_prior,
        sc_backend=resolved.sc_backend,
        ccp4_sc_bin=ccp4_sc_bin,
        msa_dirs=msa_dirs,
        auto_features=auto_features,
        rate4site_mode=resolved.rate4site_mode,
        rate4site_bin=rate4site_bin,
        foldseek_pdb_db=resolved.foldseek_pdb_db,
        foldseek_bin=foldseek_bin,
        voroif_mode=resolved.voroif_mode,
        voroif_dir=voroif_dir,
        mode=resolved.mode,
        skip_conservation=resolved.skip_conservation,
        external_models=resolved.external_models,
    )
    request = cache.request_identity(d, out, cache_validation=cache_validation, settings=settings)
    if precomputed_request is not None and precomputed_request != request:
        logger.info("inputs changed since external prebatch for %s; rescoring external features", d)
        precomputed_foldseek = None
        precomputed_voroif = None
    run = parser.parse_run(d, options=options)
    result = _score_run(
        d,
        run,
        settings,
        skip_pae_png=resolved.skip_pae_png,
        ccp4_sc_bin=ccp4_sc_bin,
        foldseek_bin=foldseek_bin,
        voroif_dir=voroif_dir,
        external_threads=external_threads,
        precomputed_foldseek=precomputed_foldseek,
        precomputed_voroif=precomputed_voroif,
    )
    _publish_scores(d, out, run, result, request, settings, cache_validation)
    return out


def _is_run_dir(d: Path) -> bool:
    try:
        pick_parser(d)
    except Exception:
        return False
    return True


def _discover_run_dirs(root: Path) -> list[Path]:
    """Walk a directory tree and collect directories that look like supported runs."""
    if not root.is_dir():
        return []
    candidates = [root, *(p for p in root.rglob("*") if p.is_dir())]
    runs = {p.resolve() for p in candidates if _is_run_dir(p)}
    return sorted(runs, key=lambda p: (len(p.parts), str(p)))


def _read_csv_rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _read_reusable_csv(path: Path, request: dict) -> list[dict] | None:
    """Return cached rows only when schema, inputs, options and software match."""
    if not cache.matches(path, request):
        logger.info("existing %s has absent or stale provenance; recomputing", path)
        return None
    rows = _read_csv_rows(path)
    if not rows:
        # Certified complete=True empty interfaces.csv (0-contact run matching csv_sha256) is a warm-cache hit.
        return []

    missing = sorted(_REQUIRED_CACHE_COLUMNS - set(rows[0]))
    if missing:
        logger.info(
            "existing %s is missing required column(s) %s; recomputing", path, ", ".join(missing)
        )
        return None
    return rows


def _build_run_summary_rows(
    d: Path,
    csv_path: Path,
    per_model_rows: list[dict],
    *,
    metascore_prior: float,
    contact_thresh: float,
    pae_filter: float,
    ipsae_pae_cutoff: float,
) -> list[dict]:
    manifest: dict = {}
    try:
        manifest = cache.read_manifest(csv_path)
    except Exception:
        manifest = {}

    resolved_d = d.resolve()
    job = resolved_d.name
    source_dir = str(resolved_d)
    backend = str(
        manifest.get("backend")
        or (per_model_rows[0].get("backend") if per_model_rows else "")
        or ""
    )
    manifest_models: list[str] = list(manifest.get("models") or [])
    structure_files: dict[str, str] = dict(manifest.get("structure_files") or {})

    raw_m_loaded = manifest.get("models_loaded")
    if raw_m_loaded is not None:
        m_loaded = int(raw_m_loaded)
    elif per_model_rows:
        m_loaded = int(
            per_model_rows[0].get("run_models_loaded")
            or len({str(r.get("model_used") or "") for r in per_model_rows})
        )
    else:
        m_loaded = len(manifest_models)

    has_slots_key = "chain_pair_slots" in manifest and manifest.get("chain_pair_slots") is not None
    if has_slots_key:
        slots_meta: list[dict[str, str]] = [dict(x) for x in manifest["chain_pair_slots"]]
    elif per_model_rows:
        seen_slots: dict[str, str] = {}
        for r in per_model_rows:
            sl = str(r.get("interface_slot") or "0_1")
            seen_slots.setdefault(sl, str(r.get("interface") or "A_B"))
        slots_meta = [{"slot": sl, "interface": lbl} for sl, lbl in seen_slots.items()]
    else:
        slots_meta = [{"slot": "0_1", "interface": "A_B"}]

    by_slot: dict[str, list[dict]] = {}
    for r in per_model_rows:
        sl = str(r.get("interface_slot") or "0_1")
        by_slot.setdefault(sl, []).append(r)
        if all(item.get("slot") != sl for item in slots_meta):
            slots_meta.append({"slot": sl, "interface": str(r.get("interface") or "A_B")})

    if not slots_meta and m_loaded == 0:
        slots_meta = [{"slot": "0_1", "interface": "A_B"}]

    is_custom_cutoffs = not (
        math.isclose(contact_thresh, 8.0, rel_tol=0.0, abs_tol=1e-9)
        and math.isclose(pae_filter, 100.0, rel_tol=0.0, abs_tol=1e-9)
        and math.isclose(ipsae_pae_cutoff, 10.0, rel_tol=0.0, abs_tol=1e-9)
    )

    out_rows: list[dict] = []
    for slot_info in slots_meta:
        slot_key = str(slot_info.get("slot") or "0_1")
        grp = by_slot.get(slot_key, [])
        if grp:
            k_contacting = len(grp)
            m_eff = max(m_loaded, k_contacting)
            best_idx, best_r = max(
                enumerate(grp),
                key=lambda item: (
                    _float_or_nan(item[1].get("interface_meta_score_v4"))
                    if math.isfinite(_float_or_nan(item[1].get("interface_meta_score_v4")))
                    else float("-inf"),
                    -item[0],
                ),
            )
            _ = best_idx
            m_scores = [_float_or_nan(r.get("interface_meta_score_v4")) for r in grp]
            w_sum = summarize_within_run_scores(m_scores, total_models=m_eff)
            run_mean = _float_or_nan(grp[0].get("interface_meta_score_v4_run_mean"))
            if not math.isfinite(run_mean):
                run_mean = w_sum.mean_score
            run_post = _float_or_nan(grp[0].get("interface_meta_posterior_v4_run"))
            out_rows.append({
                "jobs": str(best_r.get("jobs") or job),
                "source_dir": source_dir,
                "backend": str(best_r.get("backend") or backend),
                "interface_slot": slot_key,
                "interface": str(best_r.get("interface") or slot_info.get("interface") or "A_B"),
                "model_used": str(best_r.get("model_used") or ""),
                "structure_file": str(best_r.get("structure_file") or ""),
                "run_models_loaded": m_eff,
                "run_models_contacting": k_contacting,
                "interface_fraction": w_sum.interface_fraction,
                "interface_meta_score_v4_run_mean": run_mean,
                "interface_meta_posterior_v4_run": run_post,
                "interface_meta_score_v4_best": _float_or_nan(best_r.get("interface_meta_score_v4")),
                "interface_meta_score_v4_max": w_sum.max_score,
                "interface_meta_score_v4_std": w_sum.std_score,
                "metascore_prior": metascore_prior,
                "status": "ok",
            })
        else:
            first_model = manifest_models[0] if manifest_models else ""
            first_struct = structure_files.get(first_model, "") if first_model else ""
            if m_loaded > 0:
                run_mean = 0.0
                run_post = float("nan") if is_custom_cutoffs else 0.0
                best_s = 0.0
                max_s = 0.0
                std_s = 0.0
                status = "ok_zero_contacts"
            else:
                run_mean = float("nan")
                run_post = float("nan")
                best_s = float("nan")
                max_s = float("nan")
                std_s = float("nan")
                status = "error_no_models_loaded"
            out_rows.append({
                "jobs": job,
                "source_dir": source_dir,
                "backend": backend,
                "interface_slot": slot_key,
                "interface": str(slot_info.get("interface") or "A_B"),
                "model_used": first_model,
                "structure_file": first_struct,
                "run_models_loaded": m_loaded,
                "run_models_contacting": 0,
                "interface_fraction": 0.0,
                "interface_meta_score_v4_run_mean": run_mean,
                "interface_meta_posterior_v4_run": run_post,
                "interface_meta_score_v4_best": best_s,
                "interface_meta_score_v4_max": max_s,
                "interface_meta_score_v4_std": std_s,
                "metascore_prior": metascore_prior,
                "status": status,
            })
    return out_rows


def _process_one_run_full(
    d_str: str,
    contact_thresh: float,
    pae_filter: float,
    models_to_analyse: str,
    summary_csv: str | None,
    ipsae_pae_cutoff: float,
    force_recompute: bool,
    per_run_csv_name: str,
    skip_pae_png: bool | None,
    skip_biophysical_scores: bool | None,
    write_per_run_report: bool = False,
    cache_validation: str = "stat",
    af2_structure: str | None = None,
    metascore_prior: float = DEFAULT_POSTERIOR_PRIOR,
    sc_backend: str | None = None,
    ccp4_sc_bin: str | Path = "sc",
    msa_dirs: Sequence[str | Path] | None = None,
    auto_features: bool = True,
    rate4site_mode: str | None = None,
    rate4site_bin: str | Path | None = None,
    foldseek_pdb_db: str | Path | None = None,
    foldseek_bin: str | Path | None = None,
    voroif_mode: str | None = None,
    voroif_dir: str | Path | None = None,
    external_threads: int = 1,
    precomputed_foldseek: dict[str, float] | None = None,
    precomputed_voroif: dict[str, float] | None = None,
    precomputed_request: dict | None = None,
    *,
    mode: str = "standard",
    skip_conservation: bool | None = None,
    external_models: str = "best",
    collect_run_summary: bool = False,
) -> tuple[str, list[dict], list[dict]]:
    resolved = resolve_mode_options(
        mode=mode,
        models_to_analyse=models_to_analyse,
        af2_structure=af2_structure,
        sc_backend=sc_backend,
        skip_biophysical_scores=skip_biophysical_scores,
        skip_conservation=skip_conservation,
        skip_pae_png=skip_pae_png,
        rate4site_mode=rate4site_mode,
        rate4site_bin=rate4site_bin,
        foldseek_pdb_db=foldseek_pdb_db,
        voroif_mode=voroif_mode,
        voroif_dir=voroif_dir,
        external_models=external_models,
        log_auto_fallbacks=False,
    )
    d = Path(d_str)
    csv_path = d / per_run_csv_name

    rows = None
    request = None
    if csv_path.exists() and not force_recompute:
        try:
            parser = pick_parser(d)
            options = ParseOptions(resolved.af2_structure)
            settings = _build_scoring_settings(
                parser,
                options,
                contact_thresh=contact_thresh,
                pae_filter=pae_filter,
                models_to_analyse=resolved.models_to_analyse,
                ipsae_pae_cutoff=ipsae_pae_cutoff,
                skip_biophysical_scores=resolved.skip_biophysical_scores,
                metascore_prior=metascore_prior,
                sc_backend=resolved.sc_backend,
                ccp4_sc_bin=ccp4_sc_bin,
                msa_dirs=msa_dirs,
                auto_features=auto_features,
                rate4site_mode=resolved.rate4site_mode,
                rate4site_bin=rate4site_bin,
                foldseek_pdb_db=resolved.foldseek_pdb_db,
                foldseek_bin=foldseek_bin,
                voroif_mode=resolved.voroif_mode,
                voroif_dir=voroif_dir,
                mode=resolved.mode,
                skip_conservation=resolved.skip_conservation,
                external_models=resolved.external_models,
            )
            request = cache.request_identity(
                d, csv_path, settings=settings, cache_validation=cache_validation
            )
            rows = _read_reusable_csv(csv_path, request)
        except Exception as e:
            logger.warning("could not reuse %s; recomputing: %s", csv_path, e)
        if rows is not None and summary_csv is not None:
            logger.info("reused existing %s for aggregation", csv_path)
        elif rows is not None:
            logger.info("reused existing %s; skipping recompute", csv_path)

    if rows is None:
        csv_path = process(
            d_str,
            contact_thresh,
            pae_filter,
            resolved.models_to_analyse,
            ipsae_pae_cutoff,
            mode=resolved.mode,
            per_run_csv_name=per_run_csv_name,
            skip_pae_png=resolved.skip_pae_png,
            skip_biophysical_scores=resolved.skip_biophysical_scores,
            skip_conservation=resolved.skip_conservation,
            external_models=resolved.external_models,
            cache_validation=cache_validation,
            af2_structure=resolved.af2_structure,
            metascore_prior=metascore_prior,
            sc_backend=resolved.sc_backend,
            ccp4_sc_bin=ccp4_sc_bin,
            msa_dirs=msa_dirs,
            auto_features=auto_features,
            rate4site_mode=resolved.rate4site_mode,
            rate4site_bin=rate4site_bin,
            foldseek_pdb_db=resolved.foldseek_pdb_db,
            foldseek_bin=foldseek_bin,
            voroif_mode=resolved.voroif_mode,
            voroif_dir=voroif_dir,
            external_threads=external_threads,
            precomputed_foldseek=precomputed_foldseek,
            precomputed_voroif=precomputed_voroif,
            precomputed_request=precomputed_request,
        )
    elif not resolved.skip_pae_png and request is not None:
        _ensure_pae_pngs(d, csv_path, request, af2_structure=resolved.af2_structure)

    if write_per_run_report:
        try:
            generate_per_run_report(d, csv_name=per_run_csv_name)
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("per-run report failed for %s: %s", d, e)

    need_rows = (summary_csv is not None) or collect_run_summary
    if not need_rows:
        return d_str, [], []
    if rows is None:
        try:
            rows = _read_csv_rows(csv_path)
        except Exception as e:
            logger.error("failed reading %s for aggregation: %s", csv_path, e)
            rows = []

    source_dir = str(d.resolve())
    for r in rows:
        r.setdefault("source_dir", source_dir)

    run_summary_rows = (
        _build_run_summary_rows(
            d,
            csv_path,
            rows,
            metascore_prior=metascore_prior,
            contact_thresh=contact_thresh,
            pae_filter=pae_filter,
            ipsae_pae_cutoff=ipsae_pae_cutoff,
        )
        if collect_run_summary
        else []
    )
    summary_rows = rows if summary_csv is not None else []
    return d_str, summary_rows, run_summary_rows


def _process_one_run(
    d_str: str,
    contact_thresh: float,
    pae_filter: float,
    models_to_analyse: str = "best",
    summary_csv: str | None = None,
    ipsae_pae_cutoff: float = 10.0,
    force_recompute: bool = False,
    per_run_csv_name: str = "interfaces.csv",
    skip_pae_png: bool | None = None,
    skip_biophysical_scores: bool | None = None,
    write_per_run_report: bool = False,
    cache_validation: str = "stat",
    af2_structure: str | None = None,
    metascore_prior: float = DEFAULT_POSTERIOR_PRIOR,
    sc_backend: str | None = None,
    ccp4_sc_bin: str | Path = "sc",
    msa_dirs: Sequence[str | Path] | None = None,
    auto_features: bool = True,
    rate4site_mode: str | None = None,
    rate4site_bin: str | Path | None = None,
    foldseek_pdb_db: str | Path | None = None,
    foldseek_bin: str | Path | None = None,
    voroif_mode: str | None = None,
    voroif_dir: str | Path | None = None,
    external_threads: int = 1,
    precomputed_foldseek: dict[str, float] | None = None,
    precomputed_voroif: dict[str, float] | None = None,
    precomputed_request: dict | None = None,
    *,
    mode: str = "standard",
    skip_conservation: bool | None = None,
    external_models: str = "best",
) -> tuple[str, list[dict]]:
    """
    Worker: process a single run dir (or reuse its per-run CSV) and return
    (run_dir, rows_for_summary); rows are only collected when summary_csv is set.
    """
    d_out, summary_rows, _ = _process_one_run_full(
        d_str,
        contact_thresh,
        pae_filter,
        models_to_analyse,
        summary_csv,
        ipsae_pae_cutoff,
        force_recompute,
        per_run_csv_name,
        skip_pae_png,
        skip_biophysical_scores,
        write_per_run_report=write_per_run_report,
        cache_validation=cache_validation,
        af2_structure=af2_structure,
        metascore_prior=metascore_prior,
        sc_backend=sc_backend,
        ccp4_sc_bin=ccp4_sc_bin,
        msa_dirs=msa_dirs,
        auto_features=auto_features,
        rate4site_mode=rate4site_mode,
        rate4site_bin=rate4site_bin,
        foldseek_pdb_db=foldseek_pdb_db,
        foldseek_bin=foldseek_bin,
        voroif_mode=voroif_mode,
        voroif_dir=voroif_dir,
        external_threads=external_threads,
        precomputed_foldseek=precomputed_foldseek,
        precomputed_voroif=precomputed_voroif,
        precomputed_request=precomputed_request,
        mode=mode,
        skip_conservation=skip_conservation,
        external_models=external_models,
        collect_run_summary=False,
    )
    return d_out, summary_rows


def _iptm_sort_key(row: dict) -> float:
    try:
        val = float(row.get("iptm"))
    except (TypeError, ValueError):
        return float("-inf")
    return val if val == val else float("-inf")


def _load_structure_only_for_prebatch(
    d: Path,
    run: Run,
    model: str,
    options: ParseOptions,
):
    """Load only 3D coordinates for ``model`` without unpickling AF2 distograms or parsing PAE JSONs."""
    load_struct_fn = getattr(run, "load_structure", None)
    if callable(load_struct_fn):
        return load_struct_fn(model)
    if model in run.structure_files:
        rel = Path(run.structure_files[model])
        target = rel if rel.is_absolute() else (d / rel)
        return BaseParser._load_structure(str(target))
    if run.source == "af2":
        rank = run.order.index(model) if model in run.order else None
        sp = Path(BaseParser._guess_struct(d, model, rank, options=options))
        run.structure_files[model] = str(sp.relative_to(d))
        return BaseParser._load_structure(str(sp))
    if run.source == "af3":
        ranking_file = AF3Parser._ranking_scores_file(d)
        job_prefix = AF3Parser._job_prefix_from_ranking_file(ranking_file) if ranking_file else None
        is_best = bool(run.order and model == run.order[0])
        sp = Path(AF3Parser._guess_af3_struct(d, model, job_prefix, is_best))
        run.structure_files[model] = str(sp.relative_to(d))
        return BaseParser._load_structure(str(sp))
    structure, _ = run.load_model(model)
    return structure


def _prebatch_external_scores(
    run_dirs: Sequence[Path],
    *,
    contact_thresh: float,
    pae_filter: float,
    models_to_analyse: str,
    ipsae_pae_cutoff: float,
    force_recompute: bool,
    per_run_csv_name: str,
    skip_biophysical_scores: bool,
    cache_validation: str,
    af2_structure: str,
    metascore_prior: float,
    sc_backend: str,
    ccp4_sc_bin: str | Path,
    msa_dirs: Sequence[str | Path] | None,
    auto_features: bool,
    rate4site_mode: str,
    rate4site_bin: str | Path | None,
    foldseek_pdb_db: str | Path | None,
    foldseek_bin: str | Path | None,
    voroif_mode: str,
    voroif_dir: str | Path | None,
    threads: int,
    mode: str = "standard",
    skip_conservation: bool = False,
    external_models: str = "best",
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]], dict[str, dict]]:
    """Batch Foldseek-Multimer and VoroIF-GNN-v2 across cache-miss runs using structure-only coordinate loads."""
    want_fs = bool(foldseek_pdb_db)
    norm_vmode = (voroif_mode or "off").strip().lower()
    want_vo_any = norm_vmode == "on" or (norm_vmode == "auto" and voroif_runtime_available(voroif_dir))
    if not want_fs and not want_vo_any:
        return {}, {}, {}

    fs_items: list[tuple[str, list, list]] = []
    vo_items: list[tuple[str, list, list]] = []
    ikey_to_run: dict[str, str] = {}
    pre_req_by_run: dict[str, dict] = {}
    options = ParseOptions(af2_structure)

    for d in run_dirs:
        try:
            parser = pick_parser(d)
            settings = _build_scoring_settings(
                parser,
                options,
                contact_thresh=contact_thresh,
                pae_filter=pae_filter,
                models_to_analyse=models_to_analyse,
                ipsae_pae_cutoff=ipsae_pae_cutoff,
                skip_biophysical_scores=skip_biophysical_scores,
                metascore_prior=metascore_prior,
                sc_backend=sc_backend,
                ccp4_sc_bin=ccp4_sc_bin,
                msa_dirs=msa_dirs,
                auto_features=auto_features,
                rate4site_mode=rate4site_mode,
                rate4site_bin=rate4site_bin,
                foldseek_pdb_db=foldseek_pdb_db,
                foldseek_bin=foldseek_bin,
                voroif_mode=voroif_mode,
                voroif_dir=voroif_dir,
                mode=mode,
                skip_conservation=skip_conservation,
                external_models=external_models,
            )
            csv_path = d / per_run_csv_name
            req = cache.request_identity(d, csv_path, settings=settings, cache_validation=cache_validation)
            if csv_path.exists() and not force_recompute:
                if _read_reusable_csv(csv_path, req) is not None:
                    continue
            if not settings.foldseek_pdb_db and not settings.voroif_enabled:
                continue
            prefix = str(d.resolve())
            pre_req_by_run[prefix] = req
            run = parser.parse_run(d, options=options)
            all_models = _select_models_for_run(run, settings.models_to_analyse)
            ext_models = all_models[:1] if settings.external_models == "best" else all_models
            for m in ext_models:
                if pae_filter < 100.0:
                    structure, confidence = run.load_model(m)
                else:
                    structure = _load_structure_only_for_prebatch(d, run, m, options)
                    confidence = Confidence(
                        pae_matrix=None,
                        max_pae=float("nan"),
                        iptm=None,
                        ptm=None,
                        iptm_ptm=None,
                        confidence_score=None,
                        plddt_residue=[],
                        source_backend=run.source,
                    )
                comp = Complex(structure, confidence, contact_thresh, pae_filter, ipsae_pae_cutoff)
                for iface in comp.interfaces:
                    if iface.num_intf_residues == 0 or _fails_pae_filter(iface.average_interface_pae, pae_filter):
                        continue
                    ikey = f"{prefix}::{m}::{iface.label}"
                    ikey_to_run[ikey] = prefix
                    if settings.foldseek_pdb_db:
                        fs_items.append((ikey, iface.chain1, iface.chain2))
                    if settings.voroif_enabled:
                        vo_items.append((ikey, iface.chain1, iface.chain2))
        except Exception:
            logger.debug("skipping pre-batch staging for %s; worker will handle directly", d)

    fs_by_run: dict[str, dict[str, float]] = {}
    if fs_items and foldseek_pdb_db:
        try:
            fs_all = score_foldseek_multimer_interfaces(
                fs_items, foldseek_pdb_db, foldseek_bin=foldseek_bin, threads=threads  # type: ignore[arg-type]
            )
            for ikey, val in fs_all.items():
                rk = ikey_to_run.get(ikey)
                if rk is not None:
                    fs_by_run.setdefault(rk, {})[ikey] = val
        except Exception:
            logger.warning("Prebatched Foldseek-Multimer failed; workers will retry per run", exc_info=True)

    vo_by_run: dict[str, dict[str, float]] = {}
    if vo_items:
        try:
            vo_all = score_voroif_gnn_interfaces(vo_items, voroif_dir=voroif_dir, threads=threads)
            for ikey, val in vo_all.items():
                rk = ikey_to_run.get(ikey)
                if rk is not None:
                    vo_by_run.setdefault(rk, {})[ikey] = val
        except Exception:
            logger.warning("Prebatched VoroIF-GNN-v2 failed; workers will retry per run", exc_info=True)

    return fs_by_run, vo_by_run, pre_req_by_run


def _default_consensus_out_path(summary_path: str | Path) -> Path:
    p = Path(summary_path).expanduser().resolve()
    if p.suffix.lower() == ".csv":
        return p.with_suffix(".consensus.csv")
    return p.with_name(p.name + ".consensus.csv")


def _score_batch_runs(
    run_dirs: Sequence[Path],
    *,
    resolved: ResolvedModeOptions,
    contact_thresh: float,
    pae_filter: float,
    summary_csv: str | None,
    cores: int,
    ipsae_pae_cutoff: float,
    force_recompute: bool,
    per_run_csv_name: str,
    write_per_run_report: bool,
    cache_validation: str,
    metascore_prior: float,
    ccp4_sc_bin: str | Path,
    msa_dirs: Sequence[str | Path] | None,
    auto_features: bool,
    rate4site_bin: str | Path | None,
    foldseek_bin: str | Path | None,
    voroif_dir: str | Path | None,
    collect_run_summary: bool,
) -> tuple[list[dict], list[dict]]:
    if not run_dirs:
        return [], []

    requested_threads = (os.cpu_count() or 1) if cores <= 0 else cores
    worker_cores = min(requested_threads, len(run_dirs))

    pre_fs_by_run: dict[str, dict[str, float]] = {}
    pre_vo_by_run: dict[str, dict[str, float]] = {}
    pre_req_by_run: dict[str, dict] = {}
    if len(run_dirs) > 1 and (resolved.foldseek_pdb_db or resolved.voroif_mode != "off"):
        pre_fs_by_run, pre_vo_by_run, pre_req_by_run = _prebatch_external_scores(
            list(run_dirs),
            contact_thresh=contact_thresh,
            pae_filter=pae_filter,
            models_to_analyse=resolved.models_to_analyse,
            ipsae_pae_cutoff=ipsae_pae_cutoff,
            force_recompute=force_recompute,
            per_run_csv_name=per_run_csv_name,
            skip_biophysical_scores=resolved.skip_biophysical_scores,
            cache_validation=cache_validation,
            af2_structure=resolved.af2_structure,
            metascore_prior=metascore_prior,
            sc_backend=resolved.sc_backend,
            ccp4_sc_bin=ccp4_sc_bin,
            msa_dirs=msa_dirs,
            auto_features=auto_features,
            rate4site_mode=resolved.rate4site_mode,
            rate4site_bin=rate4site_bin,
            foldseek_pdb_db=resolved.foldseek_pdb_db,
            foldseek_bin=foldseek_bin,
            voroif_mode=resolved.voroif_mode,
            voroif_dir=voroif_dir,
            threads=requested_threads,
            mode=resolved.mode,
            skip_conservation=resolved.skip_conservation,
            external_models=resolved.external_models,
        )

    per_worker_threads = requested_threads if worker_cores == 1 else 1
    worker = partial(
        _process_one_run_full,
        contact_thresh=contact_thresh,
        pae_filter=pae_filter,
        models_to_analyse=resolved.models_to_analyse,
        summary_csv=summary_csv,
        ipsae_pae_cutoff=ipsae_pae_cutoff,
        force_recompute=force_recompute,
        per_run_csv_name=per_run_csv_name,
        skip_pae_png=resolved.skip_pae_png,
        skip_biophysical_scores=resolved.skip_biophysical_scores,
        write_per_run_report=write_per_run_report,
        cache_validation=cache_validation,
        af2_structure=resolved.af2_structure,
        metascore_prior=metascore_prior,
        sc_backend=resolved.sc_backend,
        ccp4_sc_bin=ccp4_sc_bin,
        msa_dirs=msa_dirs,
        auto_features=auto_features,
        rate4site_mode=resolved.rate4site_mode,
        rate4site_bin=rate4site_bin,
        foldseek_pdb_db=resolved.foldseek_pdb_db,
        foldseek_bin=foldseek_bin,
        voroif_mode=resolved.voroif_mode,
        voroif_dir=voroif_dir,
        external_threads=per_worker_threads,
        mode=resolved.mode,
        skip_conservation=resolved.skip_conservation,
        external_models=resolved.external_models,
        collect_run_summary=collect_run_summary,
    )

    aggregated_rows: list[dict] = []
    run_summary_rows: list[dict] = []
    logger.info("Processing %s runs with %s cores", len(run_dirs), worker_cores)
    if worker_cores == 1:
        for d in run_dirs:
            rk = str(d)
            try:
                _, s_rows, rs_rows = worker(
                    rk,
                    precomputed_foldseek=pre_fs_by_run.get(rk),
                    precomputed_voroif=pre_vo_by_run.get(rk),
                    precomputed_request=pre_req_by_run.get(rk),
                )
                aggregated_rows.extend(s_rows)
                run_summary_rows.extend(rs_rows)
            except Exception:
                logger.exception("failed processing %s", d)
    else:
        with ProcessPoolExecutor(max_workers=worker_cores) as ex:
            futures = [
                ex.submit(
                    worker,
                    str(d),
                    precomputed_foldseek=pre_fs_by_run.get(str(d)),
                    precomputed_voroif=pre_vo_by_run.get(str(d)),
                    precomputed_request=pre_req_by_run.get(str(d)),
                )
                for d in run_dirs
            ]
            for fut in as_completed(futures):
                try:
                    _, s_rows, rs_rows = fut.result()
                    aggregated_rows.extend(s_rows)
                    run_summary_rows.extend(rs_rows)
                except Exception:
                    logger.exception("worker failed")

    return aggregated_rows, run_summary_rows


def process_many(
    paths: list[str],
    contact_thresh: float,
    pae_filter: float,
    models_to_analyse: str = "best",
    recursive: bool = False,
    summary_csv: str | None = None,
    cores: int = 1,
    ipsae_pae_cutoff: float = 10.0,
    force_recompute: bool = False,
    per_run_csv_name: str = "interfaces.csv",
    skip_pae_png: bool | None = None,
    skip_biophysical_scores: bool | None = None,
    write_per_run_report: bool = False,
    cache_validation: str = "stat",
    af2_structure: str | None = None,
    metascore_prior: float = DEFAULT_POSTERIOR_PRIOR,
    sc_backend: str | None = None,
    ccp4_sc_bin: str | Path = "sc",
    msa_dirs: Sequence[str | Path] | None = None,
    auto_features: bool = True,
    rate4site_mode: str | None = None,
    rate4site_bin: str | Path | None = None,
    foldseek_pdb_db: str | Path | None = None,
    foldseek_bin: str | Path | None = None,
    voroif_mode: str | None = None,
    voroif_dir: str | Path | None = None,
    *,
    mode: str = "standard",
    skip_conservation: bool | None = None,
    external_models: str = "best",
    run_summary_csv: str | Path | None = None,
    triage_top_fraction: float | None = None,
    consensus_with: str | Path | Sequence[str | Path] | None = None,
    consensus_out: str | Path | None = None,
    consensus_method: str = "mean",
) -> Path | None:
    """
    Process one or more directories. Optionally recurse into nested directories
    to find supported runs. If summary_csv is provided, aggregate all per-run
    interface rows into a single CSV at that path and return it.
    """
    if not paths:
        logger.warning("no input paths provided")
        return None
    if triage_top_fraction is not None:
        tf = _float_or_nan(triage_top_fraction)
        if not (math.isfinite(tf) and 0.0 <= tf <= 1.0):
            raise ValueError(
                f"triage_top_fraction must lie in [0.0, 1.0], got {triage_top_fraction!r}"
            )

    resolved = resolve_mode_options(
        mode=mode,
        models_to_analyse=models_to_analyse,
        af2_structure=af2_structure,
        sc_backend=sc_backend,
        skip_biophysical_scores=skip_biophysical_scores,
        skip_conservation=skip_conservation,
        skip_pae_png=skip_pae_png,
        rate4site_mode=rate4site_mode,
        rate4site_bin=rate4site_bin,
        foldseek_pdb_db=foldseek_pdb_db,
        voroif_mode=voroif_mode,
        voroif_dir=voroif_dir,
        external_models=external_models,
        log_auto_fallbacks=True,
    )

    has_consensus = bool(
        consensus_with
        and (
            isinstance(consensus_with, (str, Path))
            or any(bool(x) for x in consensus_with)
        )
    )
    need_run_summary = (
        run_summary_csv is not None
        or triage_top_fraction is not None
        or has_consensus
    )

    run_dirs: dict[Path, None] = {}
    primary_csv_rows: list[dict] = []
    for p in paths:
        rp = Path(p).expanduser().resolve()
        if not rp.exists():
            logger.warning("path does not exist: %s", rp)
        elif has_consensus and rp.is_file() and rp.suffix.lower() == ".csv":
            loaded = _read_csv_rows(rp)
            for row in loaded:
                row.setdefault("source_dir", str(rp.parent))
            primary_csv_rows.extend(loaded)
        elif recursive and rp.is_dir():
            run_dirs.update(dict.fromkeys(_discover_run_dirs(rp)))
        elif _is_run_dir(rp):
            run_dirs[rp] = None
        else:
            logger.warning(
                "no supported run detected at %s (use --recursive to search within)", rp
            )

    if not run_dirs and not primary_csv_rows:
        logger.warning("no runnable directories found")
        return None

    aggregated_rows, run_summary_rows = _score_batch_runs(
        list(run_dirs),
        resolved=resolved,
        contact_thresh=contact_thresh,
        pae_filter=pae_filter,
        summary_csv=summary_csv,
        cores=cores,
        ipsae_pae_cutoff=ipsae_pae_cutoff,
        force_recompute=force_recompute,
        per_run_csv_name=per_run_csv_name,
        write_per_run_report=write_per_run_report,
        cache_validation=cache_validation,
        metascore_prior=metascore_prior,
        ccp4_sc_bin=ccp4_sc_bin,
        msa_dirs=msa_dirs,
        auto_features=auto_features,
        rate4site_bin=rate4site_bin,
        foldseek_bin=foldseek_bin,
        voroif_dir=voroif_dir,
        collect_run_summary=need_run_summary,
    )

    if run_summary_rows:
        def _rs_sort_key(r: dict) -> tuple[float, str, str]:
            sv = _float_or_nan(r.get("interface_meta_score_v4_run_mean"))
            return (
                -(sv if math.isfinite(sv) else float("-inf")),
                str(r.get("jobs") or ""),
                str(r.get("interface_slot") or ""),
            )

        run_summary_rows.sort(key=_rs_sort_key)
        if triage_top_fraction is not None:
            scores_vec = [
                _float_or_nan(r.get("interface_meta_score_v4_run_mean"))
                for r in run_summary_rows
            ]
            triage_mask = select_adaptive_followup(
                scores_vec,
                top_fraction=float(triage_top_fraction),
                high_certainty_cutoff=None,
            )
            for r, sel in zip(run_summary_rows, triage_mask):
                r["triage_stage2_selected"] = bool(sel)

    if run_summary_csv is not None:
        rs_path = Path(run_summary_csv).expanduser().resolve()
        rs_path.parent.mkdir(parents=True, exist_ok=True)
        rs_fields = list(_RUN_SUMMARY_FIELDNAMES)
        if triage_top_fraction is not None:
            rs_fields.append("triage_stage2_selected")
        for row in run_summary_rows:
            for k in row:
                if k not in rs_fields:
                    rs_fields.append(k)
        with rs_path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=rs_fields, restval="")
            w.writeheader()
            w.writerows(run_summary_rows)
        logger.info("wrote run summary %s (%s rows)", rs_path, len(run_summary_rows))

    if has_consensus:
        partner_specs = (
            [consensus_with]
            if isinstance(consensus_with, (str, Path))
            else [x for x in (consensus_with or ()) if x]
        )
        partner_rows: list[dict] = []
        partner_run_dirs: dict[Path, None] = {}
        for p_spec in partner_specs:
            pp = Path(p_spec).expanduser().resolve()
            if not pp.exists():
                raise FileNotFoundError(f"Consensus partner path does not exist: {pp}")
            if pp.is_file():
                loaded_p = _read_csv_rows(pp)
                for row in loaded_p:
                    row.setdefault("source_dir", str(pp.parent))
                partner_rows.extend(loaded_p)
            elif pp.is_dir():
                if not recursive and _is_run_dir(pp):
                    partner_run_dirs[pp] = None
                else:
                    partner_run_dirs.update(dict.fromkeys(_discover_run_dirs(pp)))

        if partner_run_dirs:
            # Partner may use a different backend (e.g. AF2 partner for AF3 primary); ensure auto af2_structure applies cleanly.
            partner_resolved = resolve_mode_options(
                mode=resolved.mode,
                models_to_analyse=resolved.models_to_analyse,
                af2_structure=af2_structure,
                sc_backend=resolved.sc_backend,
                skip_biophysical_scores=resolved.skip_biophysical_scores,
                skip_conservation=resolved.skip_conservation,
                skip_pae_png=resolved.skip_pae_png,
                rate4site_mode=resolved.rate4site_mode,
                rate4site_bin=rate4site_bin,
                foldseek_pdb_db=resolved.foldseek_pdb_db,
                voroif_mode=resolved.voroif_mode,
                voroif_dir=voroif_dir,
                external_models=resolved.external_models,
                log_auto_fallbacks=False,
            )
            _, scored_partner_rs = _score_batch_runs(
                list(partner_run_dirs),
                resolved=partner_resolved,
                contact_thresh=contact_thresh,
                pae_filter=pae_filter,
                summary_csv=None,
                cores=cores,
                ipsae_pae_cutoff=ipsae_pae_cutoff,
                force_recompute=force_recompute,
                per_run_csv_name=per_run_csv_name,
                write_per_run_report=False,
                cache_validation=cache_validation,
                metascore_prior=metascore_prior,
                ccp4_sc_bin=ccp4_sc_bin,
                msa_dirs=msa_dirs,
                auto_features=auto_features,
                rate4site_bin=rate4site_bin,
                foldseek_bin=foldseek_bin,
                voroif_dir=voroif_dir,
                collect_run_summary=True,
            )
            partner_rows.extend(scored_partner_rs)

        primary_for_consensus = [*run_summary_rows, *primary_csv_rows]
        paired_rows = pair_consensus_summaries(
            primary_for_consensus,
            partner_rows,
            prior=metascore_prior,
            method=consensus_method,
            compute_jaccard=True,
        )
        if consensus_out is not None:
            cons_path = Path(consensus_out).expanduser().resolve()
        elif summary_csv is not None:
            cons_path = _default_consensus_out_path(summary_csv)
        elif run_summary_csv is not None:
            cons_path = _default_consensus_out_path(run_summary_csv)
        else:
            first_p = Path(paths[0]).expanduser().resolve()
            cons_path = (
                (first_p / "consensus.csv")
                if len(paths) == 1 and first_p.is_dir()
                else Path("consensus.csv").resolve()
            )
        cons_path.parent.mkdir(parents=True, exist_ok=True)
        cons_fields = (
            list(paired_rows[0].keys())
            if paired_rows
            else list(_CONSENSUS_EMPTY_FIELDNAMES)
        )
        with cons_path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cons_fields, restval="")
            w.writeheader()
            w.writerows(paired_rows)
        logger.info("wrote cross-version consensus %s (%s paired rows)", cons_path, len(paired_rows))

    if not summary_csv:
        return None
    if not aggregated_rows:
        logger.info("no rows to write to summary; skipping creation")
        return None

    if triage_top_fraction is not None and run_summary_rows:
        triage_lookup = {
            (str(r.get("source_dir") or ""), str(r.get("interface_slot") or "0_1")): bool(
                r.get("triage_stage2_selected", False)
            )
            for r in run_summary_rows
        }
        for row in aggregated_rows:
            key = (str(row.get("source_dir") or ""), str(row.get("interface_slot") or "0_1"))
            if key in triage_lookup:
                row["triage_stage2_selected"] = triage_lookup[key]

    fieldnames = list(dict.fromkeys(k for row in aggregated_rows for k in row))
    aggregated_rows.sort(key=_iptm_sort_key, reverse=True)

    summary_path = Path(summary_csv).resolve()
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        w.writeheader()
        w.writerows(aggregated_rows)

    logger.info(
        "wrote summary %s (%s rows from %s runs)", summary_path, len(aggregated_rows), len(run_dirs)
    )
    return summary_path
