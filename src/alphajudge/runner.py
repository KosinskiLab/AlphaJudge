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
    resolve_rate4site_binaries,
    score_interface_conservation,
)
from .biophysics.sc import ccp4_shape_complementarity
from .complex import Complex
from .confidence import IPTM_SCOPE_CHAIN_PAIR, IPTM_SCOPE_GLOBAL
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
from .parsers import BaseParser, ParseOptions, Run, pick_parser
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
})


def _float_or_nan(value) -> float:
    return float(value) if value is not None else float("nan")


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
    rate4site_mode: str = "auto",
    rate4site_bin: str | Path | None = None,
    foldseek_pdb_db: str | Path | None = None,
    foldseek_bin: str | Path | None = None,
    voroif_mode: str = "off",
    voroif_dir: str | Path | None = None,
) -> cache.ScoringSettings:
    r4s_resolved = resolve_rate4site_binaries(rate4site_bin, mode=rate4site_mode)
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
        msa_dirs=_normalize_msa_dirs(msa_dirs),
        rate4site_bin=r4s_str,
        foldseek_pdb_db=fs_str,
        voroif_enabled=voroif_on,
        ccp4_sc_bin=ccp4_sc_str,
        foldseek_bin=fs_bin_str,
        voroif_dir=voroif_dir_str,
        auto_features=auto_features,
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


@dataclass
class _ScoredRun:
    rows: list[dict]
    models: list[str]
    complete: bool
    pae_pngs: dict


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
    models_to_analyse = settings.models_to_analyse
    ipsae_pae_cutoff = settings.ipsae_pae_cutoff
    skip_biophysical_scores = settings.skip_biophysical_scores
    models = run.order[:1] if models_to_analyse == "best" else run.order
    job = d.resolve().name
    run_key_prefix = str(d.resolve())

    rows: list[dict] = []
    models_processed = 0
    total_interfaces = 0
    dropped_by_pae = 0
    complete = True
    pae_pngs = {}
    chain_msas: dict | None = None

    fs_scores: dict[str, float] = dict(precomputed_foldseek) if precomputed_foldseek else {}
    vo_scores: dict[str, float] = dict(precomputed_voroif) if precomputed_voroif else {}
    r4s_mode = "on" if settings.rate4site_bin else "off"
    r4s_bin = settings.rate4site_bin or None

    def _build_model_rows(m: str, confidence, global_score: float, surviving: list) -> list[dict]:
        nonlocal complete
        model_rows = []
        for ikey, iface in surviving:
            evo_res = None
            if chain_msas:
                cid1 = iface.chain1[0].get_parent().id if iface.chain1 else ""
                cid2 = iface.chain2[0].get_parent().id if iface.chain2 else ""
                if cid1 in chain_msas and cid2 in chain_msas:
                    evo_res = score_interface_conservation(
                        iface.chain1,
                        iface.chain2,
                        chain_msas.get(cid1),
                        chain_msas.get(cid2),
                        rate4site_bin=r4s_bin,
                        rate4site_mode=r4s_mode,
                    )
                    if evo_res.rate4site_failed:
                        complete = False
            fs_val = fs_scores.get(ikey, float("nan"))
            vo_val = vo_scores.get(ikey, float("nan"))
            if settings.foldseek_pdb_db and math.isnan(fs_val):
                complete = False
            if settings.voroif_enabled and math.isnan(vo_val):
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
    staged_models: list[tuple[str, object, float, list]] = []
    ext_items_fs: list[tuple[str, list, list]] = []
    ext_items_vo: list[tuple[str, list, list]] = []

    for m in models:
        try:
            structure, confidence = run.load_model(m)
            comp = Complex(structure, confidence, contact_thresh, pae_filter, ipsae_pae_cutoff)
            total_interfaces += len(comp.interfaces)

            if chain_msas is None:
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

            surviving = []
            needs_local_ext = False
            for iface in comp.interfaces:
                if iface.num_intf_residues == 0:
                    continue
                if _fails_pae_filter(iface.average_interface_pae, pae_filter):
                    dropped_by_pae += 1
                    continue
                ikey = f"{run_key_prefix}::{m}::{iface.label}"
                surviving.append((ikey, iface))
                if settings.foldseek_pdb_db and ikey not in fs_scores:
                    ext_items_fs.append((ikey, iface.chain1, iface.chain2))
                    needs_local_ext = True
                if settings.voroif_enabled and ikey not in vo_scores:
                    ext_items_vo.append((ikey, iface.chain1, iface.chain2))
                    needs_local_ext = True

            if not skip_pae_png:
                fingerprint = _write_pae_png(d / f"pae_{m}.png", confidence, comp.chain_boundaries)
                if fingerprint is not None:
                    pae_pngs[m] = fingerprint

            if needs_local_ext:
                staged_models.append((m, confidence, global_score, surviving))
            else:
                rows.extend(_build_model_rows(m, confidence, global_score, surviving))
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

    for m, confidence, global_score, surviving in staged_models:
        try:
            rows.extend(_build_model_rows(m, confidence, global_score, surviving))
            models_processed += 1
            logger.info("processed model: %s via %s", m, run.source)
        except Exception:
            complete = False
            logger.exception("error scoring staged interfaces for model %s in %s", m, d)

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

    return _ScoredRun(rows, list(models), complete, pae_pngs)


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
    )
    logger.info("wrote %s", out)


def process(
    directory: str,
    contact_thresh: float,
    pae_filter: float,
    models_to_analyse: str,
    ipsae_pae_cutoff: float = 10.0,
    *,
    per_run_csv_name: str = "interfaces.csv",
    skip_pae_png: bool = False,
    skip_biophysical_scores: bool = False,
    cache_validation: str = "stat",
    af2_structure: str = "relaxed",
    metascore_prior: float = DEFAULT_POSTERIOR_PRIOR,
    sc_backend: str = "scasa",
    ccp4_sc_bin: str | Path = "sc",
    msa_dirs: Sequence[str | Path] | None = None,
    auto_features: bool = True,
    rate4site_mode: str = "auto",
    rate4site_bin: str | Path | None = None,
    foldseek_pdb_db: str | Path | None = None,
    foldseek_bin: str | Path | None = None,
    voroif_mode: str = "off",
    voroif_dir: str | Path | None = None,
    external_threads: int = 1,
    precomputed_foldseek: dict[str, float] | None = None,
    precomputed_voroif: dict[str, float] | None = None,
    precomputed_request: dict | None = None,
) -> Path:
    d = Path(directory)
    out = d / per_run_csv_name
    cache.manifest_path(out).unlink(missing_ok=True)
    parser = pick_parser(d)
    options = ParseOptions(af2_structure)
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
        skip_pae_png=skip_pae_png,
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
    with path.open() as f:
        return list(csv.DictReader(f))


def _read_reusable_csv(path: Path, request: dict) -> list[dict] | None:
    """Return cached rows only when schema, inputs, options and software match."""
    if not cache.matches(path, request):
        logger.info("existing %s has absent or stale provenance; recomputing", path)
        return None
    rows = _read_csv_rows(path)
    if not rows:
        logger.info("existing %s is empty; recomputing", path)
        return None

    missing = sorted(_REQUIRED_CACHE_COLUMNS - set(rows[0]))
    if missing:
        logger.info(
            "existing %s is missing required column(s) %s; recomputing", path, ", ".join(missing)
        )
        return None
    return rows


def _process_one_run(
    d_str: str,
    contact_thresh: float,
    pae_filter: float,
    models_to_analyse: str,
    summary_csv: str | None,
    ipsae_pae_cutoff: float,
    force_recompute: bool,
    per_run_csv_name: str,
    skip_pae_png: bool,
    skip_biophysical_scores: bool,
    write_per_run_report: bool = False,
    cache_validation: str = "stat",
    af2_structure: str = "relaxed",
    metascore_prior: float = DEFAULT_POSTERIOR_PRIOR,
    sc_backend: str = "scasa",
    ccp4_sc_bin: str | Path = "sc",
    msa_dirs: Sequence[str | Path] | None = None,
    auto_features: bool = True,
    rate4site_mode: str = "auto",
    rate4site_bin: str | Path | None = None,
    foldseek_pdb_db: str | Path | None = None,
    foldseek_bin: str | Path | None = None,
    voroif_mode: str = "off",
    voroif_dir: str | Path | None = None,
    external_threads: int = 1,
    precomputed_foldseek: dict[str, float] | None = None,
    precomputed_voroif: dict[str, float] | None = None,
    precomputed_request: dict | None = None,
) -> tuple[str, list[dict]]:
    """
    Worker: process a single run dir (or reuse its per-run CSV) and return
    (run_dir, rows_for_summary); rows are only collected when summary_csv is set.
    """
    d = Path(d_str)
    csv_path = d / per_run_csv_name

    rows = None
    request = None
    if csv_path.exists() and not force_recompute:
        try:
            parser = pick_parser(d)
            options = ParseOptions(af2_structure)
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
            models_to_analyse,
            ipsae_pae_cutoff,
            per_run_csv_name=per_run_csv_name,
            skip_pae_png=skip_pae_png,
            skip_biophysical_scores=skip_biophysical_scores,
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
        )
    elif not skip_pae_png and request is not None:
        _ensure_pae_pngs(d, csv_path, request, af2_structure=af2_structure)

    if write_per_run_report:
        try:
            generate_per_run_report(d, csv_name=per_run_csv_name)
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("per-run report failed for %s: %s", d, e)

    if summary_csv is None:
        return d_str, []
    if rows is None:
        try:
            rows = _read_csv_rows(csv_path)
        except Exception as e:
            logger.error("failed reading %s for aggregation: %s", csv_path, e)
            return d_str, []
    source_dir = str(d.resolve())
    for r in rows:
        r.setdefault("source_dir", source_dir)
    return d_str, rows


def _iptm_sort_key(row: dict) -> float:
    try:
        val = float(row.get("iptm"))
    except (TypeError, ValueError):
        return float("-inf")
    return val if val == val else float("-inf")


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
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]], dict[str, dict]]:
    """Batch Foldseek-Multimer and VoroIF-GNN-v2 across cache-miss runs, returning per-run slices and request identities."""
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
            models = run.order[:1] if models_to_analyse == "best" else run.order
            for m in models:
                structure, confidence = run.load_model(m)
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


def process_many(
    paths: list[str],
    contact_thresh: float,
    pae_filter: float,
    models_to_analyse: str,
    recursive: bool = False,
    summary_csv: str | None = None,
    cores: int = 1,
    ipsae_pae_cutoff: float = 10.0,
    force_recompute: bool = False,
    per_run_csv_name: str = "interfaces.csv",
    skip_pae_png: bool = False,
    skip_biophysical_scores: bool = False,
    write_per_run_report: bool = False,
    cache_validation: str = "stat",
    af2_structure: str = "relaxed",
    metascore_prior: float = DEFAULT_POSTERIOR_PRIOR,
    sc_backend: str = "scasa",
    ccp4_sc_bin: str | Path = "sc",
    msa_dirs: Sequence[str | Path] | None = None,
    auto_features: bool = True,
    rate4site_mode: str = "auto",
    rate4site_bin: str | Path | None = None,
    foldseek_pdb_db: str | Path | None = None,
    foldseek_bin: str | Path | None = None,
    voroif_mode: str = "off",
    voroif_dir: str | Path | None = None,
) -> Path | None:
    """
    Process one or more directories. Optionally recurse into nested directories
    to find supported runs. If summary_csv is provided, aggregate all per-run
    interface rows into a single CSV at that path and return it.
    """
    if not paths:
        logger.warning("no input paths provided")
        return None

    run_dirs: dict[Path, None] = {}
    for p in paths:
        rp = Path(p).resolve()
        if not rp.exists():
            logger.warning("path does not exist: %s", rp)
        elif recursive and rp.is_dir():
            run_dirs.update(dict.fromkeys(_discover_run_dirs(rp)))
        elif _is_run_dir(rp):
            run_dirs[rp] = None
        else:
            logger.warning(
                "no supported run detected at %s (use --recursive to search within)", rp
            )

    if not run_dirs:
        logger.warning("no runnable directories found")
        return None

    requested_threads = (os.cpu_count() or 1) if cores <= 0 else cores
    worker_cores = min(requested_threads, len(run_dirs))

    pre_fs_by_run: dict[str, dict[str, float]] = {}
    pre_vo_by_run: dict[str, dict[str, float]] = {}
    pre_req_by_run: dict[str, dict] = {}
    if len(run_dirs) > 1 and (foldseek_pdb_db or (voroif_mode or "off").strip().lower() != "off"):
        pre_fs_by_run, pre_vo_by_run, pre_req_by_run = _prebatch_external_scores(
            list(run_dirs),
            contact_thresh=contact_thresh,
            pae_filter=pae_filter,
            models_to_analyse=models_to_analyse,
            ipsae_pae_cutoff=ipsae_pae_cutoff,
            force_recompute=force_recompute,
            per_run_csv_name=per_run_csv_name,
            skip_biophysical_scores=skip_biophysical_scores,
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
            threads=requested_threads,
        )

    per_worker_threads = requested_threads if worker_cores == 1 else 1
    worker = partial(
        _process_one_run,
        contact_thresh=contact_thresh,
        pae_filter=pae_filter,
        models_to_analyse=models_to_analyse,
        summary_csv=summary_csv,
        ipsae_pae_cutoff=ipsae_pae_cutoff,
        force_recompute=force_recompute,
        per_run_csv_name=per_run_csv_name,
        skip_pae_png=skip_pae_png,
        skip_biophysical_scores=skip_biophysical_scores,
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
        external_threads=per_worker_threads,
    )
    aggregated_rows: list[dict] = []
    logger.info("Processing %s runs with %s cores", len(run_dirs), worker_cores)
    if worker_cores == 1:
        for d in run_dirs:
            rk = str(d)
            try:
                aggregated_rows.extend(
                    worker(
                        rk,
                        precomputed_foldseek=pre_fs_by_run.get(rk),
                        precomputed_voroif=pre_vo_by_run.get(rk),
                        precomputed_request=pre_req_by_run.get(rk),
                    )[1]
                )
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
                    aggregated_rows.extend(fut.result()[1])
                except Exception:
                    logger.exception("worker failed")

    if not summary_csv:
        return None
    if not aggregated_rows:
        logger.info("no rows to write to summary; skipping creation")
        return None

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
