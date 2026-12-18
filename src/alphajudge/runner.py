from __future__ import annotations

from pathlib import Path
import csv
import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from dataclasses import dataclass

from . import cache
from .parsers import BaseParser, ParseOptions, Run, pick_parser
from .complex import Complex
from .geometry import chain_boundaries
from .confidence import IPTM_SCOPE_CHAIN_PAIR, IPTM_SCOPE_GLOBAL
from .meta_score import (
    CALIBRATION_ID, DEFAULT_POSTERIOR_PRIOR, calibration_parameter_status,
    interface_meta_posterior, interface_meta_score, meta_score_components,
)
from .report import generate_per_run_report, render_pae_png

logger = logging.getLogger(__name__)


# Schema validation supplements the provenance manifest.
_REQUIRED_CACHE_COLUMNS = frozenset({
    "interface_ccc", "interface_expected_contacts", "global_confidence_scope", "iptm_scope",
    "backend", "structure_file",
    "contact_thresh", "pae_filter", "ipsae_pae_cutoff",
    "interface_meta_posterior", "metascore_prior", "metascore_calibration",
    "metascore_calibration_status", "metascore_features", "metascore_feature_count",
})


def _float_or_nan(value) -> float:
    return float(value) if value is not None else float("nan")


def _write_pae_png(path: Path, confidence, chain_boundaries: list[float]) -> dict | None:
    """Rendering is optional output and must never invalidate scored rows."""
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
    job: str, model: str, iface, confidence, global_score: float, skip_biophysical_scores: bool,
    *, backend: str = "", structure_file: str = "", metascore_prior: float = DEFAULT_POSTERIOR_PRIOR,
) -> dict:
    """One output CSV row for a scored interface."""
    pd2, _ = iface.pDockQ2()
    pair_iptm = iface.iptm_chainpair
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
        "interface_ccc": iface.ccc,
        "interface_score": iface.score_complex,
        "interface_pDockQ2": pd2,
        "interface_ipSAE": iface.ipsae(),
        "interface_LIS": iface.lis(),
        "interface_cLIS": iface.clis(),
        "interface_iLIS": iface.ilis(),
    }
    if not skip_biophysical_scores:
        row.update({
            "interface_hb": iface.hb,
            "interface_sb": iface.sb,
            "interface_ss": iface.ss,
            "interface_sc": iface.sc,
            "interface_area": iface.int_area,
            "interface_solv_en": iface.int_solv_en,
        })
    row["interface_meta_score"] = interface_meta_score(row)
    row["interface_meta_posterior"] = interface_meta_posterior(row, prior=metascore_prior)
    row["metascore_prior"] = metascore_prior
    components = meta_score_components(row)
    row["metascore_calibration"] = CALIBRATION_ID
    row["metascore_calibration_status"] = calibration_parameter_status(row)
    row["metascore_features"] = ";".join(components)
    row["metascore_feature_count"] = len(components)
    return row


@dataclass
class _ScoredRun:
    rows: list[dict]
    models: list[str]
    complete: bool
    pae_pngs: dict


def _score_run(d: Path, run: Run, settings: cache.ScoringSettings, *, skip_pae_png: bool) -> _ScoredRun:
    contact_thresh, pae_filter = settings.contact_thresh, settings.pae_filter
    models_to_analyse = settings.models_to_analyse
    ipsae_pae_cutoff = settings.ipsae_pae_cutoff
    skip_biophysical_scores = settings.skip_biophysical_scores
    models = run.order[:1] if models_to_analyse == "best" else run.order
    job = d.resolve().name

    rows: list[dict] = []
    # Diagnostics so an empty CSV can be explained rather than written silently.
    models_processed = 0
    total_interfaces = 0
    dropped_by_pae = 0
    complete = True
    pae_pngs = {}
    for m in models:
        try:
            structure, confidence = run.load_model(m)
            comp = Complex(structure, confidence, contact_thresh, pae_filter, ipsae_pae_cutoff)
            total_interfaces += len(comp.interfaces)

            global_score = (
                comp.mpDockQ
                if comp.num_chains > 2
                else (comp.interfaces[0].pDockQ if comp.interfaces else float("nan"))
            )

            model_rows = []
            for iface in comp.interfaces:
                if iface.num_intf_residues == 0:
                    continue
                if iface.average_interface_pae > pae_filter:
                    dropped_by_pae += 1
                    continue
                model_rows.append(
                    _interface_row(job, m, iface, confidence, global_score, skip_biophysical_scores,
                                   backend=run.source, structure_file=run.structure_files.get(m, ""),
                                   metascore_prior=settings.metascore_prior)
                )

            if not skip_pae_png:
                fingerprint = _write_pae_png(d / f"pae_{m}.png", confidence, comp.chain_boundaries)
                if fingerprint is not None:
                    pae_pngs[m] = fingerprint

            rows.extend(model_rows)
            models_processed += 1
            logger.info("processed model: %s via %s", m, run.source)
        except Exception:
            complete = False
            logger.exception("error processing model %s in %s", m, d)

    if not rows:
        # Explain *why* the CSV is empty instead of writing a silent zero-byte file
        # (see https://github.com/KosinskiLab/AlphaJudge/issues/17). The common case
        # for heterodimers is that AlphaFold placed the chains without any inter-chain
        # contact within --contact_thresh, so no interface is detected.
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


def _publish_scores(d: Path, out: Path, run: Run, result: _ScoredRun,
                    request: dict, settings: cache.ScoringSettings, cache_validation: str) -> None:
    """Publish rows and provenance without certifying another writer's CSV."""
    with cache.atomic_text(out) as f:
        if result.rows:
            w = csv.DictWriter(f, fieldnames=list(result.rows[0]))
            w.writeheader()
            w.writerows(result.rows)
        f.flush()
        # Hash our own temporary file, before publishing it. A concurrent writer
        # must not get its CSV certified with this run's settings.
        csv_sha256 = cache.file_digest(Path(f.name))
    # Input files may be written by a predictor while scoring is in progress.
    # Such a run must be recomputed on the next invocation.
    unchanged = request == cache.request_identity(d, out, cache_validation=cache_validation, settings=settings)
    cache.write_manifest(out, request, csv_sha256=csv_sha256, complete=result.complete and unchanged,
                         backend=run.source, models=result.models,
                         structure_files={m: run.structure_files[m] for m in result.models if m in run.structure_files},
                         pae_pngs=result.pae_pngs)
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
) -> Path:
    d = Path(directory)
    out = d / per_run_csv_name
    cache.manifest_path(out).unlink(missing_ok=True)
    parser = pick_parser(d)
    options = ParseOptions(af2_structure)
    settings = cache.ScoringSettings(contact_thresh=contact_thresh, pae_filter=pae_filter,
                    models_to_analyse=models_to_analyse, ipsae_pae_cutoff=ipsae_pae_cutoff,
                    skip_biophysical_scores=skip_biophysical_scores,
                    metascore_prior=metascore_prior,
                    parser_options=parser.cache_options(options))
    request = cache.request_identity(d, out, cache_validation=cache_validation, settings=settings)
    run = parser.parse_run(d, options=options)
    result = _score_run(d, run, settings, skip_pae_png=skip_pae_png)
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
    # Stable order, shallow first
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
) -> tuple[str, list[dict]]:
    """
    Worker: process a single run dir (or reuse its per-run CSV) and return
    (run_dir, rows_for_summary); rows are only collected when summary_csv is set.
    """
    d = Path(d_str)
    csv_path = d / per_run_csv_name

    rows = None
    if csv_path.exists() and not force_recompute:
        try:
            settings = cache.ScoringSettings(
                contact_thresh=contact_thresh, pae_filter=pae_filter,
                models_to_analyse=models_to_analyse, ipsae_pae_cutoff=ipsae_pae_cutoff,
                skip_biophysical_scores=skip_biophysical_scores,
                metascore_prior=metascore_prior,
                parser_options=pick_parser(d).cache_options(ParseOptions(af2_structure)),
            )
            request = cache.request_identity(d, csv_path, settings=settings, cache_validation=cache_validation)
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
        )
    elif not skip_pae_png:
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
    # Absolute source_dir lets the aggregate report locate per-run side files
    # (PAE PNGs, etc.) from the summary CSV.
    source_dir = str(d.resolve())
    for r in rows:
        r.setdefault("source_dir", source_dir)
    return d_str, rows


def _iptm_sort_key(row: dict) -> float:
    try:
        val = float(row.get("iptm"))
    except (TypeError, ValueError):
        return float("-inf")
    return val if val == val else float("-inf")  # NaN -> -inf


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
) -> Path | None:
    """
    Process one or more directories. Optionally recurse into nested directories
    to find supported runs. If summary_csv is provided, aggregate all per-run
    interface rows into a single CSV at that path and return it.

    cores:
      - 1 = serial
      - >1 = process pool over run directories
      - 0 or <0 = use os.cpu_count()
    """
    if not paths:
        logger.warning("no input paths provided")
        return None

    # Resolve set of run directories to process (dict keeps first-seen order)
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

    if cores <= 0:
        cores = os.cpu_count() or 1
    cores = min(cores, len(run_dirs))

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
    )
    aggregated_rows: list[dict] = []
    logger.info("Processing %s runs with %s cores", len(run_dirs), cores)
    if cores == 1:
        for d in run_dirs:
            try:
                aggregated_rows.extend(worker(str(d))[1])
            except Exception:
                logger.exception("failed processing %s", d)
    else:
        # Important: logging from multiple processes can interleave; acceptable.
        with ProcessPoolExecutor(max_workers=cores) as ex:
            for fut in as_completed([ex.submit(worker, str(d)) for d in run_dirs]):
                try:
                    aggregated_rows.extend(fut.result()[1])
                except Exception:
                    logger.exception("worker failed")

    if not summary_csv:
        return None
    if not aggregated_rows:
        logger.info("no rows to write to summary; skipping creation")
        return None

    # Union of all keys to accommodate AF2/AF3 variations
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
