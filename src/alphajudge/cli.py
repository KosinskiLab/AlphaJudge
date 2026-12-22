from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path

from .meta_score import DEFAULT_POSTERIOR_PRIOR
from .report import generate_aggregate_report
from .runner import process_many, resolve_mode_options


def main() -> None:
    p = argparse.ArgumentParser("AlphaJudge interface scoring")
    p.add_argument("paths", nargs="*", help="One or more run directories or roots")
    p.add_argument(
        "--mode",
        choices=["fast", "slow", "thorough"],
        default="slow",
        help="Two scoring modes: fast (in-memory confidence/distogram only, 10-25x faster for large screens) or slow / thorough (default: full biophysics, MSA conservation, and available external Foldseek/VoroIF scorers).",
    )
    p.add_argument("--contact_thresh", "--contact-thresh", dest="contact_thresh", type=float, default=8.0)
    p.add_argument("--pae_filter", "--pae-filter", dest="pae_filter", type=float, default=100.0)
    p.add_argument("--ipsae_pae_cutoff", "--ipsae-pae-cutoff", dest="ipsae_pae_cutoff", type=float, default=10.0)
    p.add_argument(
        "--metascore_prior",
        "--metascore-prior",
        dest="metascore_prior",
        type=float,
        default=DEFAULT_POSTERIOR_PRIOR,
        help="Prior interaction prevalence strictly in (0, 1) for interface_meta_posterior (default: 0.01).",
    )
    p.add_argument(
        "--models_to_analyse",
        "--models-to-analyse",
        dest="models_to_analyse",
        choices=["auto", "best", "all"],
        default="auto",
        help="Models to score per run: auto (default: all 5 AF2 models, 1 best sample per seed for multi-seed AF3, best for 1-seed AF3/Boltz-2), best, or all.",
    )
    p.add_argument(
        "--external_models",
        "--external-models",
        dest="external_models",
        choices=["best", "all"],
        default="best",
        help="Models sent to external structural scorers (Foldseek/VoroIF): best (default, combined with multi-model Core via Hybrid H1) or all.",
    )
    p.add_argument(
        "--af2_structure",
        "--af2-structure",
        dest="af2_structure",
        choices=["relaxed", "unrelaxed", "prefer-relaxed"],
        default=None,
        help="Preferred AF2 coordinates when multiple states exist (default: prefer-relaxed under --models-to-analyse auto, else relaxed).",
    )
    p.add_argument(
        "--cache_validation",
        "--cache-validation",
        dest="cache_validation",
        choices=["stat", "content"],
        default="stat",
        help="Validate input metadata (fast default) or hash full input content.",
    )
    p.add_argument(
        "--sc_backend",
        "--sc-backend",
        dest="sc_backend",
        choices=["scasa", "ccp4"],
        default=None,
        help="Shape complementarity engine: built-in pure-Python Connolly SCASA (default) or external CCP4 sc with 20 A cropping.",
    )
    p.add_argument(
        "--ccp4_sc_bin",
        "--ccp4-sc-bin",
        dest="ccp4_sc_bin",
        default="sc",
        help="Executable path or name for external CCP4 sc when --sc-backend ccp4 is selected.",
    )
    p.add_argument(
        "--msa_dir",
        "--msa-dir",
        dest="msa_dirs",
        action="append",
        default=[],
        help="Additional directory or file to search for monomer MSAs (.a3m, AF3 *_data.json, or AlphaPulldown monomer .pkl); repeatable.",
    )
    p.add_argument(
        "--no_auto_features",
        "--no-auto-features",
        dest="auto_features",
        action="store_false",
        default=True,
        help="Disable automatic probing of sibling AlphaPulldown ../features and ../../features directories for monomer MSAs.",
    )
    p.add_argument(
        "--rate4site_mode",
        "--rate4site-mode",
        dest="rate4site_mode",
        choices=["auto", "on", "off"],
        default=None,
        help="Optional Rate4Site Empirical Bayes upgrade for interface conservation (default: off unless --rate4site-bin is provided).",
    )
    p.add_argument(
        "--rate4site_bin",
        "--rate4site-bin",
        dest="rate4site_bin",
        default=None,
        help="Explicit path to rate4site executable for interface_consurf_evo_score.",
    )
    p.add_argument(
        "--foldseek_pdb_db",
        "--foldseek-pdb-db",
        dest="foldseek_pdb_db",
        default=None,
        help="Optional Foldseek PDB database prefix or directory to compute interface_foldseek_remote_cotm (auto-discovered from ALPHAJUDGE_FOLDSEEK_PDB_DB in slow/thorough mode).",
    )
    p.add_argument(
        "--foldseek_bin",
        "--foldseek-bin",
        dest="foldseek_bin",
        default=None,
        help="Optional path to foldseek executable (default: foldseek on PATH).",
    )
    p.add_argument(
        "--with_voroif",
        "--with-voroif",
        dest="with_voroif",
        action="store_true",
        help="Enable optional VoroIF-GNN-v2 interface scoring (requires alphajudge[voroif] and voroif-gnn-v2-app).",
    )
    p.add_argument(
        "--voroif_mode",
        "--voroif-mode",
        dest="voroif_mode",
        choices=["off", "auto", "on"],
        default=None,
        help="VoroIF-GNN-v2 activation policy: off (default in fast mode), auto, or on (auto-enabled in slow/thorough mode when installed).",
    )
    p.add_argument(
        "--voroif_dir",
        "--voroif-dir",
        dest="voroif_dir",
        default=None,
        help="Optional path to voroif-gnn-v2-app directory (overrides ALPHAJUDGE_VOROIF_DIR).",
    )
    p.add_argument("-r", "--recursive", action="store_true", help="Recursively search for runs under given PATHS")
    p.add_argument("-o", "--summary", help="Write aggregated CSV across runs to this path")
    p.add_argument(
        "--run_summary",
        "--run-summary",
        dest="run_summary",
        default=None,
        help="Write dense 1-row-per-(run, chain_pair_slot) summary CSV (including 0.0-scored 0-contact runs) to this path.",
    )
    p.add_argument(
        "--triage_top_fraction",
        "--triage-top-fraction",
        dest="triage_top_fraction",
        type=float,
        default=None,
        help="Fraction in [0.0, 1.0] (e.g. 0.15) of top Stage-1 runs marked triage_stage2_selected=True for Stage-2 verification.",
    )
    p.add_argument(
        "--consensus_with",
        "--consensus-with",
        dest="consensus_with",
        action="append",
        default=None,
        help="Partner summary/run-summary CSV or run directory/root for cross-version consensus pairing (repeatable).",
    )
    p.add_argument(
        "--consensus_out",
        "--consensus-out",
        dest="consensus_out",
        default=None,
        help="Output CSV path for cross-version consensus table (default: <summary>.consensus.csv).",
    )
    p.add_argument(
        "--consensus_method",
        "--consensus-method",
        dest="consensus_method",
        choices=["mean", "pose_damped"],
        default="mean",
        help="Cross-version score combination method: mean (plain_mean, default) or pose_damped.",
    )
    p.add_argument(
        "--force_recompute",
        "--force-recompute",
        dest="force_recompute",
        action="store_true",
        help="Ignore existing per-run CSVs and recompute scores",
    )
    p.add_argument(
        "--skip_pae_png",
        "--skip-pae-png",
        dest="skip_pae_png",
        action="store_true",
        default=None,
        help="Do not write per-model PAE heatmap PNG files",
    )
    p.add_argument(
        "--skip_biophysical_scores",
        "--skip-biophysical-scores",
        dest="skip_biophysical_scores",
        action="store_true",
        default=None,
        help="Skip expensive biophysical calculations (hydrogen bonds, salt bridges, disulfides, shape complementarity, buried surface area, solvation energy) to save time",
    )
    p.add_argument(
        "--per_run_csv_name",
        "--per-run-csv-name",
        dest="per_run_csv_name",
        default="interfaces.csv",
        help="Filename to write inside each processed run directory",
    )
    p.add_argument(
        "--cores",
        type=int,
        default=1,
        help="Number of processes to use across run directories (0 = all available cores)",
    )
    report_group = p.add_mutually_exclusive_group()
    report_group.add_argument(
        "--report",
        dest="report",
        action="store_true",
        help="Write an RCSB-style report.pdf next to each per-run interfaces.csv "
             "(default on for single-run slow/thorough scoring, off in fast mode or when --summary/--run-summary is used).",
    )
    report_group.add_argument(
        "--no-report",
        dest="report",
        action="store_false",
        help="Skip per-run report.pdf generation.",
    )
    p.set_defaults(report=None)
    p.add_argument(
        "--aggregate_report",
        "--aggregate-report",
        dest="aggregate_report",
        default=None,
        help="If set, write an aggregate validation PDF to this path. "
             "Reads the --summary CSV after scoring.",
    )
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(message)s")
    if not args.paths:
        p.error("Provide PATHS")
    if args.aggregate_report and not args.summary:
        p.error("--aggregate_report requires --summary")
    if not (args.metascore_prior == args.metascore_prior and 0.0 < args.metascore_prior < 1.0):
        p.error("--metascore_prior must lie strictly between 0 and 1")
    if args.triage_top_fraction is not None:
        if not (math.isfinite(args.triage_top_fraction) and 0.0 <= args.triage_top_fraction <= 1.0):
            p.error("--triage_top_fraction must lie between 0.0 and 1.0")
        if not args.run_summary and not args.summary:
            p.error("--triage_top_fraction requires --run_summary or --summary")
    if args.consensus_with:
        for partner_path in args.consensus_with:
            if not Path(partner_path).expanduser().exists():
                p.error(f"--consensus_with path does not exist: {partner_path}")

    resolved = resolve_mode_options(
        mode=args.mode,
        models_to_analyse=args.models_to_analyse,
        af2_structure=args.af2_structure,
        sc_backend=args.sc_backend,
        skip_biophysical_scores=args.skip_biophysical_scores,
        skip_pae_png=args.skip_pae_png,
        rate4site_mode=args.rate4site_mode,
        rate4site_bin=args.rate4site_bin,
        foldseek_pdb_db=args.foldseek_pdb_db,
        voroif_mode=args.voroif_mode,
        voroif_dir=args.voroif_dir,
        with_voroif=args.with_voroif,
        external_models=args.external_models,
        log_auto_fallbacks=True,
    )

    write_per_run_report = args.report
    if write_per_run_report is None:
        if resolved.mode == "fast":
            write_per_run_report = False
        else:
            write_per_run_report = (
                args.summary is None
                and args.run_summary is None
                and not args.consensus_with
            )

    summary_path = process_many(
        args.paths,
        args.contact_thresh,
        args.pae_filter,
        resolved.models_to_analyse,
        recursive=args.recursive,
        summary_csv=args.summary,
        cores=args.cores,
        ipsae_pae_cutoff=args.ipsae_pae_cutoff,
        force_recompute=args.force_recompute,
        per_run_csv_name=args.per_run_csv_name,
        skip_pae_png=resolved.skip_pae_png,
        skip_biophysical_scores=resolved.skip_biophysical_scores,
        write_per_run_report=write_per_run_report,
        cache_validation=args.cache_validation,
        af2_structure=resolved.af2_structure,
        metascore_prior=args.metascore_prior,
        sc_backend=resolved.sc_backend,
        ccp4_sc_bin=args.ccp4_sc_bin,
        msa_dirs=args.msa_dirs,
        auto_features=args.auto_features,
        rate4site_mode=resolved.rate4site_mode,
        rate4site_bin=args.rate4site_bin,
        foldseek_pdb_db=resolved.foldseek_pdb_db,
        foldseek_bin=args.foldseek_bin,
        voroif_mode=resolved.voroif_mode,
        voroif_dir=args.voroif_dir,
        mode=resolved.mode,
        skip_conservation=resolved.skip_conservation,
        external_models=resolved.external_models,
        run_summary_csv=args.run_summary,
        triage_top_fraction=args.triage_top_fraction,
        consensus_with=args.consensus_with,
        consensus_out=args.consensus_out,
        consensus_method=args.consensus_method,
    )

    if args.aggregate_report:
        if summary_path is None:
            p.error(
                f"--aggregate_report requested but no summary was written to "
                f"{args.summary}; refusing to build a report from a possibly "
                "stale CSV"
            )
        generate_aggregate_report(summary_path, out_pdf=args.aggregate_report)


if __name__ == "__main__":
    main()
