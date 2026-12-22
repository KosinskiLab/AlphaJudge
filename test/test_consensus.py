"""Unit tests for multi-model, multi-seed, and cross-version consensus, calibration & triage."""
from __future__ import annotations

import gzip
import math
from pathlib import Path

from Bio.PDB import Atom, Chain, MMCIFIO, Model, PDBIO, Residue, Structure
import numpy as np
import pytest

from alphajudge.consensus import (
    MultiRunConsensus,
    WithinRunSummary,
    adaptive_cascade_score,
    aggregate_within_run_scores,
    build_consensus_rows,
    canonicalize_job_id,
    consensus_log_odds_posterior,
    contact_map_jaccard,
    cross_version_consensus,
    extract_cb_contact_map,
    extract_cb_contact_pairs,
    hybrid_within_run_bma_posterior,
    hybrid_within_run_meta_v4,
    needleman_wunsch_align,
    needs_second_stage_verification,
    pair_consensus_summaries,
    parse_interface_chains,
    pose_damped_consensus,
    select_adaptive_followup,
    select_top_fraction_followup,
    structure_contact_jaccard,
    summarize_within_run_scores,
    within_run_bma_posterior,
)

_AA1_TO_3 = {
    "A": "ALA",
    "C": "CYS",
    "D": "ASP",
    "E": "GLU",
    "F": "PHE",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "K": "LYS",
    "L": "LEU",
    "M": "MET",
    "N": "ASN",
    "P": "PRO",
    "Q": "GLN",
    "R": "ARG",
    "S": "SER",
    "T": "THR",
    "V": "VAL",
    "W": "TRP",
    "Y": "TYR",
}


def _make_chain(
    cid: str,
    seq: str,
    *,
    offset_x: float = 0.0,
    shift_y: float = 0.0,
    cb_dx: float | None = None,
    start_resseq: int = 1,
) -> Chain.Chain:
    ch = Chain.Chain(cid)
    dx = (1.2 if cid in {"A", "9"} else -1.2) if cb_dx is None else cb_dx
    for idx, aa in enumerate(seq):
        resseq = start_resseq + idx
        res = Residue.Residue((" ", resseq, " "), _AA1_TO_3[aa], " ")
        ca = np.array([offset_x, float(idx + 1) * 3.8 + shift_y, 0.0], dtype=np.float32)
        res.add(Atom.Atom("CA", ca, 85.0, 1.0, " ", "CA", resseq * 2, "C"))
        if aa != "G":
            cb = ca + np.array([dx, 0.0, 0.0], dtype=np.float32)
            res.add(Atom.Atom("CB", cb, 85.0, 1.0, " ", "CB", resseq * 2 + 1, "C"))
        ch.add(res)
    return ch


def _make_structure_from_chains(*chains: Chain.Chain, struct_id: str = "test") -> Structure.Structure:
    st = Structure.Structure(struct_id)
    mdl = Model.Model(0)
    st.add(mdl)
    for ch in chains:
        mdl.add(ch)
    return st


def _write_pdb(struct: Structure.Structure, path: Path) -> Path:
    io_pdb = PDBIO()
    io_pdb.set_structure(struct)
    io_pdb.save(str(path))
    return path


def _write_cif(struct: Structure.Structure, path: Path) -> Path:
    io_cif = MMCIFIO()
    io_cif.set_structure(struct)
    io_cif.save(str(path))
    return path


# ---------------------------------------------------------------------------
# 1. Within-run multi-model aggregation, Hybrid H1, & BMA posterior
# ---------------------------------------------------------------------------


def test_within_run_aggregation_pads_noncontacting_loaded_models_and_ignores_failed_nan() -> None:
    scores = [0.42, 0.12, 0.10, 0.08]
    assert aggregate_within_run_scores(scores, total_models=5, method="mean") == pytest.approx(0.144)
    assert aggregate_within_run_scores(scores, total_models=5, method="median") == pytest.approx(0.10)
    assert aggregate_within_run_scores(scores, total_models=5, method="max") == pytest.approx(0.42)
    assert aggregate_within_run_scores(scores, total_models=5, method="min") == pytest.approx(0.0)
    assert aggregate_within_run_scores(scores, total_models=5, method="interface_fraction") == pytest.approx(0.8)

    summary = summarize_within_run_scores(scores, total_models=5)
    assert isinstance(summary, WithinRunSummary)
    assert summary.n_present == 4
    assert summary.n_expected == 5
    assert summary.mean_score == pytest.approx(0.144)
    assert aggregate_within_run_scores(scores, expected_models=5, method="summary") == summary

    # 1 failed-to-load model (NaN) ignored; 4 loaded models total (2 contacting + 2 zero-padded)
    with_nan = [0.40, float("nan"), 0.20, None]
    assert aggregate_within_run_scores(with_nan, total_models=4, method="mean") == pytest.approx(0.15)

    # 5 loaded models with 0 contacting interfaces -> 0.0; 0 loaded models -> NaN
    assert aggregate_within_run_scores([], total_models=5, method="mean") == pytest.approx(0.0)
    assert math.isnan(float(aggregate_within_run_scores([], total_models=0, method="mean")))
    assert math.isnan(float(aggregate_within_run_scores([float("nan")], total_models=None, method="mean")))


def test_within_run_aggregation_does_not_clip_unbounded_scores_unless_clip_unit_true() -> None:
    # Unbounded positive counts (e.g. interface_ccc) and negative energies (e.g. interface_solv_en)
    assert aggregate_within_run_scores([45.0, 38.0, 50.0], total_models=5) == pytest.approx(26.6)
    assert aggregate_within_run_scores([-4.5, -1.5], total_models=4) == pytest.approx(-1.5)
    assert aggregate_within_run_scores([-4.5, -1.5], total_models=2, method="min") == pytest.approx(-4.5)

    # Explicit clip_unit=True clips valid values into [0, 1] before padding
    assert aggregate_within_run_scores([1.4, -0.3, 0.5], total_models=4, clip_unit=True) == pytest.approx(
        (1.0 + 0.0 + 0.5 + 0.0) / 4.0
    )


def test_hybrid_within_run_meta_v4_exact_homogeneous_identity_and_mixed_regime_shift() -> None:
    common_scores = [0.62, 0.58, 0.55, 0.45]
    # Homogeneous regime (best_score == best_common_score): algebraically equals 5-model padded mean
    padded_mean = float(aggregate_within_run_scores(common_scores, total_models=5, method="mean"))
    assert hybrid_within_run_meta_v4(0.62, common_scores, 0.62, total_models=5) == pytest.approx(padded_mean)

    # Richer best regime (e.g. ranked_0 has CP8 / Foldseek = 0.78 while PAE/Core on ranked_0 = 0.62)
    # Shift = 0.44 - 0.62 = -0.18 -> 0.78 - 0.18 = 0.60
    assert hybrid_within_run_meta_v4(0.78, common_scores, 0.62, total_models=5) == pytest.approx(0.60)

    # Unit-interval clamping at upper and lower bounds & NaN guards
    assert hybrid_within_run_meta_v4(0.95, [0.30, 0.80, 0.80, 0.80, 0.80], 0.30, total_models=5) == pytest.approx(1.0)
    assert hybrid_within_run_meta_v4(0.10, [0.70], 0.70, total_models=5) == pytest.approx(0.0)
    assert math.isnan(hybrid_within_run_meta_v4(float("nan"), common_scores, 0.62, total_models=5))
    assert math.isnan(hybrid_within_run_meta_v4(0.78, common_scores, 0.62, total_models=0))


def test_within_run_bma_posterior_and_mixed_regime_adjustment() -> None:
    # Exact Agent 3 BMA formula with non-zero zero-score posterior baseline
    p_bma = within_run_bma_posterior([0.80, 0.40, float("nan")], total_models=5, zero_score_posterior=0.002)
    assert p_bma == pytest.approx((0.80 + 0.40 + 3 * 0.002) / 5.0)

    # Mixed-regime identity when best_posterior == best_common_posterior
    common_p = [0.50, 0.45, 0.40, 0.35]
    pure_bma = within_run_bma_posterior(common_p, total_models=5, zero_score_posterior=0.001)
    same_reg = hybrid_within_run_bma_posterior(0.50, common_p, 0.50, total_models=5, zero_score_posterior=0.001)
    assert same_reg == pytest.approx(pure_bma)

    # When all 5 models agree on common regime (0.50) and best rich regime is 0.85, all 5 shift to 0.85
    agreed_rich = hybrid_within_run_bma_posterior(
        0.85, [0.50, 0.50, 0.50, 0.50, 0.50], 0.50, total_models=5, zero_score_posterior=0.001
    )
    assert agreed_rich == pytest.approx(0.85)

    # Single-model outlier where 4 models dissociate gets suppressed ~5-fold
    outlier_rich = hybrid_within_run_bma_posterior(
        0.85, [0.50], 0.50, total_models=5, zero_score_posterior=0.001
    )
    assert outlier_rich == pytest.approx((0.85 + 4 * 0.001) / 5.0)


# ---------------------------------------------------------------------------
# 2. Cross-version consensus & variance-preserving sqrt(K) log-odds pooling
# ---------------------------------------------------------------------------


def test_cross_version_consensus_defaults_to_plain_mean_and_supports_pose_damped() -> None:
    # Default method="mean" ignores jaccard_3d and returns exact 0.5 * (score_a + score_b)
    assert cross_version_consensus(0.70, 0.50) == pytest.approx(0.60)
    assert cross_version_consensus(0.70, 0.50, jaccard_3d=0.0) == pytest.approx(0.60)

    # method="pose_damped" applies continuous sqrt((1 + J)/2) damping and falls back to mean on NaN
    assert cross_version_consensus(0.70, 0.50, jaccard_3d=1.0, method="pose_damped") == pytest.approx(0.60)
    assert cross_version_consensus(0.70, 0.50, jaccard_3d=0.0, method="pose_damped") == pytest.approx(
        0.60 * math.sqrt(0.5)
    )
    assert cross_version_consensus(0.70, 0.50, jaccard_3d=float("nan"), method="pose_damped") == pytest.approx(0.60)


def test_pose_damped_consensus_scalar_and_multirun_without_input_clipping() -> None:
    c_same1 = ("AAAA", "LLLL", frozenset({(0, 0), (1, 1), (2, 2)}))
    c_same2 = ("AAAA", "LLLL", frozenset({(0, 0), (1, 1), (2, 2)}))
    c_diff = ("AAAA", "LLLL", frozenset({(3, 3)}))

    agreed = pose_damped_consensus([0.60, 0.60], [c_same1, c_same2])
    disjoint = pose_damped_consensus([0.60, 0.60], [c_same1, c_diff])
    rescue = pose_damped_consensus([0.72, 0.06], [c_same1, ("AAAA", "LLLL", frozenset())])

    assert isinstance(agreed, MultiRunConsensus)
    assert agreed.mean_contact_jaccard == pytest.approx(1.0)
    assert agreed.pose_damped_score == pytest.approx(0.60)
    assert disjoint.mean_contact_jaccard == pytest.approx(0.0)
    assert disjoint.pose_damped_score == pytest.approx(0.60 * math.sqrt(0.5))
    assert rescue.pose_damped_score == pytest.approx(0.39 * math.sqrt(0.5))

    # Scalar form & NaN Jaccard fallback & no spurious [0, 1] input clipping
    assert pose_damped_consensus(1.8, 2.2, float("nan")) == pytest.approx(2.0)
    unbounded_multi = pose_damped_consensus([1.8, 2.2], [c_same1, c_same2])
    assert isinstance(unbounded_multi, MultiRunConsensus)
    assert unbounded_multi.mean_score == pytest.approx(2.0)
    assert unbounded_multi.pose_damped_score == pytest.approx(2.0)


def test_consensus_log_odds_posterior_variance_preserving_sqrt_k_pooling() -> None:
    prior = 0.01
    logit_p0 = math.log(prior / (1.0 - prior))

    # K=1 recovers single posterior; P_v == prior is a fixed point for any K
    assert consensus_log_odds_posterior([0.37], prior=prior) == pytest.approx(0.37)
    assert consensus_log_odds_posterior([prior, prior], prior=prior) == pytest.approx(prior)
    assert consensus_log_odds_posterior([prior, prior, prior], prior=prior) == pytest.approx(prior)

    # K=2 (AF2 + AF3): exact logit(prior) + (LLR_1 + LLR_2) / sqrt(2)
    p1, p2 = 0.25, 0.60
    llr1 = math.log(p1 / (1.0 - p1)) - logit_p0
    llr2 = math.log(p2 / (1.0 - p2)) - logit_p0
    expected = 1.0 / (1.0 + math.exp(-(logit_p0 + (llr1 + llr2) / math.sqrt(2.0))))
    assert consensus_log_odds_posterior([p1, p2], prior=prior) == pytest.approx(expected)

    # Boundary safety at 0.0 and 1.0 and NaN filtering
    assert 0.999 < consensus_log_odds_posterior([1.0, 1.0], prior=prior) <= 1.0
    assert 0.0 <= consensus_log_odds_posterior([0.0, 0.0], prior=prior) < 1e-6
    assert math.isnan(consensus_log_odds_posterior([float("nan")], prior=prior))
    with pytest.raises(ValueError, match="prior"):
        consensus_log_odds_posterior([0.5, 0.5], prior=1.0)


# ---------------------------------------------------------------------------
# 3. Sequence-aligned, homo-dimer-safe 3D contact Jaccard
# ---------------------------------------------------------------------------


def test_needleman_wunsch_align_handles_crops_met1_cleavage_and_nterm_histag() -> None:
    native = "MGLKDWAFSVERTPLKHYQND"
    # 5-residue N-terminal crop
    cropped = native[5:]
    mapping, ident = needleman_wunsch_align(cropped, native)
    assert ident == pytest.approx(len(cropped) / len(native))
    assert all(mapping[i] == i + 5 for i in range(len(cropped)))

    # N-terminal His-tag starting with "MGSSH..." must NOT split native Met1-Gly2 onto tag start
    histagged = "MGSSHHHHHH" + native
    map_tag, id_tag = needleman_wunsch_align(native, histagged)
    assert id_tag == pytest.approx(len(native) / len(histagged))
    assert all(map_tag[i] == i + 10 for i in range(len(native)))

    # Simultaneous N-terminal Met1 cleavage on seq1 and C-terminal His-tag on seq2 (full Gotoh DP path)
    s1_met_clip = native[1:]
    s2_ctag = native + "LEHHHH"
    map_both, id_both = needleman_wunsch_align(s1_met_clip, s2_ctag)
    assert id_both > 0.70
    assert all(map_both[i] == i + 1 for i in range(len(s1_met_clip)))


def test_homodimer_symmetry_and_cropped_swapped_heterodimer_contact_jaccard(tmp_path: Path) -> None:
    # Asymmetric contact on a homo-dimer (seqA == seqB): residue 1 on A contacts residue 10 on B.
    # In Structure 2, identical 3D pose has chain labels swapped (A <-> B), so contact is (10, 1).
    seq_homo = "ACDEFGHIKLMNPQRSTVWY"
    c_homo_1 = (seq_homo, seq_homo, frozenset({(1, 10), (2, 11), (3, 12)}))
    c_homo_2_swapped = (seq_homo, seq_homo, frozenset({(10, 1), (11, 2), (12, 3)}))
    assert contact_map_jaccard(c_homo_1, c_homo_2_swapped) == pytest.approx(1.0)

    # Homo-dimer with swapped chain labels AND a 5-residue N-terminal crop on Structure 2 (>=0.90 id on 60 aa)
    seq_homo_60 = seq_homo * 3
    seq_homo_55 = seq_homo_60[5:]
    c_h60 = (seq_homo_60, seq_homo_60, frozenset({(10, 40), (11, 41)}))
    c_h55_swapped = (seq_homo_55, seq_homo_55, frozenset({(35, 5), (36, 6)}))
    assert contact_map_jaccard(c_h60, c_h55_swapped) == pytest.approx(1.0)

    # Heterodimer with swapped B+A chain order AND 5-residue N-terminal crop on chain A + explicit "9_A" chain IDs
    seq_a = "MGLKDWAFSVERTPLKHYQNDACDEF"
    seq_b = "QRSTVWYKDLAGWFSVERTPLMNPQR"
    ch_decoy = _make_chain("8", "AAAAAAAAAAAAAAAAAAAA", offset_x=200.0)
    ch_a1 = _make_chain("9", seq_a, offset_x=0.0, cb_dx=1.2)
    ch_b1 = _make_chain("A", seq_b, offset_x=6.0, cb_dx=-1.2)
    st1 = _make_structure_from_chains(ch_decoy, ch_a1, ch_b1, struct_id="s1")

    # Structure 2: swapped order (B as chain "A", 5-res N-term cropped A as chain "B" shifted by +5*3.8 in Y so 3D coords match!)
    ch_b2 = _make_chain("A", seq_b, offset_x=6.0, cb_dx=-1.2)
    ch_a2_crop = _make_chain("B", seq_a[5:], offset_x=0.0, shift_y=5 * 3.8, cb_dx=1.2)
    st2 = _make_structure_from_chains(ch_b2, ch_a2_crop, struct_id="s2")

    p1 = _write_pdb(st1, tmp_path / "af2_shifted.pdb")
    p2_cif = _write_cif(st2, tmp_path / "af3_swapped_cropped.cif")
    p2_gz = tmp_path / "af3_swapped_cropped.cif.gz"
    p2_gz.write_bytes(gzip.compress(p2_cif.read_bytes()))

    assert parse_interface_chains("9_A") == ("9", "A")
    assert structure_contact_jaccard(p1, p2_gz, chains_1="9_A", chains_2=("A", "B")) == pytest.approx(1.0)

    # Tag-only artifact contact on unshared N-terminal His-tag vs core domain contact -> Jaccard == 0.0
    c_tag_only = ("MGSSHMGLKDWAFSVERTPL", seq_b, frozenset({(0, 2), (1, 3)}))
    c_core_only = ("MGLKDWAFSVERTPL", seq_b, frozenset({(8, 8), (9, 9)}))
    assert contact_map_jaccard(c_tag_only, c_core_only) == pytest.approx(0.0)

    # Fault tolerance: < 0.50 sequence identity and missing files return NaN cleanly without raising
    ch_unrelated = _make_chain("B", "CCCCCCCCCCCCCCCCCCCCCCCCCC", offset_x=6.0, cb_dx=-1.2)
    cmap1 = extract_cb_contact_pairs(p1, chains="9_A")
    cmap_unrel = extract_cb_contact_map(list(ch_a1), list(ch_unrelated))
    assert math.isnan(contact_map_jaccard(cmap1, cmap_unrel))
    assert math.isnan(structure_contact_jaccard(p1, tmp_path / "nonexistent.pdb", chains_1="9_A"))
    assert math.isnan(structure_contact_jaccard(p1, p2_cif, chains_1="Z_Y"))


# ---------------------------------------------------------------------------
# 4. Two-stage adaptive screening, canonicalize_job_id, & pair_consensus_summaries
# ---------------------------------------------------------------------------


def test_two_stage_triage_never_skips_top_4pct_hits_by_default() -> None:
    scores = np.linspace(0.01, 1.00, 100)
    # Default high_certainty_cutoff=None: top 15% selects exact 15 items and keeps ALL top 4% hits (96..99)
    mask_top15 = select_top_fraction_followup(scores, top_fraction=0.15)
    assert isinstance(mask_top15, np.ndarray)
    assert mask_top15.dtype == bool
    assert int(mask_top15.sum()) == 15
    assert bool(np.all(mask_top15[-4:]))
    assert bool(np.all(mask_top15[-15:]))
    assert not bool(np.any(mask_top15[:-15]))

    ranked_idx = select_top_fraction_followup(scores, top_fraction=0.15, return_indices=True)
    assert ranked_idx == list(range(99, 84, -1))

    # select_adaptive_followup also defaults to high_certainty_cutoff=None
    assert needs_second_stage_verification(0.98) is True
    adaptive_mask = select_adaptive_followup(scores, low_cutoff=0.86)
    assert isinstance(adaptive_mask, np.ndarray)
    assert bool(np.all(adaptive_mask[-4:]))

    # Explicit high_certainty_cutoff remains supported with conflict_std_cutoff override
    assert not needs_second_stage_verification(0.82, low_cutoff=0.18, high_certainty_cutoff=0.70, within_run_std=0.02)
    assert needs_second_stage_verification(0.82, low_cutoff=0.18, high_certainty_cutoff=0.70, within_run_std=0.14)

    # Monotonic cascade boundary
    untrig = adaptive_cascade_score(0.179, None, low_cutoff=0.18)
    trig_zero = adaptive_cascade_score(0.180, 0.0, low_cutoff=0.18)
    assert untrig < trig_zero


def test_canonicalize_job_id_across_af2_af3_boltz_uniprot_and_gene_conventions() -> None:
    expected = ("P00579", "P09372")
    variants = [
        "P00579+P09372",
        "p00579_and_p09372",
        "  P09372 + P00579  ",
        "p09372_and_p00579_seed-42",
        "P00579_P09372",
        "sp|P00579|RPB1_ECOLI+tr|P09372|RPB2_ECOLI",
        "nested_dir/p09372_and_p00579_rep2.cif.gz",
    ]
    for v in variants:
        assert canonicalize_job_id(v) == expected

    # Residue ranges normalized (_1_200 -> _1-200)
    assert canonicalize_job_id("p00579_1_200_and_p09372_50_300_seed-3") == (
        "P00579_1-200",
        "P09372_50-300",
    )
    assert canonicalize_job_id("P00579_1-200+P09372_50-300") == (
        "P00579_1-200",
        "P09372_50-300",
    )

    # Homo-dimers preserve both tokens; gene_species underscores and "AND" inside gene names stay intact
    assert canonicalize_job_id("p00579_and_p00579") == ("P00579", "P00579")
    assert canonicalize_job_id("rpb2_yeast_and_rpb1_yeast") == ("RPB1_YEAST", "RPB2_YEAST")
    assert canonicalize_job_id("hand2+sand1") == ("HAND2", "SAND1")


def test_pair_consensus_summaries_end_to_end_with_structures_and_csv_only(tmp_path: Path) -> None:
    seq_a = "MGLKDWAFSVERTPLKHYQNDACDEF"
    seq_b = "QRSTVWYKDLAGWFSVERTPLMNPQR"
    st_af2 = _make_structure_from_chains(
        _make_chain("9", seq_a, offset_x=0.0, cb_dx=1.2),
        _make_chain("A", seq_b, offset_x=6.0, cb_dx=-1.2),
        struct_id="af2",
    )
    st_af3 = _make_structure_from_chains(
        _make_chain("A", seq_b, offset_x=6.0, cb_dx=-1.2),
        _make_chain("B", seq_a, offset_x=0.0, cb_dx=1.2),
        struct_id="af3",
    )
    p_af2 = _write_pdb(st_af2, tmp_path / "af2_best.pdb")
    p_af3 = _write_pdb(st_af3, tmp_path / "af3_best.pdb")

    # 4 contacting AF2 model rows out of 5 loaded models + 1 AF3 swapped "_and_" row (string CSV values)
    af2_rows = [
        {
            "jobs": "P00579+P09372",
            "backend": "af2",
            "model_used": "model_1_multimer_v3",
            "interface": "9_A",
            "structure_file": str(p_af2),
            "run_models_analysed": "5",
            "interface_meta_score_v4": "0.80",
            "interface_meta_posterior_v4": "0.70",
            "metascore_prior": "0.01",
        },
        {
            "jobs": "P00579+P09372",
            "backend": "af2",
            "model_used": "model_2_multimer_v3",
            "interface": "A_B",
            "structure_file": str(p_af2),
            "run_models_analysed": "5",
            "interface_meta_score_v4": "0.60",
            "interface_meta_posterior_v4": "0.50",
            "metascore_prior": "0.01",
        },
    ]
    af3_rows = [
        {
            "jobs": "p09372_and_p00579_seed-1",
            "backend": "af3",
            "model_used": "seed-1_sample-0",
            "interface": "A_B",
            "structure_file": str(p_af3),
            "interface_meta_score_v4": "0.68",
            "interface_meta_posterior_v4": "0.62",
            "metascore_prior": "0.01",
        },
    ]

    paired = pair_consensus_summaries(af2_rows, af3_rows, prior=0.01, method="mean", compute_jaccard=True)
    assert len(paired) == 1
    row = paired[0]
    assert row["canonical_job"] == "P00579+P09372"
    # AF2 side: (0.80 + 0.60 + 0 + 0 + 0) / 5 = 0.28; BMA: (0.70 + 0.50 + 0 + 0 + 0) / 5 = 0.24
    assert row["primary_score"] == pytest.approx(0.28)
    assert row["primary_posterior"] == pytest.approx(0.24)
    assert row["partner_score"] == pytest.approx(0.68)
    assert row["contact_jaccard"] == pytest.approx(1.0)
    assert row["consensus_score"] == pytest.approx(0.5 * (0.28 + 0.68))
    assert row["consensus_posterior"] == pytest.approx(
        consensus_log_odds_posterior([0.24, 0.62], prior=0.01)
    )

    # Alias build_consensus_rows & CSV-only compute_jaccard=False mode
    csv_only = build_consensus_rows(af2_rows, af3_rows, method="pose_damped", compute_jaccard=False)
    assert len(csv_only) == 1
    assert math.isnan(csv_only[0]["contact_jaccard"])
    assert csv_only[0]["consensus_score"] == pytest.approx(0.5 * (0.28 + 0.68))

    # Zero-refit Bayes prior shift (e.g. rows calibrated at 0.01 queried at 0.05) + unpaired outer join
    extra_af2 = [
        *af2_rows,
        {
            "jobs": "Q99999+Q88888",
            "backend": "af2",
            "model_used": "model_1_multimer_v3",
            "interface": "A_B",
            "run_models_analysed": "5",
            "run_models_contacting": "0",
            "status": "ok_zero_contacts",
            "metascore_prior": "0.01",
        },
    ]
    outer = pair_consensus_summaries(
        extra_af2,
        af3_rows,
        prior=0.05,
        method="pose_damped",
        compute_jaccard=False,
        include_unpaired=True,
    )
    assert len(outer) == 2
    assert outer[0]["canonical_job"] == "P00579+P09372"
    assert outer[0]["consensus_posterior"] > row["consensus_posterior"]
    assert outer[1]["canonical_job"] == "Q88888+Q99999"
    assert outer[1]["consensus_score"] == pytest.approx(0.0)
    assert outer[1]["consensus_method"] == "single_unpaired"


def test_modified_ptm_residues_and_row_dict_followup_selection() -> None:
    # Modified residues (H_SEP -> S, H_TPO -> T, H_MSE -> M) align identically to unmodified S/T/M
    ch_unmod = _make_chain("A", "ASTMGK", offset_x=0.0, cb_dx=1.2)
    ch_partner = _make_chain("B", "KDLAGW", offset_x=6.0, cb_dx=-1.2)

    ch_ptm = Chain.Chain("A")
    ptm_spec = [(" ", "ALA"), ("H_SEP", "SEP"), ("H_TPO", "TPO"), ("H_MSE", "MSE"), (" ", "GLY"), (" ", "LYS")]
    for idx, (het, rname) in enumerate(ptm_spec, start=1):
        res = Residue.Residue((het, idx, " "), rname, " ")
        ca = np.array([0.0, float(idx) * 3.8, 0.0], dtype=np.float32)
        res.add(Atom.Atom("CA", ca, 85.0, 1.0, " ", "CA", idx * 2, "C"))
        if rname != "GLY":
            res.add(Atom.Atom("CB", ca + np.array([1.2, 0.0, 0.0], dtype=np.float32), 85.0, 1.0, " ", "CB", idx * 2 + 1, "C"))
        ch_ptm.add(res)

    cmap_unmod = extract_cb_contact_map(list(ch_unmod), list(ch_partner))
    cmap_ptm = extract_cb_contact_map(list(ch_ptm), list(ch_partner))
    assert cmap_ptm[0] == "ASTMGK"
    assert contact_map_jaccard(cmap_unmod, cmap_ptm) == pytest.approx(1.0)

    # Row-dict & mapping dispatch for select_top_fraction_followup and select_adaptive_followup
    rows = [{"jobs": f"P{i:05d}+Q{i:05d}", "interface_meta_score_v4": f"{i / 20.0:.3f}"} for i in range(1, 21)]
    top3_rows = select_top_fraction_followup(rows, top_fraction=0.15)
    assert [r["jobs"] for r in top3_rows] == ["P00020+Q00020", "P00019+Q00019", "P00018+Q00018"]

    score_map = {"hit_top": 0.96, "hit_mid": 0.28, "dead_neg": 0.04}
    assert select_adaptive_followup(score_map, low_cutoff=0.18) == ["hit_top", "hit_mid"]



def test_permuted_heterotrimer_interface_slot_validation() -> None:
    """Verify >=3-chain complexes with permuted chain order do not blindly pair positional slots."""
    # Primary: P1+P2+P3 -> slot 0_2 is P1-P3 (score 0.90), slot 1_2 is P2-P3 (score 0.10)
    primary = [
        {
            "jobs": "P11111+P22222+P33333",
            "interface_slot": "0_2",
            "interface": "A_C",
            "interface_meta_score_v4_run_mean": "0.90",
            "interface_meta_posterior_v4_run": "0.80",
        },
        {
            "jobs": "P11111+P22222+P33333",
            "interface_slot": "1_2",
            "interface": "B_C",
            "interface_meta_score_v4_run_mean": "0.10",
            "interface_meta_posterior_v4_run": "0.005",
        },
    ]
    # Partner: P2+P1+P3 -> slot 0_2 is P2-P3 (score 0.20), slot 1_2 is P1-P3 (score 0.80)
    partner = [
        {
            "jobs": "p22222_and_p11111_and_p33333",
            "interface_slot": "0_2",
            "interface": "A_C",
            "interface_meta_score_v4_run_mean": "0.20",
            "interface_meta_posterior_v4_run": "0.01",
        },
        {
            "jobs": "p22222_and_p11111_and_p33333",
            "interface_slot": "1_2",
            "interface": "B_C",
            "interface_meta_score_v4_run_mean": "0.80",
            "interface_meta_posterior_v4_run": "0.70",
        },
    ]
    paired = pair_consensus_summaries(primary, partner, compute_jaccard=False)
    assert len(paired) == 2
    by_slot = {r["interface_slot"]: r for r in paired}
    # Primary slot 0_2 (P1-P3, 0.90) must pair with partner slot 1_2 (P1-P3, 0.80) -> mean 0.85!
    assert float(by_slot["0_2"]["consensus_meta_score_v4"]) == pytest.approx(0.85)
    # Primary slot 1_2 (P2-P3, 0.10) must pair with partner slot 0_2 (P2-P3, 0.20) -> mean 0.15!
    assert float(by_slot["1_2"]["consensus_meta_score_v4"]) == pytest.approx(0.15)
