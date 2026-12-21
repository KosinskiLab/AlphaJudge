"""Unit tests for multi-model, multi-seed, and cross-version consensus & adaptive triage."""
from __future__ import annotations

import math
from Bio.PDB import Atom, Chain, Model, Residue, Structure
import numpy as np
import pytest

from alphajudge.consensus import (
    adaptive_cascade_score,
    aggregate_within_run_scores,
    contact_map_jaccard,
    extract_cb_contact_map,
    needs_second_stage_verification,
    pose_damped_consensus,
)


def _make_chain(cid: str, seq: str, offset_x: float = 0.0, shift_y: float = 0.0) -> Chain.Chain:
    aa1_to_3 = {"A": "ALA", "G": "GLY", "L": "LEU", "K": "LYS", "D": "ASP", "W": "TRP"}
    ch = Chain.Chain(cid)
    for i, aa in enumerate(seq, start=1):
        res = Residue.Residue((" ", i, " "), aa1_to_3[aa], " ")
        ca = np.array([offset_x, float(i) * 3.8 + shift_y, 0.0], dtype=np.float32)
        res.add(Atom.Atom("CA", ca, 85.0, 1.0, " ", "CA", i * 2, "C"))
        if aa != "G":
            cb = ca + np.array([1.2 if cid == "A" else -1.2, 0.0, 0.0], dtype=np.float32)
            res.add(Atom.Atom("CB", cb, 85.0, 1.0, " ", "CB", i * 2 + 1, "C"))
        ch.add(res)
    return ch


def test_within_run_aggregation_pads_missing_models_and_suppresses_single_model_outlier() -> None:
    # Mirrors degree1 A8MR65+Q8H156: 1 model hallucinates 0.42, 3 models score ~0.10, 1 model has no <8A interface
    summary = aggregate_within_run_scores([0.42, 0.12, 0.10, 0.08], expected_models=5)
    assert summary.n_present == 4
    assert summary.n_expected == 5
    assert summary.interface_fraction == pytest.approx(0.8)
    assert summary.max_score == pytest.approx(0.42)
    assert summary.mean_score == pytest.approx((0.42 + 0.12 + 0.10 + 0.08 + 0.0) / 5.0)
    assert summary.median_score == pytest.approx(0.10)


def test_contact_map_jaccard_handles_glycine_and_chain_order_swap() -> None:
    ch_a1 = _make_chain("A", "AGLKDW", offset_x=0.0)
    ch_b1 = _make_chain("B", "KDLAGW", offset_x=6.0)
    cmap1 = extract_cb_contact_map(list(ch_a1), list(ch_b1))
    assert len(cmap1[2]) > 0

    # Identical geometry with swapped chain order (B first, A second) -> Jaccard == 1.0
    ch_b_swap = _make_chain("A", "KDLAGW", offset_x=6.0)
    ch_a_swap = _make_chain("B", "AGLKDW", offset_x=0.0)
    # Adjust CB direction on swapped chains to match exact 3D points
    for r_orig, r_sw in zip(ch_b1, ch_b_swap):
        for a in r_orig:
            r_sw[a.id].coord = a.coord.copy()
    for r_orig, r_sw in zip(ch_a1, ch_a_swap):
        for a in r_orig:
            r_sw[a.id].coord = a.coord.copy()
    cmap_swapped = extract_cb_contact_map(list(ch_b_swap), list(ch_a_swap))
    assert contact_map_jaccard(cmap1, cmap_swapped) == pytest.approx(1.0)

    # Displaced non-overlapping docking site -> Jaccard == 0.0
    ch_b_shifted = _make_chain("B", "KDLAGW", offset_x=6.0, shift_y=100.0)
    cmap_disjoint = extract_cb_contact_map(list(ch_a1), list(ch_b_shifted))
    assert contact_map_jaccard(cmap1, cmap_disjoint) == 0.0

    # Sequence mismatch raises ValueError instead of silently comparing wrong residues
    ch_wrong = _make_chain("B", "AAAAAA", offset_x=6.0)
    cmap_wrong = extract_cb_contact_map(list(ch_a1), list(ch_wrong))
    with pytest.raises(ValueError, match="Incompatible chain sequences"):
        contact_map_jaccard(cmap1, cmap_wrong)


def test_pose_damped_consensus_rewards_agreement_without_erasing_single_run_rescues() -> None:
    c_same1 = ("AAAA", "LLLL", frozenset({(0, 0), (1, 1), (2, 2)}))
    c_same2 = ("AAAA", "LLLL", frozenset({(0, 0), (1, 1), (2, 2)}))
    c_diff = ("AAAA", "LLLL", frozenset({(3, 3)}))

    agreed = pose_damped_consensus([0.60, 0.60], [c_same1, c_same2])
    disjoint = pose_damped_consensus([0.60, 0.60], [c_same1, c_diff])
    rescue = pose_damped_consensus([0.72, 0.06], [c_same1, ("AAAA", "LLLL", frozenset())])

    assert agreed.mean_contact_jaccard == pytest.approx(1.0)
    assert agreed.pose_damped_score == pytest.approx(0.60)
    assert disjoint.mean_contact_jaccard == pytest.approx(0.0)
    assert disjoint.pose_damped_score == pytest.approx(0.60 * math.sqrt(0.5))
    # Single-version rescue retains >= 0.707 * mean instead of collapsing to min=0.06
    assert rescue.pose_damped_score == pytest.approx(0.39 * math.sqrt(0.5))
    assert rescue.pose_damped_score > 0.27


def test_adaptive_cascade_monotonic_boundary_and_uncertainty_triage() -> None:
    assert not needs_second_stage_verification(0.12, low_cutoff=0.18, high_certainty_cutoff=0.70)
    assert needs_second_stage_verification(0.35, low_cutoff=0.18, high_certainty_cutoff=0.70)
    assert not needs_second_stage_verification(0.82, low_cutoff=0.18, high_certainty_cutoff=0.70, within_run_std=0.02)
    assert needs_second_stage_verification(0.82, low_cutoff=0.18, high_certainty_cutoff=0.70, within_run_std=0.14)

    # Monotonic boundary: untriggered pair just below 0.18 cannot outrank triggered pair at 0.18 even if Stage 2 = 0.0
    untrig = adaptive_cascade_score(0.179, None, low_cutoff=0.18, high_certainty_cutoff=0.70)
    trig_zero = adaptive_cascade_score(0.180, 0.0, low_cutoff=0.18, high_certainty_cutoff=0.70)
    high_cert = adaptive_cascade_score(0.85, None, low_cutoff=0.18, high_certainty_cutoff=0.70)
    assert untrig < trig_zero
    assert high_cert == pytest.approx(0.85)
