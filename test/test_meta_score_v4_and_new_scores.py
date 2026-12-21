"""Unit and integration tests for MIT-clean Fisher Meta v4, 20 A crop, conservation, external hooks, and cache."""

from __future__ import annotations

import csv
import gzip
import io
import json
import lzma
import math
import os
from pathlib import Path
import pickle
import stat
import sys

from Bio.PDB import Atom, Chain, Model, PDBIO, Residue, Structure
import numpy as np
import pytest

from alphajudge import cache, cli, meta_score_v4, runner
from alphajudge.biophysics import (
    buried_surface_area,
    ccp4_shape_complementarity,
    crop_residues_to_interface_shell,
    discover_run_chain_msas,
    hydrogen_bonds,
    interface_solvation_energy,
    score_interface_conservation,
    shape_complementarity,
    write_interface_cropped_pdb,
)
from alphajudge.biophysics.conservation import (
    _MONOMER_TRACK_CACHE,
    _compute_monomer_profile,
    safe_pickle_load,
)
from alphajudge.contact_probs import (
    compute_actifptm_pgated,
    contact_probs_from_distogram,
)
from alphajudge.external_scores import (
    _load_voroif_v2_bundle,
    parse_foldseek_multimer_hits_for_remote_cotm,
    resolve_foldseek_db_prefix,
    score_single_voroif_v2_graph,
)
from alphajudge.parsers import AF2Parser, ParseOptions
from alphajudge.runner import _build_scoring_settings

_AF_64_BIN_EDGES = np.linspace(2.3125, 21.6875, 63, dtype=float)


def _build_protein_dimer(
    seq_a: str = "ARNDCEQGHILK",
    seq_b: str = "DFPWTYVALKRE",
    separation: float = 5.2,
) -> Structure.Structure:
    aa1_to_3 = {
        "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
        "E": "GLU", "Q": "GLN", "G": "GLY", "H": "HIS", "I": "ILE",
        "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
        "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
    }
    struct = Structure.Structure("dimer")
    model = Model.Model(0)
    struct.add(model)
    serial = 1
    for c_idx, (cid, seq) in enumerate((("A", seq_a), ("B", seq_b))):
        ch = Chain.Chain(cid)
        model.add(ch)
        y_base = 0.0 if c_idx == 0 else separation
        for r_i, aa1 in enumerate(seq, 1):
            rname = aa1_to_3[aa1]
            res = Residue.Residue((" ", r_i, " "), rname, " ")
            ch.add(res)
            x = 3.8 * r_i
            z = 0.6 * ((r_i % 3) - 1)
            atoms_spec = [("N", -0.5, 0.0, "N"), ("CA", 0.0, 0.0, "C"), ("C", 0.5, 0.0, "C"), ("O", 0.7, 0.4, "O")]
            if rname != "GLY":
                dy = 1.1 if c_idx == 0 else -1.1
                atoms_spec.append(("CB", 0.1, dy, "C"))
                atoms_spec.append(("CG", 0.2, 1.8 * np.sign(dy), "C"))
            for aname, dx, dy_off, elem in atoms_spec:
                res.add(
                    Atom.Atom(
                        aname,
                        np.array([x + dx, y_base + dy_off, z], dtype=float),
                        88.0,
                        1.0,
                        " ",
                        aname,
                        serial,
                        element=elem,
                    )
                )
                serial += 1
    return struct


def test_actifptm_pgated_math() -> None:
    rng = np.random.default_rng(7)
    logits = rng.normal(size=(10, 10, 64)).astype(np.float32)
    logits = 0.5 * (logits + logits.transpose(1, 0, 2))
    logits[2, 7, :6] += 5.0
    logits[7, 2, :6] += 5.0

    p_cp8 = contact_probs_from_distogram(logits, _AF_64_BIN_EDGES, 8.0)
    pae_good = np.full((10, 10), 2.0, dtype=float)
    pae_bad = np.full((10, 10), 25.0, dtype=float)
    idx1 = np.arange(0, 5)
    idx2 = np.arange(5, 10)
    s_good = compute_actifptm_pgated(pae_good, p_cp8, idx1, idx2)
    s_bad = compute_actifptm_pgated(pae_bad, p_cp8, idx1, idx2)
    assert 0.0 < s_bad < s_good <= 1.0
    assert math.isnan(compute_actifptm_pgated(pae_good, None, idx1, idx2))
    assert math.isnan(compute_actifptm_pgated(None, p_cp8, idx1, idx2))


def test_pure_numpy_henikoff_jsd_and_optional_rate4site(tmp_path: Path) -> None:
    seq_a = "MPVEEPLATLSSIPDSSADQAPPL"
    seq_b = "GDEVKAAQKLLEFVKSHFSRQLED"
    struct = _build_protein_dimer(seq_a, seq_b, separation=4.8)

    rng = np.random.default_rng(19)
    alphabet = list("ACDEFGHIKLMNPQRSTVWY")

    def _make_a3m(q: str) -> str:
        lines = [f">query\n{q}\n"]
        for k in range(40):
            chars = list(q)
            for pos in range(len(q)):
                if pos < 5 or pos > 19:
                    chars[pos] = alphabet[int(rng.integers(0, 20))]
                elif k % 7 == 0:
                    chars[pos] = alphabet[int(rng.integers(0, 20))]
            lines.append(f">hom_{k}\n{''.join(chars)}\n")
        return "".join(lines)

    run_dir = tmp_path / "af2_msa_run"
    (run_dir / "msas/A").mkdir(parents=True)
    (run_dir / "msas/B").mkdir(parents=True)
    (run_dir / "msas/A/uniref90_hits.a3m").write_text(_make_a3m(seq_a))
    (run_dir / "msas/B/uniref90_hits.a3m").write_text(_make_a3m(seq_b))

    discovered = discover_run_chain_msas(run_dir, [struct[0]["A"], struct[0]["B"]])
    assert set(discovered) == {"A", "B"}

    res_jsd = score_interface_conservation(
        list(struct[0]["A"]), list(struct[0]["B"]),
        discovered["A"], discovered["B"],
        rate4site_mode="off",
    )
    assert math.isfinite(res_jsd.henikoff_jsd_score)
    assert math.isnan(res_jsd.consurf_evo_score)
    assert res_jsd.neff_min > 2.0

    mock_r4s = tmp_path / "rate4site"
    mock_r4s.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "args = sys.argv[1:]\n"
        "s_file = args[args.index('-s') + 1]\n"
        "o_file = args[args.index('-o') + 1]\n"
        "y_file = args[args.index('-y') + 1]\n"
        "q = [ln.strip() for ln in open(s_file) if ln.strip() and not ln.startswith('>')][0]\n"
        "with open(o_file, 'w') as fo, open(y_file, 'w') as fy:\n"
        "    for i, ch in enumerate(q, 1):\n"
        "        sc = -1.4 if 6 <= i <= 19 else 1.1\n"
        "        or_v = 0.15 if 6 <= i <= 19 else 1.8\n"
        "        fo.write(f'{i:4d} {ch} {sc:8.4f} [-1.8000, -1.0000] 0.3500 20/20\\n')\n"
        "        fy.write(f'{i:4d} {ch} {or_v:8.4f} [0.0500, 0.3000] 0.1000 20/20\\n')\n"
    )
    mock_r4s.chmod(mock_r4s.stat().st_mode | stat.S_IEXEC)

    res_r4s = score_interface_conservation(
        list(struct[0]["A"]), list(struct[0]["B"]),
        discovered["A"], discovered["B"],
        rate4site_bin=mock_r4s,
        rate4site_mode="on",
    )
    assert math.isfinite(res_r4s.consurf_evo_score)
    assert res_r4s.henikoff_jsd_score == pytest.approx(res_jsd.henikoff_jsd_score)


def test_monomer_msa_cache_hashes_middle_sequences_and_is_order_independent() -> None:
    q = "ACDEFGHIKLMNPQRSTVWY"
    # 13-row alignments identical in rows 0..7 and 9..12, differing ONLY in row 8 (9th sequence)
    msa_a = [("query", q)] + [(f"h{k}", q) for k in range(12)]
    mut = "W" * 10 + q[10:]  # 50% identity to query -> survives min_qid=30 and adds a distinct cluster
    msa_b = list(msa_a)
    msa_b[8] = ("h7_mut", mut)

    _MONOMER_TRACK_CACHE.clear()
    cold_b = float(np.median(_compute_monomer_profile(msa_b, None)["m2_neff_pos"]))
    _MONOMER_TRACK_CACHE.clear()
    _ = _compute_monomer_profile(msa_a, None)
    warm_b = float(np.median(_compute_monomer_profile(msa_b, None)["m2_neff_pos"]))
    assert warm_b == pytest.approx(cold_b)
    assert warm_b > 1.0


def test_20A_sc_crop_exact_parity_and_15000_atom_overflow_protection(tmp_path: Path) -> None:
    seq_long = "ARNDCEQGHILKMFPSTWYV" * 6
    struct = _build_protein_dimer(seq_long, seq_long, separation=5.0)
    for r_i, res in enumerate(struct[0]["B"], 1):
        if r_i > 25:
            shift = np.array([0.0, 45.0 + 0.5 * r_i, 0.0])
            for atom in res:
                atom.coord = atom.coord + shift

    chA = list(struct[0]["A"])
    chB = list(struct[0]["B"])
    cropA, cropB = crop_residues_to_interface_shell(chA, chB, cutoff=20.0)
    assert 0 < len(cropA) < len(chA)
    assert 0 < len(cropB) < len(chB)

    assert shape_complementarity(chA, chB, crop_cutoff=20.0) == pytest.approx(
        shape_complementarity(chA, chB, crop_cutoff=0.0), abs=1e-12
    )
    assert buried_surface_area(cropA, cropB) == pytest.approx(buried_surface_area(chA, chB), abs=1e-6)
    assert interface_solvation_energy(cropA, cropB) == pytest.approx(
        interface_solvation_energy(chA, chB), abs=1e-6
    )
    assert hydrogen_bonds(cropA, cropB) == hydrogen_bonds(chA, chB)

    giant = Structure.Structure("giant")
    gmodel = Model.Model(0)
    giant.add(gmodel)
    serial = 1
    for c_idx, cid in enumerate(("A", "B")):
        ch = Chain.Chain(cid)
        gmodel.add(ch)
        for r_i in range(1, 1601):
            res = Residue.Residue((" ", r_i, " "), "ARG", " ")
            ch.add(res)
            y = (0.0 if c_idx == 0 else 5.2) if r_i <= 40 else (0.0 if c_idx == 0 else 55.0 + 0.05 * r_i)
            for k, aname in enumerate(("N", "CA", "C", "O", "CB", "CG")):
                res.add(
                    Atom.Atom(
                        aname,
                        np.array([3.8 * (r_i % 80) + 0.3 * k, y, 4.0 * (r_i // 80)], dtype=float),
                        85.0, 1.0, " ", aname, serial, element=aname[0],
                    )
                )
                serial += 1

    cropped_pdb = tmp_path / "giant_cropped.pdb"
    n_a, n_b, n_atoms, _ = write_interface_cropped_pdb(
        list(gmodel["A"]), list(gmodel["B"]), cropped_pdb, cutoff=20.0, max_atoms=13500
    )
    assert n_a > 0 and n_b > 0
    assert 0 < n_atoms <= 13500

    mock_sc = tmp_path / "mock_ccp4_sc"
    mock_sc.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "pdb_p = sys.argv[sys.argv.index('XYZIN') + 1]\n"
        "n_at = sum(1 for ln in open(pdb_p) if ln.startswith('ATOM  '))\n"
        "if n_at >= 15000:\n"
        "    sys.stderr.write('SC: MAXATOM exceeded\\n')\n"
        "    sys.exit(1)\n"
        "print(' Shape complementarity statistic Sc =   0.642')\n"
    )
    mock_sc.chmod(mock_sc.stat().st_mode | stat.S_IEXEC)
    assert ccp4_shape_complementarity(list(gmodel["A"]), list(gmodel["B"]), sc_bin=mock_sc) == pytest.approx(0.642)


def test_ccp4_sc_enforces_atom_limit_without_invoking_binary(tmp_path: Path) -> None:
    struct = _build_protein_dimer("RRRRLLLL", "DDDDFFFF", separation=4.8)
    sentinel = tmp_path / "was_called"
    mock_sc = tmp_path / "never_call_sc"
    mock_sc.write_text(
        f"#!{sys.executable}\n"
        f"open({str(sentinel)!r}, 'w').write('called')\n"
        "print(' Shape complementarity statistic Sc =   0.500')\n"
    )
    mock_sc.chmod(mock_sc.stat().st_mode | stat.S_IEXEC)

    # Set max_atoms smaller than even the smallest 10.5 A shell so the post-crop guard triggers
    val = ccp4_shape_complementarity(
        list(struct[0]["A"]), list(struct[0]["B"]), sc_bin=mock_sc, max_atoms=10
    )
    assert math.isnan(val)
    assert not sentinel.exists()


def test_foldseek_multimer_remote_cotm_parser_and_runner_hook(tmp_path: Path) -> None:
    db_dir = tmp_path / "pdb_db"
    db_dir.mkdir()
    (db_dir / "pdb.dbtype").write_bytes(b"\x00")
    assert resolve_foldseek_db_prefix(db_dir) == (db_dir / "pdb").resolve()
    assert resolve_foldseek_db_prefix(db_dir / "pdb") == (db_dir / "pdb").resolve()

    hits = tmp_path / "hits.tsv"
    row_a_rem = ["q000000_A", "1abc_A", "0.18", "120", "1e-12", "180", "0.75", "0.72", "0.74", "0.70", "0.71", "1", "0.8", "0.9", "0.9", "140", "145", "0.98", "1.8", "22", "1", "120", "1", "120"]
    row_b_rem = ["q000000_B", "1abc_B", "0.21", "110", "1e-10", "150", "0.70", "0.68", "0.70", "0.70", "0.71", "1", "0.8", "0.9", "0.9", "130", "135", "0.96", "2.0", "23", "1", "110", "1", "110"]
    row_a_hom = ["q000001_A", "9xyz_A", "0.82", "140", "1e-40", "400", "0.95", "0.94", "0.95", "0.92", "0.93", "2", "0.9", "0.98", "0.98", "145", "145", "1.0", "0.8", "115", "1", "140", "1", "140"]
    row_b_hom = ["q000001_B", "9xyz_B", "0.79", "130", "1e-35", "380", "0.93", "0.92", "0.93", "0.92", "0.93", "2", "0.9", "0.98", "0.98", "135", "135", "1.0", "0.9", "103", "1", "130", "1", "130"]
    hits.write_text("\n".join("\t".join(r) for r in (row_a_rem, row_b_rem, row_a_hom, row_b_hom)) + "\n")

    parsed = parse_foldseek_multimer_hits_for_remote_cotm(hits, ["q000000", "q000001"])
    assert parsed["q000000"] > 1.5
    assert parsed["q000001"] == 0.0

    # End-to-end runner test with a mock foldseek binary + AF2 run with 64-bin distogram pickle
    run_dir = tmp_path / "af2_full_v4"
    run_dir.mkdir()
    model_name = "model_1_multimer_v3_pred_0"
    struct = _build_protein_dimer("ARNDCEQGHILK", "DFPWTYVALKRE", separation=5.0)
    writer = PDBIO()
    writer.set_structure(struct)
    writer.save(str(run_dir / f"relaxed_{model_name}.pdb"))
    (run_dir / "ranking_debug.json").write_text(
        json.dumps({"order": [model_name], "iptm+ptm": {model_name: 0.81}, "iptm": {model_name: 0.83}, "ptm": {model_name: 0.73}})
    )
    n_res = 24
    pae = np.full((n_res, n_res), 0.3, dtype=np.float32)
    logits = np.full((n_res, n_res, 64), -3.0, dtype=np.float32)
    logits[:12, 12:, :8] = 2.5
    logits[12:, :12, :8] = 2.5
    with gzip.open(run_dir / f"result_{model_name}.pkl.gz", "wb") as fh:
        pickle.dump(
            {
                "predicted_aligned_error": pae,
                "distogram": {"logits": logits, "bin_edges": _AF_64_BIN_EDGES},
                "iptm": 0.83,
                "ptm": 0.73,
            },
            fh,
        )

    mock_fs = tmp_path / "foldseek"
    mock_fs.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        "qdir = pathlib.Path(sys.argv[2])\n"
        "hits_out = pathlib.Path(sys.argv[4])\n"
        "lines = []\n"
        "for p in sorted(qdir.glob('*.pdb')):\n"
        "    q = p.stem\n"
        "    lines.append('\\t'.join([f'{q}_A','1abc_A','0.15','12','1e-6','95','0.7','0.65','0.7','0.68','0.68','1','0.8','0.9','0.9','12','12','0.95','1.5','2','1','12','1','12']))\n"
        "    lines.append('\\t'.join([f'{q}_B','1abc_B','0.19','12','1e-6','90','0.7','0.64','0.7','0.68','0.68','1','0.8','0.9','0.9','12','12','0.94','1.6','2','1','12','1','12']))\n"
        "hits_out.write_text('\\n'.join(lines) + '\\n')\n"
    )
    mock_fs.chmod(mock_fs.stat().st_mode | stat.S_IEXEC)

    out_csv = runner.process(
        str(run_dir), 8.0, 100.0, "best",
        skip_pae_png=True,
        foldseek_pdb_db=db_dir,
        foldseek_bin=mock_fs,
    )
    rows = list(csv.DictReader(out_csv.open()))
    assert len(rows) == 1
    r = rows[0]
    assert float(r["interface_actifptm_pgated"]) > 0.5
    assert "interface_bayesian_prior_cp" not in r
    assert "interface_naive_bayes_top10_cp" not in r
    assert "interface_meta_score_v4_gbdt" not in r
    assert float(r["interface_foldseek_remote_cotm"]) > 0.5
    assert 0.0 < float(r["interface_meta_score_v4"]) <= 1.0
    assert 0.0 < float(r["interface_meta_posterior_v4"]) < 1.0


def test_external_scorers_distinguish_missing_or_corrupt_outputs_from_zero(tmp_path: Path) -> None:
    # 1. Foldseek missing file -> FileNotFoundError; corrupt non-empty -> ValueError; empty -> 0.0
    with pytest.raises(FileNotFoundError):
        parse_foldseek_multimer_hits_for_remote_cotm(tmp_path / "does_not_exist.tsv", ["q0"])
    empty_tsv = tmp_path / "empty.tsv"
    empty_tsv.write_text("")
    assert parse_foldseek_multimer_hits_for_remote_cotm(empty_tsv, ["q0"]) == {"q0": 0.0}
    corrupt_tsv = tmp_path / "corrupt.tsv"
    corrupt_tsv.write_text("not\ta\tvalid\tfoldseek\trow\n")
    with pytest.raises(ValueError, match="Malformed Foldseek"):
        parse_foldseek_multimer_hits_for_remote_cotm(corrupt_tsv, ["q0"])

    # 2. VoroIF missing or malformed node table -> NaN; valid header with 0 rows -> 0.0
    assert math.isnan(score_single_voroif_v2_graph(tmp_path / "missing_nodes", tmp_path / "missing_links", {}, {}, []))
    bad_nodes = tmp_path / "bad_nodes"
    bad_nodes.write_text("foo bar\n1 2\n")
    assert math.isnan(score_single_voroif_v2_graph(bad_nodes, tmp_path / "missing_links", {}, {}, []))
    from alphajudge.external_scores import V2_RAW_COLS_TO_COEFF
    hdr_only = tmp_path / "hdr_only_nodes"
    hdr_only.write_text(" ".join(["area", *V2_RAW_COLS_TO_COEFF]) + "\n")
    assert score_single_voroif_v2_graph(hdr_only, tmp_path / "missing_links", {}, {}, []) == 0.0


def test_meta_score_v4_fisher_regimes_monotonicity_and_strict_posterior() -> None:
    assert meta_score_v4._PARAMS["goap_included"] is False
    assert "goap_r6_cnorm" not in meta_score_v4.FEATURE_DIRECTIONS
    assert "interface_naive_bayes_top10_cp" not in meta_score_v4.FEATURE_DIRECTIONS
    assert "interface_bayesian_prior_cp" not in meta_score_v4.FEATURE_DIRECTIONS
    assert "gbdt" not in meta_score_v4._PARAMS["frozen_models"]["af3"]

    sample = {
        "backend": "af3",
        "contact_thresh": 8.0,
        "pae_filter": 100.0,
        "ipsae_pae_cutoff": 10.0,
        "interface_LIS": 0.42,
        "interface_ipSAE": 0.58,
        "interface_pDockQ2": 0.28,
        "iptm": 0.72,
        "confidence_score": 0.76,
        "average_interface_pae": 6.5,
        "pDockQ/mpDockQ": 0.52,
        "interface_sc": 0.61,
        "interface_hb": 11.0,
        "interface_solv_en": -16.0,
        "interface_contact_prob_top10_mean": 0.84,
        "interface_actifptm_pgated": 0.74,
        "interface_henikoff_jsd_score": 0.32,
        "interface_neff_min": 85.0,
    }

    assert meta_score_v4.select_regime(sample) == "with_cp"
    s_f = meta_score_v4.interface_meta_score(sample)
    p01 = meta_score_v4.interface_meta_posterior(sample, prior=0.01)
    p50 = meta_score_v4.interface_meta_posterior(sample, prior=0.50)
    assert 0.0 < s_f <= 1.0
    assert 0.0 < p01 < p50 < 1.0

    for feat in (
        "interface_contact_prob_top10_mean",
        "interface_ipSAE",
        "average_interface_pae",
        "interface_sc",
        "interface_solv_en",
        "interface_actifptm_pgated",
        "interface_henikoff_jsd_score",
    ):
        direction = meta_score_v4.FEATURE_DIRECTIONS[feat]
        r_lo = dict(sample)
        r_hi = dict(sample)
        v0 = float(sample[feat])
        delta = max(0.25, 0.20 * abs(v0))
        r_lo[feat] = v0 - delta * direction
        r_hi[feat] = v0 + delta * direction
        assert meta_score_v4.interface_meta_score(r_lo) <= meta_score_v4.interface_meta_score(r_hi) + 1e-12

    # Strict calibration contract: arbitrary unmatched >=3-feature subset must return NaN posterior
    uncalibrated_partial = {
        "backend": "af2",
        "contact_thresh": 8.0,
        "pae_filter": 100.0,
        "ipsae_pae_cutoff": 10.0,
        "interface_LIS": 0.5,
        "interface_ipSAE": 0.6,
        "interface_contact_prob_top10_mean": 0.8,
        "interface_sc": 0.65,
    }
    assert math.isfinite(meta_score_v4.interface_meta_score(uncalibrated_partial))
    assert math.isnan(meta_score_v4.interface_meta_posterior(uncalibrated_partial))

    # without_cp regime (Boltz-2 / ColabFold), including PAE-absent Boltz-2 calibrated signature
    nocp = {k: v for k, v in sample.items() if k not in meta_score_v4.DISTOGRAM_COLS}
    nocp["backend"] = "boltz2"
    assert meta_score_v4.select_regime(nocp) == "without_cp"
    assert 0.0 < meta_score_v4.interface_meta_score(nocp) <= 1.0
    assert 0.0 < meta_score_v4.interface_meta_posterior(nocp) < 1.0

    nocp_nopae = {
        k: v for k, v in nocp.items()
        if k not in {"interface_LIS", "interface_ipSAE", "interface_pDockQ2", "average_interface_pae"}
    }
    assert meta_score_v4.select_regime(nocp_nopae) == "without_cp"
    assert 0.0 < meta_score_v4.interface_meta_score(nocp_nopae) <= 1.0
    assert 0.0 < meta_score_v4.interface_meta_posterior(nocp_nopae) < 1.0

    # coord_only regime (Python row-scoring API)
    coord = {
        "backend": "af3",
        "contact_thresh": 8.0,
        "pae_filter": 100.0,
        "ipsae_pae_cutoff": 10.0,
        "interface_sc": 0.64,
        "interface_hb": 10.0,
        "interface_solv_en": -18.0,
        "interface_henikoff_jsd_score": 0.35,
    }
    assert meta_score_v4.select_regime(coord) == "coord_only"
    assert 0.0 < meta_score_v4.interface_meta_score(coord) <= 1.0
    assert 0.0 < meta_score_v4.interface_meta_posterior(coord) < 1.0


def test_new_cli_flags_forward_cleanly(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(cli, "process_many", lambda *a, **kw: calls.append(kw))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "alphajudge",
            "run_dir",
            "--no-report",
            "--foldseek-pdb-db",
            "/tmp/fake_pdb_db",
            "--with-voroif",
            "--msa-dir",
            "/tmp/msas",
            "--no-auto-features",
            "--rate4site-mode",
            "off",
            "--sc-backend",
            "ccp4",
        ],
    )
    cli.main()
    assert len(calls) == 1
    assert calls[0]["foldseek_pdb_db"] == "/tmp/fake_pdb_db"
    assert calls[0]["voroif_mode"] == "on"
    assert calls[0]["msa_dirs"] == ["/tmp/msas"]
    assert calls[0]["auto_features"] is False
    assert calls[0]["rate4site_mode"] == "off"
    assert calls[0]["sc_backend"] == "ccp4"


class _FakeAlphaPulldownMonomericObject:
    def __init__(self, seq: str, msa: np.ndarray) -> None:
        self.sequence = seq
        self.feature_dict = {"sequence": np.array([seq.encode("ascii")]), "msa": msa}


def test_safe_pickle_unpickler_blocks_exploits_and_loads_alphapulldown(tmp_path: Path) -> None:
    # Malicious pickle payloads invoking builtins.eval / os.system must be rejected
    class _ExploitEval:
        def __reduce__(self):
            return (eval, ("1+1",))

    class _ExploitSystem:
        def __reduce__(self):
            return (os.system, ("echo hacked",))

    for payload in (_ExploitEval(), _ExploitSystem()):
        raw = pickle.dumps(payload)
        with pytest.raises(pickle.UnpicklingError, match="Disallowed pickle global"):
            safe_pickle_load(io.BytesIO(raw))

    seq_a = "MPVEEPLATLSSIPDSSADQAPPL"
    seq_b = "GDEVKAAQKLLEFVKSHFSRQLED"
    struct = _build_protein_dimer(seq_a, seq_b, separation=4.8)
    hh_order = {c: i for i, c in enumerate("ACDEFGHIKLMNPQRSTVWYX-")}

    def _encode_msa(seq: str) -> np.ndarray:
        row0 = np.array([hh_order[c] for c in seq], dtype=np.int32)
        rows = [row0]
        for k in range(25):
            r = row0.copy()
            r[k % len(seq)] = (r[k % len(seq)] + 1) % 20
            rows.append(r)
        return np.stack(rows, axis=0)

    campaign = tmp_path / "ap_campaign"
    feat_dir = campaign / "features"
    run_dir = campaign / "predictions" / "P32367+Q12308"
    feat_dir.mkdir(parents=True)
    run_dir.mkdir(parents=True)

    for idx in range(80):
        (feat_dir / f"A00{idx:03d}.pkl.xz").write_bytes(b"not_a_valid_pickle")
    with lzma.open(feat_dir / "P32367.pkl.xz", "wb") as fh:
        pickle.dump(_FakeAlphaPulldownMonomericObject(seq_a, _encode_msa(seq_a)), fh)
    with lzma.open(feat_dir / "Q12308.pkl.xz", "wb") as fh:
        pickle.dump(_FakeAlphaPulldownMonomericObject(seq_b, _encode_msa(seq_b)), fh)

    found = discover_run_chain_msas(run_dir, [struct[0]["A"], struct[0]["B"]])
    assert set(found.keys()) == {"A", "B"}
    assert found["A"][0][0][1] == seq_a
    assert found["B"][0][0][1] == seq_b

    # --no-auto-features disables sibling features/ discovery
    found_off = discover_run_chain_msas(run_dir, [struct[0]["A"], struct[0]["B"]], auto_features=False)
    assert found_off == {}


def test_msa_discovery_direct_json_file_and_deeper_external_override(tmp_path: Path) -> None:
    seq_a = "MPVEEPLATLSSIPDSSADQAPPL"
    seq_b = "GDEVKAAQKLLEFVKSHFSRQLED"
    struct = _build_protein_dimer(seq_a, seq_b, separation=4.8)

    run_dir = tmp_path / "af3_empty_local"
    run_dir.mkdir()
    # Local AF3 data JSON has empty unpairedMsa -> must NOT register N=1 or block --msa-dir
    (run_dir / "job_data.json").write_text(json.dumps({
        "sequences": [
            {"protein": {"id": "A", "sequence": seq_a, "unpairedMsa": "", "pairedMsa": ""}},
            {"protein": {"id": "B", "sequence": seq_b, "unpairedMsa": "", "pairedMsa": ""}},
        ]
    }))
    assert discover_run_chain_msas(run_dir, [struct[0]["A"], struct[0]["B"]]) == {}

    ext_dir = tmp_path / "ext_json"
    ext_dir.mkdir()
    ext_json = ext_dir / "external_data.json"
    ext_json.write_text(json.dumps({
        "sequences": [
            {"protein": {"id": "A", "sequence": seq_a, "unpairedMsa": f">q\n{seq_a}\n>h1\n{seq_a[:-1]}A\n>h2\n{seq_a[:-1]}G\n"}},
            {"protein": {"id": "B", "sequence": seq_b, "unpairedMsa": f">q\n{seq_b}\n>h1\n{seq_b[:-1]}A\n"}},
        ]
    }))
    # Direct JSON file path and parent directory must return identical MSAs
    via_file = discover_run_chain_msas(run_dir, [struct[0]["A"], struct[0]["B"]], msa_dirs=[ext_json])
    via_dir = discover_run_chain_msas(run_dir, [struct[0]["A"], struct[0]["B"]], msa_dirs=[ext_dir])
    assert set(via_file) == {"A", "B"}
    assert len(via_file["A"][0]) == 3
    assert len(via_file["B"][0]) == 2
    assert len(via_dir["A"][0]) == len(via_file["A"][0])


def test_prebatch_toctou_invalidates_stale_precomputed_scores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_dir = tmp_path / "af2_toctou"
    run_dir.mkdir()
    model_name = "model_1_multimer_v3_pred_0"
    struct = _build_protein_dimer("ARNDCEQGHILK", "DFPWTYVALKRE", separation=5.0)
    writer = PDBIO()
    writer.set_structure(struct)
    writer.save(str(run_dir / f"relaxed_{model_name}.pdb"))
    (run_dir / "ranking_debug.json").write_text(json.dumps({"order": [model_name]}))
    pae = np.full((24, 24), 1.0, dtype=np.float32)
    with gzip.open(run_dir / f"result_{model_name}.pkl.gz", "wb") as fh:
        pickle.dump({"predicted_aligned_error": pae, "iptm": 0.7, "ptm": 0.7}, fh)

    db_dir = tmp_path / "pdb_db"
    db_dir.mkdir()
    (db_dir / "pdb.dbtype").write_bytes(b"\x00")
    ikey = f"{run_dir.resolve()}::{model_name}::A_B"

    rescore_calls: list[int] = []
    monkeypatch.setattr(
        runner,
        "score_foldseek_multimer_interfaces",
        lambda items, *a, **kw: (rescore_calls.append(len(items)) or {k: 0.77 for k, _, _ in items}),
    )

    out_csv = runner.process(
        str(run_dir), 8.0, 100.0, "best",
        skip_pae_png=True,
        skip_biophysical_scores=True,
        foldseek_pdb_db=db_dir,
        precomputed_foldseek={ikey: 0.11},
        precomputed_request={"stale": True},
    )
    rows = list(csv.DictReader(out_csv.open()))
    assert rescore_calls == [1]
    assert float(rows[0]["interface_foldseek_remote_cotm"]) == pytest.approx(0.77)


@pytest.mark.parametrize("cache_validation", ["stat", "content"])
def test_cache_fingerprints_external_msa_dir_and_sibling_features(
    tmp_path: Path, cache_validation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    campaign = tmp_path / "ap_campaign"
    feat_dir = campaign / "features"
    run_dir = campaign / "predictions" / "P32367+Q12308"
    ext_msa_dir = tmp_path / "external_msas"
    feat_dir.mkdir(parents=True)
    run_dir.mkdir(parents=True)
    ext_msa_dir.mkdir(parents=True)

    (run_dir / "ranking_debug.json").write_text('{"order": ["model_1"]}')
    for idx in range(5):
        (feat_dir / f"A00{idx:03d}.pkl.xz").write_bytes(b"decoy")
    sibling_feat = feat_dir / "P32367.pkl.xz"
    sibling_feat.write_bytes(b"PAYLOAD_AAAA")
    ext_a3m = ext_msa_dir / "chainA.a3m"
    ext_a3m.write_text(">q\nAAAA\n>h1\nAAAB\n")

    csv_path = run_dir / "interfaces.csv"
    settings_with_ext = cache.ScoringSettings(msa_dirs=(str(ext_msa_dir.resolve()),))

    if cache_validation == "stat":
        orig_digest = cache.file_digest
        def guarded_digest(p: Path) -> str:
            assert p.resolve() not in {ext_a3m.resolve(), sibling_feat.resolve()}
            return orig_digest(p)
        monkeypatch.setattr(cache, "file_digest", guarded_digest)

    req_before = cache.request_identity(
        run_dir, csv_path, settings=settings_with_ext, cache_validation=cache_validation
    )
    assert str(ext_a3m.resolve()) in req_before["external_inputs"]
    assert str(sibling_feat.resolve()) in req_before["external_inputs"]
    assert str((feat_dir / "A00000.pkl.xz").resolve()) not in req_before["external_inputs"]

    st_a3m = ext_a3m.stat()
    ext_a3m.write_text(">q\nAAAA\n>h1\nAAAC\n")
    new_mtime = st_a3m.st_mtime_ns if cache_validation == "content" else st_a3m.st_mtime_ns + 2_000_000_000
    os.utime(ext_a3m, ns=(st_a3m.st_atime_ns, new_mtime))
    assert ext_a3m.stat().st_size == st_a3m.st_size
    assert cache.request_identity(
        run_dir, csv_path, settings=settings_with_ext, cache_validation=cache_validation
    ) != req_before

    settings_auto = cache.ScoringSettings()
    req_auto_before = cache.request_identity(
        run_dir, csv_path, settings=settings_auto, cache_validation=cache_validation
    )
    assert str(sibling_feat.resolve()) in req_auto_before["external_inputs"]

    st_feat = sibling_feat.stat()
    sibling_feat.write_bytes(b"PAYLOAD_BBBB")
    new_mtime_f = st_feat.st_mtime_ns if cache_validation == "content" else st_feat.st_mtime_ns + 2_000_000_000
    os.utime(sibling_feat, ns=(st_feat.st_atime_ns, new_mtime_f))
    assert sibling_feat.stat().st_size == st_feat.st_size
    assert cache.request_identity(
        run_dir, csv_path, settings=settings_auto, cache_validation=cache_validation
    ) != req_auto_before

    # auto_features=False excludes sibling features/ from cache fingerprint
    req_no_auto = cache.request_identity(
        run_dir, csv_path, settings=cache.ScoringSettings(auto_features=False), cache_validation=cache_validation
    )
    assert str(sibling_feat.resolve()) not in req_no_auto["external_inputs"]


def test_cache_invalidates_when_external_scorer_selections_change(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_ext_cache"
    run_dir.mkdir()
    (run_dir / "ranking_debug.json").write_text('{"order": ["model_1"]}')
    csv_path = run_dir / "interfaces.csv"

    sc_v1 = tmp_path / "sc_v1"
    sc_v2 = tmp_path / "sc_v2"
    fs_v1 = tmp_path / "foldseek_v1"
    fs_v2 = tmp_path / "foldseek_v2"
    for exe in (sc_v1, sc_v2, fs_v1, fs_v2):
        exe.write_text("#!/bin/sh\nexit 0\n")
        exe.chmod(0o755)

    fs_db_dir = tmp_path / "fs_db"
    fs_db_dir.mkdir()
    (fs_db_dir / "pdb.dbtype").write_bytes(b"\x00")

    voro_v1 = tmp_path / "voroif_v1"
    voro_v2 = tmp_path / "voroif_v2"
    for vd in (voro_v1, voro_v2):
        (vd / "statistical_data").mkdir(parents=True)
        (vd / "trained_gnn_models" / "set1").mkdir(parents=True)
        (vd / "trained_gnn_models" / "set2").mkdir(parents=True)
        (vd / "voronota-js-fast-iface-data-graph-v2").write_text("#!/bin/sh\n")
        (vd / "statistical_data" / "voromqalike_area_kbps_raw").write_text("name mean sd\n")

    parser = AF2Parser()
    opts = ParseOptions()
    common = dict(
        contact_thresh=8.0,
        pae_filter=100.0,
        models_to_analyse="best",
        ipsae_pae_cutoff=10.0,
        skip_biophysical_scores=False,
        metascore_prior=0.01,
        rate4site_mode="off",
    )

    s_scasa_1 = _build_scoring_settings(parser, opts, sc_backend="scasa", ccp4_sc_bin=sc_v1, **common)
    s_scasa_2 = _build_scoring_settings(parser, opts, sc_backend="scasa", ccp4_sc_bin=sc_v2, **common)
    assert s_scasa_1 == s_scasa_2 and s_scasa_1.ccp4_sc_bin == ""

    s_ccp4_1 = _build_scoring_settings(parser, opts, sc_backend="ccp4", ccp4_sc_bin=sc_v1, **common)
    s_ccp4_2 = _build_scoring_settings(parser, opts, sc_backend="ccp4", ccp4_sc_bin=sc_v2, **common)
    assert s_ccp4_1.ccp4_sc_bin == str(sc_v1.resolve())
    assert s_ccp4_2.ccp4_sc_bin == str(sc_v2.resolve())
    assert cache.request_identity(run_dir, csv_path, settings=s_ccp4_1) != cache.request_identity(
        run_dir, csv_path, settings=s_ccp4_2
    )

    s_fs_1 = _build_scoring_settings(parser, opts, foldseek_pdb_db=fs_db_dir / "pdb", foldseek_bin=fs_v1, **common)
    s_fs_2 = _build_scoring_settings(parser, opts, foldseek_pdb_db=fs_db_dir / "pdb", foldseek_bin=fs_v2, **common)
    assert s_fs_1.foldseek_bin == str(fs_v1.resolve())
    assert s_fs_2.foldseek_bin == str(fs_v2.resolve())
    assert cache.request_identity(run_dir, csv_path, settings=s_fs_1) != cache.request_identity(
        run_dir, csv_path, settings=s_fs_2
    )

    s_vo_1 = _build_scoring_settings(parser, opts, voroif_mode="on", voroif_dir=voro_v1, **common)
    s_vo_2 = _build_scoring_settings(parser, opts, voroif_mode="on", voroif_dir=voro_v2, **common)
    assert s_vo_1.voroif_dir == str(voro_v1.resolve())
    assert s_vo_2.voroif_dir == str(voro_v2.resolve())
    assert cache.request_identity(run_dir, csv_path, settings=s_vo_1) != cache.request_identity(
        run_dir, csv_path, settings=s_vo_2
    )


@pytest.mark.parametrize("cache_validation", ["stat", "content"])
def test_external_msa_cache_invalidates_on_third_chain_pkl_edit(
    tmp_path: Path, cache_validation: str
) -> None:
    from alphajudge.biophysics.conservation import _HHBLITS_ID_TO_CHAR
    char_to_id = {ch: idx for idx, ch in enumerate(_HHBLITS_ID_TO_CHAR.tolist())}

    seq_a = "ARNDCEQGHILK"
    seq_b = "DFPWTYVALKRE"
    seq_c = "MKTAYIAKQRQI"

    # Build a 3-chain complex inside a 2-token run directory name (P1+P2)
    struct = _build_protein_dimer(seq_a, seq_b, separation=5.0)
    aa1_to_3 = {
        "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
        "E": "GLU", "Q": "GLN", "G": "GLY", "H": "HIS", "I": "ILE",
        "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
        "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
    }
    ch_c = Chain.Chain("C")
    for idx, aa in enumerate(seq_c, start=1):
        res = Residue.Residue((" ", idx, " "), aa1_to_3[aa], " ")
        res.add(Atom.Atom("CA", np.array([float(idx) * 3.8, 10.0, 0.0], dtype=np.float32), 80.0, 1.0, " ", "CA", 500 + idx, "C"))
        ch_c.add(res)
    struct[0].add(ch_c)

    run_dir = tmp_path / "P1+P2"
    run_dir.mkdir()
    (run_dir / "ranking_debug.json").write_text('{"order": ["model_1"]}')
    csv_path = run_dir / "interfaces.csv"

    ext_msa = tmp_path / "ext_pkls"
    ext_msa.mkdir()

    def _write_pkl(path: Path, seqs: list[str]) -> None:
        arr = np.array([[char_to_id[ch] for ch in s] for s in seqs], dtype=np.int32)
        with lzma.open(path, "wb") as fh:
            pickle.dump({"feature_dict": {"msa": arr, "sequence": [seqs[0].encode("ascii")]}}, fh)

    _write_pkl(ext_msa / "P1.pkl.xz", [seq_a, "ARNDCQQGHILK"])
    _write_pkl(ext_msa / "P2.pkl.xz", [seq_b, "DFPWTSVALKRE"])
    third_pkl = ext_msa / "UNLISTED_THIRD.pkl.xz"
    _write_pkl(third_pkl, [seq_c, "MKTAYVAKQRQI", "MKTAYLAKQRQI"])

    disc_before = discover_run_chain_msas(
        run_dir, [struct[0]["A"], struct[0]["B"], struct[0]["C"]], msa_dirs=[ext_msa]
    )
    assert set(disc_before) == {"A", "B", "C"}
    assert len(disc_before["C"][0]) == 3

    settings = cache.ScoringSettings(msa_dirs=(str(ext_msa.resolve()),), auto_features=False)
    req_before = cache.request_identity(
        run_dir, csv_path, settings=settings, cache_validation=cache_validation
    )
    assert str(third_pkl.resolve()) in req_before["external_inputs"]

    st_before = third_pkl.stat()
    _write_pkl(third_pkl, [seq_c, "MKTAYVAKQRQI"])  # homolog depth drops from 3 to 2
    if cache_validation == "stat":
        os.utime(third_pkl, ns=(st_before.st_atime_ns, st_before.st_mtime_ns + 2_000_000_000))

    disc_after = discover_run_chain_msas(
        run_dir, [struct[0]["A"], struct[0]["B"], struct[0]["C"]], msa_dirs=[ext_msa]
    )
    assert len(disc_after["C"][0]) == 2
    req_after = cache.request_identity(
        run_dir, csv_path, settings=settings, cache_validation=cache_validation
    )
    assert req_after != req_before


def test_direct_a3m_gapped_query_projects_columns_without_residue_shift(tmp_path: Path) -> None:
    from alphajudge.biophysics.conservation import parse_a3m_clean

    seq_a = "ARNDCEQGHILK"
    seq_b = "DFPWTYVALKRE"
    struct = _build_protein_dimer(seq_a, seq_b, separation=4.8)

    gapped_a3m = tmp_path / "chainA_gapped.a3m"
    gapped_a3m.write_text(
        ">query\nARND--CEQGHILK\n"
        ">h1\nARNDWWCEQGWILK\n"
        ">h2\nARNDYYCEQGYILK\n"
        ">h3\nARNDPPCEQGFILK\n"
    )
    ungapped_a3m = tmp_path / "chainA_ungapped.a3m"
    ungapped_a3m.write_text(
        ">query\nARNDCEQGHILK\n"
        ">h1\nARNDCEQGWILK\n"
        ">h2\nARNDCEQGYILK\n"
        ">h3\nARNDCEQGFILK\n"
    )
    chain_b_a3m = tmp_path / "chainB.a3m"
    chain_b_a3m.write_text(
        f">query\n{seq_b}\n"
        ">h1\nDFPWTYVALKRD\n"
        ">h2\nDFPWTYVALKRQ\n"
        ">h3\nDFPWTYVALKRN\n"
    )

    parsed_gapped = parse_a3m_clean(gapped_a3m.read_text())
    parsed_ungapped = parse_a3m_clean(ungapped_a3m.read_text())
    assert [s for _, s in parsed_gapped] == [s for _, s in parsed_ungapped]

    run_dir = tmp_path / "empty_run"
    run_dir.mkdir()
    disc_gap = discover_run_chain_msas(
        run_dir, [struct[0]["A"], struct[0]["B"]], msa_dirs=[gapped_a3m, chain_b_a3m]
    )
    disc_ungap = discover_run_chain_msas(
        run_dir, [struct[0]["A"], struct[0]["B"]], msa_dirs=[ungapped_a3m, chain_b_a3m]
    )
    assert set(disc_gap) == {"A", "B"}
    evo_gap = score_interface_conservation(
        list(struct[0]["A"]), list(struct[0]["B"]), disc_gap["A"], disc_gap["B"], rate4site_mode="off"
    )
    evo_ungap = score_interface_conservation(
        list(struct[0]["A"]), list(struct[0]["B"]), disc_ungap["A"], disc_ungap["B"], rate4site_mode="off"
    )
    assert evo_gap.henikoff_jsd_score == pytest.approx(evo_ungap.henikoff_jsd_score)


def test_foldseek_corrupt_query_row_returns_nan_without_poisoning_valid_queries(tmp_path: Path) -> None:
    def _mk_row(q: str, t: str, fid: str, bits: str, qtm: str, cqtm: str, aid: str, qlen: str, prob: str) -> str:
        cols = [""] * 24
        cols[0], cols[1], cols[2], cols[5], cols[7], cols[9], cols[11], cols[15], cols[17] = (
            q, t, fid, bits, qtm, cqtm, aid, qlen, prob,
        )
        return "\t".join(cols)

    hits = tmp_path / "hits.tsv"
    hits.write_text(
        "\n".join([
            _mk_row("q000000_A", "1xyz_X", "0.22", "180", "0.80", "0.86", "1", "100", "0.95"),
            _mk_row("q000000_B", "1xyz_Y", "0.24", "160", "0.78", "0.86", "1", "100", "0.92"),
            "q000002_A\ttruncated_corrupt_row",
        ]) + "\n"
    )
    res = parse_foldseek_multimer_hits_for_remote_cotm(hits, ["q000000", "q000001", "q000002"])
    assert res["q000000"] > 0.25
    assert res["q000001"] == 0.0  # genuine 0-hit query remains measured 0.0
    assert math.isnan(res["q000002"])  # corrupt row yields NaN, not 0.0


def test_voroif_malformed_numeric_or_edge_bounds_returns_nan(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from alphajudge.external_scores import V2_LINK_COLS, V2_RAW_COLS_TO_COEFF

    node_cols = ["area", *V2_RAW_COLS_TO_COEFF]
    node_stats = {c: (0.0, 1.0) for c in node_cols}
    node_stats.update({f"{c}_coeff": (0.0, 1.0) for c in V2_RAW_COLS_TO_COEFF})
    link_stats = {c: (0.0, 1.0) for c in V2_LINK_COLS}

    nodes_bad_num = tmp_path / "bad_num_nodes"
    nodes_bad_num.write_text(
        " ".join(node_cols) + "\n" + " ".join(["not_a_float"] + ["1.0"] * (len(node_cols) - 1)) + "\n"
    )
    links_empty = tmp_path / "empty_links"
    assert math.isnan(score_single_voroif_v2_graph(nodes_bad_num, links_empty, node_stats, link_stats, []))

    nodes_ok = tmp_path / "ok_nodes"
    nodes_ok.write_text(" ".join(node_cols) + "\n" + " ".join(["2.0"] * len(node_cols)) + "\n")
    links_oob = tmp_path / "oob_links"
    links_oob.write_text(
        "ir_contact_index1 ir_contact_index2 " + " ".join(V2_LINK_COLS) + "\n"
        + "0 99 " + " ".join(["0.5"] * len(V2_LINK_COLS)) + "\n"
    )
    assert math.isnan(score_single_voroif_v2_graph(nodes_ok, links_oob, node_stats, link_stats, []))


def test_transient_rate4site_failure_not_memoized_and_marks_cache_incomplete(tmp_path: Path) -> None:
    seq_a = "ARNDCEQGHILK"
    seq_b = "DFPWTYVALKRE"
    struct = _build_protein_dimer(seq_a, seq_b, separation=4.8)

    run_dir = tmp_path / "af2_transient_r4s"
    (run_dir / "msas/A").mkdir(parents=True)
    (run_dir / "msas/B").mkdir(parents=True)
    model_name = "model_1_multimer_v3_pred_0"
    writer = PDBIO()
    writer.set_structure(struct)
    writer.save(str(run_dir / f"relaxed_{model_name}.pdb"))
    (run_dir / "ranking_debug.json").write_text(json.dumps({"order": [model_name]}))
    pae = np.full((24, 24), 1.5, dtype=np.float32)
    with gzip.open(run_dir / f"result_{model_name}.pkl.gz", "wb") as fh:
        pickle.dump({"predicted_aligned_error": pae, "iptm": 0.75, "ptm": 0.75}, fh)

    rng = np.random.default_rng(7)
    alphabet = list("ACDEFGHIKLMNPQRSTVWY")
    for cid, q in (("A", seq_a), ("B", seq_b)):
        lines = [f">query\n{q}\n"]
        for k in range(12):
            mut = list(q)
            mut[k % len(q)] = alphabet[int(rng.integers(0, 20))]
            mut[(k + 5) % len(q)] = alphabet[int(rng.integers(0, 20))]
            lines.append(f">h{k}\n{''.join(mut)}\n")
        (run_dir / f"msas/{cid}/hits.a3m").write_text("".join(lines))

    state_flag = tmp_path / "r4s_should_succeed"
    flaky_r4s = tmp_path / "flaky_rate4site"
    flaky_r4s.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        f"if not pathlib.Path({str(state_flag)!r}).exists():\n"
        "    sys.exit(1)\n"
        "args = sys.argv[1:]\n"
        "s_file = args[args.index('-s') + 1]\n"
        "o_file = args[args.index('-o') + 1]\n"
        "y_file = args[args.index('-y') + 1]\n"
        "q = [ln.strip() for ln in open(s_file) if ln.strip() and not ln.startswith('>')][0]\n"
        "with open(o_file, 'w') as fo, open(y_file, 'w') as fy:\n"
        "    for i, ch in enumerate(q, 1):\n"
        "        fo.write(f'{i:4d} {ch} {-0.8:8.4f} [-1.2000, -0.4000] 0.2500 10/10\\n')\n"
        "        fy.write(f'{i:4d} {ch} {0.35:8.4f} [0.1000, 0.6000] 0.1000 10/10\\n')\n"
    )
    flaky_r4s.chmod(flaky_r4s.stat().st_mode | stat.S_IEXEC)

    _MONOMER_TRACK_CACHE.clear()
    out1 = runner.process(
        str(run_dir), 8.0, 100.0, "best",
        skip_pae_png=True,
        rate4site_mode="on",
        rate4site_bin=flaky_r4s,
    )
    assert len(_MONOMER_TRACK_CACHE) == 0
    rows1 = list(csv.DictReader(out1.open()))
    assert math.isnan(float(rows1[0]["interface_consurf_evo_score"]))
    assert math.isfinite(float(rows1[0]["interface_henikoff_jsd_score"]))
    manifest1 = json.loads(cache.manifest_path(out1).read_text())
    assert manifest1["complete"] is False

    # Flip external binary state without touching any files -> retry must NOT reuse incomplete cache
    state_flag.write_text("ok")
    out2 = runner.process(
        str(run_dir), 8.0, 100.0, "best",
        skip_pae_png=True,
        rate4site_mode="on",
        rate4site_bin=flaky_r4s,
    )
    rows2 = list(csv.DictReader(out2.open()))
    assert math.isfinite(float(rows2[0]["interface_consurf_evo_score"]))
    manifest2 = json.loads(cache.manifest_path(out2).read_text())
    assert manifest2["complete"] is True


@pytest.mark.parametrize("cache_validation", ["stat", "content"])
def test_inplace_external_binary_edit_invalidates_cache(tmp_path: Path, cache_validation: str) -> None:
    run_dir = tmp_path / "run_inplace_bin"
    run_dir.mkdir()
    (run_dir / "ranking_debug.json").write_text('{"order": ["model_1"]}')
    csv_path = run_dir / "interfaces.csv"

    sc_bin = tmp_path / "sc_inplace"
    sc_bin.write_text("#!/bin/sh\n# v1\nexit 0\n")
    sc_bin.chmod(0o755)

    settings = _build_scoring_settings(
        AF2Parser(),
        ParseOptions(),
        contact_thresh=8.0,
        pae_filter=100.0,
        models_to_analyse="best",
        ipsae_pae_cutoff=10.0,
        skip_biophysical_scores=False,
        metascore_prior=0.01,
        sc_backend="ccp4",
        ccp4_sc_bin=sc_bin,
        rate4site_mode="off",
    )
    req1 = cache.request_identity(run_dir, csv_path, settings=settings, cache_validation=cache_validation)
    assert str(sc_bin.resolve()) in req1["external_tools"]

    st0 = sc_bin.stat()
    sc_bin.write_text("#!/bin/sh\n# v2\nexit 0\n")  # same byte length, different content!
    assert sc_bin.stat().st_size == st0.st_size
    new_mtime = st0.st_mtime_ns if cache_validation == "content" else st0.st_mtime_ns + 2_000_000_000
    os.utime(sc_bin, ns=(st0.st_atime_ns, new_mtime))

    req2 = cache.request_identity(run_dir, csv_path, settings=settings, cache_validation=cache_validation)
    assert req2 != req1
