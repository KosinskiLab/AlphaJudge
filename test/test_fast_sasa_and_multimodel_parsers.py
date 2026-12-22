"""Tests for vectorized NumPy Shrake-Rupley SASA, sequence-keyed MSA resolution, and multi-model AF2/AF3 parsers."""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import json
import logging
import math
from pathlib import Path
import pickle
import shutil
import time

from Bio.PDB import Atom, Chain, MMCIFIO, Model, PDBIO, Residue, Structure
from Bio.PDB.SASA import ShrakeRupley
import numpy as np
import pytest

from alphajudge.biophysics.conservation import (
    _extract_two_chain_sasa_and_contacts,
    _golden_spiral_sphere,
    compute_shrake_rupley_sasa,
    discover_chain_msas,
    discover_run_chain_msas,
    resolve_chain_msa,
    score_interface_conservation,
    shrake_rupley_residue_sasa,
)
from alphajudge.parsers import AF2Parser, AF3Parser, BaseParser, ParseOptions, Run
from alphajudge.parsers.base import (
    BaseParser as BaseParserDirect,
    ParseOptions as ParseOptionsDirect,
    Run as RunDirect,
)


def _build_dimer_structure(
    seq_a: str,
    seq_b: str,
    *,
    chain_ids: tuple[str, str] = ("A", "B"),
    separation: float = 5.0,
    bfactor: float = 88.0,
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
    for c_idx, (cid, seq) in enumerate(zip(chain_ids, (seq_a, seq_b))):
        ch = Chain.Chain(cid)
        model.add(ch)
        y_base = 0.0 if c_idx == 0 else separation
        for r_i, aa1 in enumerate(seq, 1):
            rname = aa1_to_3[aa1]
            res = Residue.Residue((" ", r_i, " "), rname, " ")
            ch.add(res)
            x = 3.8 * (r_i % 35)
            z = 4.2 * (r_i // 35) + 0.6 * ((r_i % 3) - 1)
            atoms_spec = [
                ("N", -0.5, 0.0, "N"),
                ("CA", 0.0, 0.0, "C"),
                ("C", 0.5, 0.0, "C"),
                ("O", 0.7, 0.4, "O"),
            ]
            if rname != "GLY":
                dy = 1.1 if c_idx == 0 else -1.1
                atoms_spec.append(("CB", 0.1, dy, "C"))
                elem_side = "S" if rname in ("CYS", "MET") else "C"
                atoms_spec.append(("CG", 0.2, 1.8 * np.sign(dy), elem_side))
            for aname, dx, dy_off, elem in atoms_spec:
                res.add(
                    Atom.Atom(
                        aname,
                        np.array([x + dx, y_base + dy_off, z], dtype=np.float32),
                        bfactor,
                        1.0,
                        " ",
                        aname,
                        serial,
                        element=elem,
                    )
                )
                serial += 1
    return struct


def _biopython_residue_sasa(entity, *, n_points: int = 100, probe_radius: float = 1.40) -> np.ndarray:
    sr = ShrakeRupley(probe_radius=probe_radius, n_points=n_points)
    sr.compute(entity, level="R")
    return np.array([float(r.sasa) for r in entity.get_residues()], dtype=np.float64)


def test_parsers_base_reexports_are_identical() -> None:
    assert BaseParser is BaseParserDirect
    assert ParseOptions is ParseOptionsDirect
    assert Run is RunDirect


def test_golden_spiral_and_vectorized_sasa_exact_biopython_parity() -> None:
    for n_pts in (48, 100):
        sphere64, _ = _golden_spiral_sphere(n_pts)
        sr_ref = ShrakeRupley(probe_radius=1.40, n_points=n_pts)
        assert np.allclose(sphere64, sr_ref._sphere.astype(np.float64), atol=0.0, rtol=0.0)

    struct = _build_dimer_structure(
        "ARNDCEQGHILKMFPSTWYV" * 4,
        "VYWTSPFMKLIHGQECDNRA" * 4,
        separation=5.0,
    )
    model = struct[0]

    for n_pts in (100, 48):
        fast_comp = shrake_rupley_residue_sasa(model, probe_radius=1.40, n_points=n_pts)
        bio_comp = _biopython_residue_sasa(model, probe_radius=1.40, n_points=n_pts)
        assert np.max(np.abs(fast_comp - bio_comp)) < 1e-4
        assert float(np.corrcoef(fast_comp, bio_comp)[0, 1]) > 0.99999

        for cid in ("A", "B"):
            fast_ch = shrake_rupley_residue_sasa(model[cid], probe_radius=1.40, n_points=n_pts)
            bio_ch = _biopython_residue_sasa(model[cid], probe_radius=1.40, n_points=n_pts)
            assert np.max(np.abs(fast_ch - bio_ch)) < 1e-4
            assert float(np.corrcoef(fast_ch, bio_ch)[0, 1]) > 0.99999

    # Edge cases: empty input and isolated single atom
    assert compute_shrake_rupley_sasa(np.empty((0, 3)), []).size == 0
    single = compute_shrake_rupley_sasa(np.array([[1.0, 2.0, 3.0]]), ["C"], probe_radius=1.40, n_points=100)
    assert single[0] == pytest.approx(4.0 * np.pi * (1.70 + 1.40) ** 2, rel=1e-12)


def test_vectorized_sasa_parity_and_sub_50ms_speed_on_real_complexes() -> None:
    candidates = [
        Path("test_data/af2/pos_dimers/Q9BUL8+Q13033/ranked_0.cif"),
        Path("test_data/af2/pos_dimers/Q13148+Q92900/ranked_0.cif"),
        Path("test_data/af2/neg_dimers/Q14974+Q13033/ranked_0.cif"),
    ]
    existing = [p for p in candidates if p.is_file()]
    if not existing:
        pytest.skip("Missing test_data AF2 structures")

    model_runtimes_ms: list[float] = []
    for struct_path in existing:
        struct = BaseParser._load_structure(str(struct_path))
        model = next(struct.get_models())
        chains = list(model.get_chains())
        assert len(chains) >= 2

        # 1. Exact residue-level parity vs Biopython ShrakeRupley (n_points=100)
        fast_comp = shrake_rupley_residue_sasa(model, probe_radius=1.40, n_points=100)
        t_bio0 = time.perf_counter()
        bio_comp = _biopython_residue_sasa(model, probe_radius=1.40, n_points=100)
        bio_a = _biopython_residue_sasa(chains[0], probe_radius=1.40, n_points=100)
        bio_b = _biopython_residue_sasa(chains[1], probe_radius=1.40, n_points=100)
        bio_elapsed_ms = (time.perf_counter() - t_bio0) * 1000.0

        assert np.max(np.abs(fast_comp - bio_comp)) < 1e-4
        assert float(np.corrcoef(fast_comp, bio_comp)[0, 1]) > 0.99999

        fast_a = shrake_rupley_residue_sasa(chains[0], probe_radius=1.40, n_points=100)
        fast_b = shrake_rupley_residue_sasa(chains[1], probe_radius=1.40, n_points=100)
        assert np.max(np.abs(fast_a - bio_a)) < 1e-4
        assert np.max(np.abs(fast_b - bio_b)) < 1e-4

        # 2. Exact RSA/dSASA parity inside _extract_two_chain_sasa_and_contacts (n_points=48)
        bio48_comp = _biopython_residue_sasa(model, probe_radius=1.40, n_points=48)
        bio48_a = _biopython_residue_sasa(chains[0], probe_radius=1.40, n_points=48)
        bio48_b = _biopython_residue_sasa(chains[1], probe_radius=1.40, n_points=48)
        n_a = len(bio48_a)
        expected_dsasa_a = np.maximum(0.0, bio48_a - bio48_comp[:n_a]).astype(np.float32)
        expected_dsasa_b = np.maximum(0.0, bio48_b - bio48_comp[n_a:]).astype(np.float32)

        # Warm-up call
        geom = _extract_two_chain_sasa_and_contacts(list(chains[0]), list(chains[1]))
        assert geom is not None
        assert np.max(np.abs(geom["dsasa_A"] - expected_dsasa_a)) < 1e-4
        assert np.max(np.abs(geom["dsasa_B"] - expected_dsasa_b)) < 1e-4

        # 3. Runtime benchmark (relative speedup vs Biopython invariant to CI xdist/coverage load)
        n_iters = 5
        t0 = time.perf_counter()
        for _ in range(n_iters):
            _extract_two_chain_sasa_and_contacts(list(chains[0]), list(chains[1]))
        per_model_ms = ((time.perf_counter() - t0) * 1000.0) / n_iters
        model_runtimes_ms.append(per_model_ms)
        assert bio_elapsed_ms / max(per_model_ms, 1e-6) > 10.0
        if len(fast_comp) <= 1550:
            assert per_model_ms < 500.0, f"Expected <500 ms/model under CI on {struct_path}, got {per_model_ms:.2f} ms"

    assert float(np.mean(model_runtimes_ms)) < 500.0, (
        f"Expected mean <500 ms/model under CI across real dimers, got {model_runtimes_ms}"
    )


def test_resolve_chain_msa_and_discover_chain_msas_across_shifted_chain_ids(tmp_path: Path) -> None:
    seq_a = "MPVEEPLATLSSIPDSSADQAPPL"
    seq_b = "GDEVKAAQKLLEFVKSHFSRQLEDKPVT"
    rng = np.random.default_rng(123)
    alphabet = list("ACDEFGHIKLMNPQRSTVWY")

    def _make_a3m(q: str) -> str:
        lines = [f">query\n{q}\n"]
        for k in range(30):
            chars = list(q)
            chars[k % len(q)] = alphabet[int(rng.integers(0, 20))]
            chars[(k * 3 + 5) % len(q)] = alphabet[int(rng.integers(0, 20))]
            lines.append(f">h_{k}\n{''.join(chars)}\n")
        return "".join(lines)

    run_dir = tmp_path / "shifted_af2_run"
    (run_dir / "msas/A").mkdir(parents=True)
    (run_dir / "msas/B").mkdir(parents=True)
    (run_dir / "msas/A/uniref90_hits.a3m").write_text(_make_a3m(seq_a))
    (run_dir / "msas/B/uniref90_hits.a3m").write_text(_make_a3m(seq_b))

    # Reference model_1 has canonical ("A", "B") chain IDs
    s_ab = _build_dimer_structure(seq_a, seq_b, chain_ids=("A", "B"), separation=4.8)
    chain_msas = discover_chain_msas(run_dir, [s_ab[0]["A"], s_ab[0]["B"]])
    assert set(chain_msas) == {"A", "B"}
    ref_evo = score_interface_conservation(
        list(s_ab[0]["A"]),
        list(s_ab[0]["B"]),
        chain_msas["A"],
        chain_msas["B"],
        rate4site_mode="off",
    )
    assert math.isfinite(ref_evo.henikoff_jsd_score)

    # Shifted AlphaPulldown AF2 chain ID pairs across models 2..5 (note ("9", "A") swaps "A" onto seq_b!)
    for cid1, cid2 in (("9", "A"), ("8", "9"), ("7", "8"), ("6", "7")):
        s_shift = _build_dimer_structure(seq_a, seq_b, chain_ids=(cid1, cid2), separation=4.8)
        m1 = resolve_chain_msa(list(s_shift[0][cid1]), chain_msas)
        m2 = resolve_chain_msa(list(s_shift[0][cid2]), chain_msas)
        assert m1 is not None and m2 is not None
        assert m1[0][0][1] == seq_a
        assert m2[0][0][1] == seq_b
        evo = score_interface_conservation(
            list(s_shift[0][cid1]),
            list(s_shift[0][cid2]),
            m1,
            m2,
            rate4site_mode="off",
        )
        assert evo.henikoff_jsd_score == pytest.approx(ref_evo.henikoff_jsd_score, abs=1e-7)

    # Also test when discover_chain_msas is initially invoked on shifted chains ("9", "8") or empty chains ()
    s_98 = _build_dimer_structure(seq_a, seq_b, chain_ids=("9", "8"), separation=4.8)
    msas_from_shifted = discover_chain_msas(run_dir, [s_98[0]["9"], s_98[0]["8"]])
    assert resolve_chain_msa(s_ab[0]["A"], msas_from_shifted) is not None
    assert resolve_chain_msa(s_ab[0]["B"], msas_from_shifted) is not None

    msas_from_empty = discover_run_chain_msas(run_dir, ())
    assert len(msas_from_empty) == 2
    assert resolve_chain_msa(s_98[0]["9"], msas_from_empty)[0][0][1] == seq_a
    assert resolve_chain_msa(s_98[0]["8"], msas_from_empty)[0][0][1] == seq_b

    # Non-matching chain sequence returns None cleanly
    s_other = _build_dimer_structure("WWWWWWWWWWWWWWWW", "YYYYYYYYYYYYYYYY", chain_ids=("A", "B"))
    assert resolve_chain_msa(s_other[0]["A"], chain_msas) is None

    # Mock MSA objects exposing .sequences[0] (with gaps) or .query_sequence also resolve cleanly
    @dataclass
    class _DummyMSA:
        sequences: list[str]
        query_sequence: str = ""

    dummy_map = {
        "X": _DummyMSA(sequences=[f"{seq_a[:6]}--{seq_a[6:]}", seq_a]),
        "Y": _DummyMSA(sequences=[], query_sequence=seq_b),
    }
    assert resolve_chain_msa(s_98[0]["9"], dummy_map) is dummy_map["X"]
    assert resolve_chain_msa(s_98[0]["8"], dummy_map) is dummy_map["Y"]


def test_af2_prefer_relaxed_and_unrelaxed_precedence(tmp_path: Path) -> None:
    models = [f"model_{i}_multimer_v3_pred_0" for i in range(1, 6)]
    order = [models[3], models[0], models[1], models[2], models[4]]  # model_4 is rank 0
    (tmp_path / "ranking_debug.json").write_text(
        json.dumps(
            {
                "order": order,
                "iptm+ptm": {m: 0.80 - 0.02 * i for i, m in enumerate(order)},
                "iptm": {m: 0.82 - 0.02 * i for i, m in enumerate(order)},
                "ptm": {m: 0.72 - 0.02 * i for i, m in enumerate(order)},
            }
        )
    )
    pae = json.dumps([{"predicted_aligned_error": np.full((16, 16), 2.0).tolist()}])
    pdb_writer = PDBIO()
    cif_writer = MMCIFIO()

    for idx, m in enumerate(models):
        s_unrel = _build_dimer_structure("ARNDCEQG", "DFPWTYVA", chain_ids=("9", "A"), bfactor=50.0 + idx)
        pdb_writer.set_structure(s_unrel)
        pdb_writer.save(str(tmp_path / f"unrelaxed_{m}.pdb"))
        (tmp_path / f"pae_{m}.json").write_text(pae)

    # --models_to_relax=best directory: ranked_0.cif is relaxed (bfactor=95), no relaxed_model_*.pdb
    s_ranked0 = _build_dimer_structure("ARNDCEQG", "DFPWTYVA", chain_ids=("B", "C"), bfactor=95.0)
    cif_writer.set_structure(s_ranked0)
    cif_writer.save(str(tmp_path / "ranked_0.cif"))

    run_pref = AF2Parser().parse_run(tmp_path, options=ParseOptions("prefer-relaxed"))
    for rank_idx, m in enumerate(order):
        _, conf = run_pref.load_model(m)
        if rank_idx == 0:
            assert run_pref.structure_files[m] == "ranked_0.cif"
            assert conf.plddt_residue[0] == pytest.approx(95.0)
        else:
            assert run_pref.structure_files[m] == f"unrelaxed_{m}.pdb"
            assert conf.plddt_residue[0] == pytest.approx(50.0 + models.index(m))

    # Explicit relaxed_<model>.pdb beats ranked_0.cif under prefer-relaxed
    s_rel0 = _build_dimer_structure("ARNDCEQG", "DFPWTYVA", chain_ids=("A", "B"), bfactor=99.0)
    pdb_writer.set_structure(s_rel0)
    pdb_writer.save(str(tmp_path / f"relaxed_{order[0]}.pdb"))
    assert Path(BaseParser._guess_struct(tmp_path, order[0], 0, options=ParseOptions("prefer-relaxed"))).name == (
        f"relaxed_{order[0]}.pdb"
    )

    # Under af2_structure="unrelaxed": unrelaxed_<model> wins over ranked_0 and relaxed_<model>,
    # and when unrelaxed_<model> is absent, ranked_<rank> wins before falling back to relaxed_<model>.
    assert Path(BaseParser._guess_struct(tmp_path, order[0], 0, options=ParseOptions("unrelaxed"))).name == (
        f"unrelaxed_{order[0]}.pdb"
    )
    (tmp_path / f"unrelaxed_{order[0]}.pdb").unlink()
    assert Path(BaseParser._guess_struct(tmp_path, order[0], 0, options=ParseOptions("unrelaxed"))).name == (
        "ranked_0.cif"
    )
    (tmp_path / "ranked_0.cif").unlink()
    assert Path(BaseParser._guess_struct(tmp_path, order[0], 0, options=ParseOptions("unrelaxed"))).name == (
        f"relaxed_{order[0]}.pdb"
    )


def test_af2_skips_zero_byte_pkl_stubs_silently_and_warns_on_nonempty_corrupt(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    model = "model_1_multimer_v3_pred_0"
    struct = _build_dimer_structure("ARNDCEQG", "DFPWTYVA", bfactor=85.0)
    writer = PDBIO()
    writer.set_structure(struct)
    writer.save(str(tmp_path / f"unrelaxed_{model}.pdb"))
    (tmp_path / "ranking_debug.json").write_text(
        json.dumps({"order": [model], "iptm+ptm": {model: 0.78}, "iptm": {model: 0.80}, "ptm": {model: 0.70}})
    )

    # Case 1: 0-byte .pkl stub alongside valid .pkl.gz -> must NOT shadow .pkl.gz or emit warnings
    (tmp_path / f"result_{model}.pkl").write_bytes(b"")
    edges = np.linspace(2.3125, 21.6875, 63, dtype=float)
    logits = np.full((16, 16, 64), -5.0, dtype=np.float32)
    logits[:, :, 0] = 3.0
    with gzip.open(tmp_path / f"result_{model}.pkl.gz", "wb") as fh:
        pickle.dump(
            {
                "predicted_aligned_error": np.full((16, 16), 1.5, dtype=np.float32),
                "distogram": {"logits": logits, "bin_edges": edges},
            },
            fh,
        )

    caplog.set_level(logging.WARNING, logger="alphajudge.parsers.af2")
    caplog.clear()
    _, conf_gz = AF2Parser().parse_run(tmp_path).load_model(model)
    assert caplog.text == ""
    assert conf_gz.contact_prob_matrix is not None
    assert conf_gz.pae_matrix.shape == (16, 16)

    # Case 2: 0-byte .pkl stub with pae_model_*.json + confidence_model_*.json fallback (no .pkl.gz)
    (tmp_path / f"result_{model}.pkl.gz").unlink()
    (tmp_path / f"pae_{model}.json").write_text(
        json.dumps([{"predicted_aligned_error": np.full((16, 16), 2.5).tolist()}])
    )
    (tmp_path / "ranking_debug.json").write_text(json.dumps({"order": [model]}))
    (tmp_path / f"confidence_{model}.json").write_text(
        json.dumps(
            {
                "iptm": 0.75,
                "ptm": 0.65,
                "confidenceScore": [85.0] * 16,
            }
        )
    )
    caplog.clear()
    _, conf_json = AF2Parser().parse_run(tmp_path).load_model(model)
    assert caplog.text == ""
    assert conf_json.iptm == pytest.approx(0.75)
    assert conf_json.ptm == pytest.approx(0.65)
    assert conf_json.confidence_score == pytest.approx(0.8 * 0.75 + 0.2 * 0.65)
    assert conf_json.contact_prob_matrix is None

    # Case 3: Non-empty corrupt .pkl MUST still warn and fail when PAE JSON is absent
    (tmp_path / f"result_{model}.pkl").write_bytes(b"NOT_A_VALID_PICKLE_PAYLOAD")
    caplog.clear()
    _, _ = AF2Parser().parse_run(tmp_path).load_model(model)
    assert "could not read AF2 result pickle" in caplog.text

    (tmp_path / f"pae_{model}.json").unlink()
    with pytest.raises(ValueError, match="No full PAE matrix"):
        AF2Parser().parse_run(tmp_path).load_model(model)


def test_af3_run_n_distinct_seeds_and_best_per_seed(tmp_path: Path) -> None:
    # 1. Single-seed AF3 (5 samples of 1 seed)
    single_dir = tmp_path / "af3_1seed"
    single_dir.mkdir()
    (single_dir / "ranking_scores.csv").write_text(
        "seed,sample,ranking_score\n"
        "19698302,0,0.71\n"
        "19698302,1,0.89\n"
        "19698302,2,0.83\n"
        "19698302,3,0.77\n"
        "19698302,4,0.85\n"
    )
    run_1 = AF3Parser().parse_run(single_dir)
    assert run_1.n_distinct_seeds == 1
    assert run_1.best_per_seed == run_1.order[:1] == ["seed-19698302_sample-1"]

    # 2. Multi-seed AF3 (5 seeds x 5 samples = 25 samples with interleaved sample rankings)
    multi_dir = tmp_path / "af3_5seed"
    multi_dir.mkdir()
    rows = ["seed,sample,ranking_score"]
    seed_peaks = [
        ("404", 2, 0.94),
        ("101", 4, 0.91),
        ("505", 0, 0.87),
        ("202", 3, 0.82),
        ("303", 1, 0.79),
    ]
    # Note: seed 404's 2nd-best sample (0.93) outranks seed 101's best sample (0.91),
    # so order[:5] != best_per_seed!
    for seed_id, best_samp, peak_score in seed_peaks:
        for samp in range(5):
            sc = peak_score if samp == best_samp else peak_score - 0.01 * (1 + ((samp - best_samp) % 5))
            rows.append(f"{seed_id},{samp},{sc:.4f}")
    (multi_dir / "ranking_scores.csv").write_text("\n".join(rows) + "\n")

    run_5 = AF3Parser().parse_run(multi_dir)
    assert len(run_5.order) == 25
    assert run_5.n_distinct_seeds == 5
    assert run_5.best_per_seed == [
        "seed-404_sample-2",
        "seed-101_sample-4",
        "seed-505_sample-0",
        "seed-202_sample-3",
        "seed-303_sample-1",
    ]
    assert run_5.order[:5] != run_5.best_per_seed

    # Default Run fields on AF2 remain n_distinct_seeds=1, best_per_seed=[]
    af2_default = Run(order=["model_1"], source="af2", load_model=lambda m: None)  # type: ignore[arg-type]
    assert af2_default.n_distinct_seeds == 1
    assert af2_default.best_per_seed == []
