"""Integration tests for --mode presets, --models-to-analyse auto, 0.0-padded Hybrid H1/BMA run summaries,
warm-cache 0-contact reuse, structure-only external prebatching, and --consensus-with cross-version CLI.
"""

from __future__ import annotations

import csv
import gzip
import json
import logging
import math
import os
from pathlib import Path
import pickle
import stat
import sys

from Bio.PDB import Atom, Chain, MMCIFIO, Model, PDBIO, Residue, Structure
import numpy as np
import pytest

from alphajudge import cache, cli, meta_score_v4, runner
from alphajudge.consensus import (
    consensus_log_odds_posterior,
    hybrid_within_run_bma_posterior,
    hybrid_within_run_meta_v4,
)
from alphajudge.parsers import AF2Parser, ParseOptions, Run

_AF_64_BIN_EDGES = np.linspace(2.3125, 21.6875, 63, dtype=float)
_AA1_TO_3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "E": "GLU", "Q": "GLN", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}


def _build_dimer_structure(
    seq_a: str = "MPVEEPLATLSSIPDS",
    seq_b: str = "GDEVKAAQKLLEFVKS",
    *,
    chain_ids: tuple[str, str] = ("A", "B"),
    separation: float = 5.0,
    bfactor: float = 88.0,
) -> Structure.Structure:
    struct = Structure.Structure("dimer")
    model = Model.Model(0)
    struct.add(model)
    serial = 1
    for c_idx, (cid, seq) in enumerate(zip(chain_ids, (seq_a, seq_b))):
        ch = Chain.Chain(cid)
        model.add(ch)
        y_base = 0.0 if c_idx == 0 else separation
        for r_i, aa1 in enumerate(seq, 1):
            rname = _AA1_TO_3[aa1]
            res = Residue.Residue((" ", r_i, " "), rname, " ")
            ch.add(res)
            x = 3.8 * r_i
            z = 0.5 * ((r_i % 3) - 1)
            atoms_spec = [
                ("N", -0.5, 0.0, "N"),
                ("CA", 0.0, 0.0, "C"),
                ("C", 0.5, 0.0, "C"),
                ("O", 0.7, 0.4, "O"),
            ]
            if rname != "GLY":
                dy = 1.1 if c_idx == 0 else -1.1
                atoms_spec.append(("CB", 0.1, dy, "C"))
                atoms_spec.append(("CG", 0.2, 1.7 * np.sign(dy), "C"))
            for aname, dx, dy_off, elem in atoms_spec:
                res.add(
                    Atom.Atom(
                        aname,
                        np.array([x + dx, y_base + dy_off, z], dtype=float),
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


def _write_a3m_msas(run_dir: Path, seq_a: str, seq_b: str) -> None:
    rng = np.random.default_rng(31)
    alphabet = list("ACDEFGHIKLMNPQRSTVWY")
    for cid, q in (("A", seq_a), ("B", seq_b)):
        sub = run_dir / "msas" / cid
        sub.mkdir(parents=True, exist_ok=True)
        lines = [f">query\n{q}\n"]
        for k in range(24):
            chars = list(q)
            chars[k % len(q)] = alphabet[int(rng.integers(0, 20))]
            chars[(k * 3 + 2) % len(q)] = alphabet[int(rng.integers(0, 20))]
            lines.append(f">h_{k}\n{''.join(chars)}\n")
        (sub / "uniref90_hits.a3m").write_text("".join(lines))


def _write_af2_multimodel_run(
    run_dir: Path,
    *,
    seq_a: str = "MPVEEPLATLSSIPDS",
    seq_b: str = "GDEVKAAQKLLEFVKS",
    separations: tuple[float, ...] = (4.8, 5.0, 5.2, 5.4, 5.6),
    with_distograms: tuple[bool, ...] = (True, True, True, True, True),
    shifted_chains: bool = True,
    prefer_relaxed_layout: bool = True,
    with_msas: bool = True,
) -> list[str]:
    run_dir.mkdir(parents=True, exist_ok=True)
    models = [f"model_{i}_multimer_v3_pred_0" for i in range(1, len(separations) + 1)]
    # Make model_2 rank 0 so order != lexical order
    order = [models[1], models[0], *models[2:]] if len(models) >= 2 else list(models)
    ranking = {
        "order": order,
        "iptm+ptm": {m: round(0.84 - 0.03 * i, 4) for i, m in enumerate(order)},
        "iptm": {m: round(0.86 - 0.03 * i, 4) for i, m in enumerate(order)},
        "ptm": {m: round(0.76 - 0.03 * i, 4) for i, m in enumerate(order)},
    }
    (run_dir / "ranking_debug.json").write_text(json.dumps(ranking))

    chain_pairs = (
        (("B", "C"), ("9", "A"), ("8", "9"), ("7", "8"), ("6", "7"))
        if shifted_chains
        else (("A", "B"),) * len(order)
    )
    pdb_writer = PDBIO()
    cif_writer = MMCIFIO()
    n_res = len(seq_a) + len(seq_b)

    for rank_idx, m in enumerate(order):
        sep = separations[rank_idx]
        cids = chain_pairs[rank_idx % len(chain_pairs)]
        unrel_cids = ("9", "A") if (shifted_chains and rank_idx == 0) else cids
        s_unrel = _build_dimer_structure(
            seq_a, seq_b, chain_ids=unrel_cids, separation=sep, bfactor=78.0 - rank_idx
        )
        pdb_writer.set_structure(s_unrel)
        pdb_writer.save(str(run_dir / f"unrelaxed_{m}.pdb"))

        if prefer_relaxed_layout and rank_idx == 0:
            s_rel0 = _build_dimer_structure(
                seq_a, seq_b, chain_ids=cids, separation=sep, bfactor=92.0
            )
            cif_writer.set_structure(s_rel0)
            cif_writer.save(str(run_dir / "ranked_0.cif"))
        elif not prefer_relaxed_layout:
            s_rel = _build_dimer_structure(
                seq_a, seq_b, chain_ids=cids, separation=sep, bfactor=90.0 - rank_idx
            )
            pdb_writer.set_structure(s_rel)
            pdb_writer.save(str(run_dir / f"relaxed_{m}.pdb"))

        pae_val = 1.4 + 0.6 * rank_idx
        pae_mat = np.full((n_res, n_res), pae_val, dtype=np.float32)
        (run_dir / f"pae_{m}.json").write_text(
            json.dumps([{"predicted_aligned_error": pae_mat.tolist()}])
        )

        if with_distograms[rank_idx]:
            logits = np.full((n_res, n_res, 64), -3.5, dtype=np.float32)
            logits[: len(seq_a), len(seq_a) :, :8] = 2.6 - 0.25 * rank_idx
            logits[len(seq_a) :, : len(seq_a), :8] = 2.6 - 0.25 * rank_idx
            with gzip.open(run_dir / f"result_{m}.pkl.gz", "wb") as fh:
                pickle.dump(
                    {
                        "predicted_aligned_error": pae_mat,
                        "distogram": {"logits": logits, "bin_edges": _AF_64_BIN_EDGES},
                        "iptm": ranking["iptm"][m],
                        "ptm": ranking["ptm"][m],
                    },
                    fh,
                )
        else:
            # 0-byte AlphaPulldown slim-storage sentinel stub
            (run_dir / f"result_{m}.pkl").write_bytes(b"")

    if with_msas:
        _write_a3m_msas(run_dir, seq_a, seq_b)
    return order


def _write_af3_run(
    run_dir: Path,
    *,
    seeds: tuple[int, ...] = (101,),
    samples_per_seed: int = 5,
    seq_a: str = "MPVEEPLATLSSIPDS",
    seq_b: str = "GDEVKAAQKLLEFVKS",
    chain_ids: tuple[str, str] = ("A", "B"),
    swapped_sequences: bool = False,
    separation: float = 5.0,
) -> list[str]:
    run_dir.mkdir(parents=True, exist_ok=True)
    sa, sb = (seq_b, seq_a) if swapped_sequences else (seq_a, seq_b)
    n_res = len(sa) + len(sb)
    cif_writer = MMCIFIO()
    token_chains = [chain_ids[0]] * len(sa) + [chain_ids[1]] * len(sb)
    token_res = list(range(1, len(sa) + 1)) + list(range(1, len(sb) + 1))

    csv_lines = ["seed,sample,ranking_score"]
    scored_models: list[tuple[float, str]] = []
    for s_idx, seed in enumerate(seeds):
        for samp in range(samples_per_seed):
            # Sample 1 is best for each seed
            rank_sc = round(0.90 - 0.03 * s_idx - (0.0 if samp == 1 else 0.004 * (samp + 1)), 4)
            csv_lines.append(f"{seed},{samp},{rank_sc}")
            m_name = f"seed-{seed}_sample-{samp}"
            scored_models.append((rank_sc, m_name))
            mdir = run_dir / m_name
            mdir.mkdir(parents=True, exist_ok=True)

            st = _build_dimer_structure(
                sa, sb, chain_ids=chain_ids, separation=separation, bfactor=90.0 - s_idx
            )
            cif_writer.set_structure(st)
            cif_writer.save(str(mdir / "model.cif"))

            pae = np.full((n_res, n_res), 1.6 + 0.3 * s_idx, dtype=float)
            cprobs = np.full((n_res, n_res), 0.05, dtype=float)
            cprobs[: len(sa), len(sa) :] = 0.82 - 0.03 * s_idx if separation < 12.0 else 0.01
            cprobs[len(sa) :, : len(sa)] = 0.82 - 0.03 * s_idx if separation < 12.0 else 0.01
            (mdir / "confidences.json").write_text(
                json.dumps(
                    {
                        "pae": pae.tolist(),
                        "contact_probs": cprobs.tolist(),
                        "token_chain_ids": token_chains,
                        "token_res_ids": token_res,
                    }
                )
            )
            iptm_v = max(0.05, rank_sc - 0.02) if separation < 12.0 else 0.08
            (mdir / "summary_confidences.json").write_text(
                json.dumps(
                    {
                        "iptm": iptm_v,
                        "ptm": 0.78,
                        "ranking_score": rank_sc,
                        "chain_pair_iptm": [[0.9, iptm_v], [iptm_v, 0.88]],
                    }
                )
            )

    (run_dir / "ranking_scores.csv").write_text("\n".join(csv_lines) + "\n")
    scored_models.sort(key=lambda t: t[0], reverse=True)
    return [m for _, m in scored_models]


def _make_mock_foldseek(tmp_path: Path) -> tuple[Path, Path, Path]:
    db_dir = tmp_path / "mock_fs_db"
    db_dir.mkdir(parents=True, exist_ok=True)
    (db_dir / "pdb.dbtype").write_bytes(b"\x00")
    call_log = tmp_path / "foldseek_calls.log"
    mock_fs = tmp_path / "foldseek"
    mock_fs.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        "qdir = pathlib.Path(sys.argv[2])\n"
        "hits_out = pathlib.Path(sys.argv[4])\n"
        "queries = sorted(p.stem for p in qdir.glob('*.pdb'))\n"
        f"with open({str(call_log)!r}, 'a') as lf:\n"
        "    lf.write(','.join(queries) + '\\n')\n"
        "lines = []\n"
        "for q in queries:\n"
        "    lines.append('\\t'.join([f'{q}_A','1abc_A','0.17','16','1e-8','110','0.74','0.70','0.72','0.71','0.71','1','0.8','0.9','0.9','16','16','0.96','1.5','3','1','16','1','16']))\n"
        "    lines.append('\\t'.join([f'{q}_B','1abc_B','0.19','16','1e-8','105','0.72','0.69','0.71','0.71','0.71','1','0.8','0.9','0.9','16','16','0.95','1.6','3','1','16','1','16']))\n"
        "hits_out.write_text('\\n'.join(lines) + '\\n')\n"
    )
    mock_fs.chmod(mock_fs.stat().st_mode | stat.S_IEXEC)
    return db_dir, mock_fs, call_log


def test_two_modes_fast_and_slow_thorough_and_cache_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    run_dir = tmp_path / "P10001+Q20002"
    order = _write_af2_multimodel_run(run_dir, prefer_relaxed_layout=False)
    monkeypatch.delenv("ALPHAJUDGE_FOLDSEEK_PDB_DB", raising=False)
    monkeypatch.setattr(runner, "voroif_runtime_available", lambda *_a, **_kw: False)

    # 1. --mode fast via CLI: skips SCASA, Henikoff JSD, biophysics, PAE PNGs, external tools, and report.pdf
    db_dir, mock_fs, fs_log = _make_mock_foldseek(tmp_path)
    monkeypatch.setenv("ALPHAJUDGE_FOLDSEEK_PDB_DB", str(db_dir))
    monkeypatch.setattr(
        sys, "argv", ["alphajudge", str(run_dir), "--mode", "fast", "--models-to-analyse", "best"]
    )
    cli.main()
    assert not fs_log.exists()

    csv_path = run_dir / "interfaces.csv"
    fast_rows = list(csv.DictReader(csv_path.open()))
    assert len(fast_rows) == 1
    r_fast = fast_rows[0]
    assert "interface_sc" not in r_fast
    assert "interface_hb" not in r_fast
    assert "interface_solv_en" not in r_fast
    assert math.isnan(float(r_fast["interface_henikoff_jsd_score"]))
    assert math.isfinite(float(r_fast["interface_contact_prob_top10_mean"]))
    assert math.isfinite(float(r_fast["interface_actifptm_pgated"]))
    assert 0.0 < float(r_fast["interface_meta_score_v4"]) <= 1.0
    assert 0.0 < float(r_fast["interface_meta_posterior_v4"]) < 1.0
    assert not (run_dir / f"pae_{order[0]}.png").exists()
    assert not (run_dir / "report.pdf").exists()

    # Explicit --report override in fast mode generates report.pdf without rescoring
    process_calls: list[int] = []
    orig_process = runner.process
    monkeypatch.setattr(
        runner, "process", lambda *a, **kw: (process_calls.append(1) or orig_process(*a, **kw))
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["alphajudge", str(run_dir), "--mode", "fast", "--models-to-analyse", "best", "--report"],
    )
    cli.main()
    assert process_calls == []
    assert (run_dir / "report.pdf").is_file()

    # 2. Switching from --mode fast -> --mode slow (without external tools configured) computes SCASA + JSD + PAE PNG
    monkeypatch.delenv("ALPHAJUDGE_FOLDSEEK_PDB_DB", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["alphajudge", str(run_dir), "--mode", "slow", "--models-to-analyse", "best", "--no-report"],
    )
    cli.main()
    assert len(process_calls) == 1
    std_rows = list(csv.DictReader(csv_path.open()))
    r_std = std_rows[0]
    assert math.isfinite(float(r_std["interface_sc"]))
    assert math.isfinite(float(r_std["interface_henikoff_jsd_score"]))
    assert math.isnan(float(r_std["interface_consurf_evo_score"]))
    assert (run_dir / f"pae_{order[0]}.png").is_file()

    # 3. With ALPHAJUDGE_FOLDSEEK_PDB_DB set, --mode slow auto-discovers Foldseek and invalidates prior cache
    monkeypatch.setenv("ALPHAJUDGE_FOLDSEEK_PDB_DB", str(db_dir))
    caplog.set_level(logging.INFO, logger="alphajudge.runner")
    caplog.clear()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "alphajudge",
            str(run_dir),
            "--mode",
            "slow",
            "--models-to-analyse",
            "best",
            "--foldseek-bin",
            str(mock_fs),
            "--no-report",
        ],
    )
    cli.main()
    assert len(process_calls) == 2
    assert "VoroIF-GNN-v2 runtime not available" in caplog.text
    slow_rows = list(csv.DictReader(csv_path.open()))
    assert float(slow_rows[0]["interface_foldseek_remote_cotm"]) > 0.4

    # 4. --mode thorough (and default omitted --mode) are exact aliases for --mode slow -> warm cache HIT (no rescore!)
    for alias_args in (["--mode", "thorough"], []):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "alphajudge",
                str(run_dir),
                *alias_args,
                "--models-to-analyse",
                "best",
                "--foldseek-bin",
                str(mock_fs),
                "--no-report",
            ],
        )
        cli.main()
        assert len(process_calls) == 2
    assert cache.ScoringSettings(mode="thorough") == cache.ScoringSettings(mode="slow")
    with pytest.raises(ValueError, match="mode must be"):
        runner.normalize_scoring_mode("standard")


def test_default_slow_mode_never_auto_runs_rate4site_on_path_unless_explicit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "P30003+Q40004"
    _write_af2_multimodel_run(run_dir, separations=(5.0,), with_distograms=(True,), prefer_relaxed_layout=False)

    bin_dir = tmp_path / "fake_path_bin"
    bin_dir.mkdir()
    r4s_marker = tmp_path / "rate4site_was_invoked"
    fake_r4s = bin_dir / "rate4site"
    fake_r4s.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        f"pathlib.Path({str(r4s_marker)!r}).write_text('called')\n"
        "args = sys.argv[1:]\n"
        "s_file = args[args.index('-s') + 1]\n"
        "o_file = args[args.index('-o') + 1]\n"
        "y_file = args[args.index('-y') + 1]\n"
        "q = [ln.strip() for ln in open(s_file) if ln.strip() and not ln.startswith('>')][0]\n"
        "with open(o_file, 'w') as fo, open(y_file, 'w') as fy:\n"
        "    for i, ch in enumerate(q, 1):\n"
        "        fo.write(f'{i:4d} {ch} {-0.9:8.4f} [-1.2000, -0.5000] 0.2500 10/10\\n')\n"
        "        fy.write(f'{i:4d} {ch} {0.30:8.4f} [0.1000, 0.6000] 0.1000 10/10\\n')\n"
    )
    fake_r4s.chmod(fake_r4s.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")

    # Default standard mode must NOT invoke rate4site on PATH
    out_std = runner.process(str(run_dir), 8.0, 100.0, "best", skip_pae_png=True)
    assert not r4s_marker.exists()
    rows_std = list(csv.DictReader(out_std.open()))
    assert math.isfinite(float(rows_std[0]["interface_henikoff_jsd_score"]))
    assert math.isnan(float(rows_std[0]["interface_consurf_evo_score"]))

    # Explicit --rate4site-bin (without --rate4site-mode) enables Rate4Site
    out_r4s = runner.process(
        str(run_dir), 8.0, 100.0, "best", skip_pae_png=True, rate4site_bin=fake_r4s
    )
    assert r4s_marker.exists()
    rows_r4s = list(csv.DictReader(out_r4s.open()))
    assert math.isfinite(float(rows_r4s[0]["interface_consurf_evo_score"]))


def test_models_to_analyse_auto_shifted_msas_and_zero_padded_hybrid_h1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. AF2 --models_to_relax=best directory: 3 contacting models (4.8, 5.0, 5.2 A) + 2 dissociated models (25.0 A)
    #    Only rank 0 has a distogram (.pkl.gz); models 1..4 have 0-byte .pkl stubs + shifted chain IDs (9_A, 8_9, ...).
    af2_dir = tmp_path / "AF2_P11111+Q22222"
    order_af2 = _write_af2_multimodel_run(
        af2_dir,
        separations=(4.8, 5.0, 25.0, 5.2, 26.0),
        with_distograms=(True, False, False, False, False),
        shifted_chains=True,
        prefer_relaxed_layout=True,
        with_msas=True,
    )

    monkeypatch.setattr(
        sys, "argv", ["alphajudge", str(af2_dir), "--skip-pae-png", "--no-report"]
    )
    cli.main()

    rows = list(csv.DictReader((af2_dir / "interfaces.csv").open()))
    # 3 contacting models in strict ranking order; 2 non-contacting models padded with 0.0
    assert [r["model_used"] for r in rows] == [order_af2[0], order_af2[1], order_af2[3]]
    assert rows[0]["structure_file"] == "ranked_0.cif"
    assert rows[1]["structure_file"] == f"unrelaxed_{order_af2[1]}.pdb"
    assert [r["interface"] for r in rows] == ["B_C", "9_A", "7_8"]
    assert all(r["interface_slot"] == "0_1" for r in rows)

    # Shifted unrelaxed chain IDs ("9_A", "7_8") MUST receive valid sequence-matched MSAs!
    jsd_vals = [float(r["interface_henikoff_jsd_score"]) for r in rows]
    assert all(math.isfinite(v) for v in jsd_vals)

    # Verify exact 0.0-padded Hybrid H1 and mixed-regime BMA across M=5 loaded models
    assert all(int(r["run_models_loaded"]) == 5 for r in rows)
    assert all(int(r["run_models_contacting"]) == 3 for r in rows)

    r0_common = {
        **rows[0],
        "interface_contact_prob_top10_mean": float("nan"),
        "interface_actifptm_pgated": float("nan"),
    }
    best_with_cp = float(rows[0]["interface_meta_score_v4"])
    best_without_cp = meta_score_v4.interface_meta_score(r0_common)
    common_scores = [
        best_without_cp,
        float(rows[1]["interface_meta_score_v4"]),
        float(rows[2]["interface_meta_score_v4"]),
    ]
    expected_h1 = hybrid_within_run_meta_v4(
        best_with_cp, common_scores, best_without_cp, total_models=5
    )
    expected_bma = hybrid_within_run_bma_posterior(
        float(rows[0]["interface_meta_posterior_v4"]),
        [
            meta_score_v4.interface_meta_posterior(r0_common, prior=0.01),
            float(rows[1]["interface_meta_posterior_v4"]),
            float(rows[2]["interface_meta_posterior_v4"]),
        ],
        meta_score_v4.interface_meta_posterior(r0_common, prior=0.01),
        total_models=5,
        zero_score_posterior=0.0,
    )
    for r in rows:
        assert float(r["interface_meta_score_v4_run_mean"]) == pytest.approx(expected_h1, abs=1e-9)
        assert float(r["interface_meta_posterior_v4_run"]) == pytest.approx(expected_bma, abs=1e-9)

    # 2. AF3 1-seed (5 samples) -> auto analyses ONLY 1 model (best)
    af3_1s = tmp_path / "AF3_1SEED"
    order_1s = _write_af3_run(af3_1s, seeds=(777,), samples_per_seed=5)
    runner.process(str(af3_1s), 8.0, 100.0, "auto", skip_pae_png=True, skip_biophysical_scores=True)
    rows_1s = list(csv.DictReader((af3_1s / "interfaces.csv").open()))
    assert [r["model_used"] for r in rows_1s] == [order_1s[0]]
    assert int(rows_1s[0]["run_models_loaded"]) == 1

    # 3. AF3 5-seed (25 samples) -> auto analyses 5 best_per_seed models (1 per distinct trunk seed)
    af3_5s = tmp_path / "AF3_5SEED"
    _write_af3_run(af3_5s, seeds=(10, 20, 30, 40, 50), samples_per_seed=5)
    runner.process(str(af3_5s), 8.0, 100.0, "auto", skip_pae_png=True, skip_biophysical_scores=True)
    rows_5s = list(csv.DictReader((af3_5s / "interfaces.csv").open()))
    assert len(rows_5s) == 5
    assert len({r["model_used"].split("_sample-")[0] for r in rows_5s}) == 5
    assert int(rows_5s[0]["run_models_loaded"]) == 5


def test_slow_mode_external_models_best_vs_all_and_structure_only_prebatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "batch_af2"
    d1 = root / "P00001+Q00001"
    d2 = root / "P00002+Q00002"
    _write_af2_multimodel_run(d1, with_msas=False)
    _write_af2_multimodel_run(d2, with_msas=False)
    db_dir, mock_fs, fs_log = _make_mock_foldseek(tmp_path)

    # Guard AF2Parser._load_result during _prebatch_external_scores: MUST NEVER unpickle result_*.pkl!
    orig_load_result = AF2Parser._load_result
    orig_prebatch = runner._prebatch_external_scores
    unpickle_during_prebatch: list[str] = []

    def guarded_prebatch(*args, **kwargs):
        monkeypatch.setattr(
            AF2Parser,
            "_load_result",
            classmethod(lambda cls, d, m: unpickle_during_prebatch.append(f"{d.name}:{m}") or (None, {})),
        )
        try:
            return orig_prebatch(*args, **kwargs)
        finally:
            monkeypatch.setattr(AF2Parser, "_load_result", orig_load_result)

    monkeypatch.setattr(runner, "_prebatch_external_scores", guarded_prebatch)
    monkeypatch.setattr(runner, "voroif_runtime_available", lambda *_a, **_kw: False)

    summary_best = tmp_path / "summary_ext_best.csv"
    runner.process_many(
        [str(d1), str(d2)],
        8.0,
        100.0,
        "auto",
        summary_csv=str(summary_best),
        mode="slow",
        external_models="best",
        foldseek_pdb_db=db_dir,
        foldseek_bin=mock_fs,
        skip_pae_png=True,
    )
    assert unpickle_during_prebatch == []
    # 2 runs x 1 best model each = 2 queries in 1 prebatched Foldseek invocation (not 10!)
    fs_batches = [ln.strip().split(",") for ln in fs_log.read_text().splitlines() if ln.strip()]
    assert len(fs_batches) == 1
    assert len(fs_batches[0]) == 2

    d1_rows = list(csv.DictReader((d1 / "interfaces.csv").open()))
    assert len(d1_rows) == 5
    assert math.isfinite(float(d1_rows[0]["interface_foldseek_remote_cotm"]))
    assert all(math.isnan(float(r["interface_foldseek_remote_cotm"])) for r in d1_rows[1:])
    assert json.loads(cache.manifest_path(d1 / "interfaces.csv").read_text())["complete"] is True

    # Switching external_models="all" invalidates cache and runs Foldseek on all 5 x 2 = 10 models
    fs_log.unlink()
    runner.process_many(
        [str(d1), str(d2)],
        8.0,
        100.0,
        "auto",
        mode="slow",
        external_models="all",
        foldseek_pdb_db=db_dir,
        foldseek_bin=mock_fs,
        skip_pae_png=True,
    )
    fs_batches_all = [ln.strip().split(",") for ln in fs_log.read_text().splitlines() if ln.strip()]
    assert len(fs_batches_all) == 1
    assert len(fs_batches_all[0]) == 10

    # Also verify custom run.load_structure(m) hook is honored by _load_structure_only_for_prebatch
    loaded_via_hook: list[str] = []
    dummy_struct = _build_dimer_structure()
    custom_run = Run(
        order=["m0"],
        source="custom",
        load_model=lambda _m: (_ for _ in ()).throw(AssertionError("load_model must not be called")),
    )
    custom_run.load_structure = lambda m: (loaded_via_hook.append(m) or dummy_struct)  # type: ignore[attr-defined]
    got_st = runner._load_structure_only_for_prebatch(d1, custom_run, "m0", ParseOptions())
    assert got_st is dummy_struct
    assert loaded_via_hook == ["m0"]


def test_software_identity_lru_cache_zero_contact_warm_cache_and_run_summary_triage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache.software_identity.cache_clear()
    id1 = cache.software_identity()
    id2 = cache.software_identity()
    assert id1 == id2
    assert cache.software_identity.cache_info().hits >= 1

    # Monkeypatching alphajudge.__version__ invalidates software_identity without manual cache_clear
    import alphajudge

    monkeypatch.setattr(alphajudge, "__version__", "9.9.9-test", raising=False)
    id_patched = cache.software_identity()
    assert id_patched != id1
    assert id_patched["packages"]["alphajudge"] == "9.9.9-test"
    monkeypatch.delattr(alphajudge, "__version__", raising=False)
    assert cache.software_identity() == id1

    # 4 runs: 2 strong positives, 1 weak contact, 1 zero-contact dimer (chains 30 A apart across all 5 models)
    r_strong1 = tmp_path / "runs" / "P10001+Q10001"
    r_strong2 = tmp_path / "runs" / "P10002+Q10002"
    r_weak = tmp_path / "runs" / "P10003+Q10003"
    r_zero = tmp_path / "runs" / "P10004+Q10004"

    _write_af2_multimodel_run(r_strong1, separations=(4.6, 4.7, 4.8, 4.9, 5.0), with_msas=False)
    _write_af2_multimodel_run(r_strong2, separations=(4.8, 4.9, 5.0, 5.1, 25.0), with_msas=False)
    _write_af2_multimodel_run(r_weak, separations=(5.5, 25.0, 25.0, 25.0, 25.0), with_msas=False)
    _write_af2_multimodel_run(r_zero, separations=(30.0, 30.0, 30.0, 30.0, 30.0), with_msas=False)

    run_summary_csv = tmp_path / "run_summary.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "alphajudge",
            str(tmp_path / "runs"),
            "-r",
            "--mode",
            "fast",
            "--run-summary",
            str(run_summary_csv),
            "--triage-top-fraction",
            "0.5",
        ],
    )
    cli.main()

    assert (r_zero / "interfaces.csv").exists()
    assert (r_zero / "interfaces.csv").stat().st_size == 0

    rs_rows = list(csv.DictReader(run_summary_csv.open()))
    assert len(rs_rows) == 4
    by_job = {r["jobs"]: r for r in rs_rows}
    zero_row = by_job["P10004+Q10004"]
    assert int(zero_row["run_models_loaded"]) == 5
    assert int(zero_row["run_models_contacting"]) == 0
    assert float(zero_row["interface_meta_score_v4_run_mean"]) == 0.0
    assert float(zero_row["interface_meta_posterior_v4_run"]) == 0.0
    assert zero_row["status"] == "ok_zero_contacts"
    assert zero_row["triage_stage2_selected"] == "False"

    # Top 50% (2 of 4 runs) selected for Stage-2 verification, including the #1 top hit
    selected_jobs = [r["jobs"] for r in rs_rows if r["triage_stage2_selected"] == "True"]
    assert len(selected_jobs) == 2
    assert rs_rows[0]["jobs"] in selected_jobs
    assert "P10004+Q10004" not in selected_jobs

    # Warm-cache second run MUST reuse 0-contact r_zero without calling runner.process!
    process_calls: list[str] = []
    orig_process = runner.process
    monkeypatch.setattr(
        runner, "process", lambda d, *a, **kw: (process_calls.append(str(d)) or orig_process(d, *a, **kw))
    )
    run_summary_csv_warm = tmp_path / "run_summary_warm.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "alphajudge",
            str(tmp_path / "runs"),
            "-r",
            "--mode",
            "fast",
            "--run-summary",
            str(run_summary_csv_warm),
            "--triage-top-fraction",
            "0.5",
        ],
    )
    cli.main()
    assert process_calls == []
    rs_warm = list(csv.DictReader(run_summary_csv_warm.open()))
    assert rs_warm == rs_rows


def test_cross_version_consensus_cli_with_partner_dirs_and_prescored_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seq_a = "MPVEEPLATLSSIPDS"
    seq_b = "GDEVKAAQKLLEFVKS"

    # Pair 1: P00579+P09372 contacts in BOTH AF2 and AF3 (AF3 has swapped job ID p09372_and_p00579_seed-1 & swapped chains!)
    af2_root = tmp_path / "af2_runs"
    af3_root = tmp_path / "af3_runs"
    _write_af2_multimodel_run(
        af2_root / "P00579+P09372",
        seq_a=seq_a,
        seq_b=seq_b,
        separations=(5.0, 5.0, 5.0, 25.0, 25.0),
        with_msas=False,
    )
    _write_af3_run(
        af3_root / "p09372_and_p00579_seed-1",
        seeds=(1, 2, 3),
        samples_per_seed=3,
        seq_a=seq_a,
        seq_b=seq_b,
        swapped_sequences=True,
        separation=5.0,
    )

    # Pair 2: P11111+P22222 contacts in AF2 (1 outlier model) but has ZERO contacts across all 3 seeds in AF3!
    _write_af2_multimodel_run(
        af2_root / "P11111+P22222",
        seq_a=seq_a,
        seq_b=seq_b,
        separations=(5.2, 25.0, 25.0, 25.0, 25.0),
        with_msas=False,
    )
    _write_af3_run(
        af3_root / "p11111_and_p22222",
        seeds=(1, 2, 3),
        samples_per_seed=2,
        seq_a=seq_a,
        seq_b=seq_b,
        separation=30.0,
    )

    # 1. Run CLI with --summary (omitting --consensus-out -> writes <summary>.consensus.csv)
    summary_af2 = tmp_path / "af2_summary.csv"
    partner_rs_csv = tmp_path / "af3_run_summary.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "alphajudge",
            str(af2_root),
            "-r",
            "--mode",
            "fast",
            "-o",
            str(summary_af2),
            "--consensus-with",
            str(af3_root),
        ],
    )
    cli.main()

    default_cons_csv = tmp_path / "af2_summary.consensus.csv"
    assert default_cons_csv.is_file()
    cons_rows = list(csv.DictReader(default_cons_csv.open()))
    assert len(cons_rows) == 2

    by_canon = {r["canonical_job"]: r for r in cons_rows}
    hit = by_canon["P00579+P09372"]
    decoy = by_canon["P11111+P22222"]

    p_score = float(hit["primary_score"])
    q_score = float(hit["partner_score"])
    p_post = float(hit["primary_posterior"])
    q_post = float(hit["partner_posterior"])
    assert float(hit["contact_jaccard"]) == pytest.approx(1.0)
    assert float(hit["consensus_meta_score_v4"]) == pytest.approx(0.5 * (p_score + q_score))
    assert float(hit["consensus_meta_posterior_v4"]) == pytest.approx(
        consensus_log_odds_posterior([p_post, q_post], prior=0.01)
    )

    # Decoy had 0 contacts in AF3 -> paired at partner_score == 0.0, contact_jaccard == 0.0!
    assert float(decoy["partner_score"]) == pytest.approx(0.0)
    assert float(decoy["contact_jaccard"]) == pytest.approx(0.0)
    assert float(decoy["consensus_meta_score_v4"]) == pytest.approx(0.5 * float(decoy["primary_score"]))

    # 2. Pre-score AF3 to run-summary CSV, then test --consensus-with <partner.csv> --consensus-method pose_damped --consensus-out
    runner.process_many(
        [str(af3_root)],
        8.0,
        100.0,
        "auto",
        recursive=True,
        mode="fast",
        run_summary_csv=partner_rs_csv,
    )
    explicit_cons_out = tmp_path / "custom_pose_damped_consensus.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "alphajudge",
            str(af2_root),
            "-r",
            "--mode",
            "fast",
            "--consensus-with",
            str(partner_rs_csv),
            "--consensus-out",
            str(explicit_cons_out),
            "--consensus-method",
            "pose_damped",
        ],
    )
    cli.main()

    damped_rows = {r["canonical_job"]: r for r in csv.DictReader(explicit_cons_out.open())}
    assert damped_rows["P00579+P09372"]["consensus_method"] == "pose_damped"
    # J=1.0 on agreed pose -> pose_damped == plain_mean
    assert float(damped_rows["P00579+P09372"]["consensus_meta_score_v4"]) == pytest.approx(
        float(hit["consensus_meta_score_v4"])
    )
    # J=0.0 on 0-contact decoy -> pose_damped == plain_mean * sqrt(0.5)
    assert float(damped_rows["P11111+P22222"]["consensus_meta_score_v4"]) == pytest.approx(
        float(decoy["consensus_meta_score_v4"]) * math.sqrt(0.5)
    )


def test_boltz2_auto_mode_voroif_auto_enable_and_trimer_run_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Multi-model Boltz-2 directory under models_to_analyse="auto" + --mode fast (distogram-absent)
    boltz_dir = tmp_path / "boltz_2model"
    boltz_dir.mkdir()
    cif_writer = MMCIFIO()
    for m_idx in (0, 1):
        m_name = f"pair_model_{m_idx}"
        st = _build_dimer_structure(separation=5.0 + 0.2 * m_idx)
        cif_writer.set_structure(st)
        cif_writer.save(str(boltz_dir / f"{m_name}.cif"))
        n_tok = 32
        np.savez(boltz_dir / f"pae_{m_name}.npz", pae=np.full((n_tok, n_tok), 2.0 + m_idx))
        np.savez(boltz_dir / f"plddt_{m_name}.npz", plddt=np.full(n_tok, 86.0 - m_idx))
        (boltz_dir / f"confidence_{m_name}.json").write_text(
            json.dumps({"iptm": 0.78 - 0.05 * m_idx, "ptm": 0.80, "confidence_score": 0.79 - 0.04 * m_idx})
        )

    runner.process(str(boltz_dir), 8.0, 100.0, "auto", mode="fast")
    b_rows = list(csv.DictReader((boltz_dir / "interfaces.csv").open()))
    assert [r["model_used"] for r in b_rows] == ["pair_model_0"]
    assert b_rows[0]["metascore_v4_regime"] == "without_cp"
    assert 0.0 < float(b_rows[0]["interface_meta_score_v4"]) <= 1.0
    assert 0.0 < float(b_rows[0]["interface_meta_posterior_v4"]) < 1.0
    assert all(
        math.isfinite(float(b_rows[0][col]))
        for col in (
            "iptm",
            "ptm",
            "pDockQ/mpDockQ",
            "interface_pDockQ2",
            "interface_ipSAE",
            "interface_LIS",
            "interface_cLIS",
            "interface_iLIS",
            "interface_ccc",
            "interface_score",
        )
    )

    # 2. resolve_mode_options in slow mode auto-enables voroif_mode="on" when runtime is available,
    #    and preserves explicit --with-voroif even when runtime is unavailable.
    monkeypatch.setattr(runner, "voroif_runtime_available", lambda *_a, **_kw: True)
    res_vo_avail = runner.resolve_mode_options(mode="slow", models_to_analyse="auto")
    assert res_vo_avail.voroif_mode == "on"
    assert res_vo_avail.af2_structure == "prefer-relaxed"

    monkeypatch.setattr(runner, "voroif_runtime_available", lambda *_a, **_kw: False)
    res_vo_forced = runner.resolve_mode_options(mode="slow", with_voroif=True)
    assert res_vo_forced.voroif_mode == "on"

    # Explicit --af2-structure unrelaxed overrides auto's prefer-relaxed default
    res_af2_pinned = runner.resolve_mode_options(
        mode="slow", models_to_analyse="auto", af2_structure="unrelaxed"
    )
    assert res_af2_pinned.af2_structure == "unrelaxed"

    # 3. 3-chain trimer run-summary: slots 0_1 and 1_2 contact, while slot 0_2 has 0 contacts -> 3 dense rows!
    trimer_dir = tmp_path / "trimer_ABC"
    trimer_dir.mkdir()
    st3 = Structure.Structure("trimer")
    mdl3 = Model.Model(0)
    st3.add(mdl3)
    serial = 1
    for cid, y_pos in (("A", 0.0), ("B", 5.0), ("C", 10.0)):
        ch = Chain.Chain(cid)
        mdl3.add(ch)
        for r_i in range(1, 9):
            res = Residue.Residue((" ", r_i, " "), "ALA", " ")
            ch.add(res)
            for aname, dx in (("CA", 0.0), ("CB", 0.4)):
                res.add(
                    Atom.Atom(
                        aname,
                        np.array([3.8 * r_i + dx, y_pos, 0.0], dtype=float),
                        88.0,
                        1.0,
                        " ",
                        aname,
                        serial,
                        element="C",
                    )
                )
                serial += 1
    pdb_writer = PDBIO()
    pdb_writer.set_structure(st3)
    pdb_writer.save(str(trimer_dir / "relaxed_model_1.pdb"))
    (trimer_dir / "ranking_debug.json").write_text(
        json.dumps({"order": ["model_1"], "iptm+ptm": {"model_1": 0.8}, "iptm": {"model_1": 0.8}, "ptm": {"model_1": 0.8}})
    )
    (trimer_dir / "pae_model_1.json").write_text(
        json.dumps([{"predicted_aligned_error": np.full((24, 24), 1.8).tolist()}])
    )

    trimer_rs = tmp_path / "trimer_run_summary.csv"
    runner.process_many(
        [str(trimer_dir)],
        8.0,
        100.0,
        "auto",
        mode="fast",
        run_summary_csv=trimer_rs,
    )
    t_rows = {r["interface_slot"]: r for r in csv.DictReader(trimer_rs.open())}
    assert set(t_rows) == {"0_1", "0_2", "1_2"}
    assert int(t_rows["0_1"]["run_models_contacting"]) == 1
    assert int(t_rows["1_2"]["run_models_contacting"]) == 1
    assert int(t_rows["0_2"]["run_models_contacting"]) == 0
    assert float(t_rows["0_2"]["interface_meta_score_v4_run_mean"]) == 0.0
    assert t_rows["0_2"]["status"] == "ok_zero_contacts"

