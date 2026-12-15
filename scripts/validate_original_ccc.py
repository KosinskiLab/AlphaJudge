#!/usr/bin/env python3
"""
Validate AlphaJudge's confident contact count (CCC) against the original
Interactome3D/rosa ``contacts`` binary and Lambourne et al.'s released YeRI
AlphaFold outputs, and generate frozen reference fixtures for unit tests.

This script is dev-only: AlphaJudge itself never imports or shells out to the
GPL-licensed ``rosa`` tools at runtime.

Upstream reference sources:
- CCSB-DFCI Interactome3D/rosa ``contacts`` tool:
  https://github.com/CCSB-DFCI/HuRI_paper/tree/master/pdb_structure_code/number_of_contacts/rosa-master
- Lambourne et al. analysis loader (``notebooks/alphafold_multimer_utils.py``)
  and score tables (``supplementary_tables/AlphaFold_confidence_YeRI.tsv``):
  https://github.com/ccsb-dfci/ai-interactome-experimental-assessment/tree/v1.1
- Deposited YeRI AlphaFold structures and ``ranked_0_residue_contacts_Interactome3D.out``:
  https://doi.org/10.5281/zenodo.18601049
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from Bio.PDB import PDBIO, PDBParser

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from alphajudge.complex import Complex  # noqa: E402
from alphajudge.confident_contacts import (  # noqa: E402
    confident_contact_count,
    interactome3d_contact_pairs,
)
from alphajudge.geometry import is_pae_token_residue  # noqa: E402
from alphajudge.parsers import ParseOptions, pick_parser  # noqa: E402

ROSA_HEADER = "    Residue     Atom   Residue     Atom  Type     Dist"
DEFAULT_RUNS = (
    "test_data/af2/pos_dimers/Q13148+Q92900",
    "test_data/af2/pos_dimers/Q9BUL8+Q13033",
    "test_data/af2/neg_dimers/Q14974+Q13033",
    "test_data/af3/pos_dimers/Q13148+Q92900",
    "test_data/af3/pos_dimers/Q9BUL8+Q13033",
    "test_data/af3/neg_dimers/Q14974+Q13033",
    "test/fixtures/af3x_4g3y_bc_dsso",
    "test_data/boltz2/6OGE_ABC_DSSO_CDI_seed_3",
)


def parse_rosa_contacts_table(text: str) -> tuple[dict[tuple[int, int], str], dict[str, int]]:
    """Parse ``contacts -t`` tabular output into {(resSeq_1, resSeq_2): type}."""
    lines = text.splitlines()
    if not lines or lines[0] != ROSA_HEADER:
        raise ValueError(f"Unexpected rosa contacts header: {lines[:1]!r}")
    body = lines[1:-7]
    pairs: dict[tuple[int, int], str] = {}
    types: Counter[str] = Counter()
    for raw in body:
        stripped = raw.strip()
        if not stripped:
            continue
        fields = stripped.split()
        if len(fields) != 8:
            raise ValueError(f"Unexpected rosa contact row: {raw!r}")
        key = (int(fields[1]), int(fields[4]))
        contact_type = fields[6]
        pairs[key] = contact_type
        types[contact_type] += 1
    return pairs, dict(sorted(types.items()))


def pair_set_sha256(pairs: set[tuple[int, int]]) -> str:
    canonical = "\n".join(f"{a},{b}" for a, b in sorted(pairs))
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def _read_pae_csv(path: Path) -> np.ndarray:
    with path.open(newline="") as handle:
        reader = csv.reader(handle)
        next(reader)  # header row
        rows = [[float(val) for val in row[1:]] for row in reader if row]
    return np.asarray(rows, dtype=float)


def _run_rosa(rosa_bin: Path, pdb_path: Path, chain1: str, chain2: str) -> str:
    c1 = "_" if chain1 == " " else chain1
    c2 = "_" if chain2 == " " else chain2
    proc = subprocess.run(
        [str(rosa_bin), "-t", str(pdb_path), c1, c2],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return proc.stdout


def generate_bundled_references(rosa_bin: Path) -> list[dict]:
    """Validate all bundled AlphaJudge runs against ``rosa`` and build records."""
    references: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="alphajudge_ccc_") as td:
        tmpdir = Path(td)
        for rel_run in DEFAULT_RUNS:
            run_dir = REPO_ROOT / rel_run
            parser = pick_parser(run_dir)
            preferences = ("relaxed", "unrelaxed") if parser.name == "af2" else ("relaxed",)
            for pref in preferences:
                run = parser.parse_run(run_dir, options=ParseOptions(structure_preference=pref))
                for model_name in run.order:
                    structure, conf = run.load_model(model_name)
                    comp = Complex(structure, conf, 8.0, 100.0, 10.0)
                    pdb_path = tmpdir / "scored.pdb"
                    io = PDBIO()
                    io.set_structure(comp._scored_structure)
                    io.save(str(pdb_path))

                    for iface in comp.interfaces:
                        c1, c2 = iface._cid1_id, iface._cid2_id
                        rosa_out = _run_rosa(rosa_bin, pdb_path, c1, c2)
                        rosa_pairs_typed, type_counts = parse_rosa_contacts_table(rosa_out)
                        rosa_pairs = set(rosa_pairs_typed)

                        aj_pairs = {(r1.id[1], r2.id[1]) for r1, r2 in iface._interactome3d_pairs}
                        if rosa_pairs != aj_pairs:
                            raise RuntimeError(
                                f"Contact-pair mismatch on {rel_run} ({pref}, {model_name}, "
                                f"{iface.label}): only_rosa={sorted(rosa_pairs - aj_pairs)}, "
                                f"only_aj={sorted(aj_pairs - rosa_pairs)}"
                            )

                        res1_by_num = {r.id[1]: r for r in iface.chain1}
                        res2_by_num = {r.id[1]: r for r in iface.chain2}
                        orig_lt4 = 0
                        orig_le4 = 0
                        for ix, iy in rosa_pairs:
                            pi = comp._res_index_map[(c1, res1_by_num[ix].id)]
                            pj = comp._res_index_map[(c2, res2_by_num[iy].id)]
                            pae_ab = float(conf.pae_matrix[pi, pj])
                            if pae_ab < 4.0:
                                orig_lt4 += 1
                            if pae_ab <= 4.0:
                                orig_le4 += 1

                        aj_lt4 = iface.ccc
                        aj_le4 = iface.confident_contacts(inclusive=True)
                        if (orig_lt4, orig_le4) != (aj_lt4, aj_le4):
                            raise RuntimeError(
                                f"CCC mismatch on {rel_run} ({pref}, {model_name}, {iface.label}): "
                                f"orig={(orig_lt4, orig_le4)} vs aj={(aj_lt4, aj_le4)}"
                            )

                        ref_id = (
                            f"{rel_run}__{pref}__{model_name}__{iface.label}"
                            .replace("/", "__")
                            .replace("+", "_plus_")
                            .replace(".", "_")
                        )
                        references.append(
                            {
                                "id": ref_id,
                                "run_dir": rel_run,
                                "backend": parser.name,
                                "structure_preference": pref,
                                "model": model_name,
                                "interface": iface.label,
                                "chains": [c1, c2],
                                "n_contacts": len(rosa_pairs),
                                "contact_types": type_counts,
                                "contact_pairs_sha256": pair_set_sha256(rosa_pairs),
                                "ccc_lt_4A": orig_lt4,
                                "ccc_le_4A": orig_le4,
                            }
                        )
    return references


def validate_yeri_directory(
    yeri_dir: Path,
    *,
    yeri_tsv: Path | None = None,
    rosa_bin: Path | None = None,
) -> dict[str, int]:
    """Cross-check AlphaJudge against Lambourne et al.'s deposited YeRI folders."""
    published_ccc: dict[str, int] = {}
    if yeri_tsv is not None:
        with yeri_tsv.open(newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                published_ccc[row["pair"]] = int(float(row["CCC"]))

    pdb_parser = PDBParser(QUIET=True)
    n_checked = 0
    n_byte_exact = 0
    n_tsv_matched = 0
    total_contacts = 0

    for out_file in sorted(yeri_dir.glob("*/ranked_0_residue_contacts_Interactome3D.out")):
        pair_dir = out_file.parent
        pair = pair_dir.name
        pdb_path = pair_dir / "ranked_0.pdb"
        pae_path = pair_dir / "ranked_0_PAE.csv"
        if not (pdb_path.exists() and pae_path.exists()):
            continue

        stored_text = out_file.read_text()
        if rosa_bin is not None:
            fresh_text = _run_rosa(rosa_bin, pdb_path, "A", "B")
            if fresh_text != stored_text:
                raise RuntimeError(f"Compiled rosa output differed from stored {out_file}")
            n_byte_exact += 1

        orig_typed, _ = parse_rosa_contacts_table(stored_text)
        orig_pairs = set(orig_typed)
        pae = _read_pae_csv(pae_path)

        structure = pdb_parser.get_structure(pair, str(pdb_path))
        chains = list(next(structure.get_models()).get_chains())
        if len(chains) != 2:
            raise ValueError(f"{pdb_path}: expected 2 chains, found {len(chains)}")

        len_a = len(list(chains[0].get_residues()))
        orig_ccc = sum(1 for ix, iy in orig_pairs if float(pae[ix - 1, len_a + iy - 1]) < 4.0)

        chain_a = [r for r in chains[0] if is_pae_token_residue(r)]
        chain_b = [r for r in chains[1] if is_pae_token_residue(r)]
        rim: dict[tuple[str, tuple], int] = {}
        idx = 0
        for ch_residues in (chain_a, chain_b):
            for res in ch_residues:
                rim[(res.get_parent().id, res.id)] = idx
                idx += 1

        aj_raw = interactome3d_contact_pairs(chain_a, chain_b)
        aj_pairs = {(r1.id[1], r2.id[1]) for r1, r2 in aj_raw}
        aj_ccc = confident_contact_count(aj_raw, pae, rim)

        if orig_pairs != aj_pairs:
            raise RuntimeError(
                f"YeRI contact-pair mismatch on {pair}: "
                f"only_orig={sorted(orig_pairs - aj_pairs)}, only_aj={sorted(aj_pairs - orig_pairs)}"
            )
        if orig_ccc != aj_ccc:
            raise RuntimeError(f"YeRI CCC mismatch on {pair}: orig={orig_ccc}, aj={aj_ccc}")
        if pair in published_ccc:
            if published_ccc[pair] != orig_ccc:
                raise RuntimeError(
                    f"Published TSV CCC mismatch on {pair}: tsv={published_ccc[pair]}, orig={orig_ccc}"
                )
            n_tsv_matched += 1

        n_checked += 1
        total_contacts += len(orig_pairs)

    return {
        "n_pairs_checked": n_checked,
        "n_rosa_byte_exact": n_byte_exact,
        "n_published_tsv_matched": n_tsv_matched,
        "total_contacts": total_contacts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rosa-contacts",
        type=Path,
        help="Path to compiled Interactome3D/rosa `contacts` executable",
    )
    parser.add_argument(
        "--yeri-dir",
        type=Path,
        help="Directory of extracted Lambourne et al. YeRI prediction folders",
    )
    parser.add_argument(
        "--yeri-tsv",
        type=Path,
        help="Path to Lambourne et al. AlphaFold_confidence_YeRI.tsv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "test" / "fixtures" / "original_ccc_reference.json",
    )
    args = parser.parse_args()

    if args.rosa_contacts is None and args.yeri_dir is None:
        parser.error("Provide at least one of --rosa-contacts or --yeri-dir")

    yeri_summary = None
    if args.yeri_dir is not None:
        yeri_summary = validate_yeri_directory(
            args.yeri_dir,
            yeri_tsv=args.yeri_tsv,
            rosa_bin=args.rosa_contacts,
        )
        print(
            f"validated {yeri_summary['n_pairs_checked']} external dimer(s) "
            f"({yeri_summary['total_contacts']} contacts; "
            f"published TSV matched: {yeri_summary['n_published_tsv_matched']}; "
            f"rosa byte-exact: {yeri_summary['n_rosa_byte_exact']})"
        )

    if args.rosa_contacts is not None:
        references = generate_bundled_references(args.rosa_contacts)
        payload = {
            "generated_by": "scripts/validate_original_ccc.py",
            "upstream": {
                "analysis_repo": "https://github.com/ccsb-dfci/ai-interactome-experimental-assessment/tree/v1.1",
                "analysis_script": "notebooks/alphafold_multimer_utils.py",
                "pae_rule": "PAE[chain1_residue, chain2_residue] < 4.0 A (n_contacts_PAE_lt_4A)",
                "rosa_repo": "https://github.com/CCSB-DFCI/HuRI_paper/tree/master/pdb_structure_code/number_of_contacts/rosa-master",
                "rosa_tool": "contacts -t <pdb> <chain1> <chain2>",
                "zenodo_yeri_structures": "https://doi.org/10.5281/zenodo.18601049",
            },
            "external_yeri_validation": yeri_summary,
            "references": references,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        print(f"wrote {args.output} ({len(references)} bundled interface references)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
