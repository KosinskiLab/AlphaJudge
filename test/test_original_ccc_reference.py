"""Regression tests comparing AlphaJudge CCC against original Interactome3D/rosa
and Lambourne et al. (Nat. Commun. 17:4894, 2026) reference values.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from alphajudge.complex import Complex
from alphajudge.confident_contacts import (
    ContactGeometry,
    PaeDirection,
    confident_contact_count,
)
from alphajudge.interface import Interface
from alphajudge.parsers import ParseOptions, pick_parser

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_PATH = PROJECT_ROOT / "test" / "fixtures" / "original_ccc_reference.json"


def _references() -> list[dict[str, Any]]:
    if not REFERENCE_PATH.exists():
        pytest.skip(f"missing original CCC reference fixture: {REFERENCE_PATH}")
    return json.loads(REFERENCE_PATH.read_text())["references"]


def _pair_set_sha256(pairs: set[tuple[int, int]]) -> str:
    canonical = "\n".join(f"{a},{b}" for a, b in sorted(pairs))
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


@lru_cache(maxsize=16)
def _load_run(rel_run: str, structure_preference: str):
    run_dir = PROJECT_ROOT / rel_run
    parser = pick_parser(run_dir)
    return parser.parse_run(
        run_dir,
        options=ParseOptions(structure_preference=structure_preference),
    )


@lru_cache(maxsize=64)
def _load_complex(rel_run: str, structure_preference: str, model_name: str) -> Complex:
    run = _load_run(rel_run, structure_preference)
    structure, conf = run.load_model(model_name)
    return Complex(structure, conf, 8.0, 100.0, 10.0)


@pytest.mark.parametrize("reference", _references(), ids=lambda r: r["id"])
def test_ccc_and_contacts_match_original_rosa_reference(reference: dict[str, Any]):
    run_dir = PROJECT_ROOT / reference["run_dir"]
    if not run_dir.exists():
        pytest.skip(f"missing run fixture: {run_dir}")

    comp = _load_complex(
        reference["run_dir"],
        reference["structure_preference"],
        reference["model"],
    )
    by_label = {iface.label: iface for iface in comp.interfaces}
    assert reference["interface"] in by_label

    iface = by_label[reference["interface"]]
    pairs = {(r1.id[1], r2.id[1]) for r1, r2 in iface._interactome3d_pairs}

    assert len(pairs) == reference["n_contacts"]
    assert _pair_set_sha256(pairs) == reference["contact_pairs_sha256"]
    assert iface.ccc == reference["ccc_lt_4A"]
    assert iface.confident_contacts(inclusive=True) == reference["ccc_le_4A"]


class _FakeResidue:
    def __init__(self, chain_id: str, res_id: Any):
        self.id = res_id
        self._parent = type("_Chain", (), {"id": chain_id})()

    def get_parent(self):
        return self._parent


def test_confident_contacts_accepts_string_enums_and_generators_and_rejects_invalid():
    a1, a2 = _FakeResidue("A", (" ", 1, " ")), _FakeResidue("A", (" ", 2, " "))
    b1, b2 = _FakeResidue("B", (" ", 1, " ")), _FakeResidue("B", (" ", 2, " "))

    # Asymmetric PAE: A1->B1 = 2.0, B1->A1 = 8.0 (mean = 5.0 >= 4.0);
    #                 A2->B2 = 9.0, B2->A2 = 1.0 (mean = 5.0 >= 4.0).
    # Before string-enum coercion, passing direction="ab" silently fell through
    # to MEAN (returning 0 instead of 1).
    pae = np.array(
        [
            [0.0, 0.0, 2.0, 20.0],
            [0.0, 0.0, 20.0, 9.0],
            [8.0, 20.0, 0.0, 0.0],
            [20.0, 1.0, 0.0, 0.0],
        ]
    )
    rim = {("A", a1.id): 0, ("A", a2.id): 1, ("B", b1.id): 2, ("B", b2.id): 3}
    raw_pairs = [(a1, b1), (a2, b2)]

    # Generator input + string direction variants
    assert confident_contact_count((p for p in raw_pairs), pae, rim, direction="ab") == 1
    assert confident_contact_count(raw_pairs, pae, rim, direction="ba") == 1
    assert confident_contact_count(raw_pairs, pae, rim, direction="min") == 2
    assert confident_contact_count(raw_pairs, pae, rim, direction="mean") == 0
    assert confident_contact_count(raw_pairs, pae, rim, direction="max") == 0

    iface = object.__new__(Interface)
    iface.chain1, iface.chain2 = [a1, a2], [b1, b2]
    iface._pae = pae
    iface._cid1_id = "A"
    iface._rim = rim
    iface._pairs = set(raw_pairs)
    iface._interactome3d_pairs = {(a1, b1)}

    assert iface.confident_contacts(geometry="representative_atom", direction="min") == 2
    assert iface.confident_contacts(geometry="interactome3d", direction="min") == 1
    assert iface.confident_contacts(geometry=ContactGeometry.REPRESENTATIVE_ATOM, direction=PaeDirection.AB) == 1

    with pytest.raises(ValueError):
        confident_contact_count(raw_pairs, pae, rim, direction="invalid")
    with pytest.raises(ValueError):
        confident_contact_count([], pae, rim, direction="invalid")
    with pytest.raises(ValueError):
        confident_contact_count(raw_pairs, pae, rim, pae_cutoff=float("nan"))
    with pytest.raises(ValueError):
        iface.confident_contacts(geometry="invalid")
    with pytest.raises(ValueError):
        iface.confident_contacts(direction="invalid")
