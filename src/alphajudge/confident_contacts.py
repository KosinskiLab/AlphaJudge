"""Confident contact count (CCC).

CCC counts inter-chain residue pairs that are simultaneously (i) in physical
contact and (ii) confidently placed relative to one another, the latter judged
by the predicted aligned error.  It was introduced by Lambourne et al. as a
screening statistic for AlphaFold interaction predictions and reported there to
separate real interactions from random pairs better than the confidence scores
in common use at low false-positive rates.

Two conventions have to be fixed to make the count reproducible, and both are
exposed here rather than hard-coded.

**Contact geometry.**  ``INTERACTOME3D`` is the default and follows Mosca et
al.'s Interactome3D definition, which Lambourne et al. adopt.  That definition
lists four rules -- disulfides (Cys S--S <= 2.56 A), hydrogen bonds (N--O <=
3.5 A), salt bridges (N--O <= 5.5 A) and van der Waals contacts (C--C <= 5.0 A)
-- but the hydrogen-bond rule is strictly subsumed by the salt-bridge rule,
being the same atom pair at a shorter distance.  Three tests therefore decide
membership:

* a Cys--Cys sulfur pair within ``2.56`` A,
* a nitrogen--oxygen pair within ``5.5`` A, or
* a carbon--carbon pair within ``5.0`` A

for any heavy-atom pair of the two residues, and each residue pair is counted
once however many atom pairs qualify.  ``REPRESENTATIVE_ATOM`` instead
reuses the contact definition the rest of AlphaJudge uses -- representative
atom, CB else CA, within the complex's ``contact_thresh`` -- so that CCC,
``contact_pairs`` and ``cLIS`` are computed over one identical pair set.  The
two are not interchangeable and the choice is recorded in the score name.

**PAE direction.**  The predicted aligned error is asymmetric.  ``ab`` scores
each pair once, in the order (chain1 residue, chain2 residue), matching the
authors' released ``alphafold_multimer_utils.py`` loader
(``pae.at[res_X - 1, len_A + res_Y - 1]``).  ``ba`` is the reverse, and
``min``/``mean``/``max`` symmetrise.  The non-default directions exist to audit
how much of the count depends on the asymmetry.

.. note::
   The publication's main text and ``notebooks/alphafold_PRS_RRS.ipynb`` write
   ``PAE <= 4`` A, whereas its Methods heading and
   ``notebooks/alphafold_multimer_utils.py`` (``n_contacts_PAE_lt_4A``, used to
   produce ``AlphaFold_confidence_YeRI.tsv``) use strict ``PAE < 4`` A.  Strict
   is the default here; pass ``inclusive=True`` for ``<=``.  The two differ only
   by contacts sitting exactly on the cutoff.

   Validated against CCSB-DFCI's Interactome3D/``rosa`` ``contacts`` tool and
   Lambourne et al.'s released ``alphafold_multimer_utils.py`` and
   ``AlphaFold_confidence_YeRI.tsv`` reference outputs (see
   ``scripts/validate_original_ccc.py``).
"""

from __future__ import annotations

from enum import Enum
import math

import numpy as np
from Bio.PDB import NeighborSearch


#: Published PAE cutoff, in Angstroms.  A pair counts when its PAE is strictly
#: below this value (see the module note on the ``<`` / ``<=`` discrepancy).
DEFAULT_PAE_CUTOFF = 4.0

#: Interactome3D-style atom-pair rules: (element pair, maximum distance).
DISULFIDE_MAX = 2.56
NITROGEN_OXYGEN_MAX = 5.5
CARBON_CARBON_MAX = 5.0

#: Widest of the atom-pair rules; used as a neighbour-search prefilter so that
#: no qualifying pair can be missed before the per-rule test is applied.
_PREFILTER_MAX = max(DISULFIDE_MAX, NITROGEN_OXYGEN_MAX, CARBON_CARBON_MAX)


class ContactGeometry(str, Enum):
    """How an inter-chain residue pair is judged to be in contact."""

    INTERACTOME3D = "interactome3d"
    REPRESENTATIVE_ATOM = "representative_atom"


class PaeDirection(str, Enum):
    """Which entry of the asymmetric PAE matrix gates a contact."""

    AB = "ab"
    BA = "ba"
    MIN = "min"
    MEAN = "mean"
    MAX = "max"


def _element(atom) -> str:
    return str(getattr(atom, "element", "") or "").strip().upper()


def _interactome3d_contact(atom1, atom2) -> bool:
    """Whether one heavy-atom pair satisfies any Interactome3D-style rule."""
    e1, e2 = _element(atom1), _element(atom2)
    if "H" in (e1, e2):
        return False
    distance = float(atom1 - atom2)
    if e1 == e2 == "C":
        return distance <= CARBON_CARBON_MAX
    if {e1, e2} == {"N", "O"}:
        return distance <= NITROGEN_OXYGEN_MAX
    if e1 == e2 == "S":
        return (
            distance <= DISULFIDE_MAX
            and atom1.get_parent().get_resname().strip().upper() == "CYS"
            and atom2.get_parent().get_resname().strip().upper() == "CYS"
        )
    return False


def interactome3d_contact_pairs(chain1, chain2) -> set[tuple[object, object]]:
    """Unique (chain1 residue, chain2 residue) pairs in Interactome3D-style contact.

    Ordering is always (chain1, chain2) so that the caller can apply a
    directional PAE convention without re-deriving which residue came from
    which chain.
    """
    residues1, residues2 = list(chain1), list(chain2)
    if not residues1 or not residues2:
        return set()

    from_chain1 = {id(res) for res in residues1}
    atoms = [
        atom
        for res in residues1 + residues2
        for atom in res.get_atoms()
        if _element(atom) != "H"
    ]
    if not atoms:
        return set()

    pairs: set[tuple[object, object]] = set()
    for atom1, atom2 in NeighborSearch(atoms).search_all(_PREFILTER_MAX, level="A"):
        res1, res2 = atom1.get_parent(), atom2.get_parent()
        in1, in2 = id(res1) in from_chain1, id(res2) in from_chain1
        if in1 == in2:  # same chain, or neither recognised
            continue
        if not in1:  # orient as (chain1, chain2)
            atom1, atom2 = atom2, atom1
            res1, res2 = res2, res1
        if (res1, res2) in pairs:
            continue
        if _interactome3d_contact(atom1, atom2):
            pairs.add((res1, res2))
    return pairs


def _gated_pae(pae, i: int, j: int, direction: PaeDirection | str) -> float:
    resolved = direction if isinstance(direction, PaeDirection) else PaeDirection(direction)
    ab, ba = float(pae[i, j]), float(pae[j, i])
    if resolved is PaeDirection.AB:
        return ab
    if resolved is PaeDirection.BA:
        return ba
    if resolved is PaeDirection.MIN:
        return min(ab, ba)
    if resolved is PaeDirection.MAX:
        return max(ab, ba)
    if resolved is PaeDirection.MEAN:
        return 0.5 * (ab + ba)
    raise ValueError(f"Unsupported PAE direction: {direction!r}")


def confident_contact_count(
    pairs,
    pae,
    res_index_map,
    pae_cutoff: float = DEFAULT_PAE_CUTOFF,
    direction: PaeDirection | str = PaeDirection.AB,
    inclusive: bool = False,
) -> int:
    """Count contacting residue pairs whose PAE is at or below ``pae_cutoff``.

    ``pairs`` must already be oriented (chain1 residue, chain2 residue).  Pairs
    whose residues carry no PAE token -- ligands and other non-polymer entities
    -- are skipped rather than counted as confident.

    The comparison is ``PAE < cutoff``, matching ``alphafold_multimer_utils.py``
    (``n_contacts_PAE_lt_4A``).  ``inclusive=True`` switches to ``PAE <= cutoff``,
    matching ``alphafold_PRS_RRS.ipynb`` and the publication's main text; the two
    differ only by contacts sitting exactly on the cutoff.
    """
    resolved_dir = PaeDirection(direction)
    cutoff = float(pae_cutoff)
    if math.isnan(cutoff):
        raise ValueError("pae_cutoff must not be NaN")
    if pae is None:
        return 0
    pair_list = list(pairs)
    if not pair_list:
        return 0
    pae_arr = np.asarray(pae)
    count = 0
    for res1, res2 in pair_list:
        i = res_index_map.get((res1.get_parent().id, res1.id))
        j = res_index_map.get((res2.get_parent().id, res2.id))
        if i is None or j is None:
            continue
        gated = _gated_pae(pae_arr, i, j, resolved_dir)
        if (gated <= cutoff) if inclusive else (gated < cutoff):
            count += 1
    return count
