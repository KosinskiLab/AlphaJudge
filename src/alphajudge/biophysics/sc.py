"""SCASA/CCP4-SC shape-complementarity scoring and 20 A interface-shell cropping."""

from __future__ import annotations

import logging

from collections.abc import Iterable, Sequence
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from scipy.spatial import cKDTree

from .connolly import BURIED_FLAG, PROBE_RADIUS, get_radius, mds as _connolly_mds

logger = logging.getLogger(__name__)

DEFAULT_SC_CROP_CUTOFF = 20.0
DEFAULT_CCP4_MAX_ATOMS = 13500
_MSE_TO_STD = {"MSE": "MET", "SEC": "CYS", "PYL": "LYS"}


def _atom_is_hydrogen(atom) -> bool:
    elem = (getattr(atom, "element", "") or "").strip().upper()
    if elem == "H":
        return True
    name = atom.id.strip().upper()
    return name.startswith("H") and elem not in {"HG", "HF", "HO", "HE"}


def _collect_residue_coords(residues: Sequence, *, heavy_only: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(coords, owner_residue_index)`` across ``residues``."""
    coords_list: list[np.ndarray] = []
    owners_list: list[int] = []
    for r_idx, residue in enumerate(residues):
        for atom in residue:
            if heavy_only and _atom_is_hydrogen(atom):
                continue
            coords_list.append(atom.coord)
            owners_list.append(r_idx)
    if not coords_list:
        return np.empty((0, 3), dtype=float), np.empty(0, dtype=np.int32)
    return np.asarray(coords_list, dtype=float), np.asarray(owners_list, dtype=np.int32)


def crop_residues_to_interface_shell(
    residues1,
    residues2,
    cutoff: float = DEFAULT_SC_CROP_CUTOFF,
    *,
    heavy_only: bool = False,
) -> tuple[list, list]:
    """
    Crop two chains to residues having at least one atom within ``cutoff`` Angstrom
    of the partner chain, preserving original residue ordering.

    A 20 A interface shell preserves the full local Connolly probe and Shrake-Rupley
    surface neighborhood while preventing >15,000-atom Fortran CCP4 ``sc`` buffer
    overflows and eliminating far-domain overhead on large multi-domain complexes.
    """
    res1 = list(residues1)
    res2 = list(residues2)
    if not res1 or not res2 or cutoff <= 0.0 or not np.isfinite(cutoff):
        return res1, res2

    c1, own1 = _collect_residue_coords(res1, heavy_only=heavy_only)
    c2, own2 = _collect_residue_coords(res2, heavy_only=heavy_only)
    if c1.size == 0 or c2.size == 0:
        return [], []

    hit1 = cKDTree(c2).query_ball_point(c1, float(cutoff), return_length=True) > 0
    if not np.any(hit1):
        return [], []
    hit2 = cKDTree(c1).query_ball_point(c2, float(cutoff), return_length=True) > 0
    if not np.any(hit2):
        return [], []

    keep1 = set(np.unique(own1[hit1]).tolist())
    keep2 = set(np.unique(own2[hit2]).tolist())
    return (
        [r for idx, r in enumerate(res1) if idx in keep1],
        [r for idx, r in enumerate(res2) if idx in keep2],
    )


def write_interface_cropped_pdb(
    residues1,
    residues2,
    out_pdb: str | Path,
    *,
    cutoff: float = DEFAULT_SC_CROP_CUTOFF,
    max_atoms: int = DEFAULT_CCP4_MAX_ATOMS,
) -> tuple[int, int, int, float]:
    """
    Write a standardized 2-chain (``A``, ``B``) heavy-atom PDB cropped around the
    interface to stay below ``max_atoms`` (CCP4 Fortran ``sc`` hard-codes
    ``MAXATOM = 15000``).

    Steps down across ``(cutoff, 16.0, 13.0, 10.5)`` A when an interface exceeds
    ``max_atoms``. If even the smallest shell exceeds ``max_atoms``, writes that
    shell and returns the actual ``n_atoms`` so callers can enforce the limit
    before invoking CCP4 ``sc``. Returns ``(n_res_A, n_res_B, n_atoms, used_cutoff)``.
    """
    res1 = list(residues1)
    res2 = list(residues2)
    out_path = Path(out_pdb)
    radii_grid = [float(cutoff)] + [r for r in (20.0, 16.0, 13.0, 10.5) if r < float(cutoff) - 1e-6]

    chosen_r1: list = []
    chosen_r2: list = []
    used_radius = float(cutoff)

    for idx_r, radius in enumerate(radii_grid):
        sub1, sub2 = crop_residues_to_interface_shell(res1, res2, cutoff=radius, heavy_only=True)
        if not sub1 or not sub2:
            continue
        n_heavy = sum(
            1
            for r in (sub1 + sub2)
            for a in r
            if not _atom_is_hydrogen(a) and getattr(a, "altloc", " ") in (" ", "", "A")
        )
        chosen_r1, chosen_r2, used_radius = sub1, sub2, radius
        if n_heavy <= max_atoms or idx_r == len(radii_grid) - 1:
            break

    if not chosen_r1 or not chosen_r2:
        out_path.write_text("END\n")
        return 0, 0, 0, used_radius

    lines: list[str] = []
    serial = 0
    for cid, chain_residues in (("A", chosen_r1), ("B", chosen_r2)):
        for r_seq, residue in enumerate(chain_residues, 1):
            raw_rn = residue.get_resname().strip().upper()
            resname = _MSE_TO_STD.get(raw_rn, raw_rn)[:3]
            rseq_mod = r_seq if r_seq <= 9999 else (r_seq % 10000)
            for atom in residue:
                alt = getattr(atom, "altloc", " ")
                if alt not in (" ", "", "A") or _atom_is_hydrogen(atom):
                    continue
                aname = atom.id.strip().upper()[:4]
                if not aname:
                    continue
                serial += 1
                serial_mod = serial if serial <= 99999 else (serial % 100000)
                atom_field = f" {aname:<3s}" if len(aname) < 4 else f"{aname:<4s}"
                elem = (getattr(atom, "element", "") or "").strip().upper()
                if not elem or elem == "X":
                    elem = aname[0]
                xyz = atom.coord
                occ = float(atom.get_occupancy() if atom.get_occupancy() is not None else 1.0)
                bfac = float(atom.get_bfactor() if atom.get_bfactor() is not None else 0.0)
                lines.append(
                    f"ATOM  {serial_mod:5d} {atom_field} {resname:>3s} {cid}{rseq_mod:4d}    "
                    f"{float(xyz[0]):8.3f}{float(xyz[1]):8.3f}{float(xyz[2]):8.3f}"
                    f"{occ:6.2f}{bfac:6.2f}          {elem[:2]:>2s}\n"
                )
        lines.append("TER\n")
    lines.append("END\n")
    out_path.write_text("".join(lines))
    return len(chosen_r1), len(chosen_r2), serial, used_radius


_CCP4_SC_RE = re.compile(r"Shape complementarity statistic Sc =\s*([-+0-9.eE]+)")


def ccp4_shape_complementarity(
    residues1,
    residues2,
    *,
    sc_bin: str | Path = "sc",
    cutoff: float = DEFAULT_SC_CROP_CUTOFF,
    max_atoms: int = DEFAULT_CCP4_MAX_ATOMS,
    timeout: float = 300.0,
) -> float:
    """
    Run external CCP4 ``sc`` with automatic 20 A interface-neighborhood cropping
    to prevent the 15,000-atom Fortran ``MAXATOM`` crash.
    """
    with tempfile.TemporaryDirectory(prefix="alphajudge_ccp4_sc_") as td_str:
        td = Path(td_str)
        cropped_pdb = td / "cropped_20A.pdb"
        n_a, n_b, n_atoms, _ = write_interface_cropped_pdb(
            residues1, residues2, cropped_pdb, cutoff=cutoff, max_atoms=max_atoms
        )
        if n_a == 0 or n_b == 0 or n_atoms == 0:
            return 0.0
        if n_atoms > max_atoms:
            logger.warning(
                "CCP4 sc skipped: smallest cropped interface shell has %d heavy atoms "
                "(exceeds max_atoms=%d); returning NaN.",
                n_atoms,
                max_atoms,
            )
            return float("nan")
        ccp4_scr = td / "ccp4_scr"
        ccp4_scr.mkdir(exist_ok=True)
        env = os.environ.copy()
        env["CCP4_SCR"] = str(ccp4_scr)
        sc_stdin = "MOLECULE 1\nCHAIN B\nMOLECULE 2\nCHAIN A\nEND\n"
        proc = subprocess.run(
            [str(sc_bin), "XYZIN", str(cropped_pdb)],
            input=sc_stdin,
            cwd=td,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        match = _CCP4_SC_RE.search(combined)
        if not match:
            raise RuntimeError(
                f"CCP4 sc failed (exit {proc.returncode}) on cropped interface ({n_atoms} atoms): "
                f"{combined.strip()[-400:]}"
            )
        return float(match.group(1))


def _collect_atoms(residues: Iterable) -> tuple[np.ndarray, np.ndarray]:
    """Coordinates and CCP4 SC radii of every atom in ``residues``."""
    coords, radii = [], []
    for r in residues:
        rn = r.get_resname().strip().upper()
        for a in r:
            coords.append(a.coord)
            radii.append(get_radius(rn, a.id.strip().upper()))
    if not coords:
        return np.empty((0, 3)), np.empty(0)
    return np.asarray(coords, dtype=float), np.asarray(radii, dtype=float)


def _has_neighbour(points: np.ndarray, others: np.ndarray, distance: float) -> np.ndarray:
    return cKDTree(others).query_ball_point(points, distance, return_length=True) > 0


def _nearest(points: np.ndarray, others: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Index of, and distance to, each point's nearest neighbour in ``others``."""
    _, idx = cKDTree(others).query(points)
    return idx, np.linalg.norm(points - others[idx], axis=1)


def shape_complementarity(
    residues1,
    residues2,
    distance: float = 8.0,
    density: float = 15.0,
    weight: float = 0.5,
    trim_cutoff: float = 1.6,
    *,
    crop_cutoff: float = DEFAULT_SC_CROP_CUTOFF,
) -> float:
    """
    CCP4-SC shape complementarity via Connolly molecular surface.

    Ported from SCASA (Lawrence & Colman, 1993; Connolly, 1983).
    Pre-crops large multi-domain chains to a 20 A interface shell before
    atom-radius collection and 8 A Connolly surface generation.
    Returns SC in [-1, 1]; 0 on failure.
    """
    res1 = list(residues1)
    res2 = list(residues2)
    if not res1 or not res2:
        return 0.0

    eff_crop = max(float(crop_cutoff), float(distance) + 6.0) if crop_cutoff > 0 else 0.0
    if eff_crop > 0.0 and (len(res1) + len(res2) > 64):
        res1, res2 = crop_residues_to_interface_shell(res1, res2, cutoff=eff_crop)
        if not res1 or not res2:
            return 0.0

    coords1, radii1 = _collect_atoms(res1)
    coords2, radii2 = _collect_atoms(res2)
    if coords1.size == 0 or coords2.size == 0:
        return 0.0

    # SCASA filters side 1 against side 2, then side 2 against the filtered
    # side 1. This slightly asymmetric ordering matches its CLI/reference path.
    mask1 = _has_neighbour(coords1, coords2, distance)
    c1 = coords1[mask1]
    if c1.size == 0:
        return 0.0
    mask2 = _has_neighbour(coords2, c1, distance)
    c2 = coords2[mask2]
    if c2.size == 0:
        return 0.0

    atoms = np.vstack([c1, c2])
    radii = np.concatenate([radii1[mask1], radii2[mask2]])
    mol = np.array([1] * len(c1) + [2] * len(c2), dtype=int)

    dots, normals, flags, dot_mol = _connolly_mds(
        PROBE_RADIUS, atoms, radii, mol, density=density
    )
    if len(dots) == 0:
        return 0.0

    buried = flags == BURIED_FLAG
    d1 = dots[(dot_mol == 1) & buried]
    nA = normals[(dot_mol == 1) & buried]
    d2 = dots[(dot_mol == 2) & buried]
    nB = normals[(dot_mol == 2) & buried]
    if len(d1) == 0 or len(d2) == 0:
        return 0.0

    # This is the SCASA/CCP4-compatible edge trim used by the frozen
    # references. Applying Connolly's same-surface trim directly removes too
    # many buried dots on AlphaFold interfaces.
    _, dist1 = _nearest(d1, d2)
    _, dist2 = _nearest(d2, d1)
    m1 = dist1 <= trim_cutoff
    m2 = dist2 <= trim_cutoff
    d1, nA = d1[m1], nA[m1]
    d2, nB = d2[m2], nB[m2]
    if len(d1) == 0 or len(d2) == 0:
        return 0.0

    i2, dist1 = _nearest(d1, d2)
    i1, dist2 = _nearest(d2, d1)
    dot1 = -(np.einsum("ij,ij->i", nA, nB[i2]))
    dot2 = -(np.einsum("ij,ij->i", nB, nA[i1]))

    if weight > 0:
        s1 = dot1 * np.exp(-(dist1**2) * weight)
        s2 = dot2 * np.exp(-(dist2**2) * weight)
    else:
        s1, s2 = dot1, dot2

    return float((np.median(s1) + np.median(s2)) / 2)


__all__ = [
    "DEFAULT_CCP4_MAX_ATOMS",
    "DEFAULT_SC_CROP_CUTOFF",
    "ccp4_shape_complementarity",
    "crop_residues_to_interface_shell",
    "shape_complementarity",
    "write_interface_cropped_pdb",
]
