"""Pure-NumPy Henikoff-weighted JSD/BLOSUM62 interface conservation and optional Rate4Site ConSurf."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import gzip
import hashlib
import json
import logging
import lzma
import math
import os
from pathlib import Path
import pickle
import re
import shutil
import subprocess
import tempfile

from Bio.PDB import Atom, Chain, Model, Residue, Structure
from Bio.PDB.SASA import ATOMIC_RADII as _BIOPYTHON_ATOMIC_RADII
import numpy as np
from scipy.spatial import cKDTree

logger = logging.getLogger(__name__)

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_ALPHABET)}

AA3_TO_1 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}
MSE_MAP = {"MSE": "MET", "SEC": "CYS", "PYL": "LYS"}

# Exact AlphaFold residue_constants.ID_TO_HHBLITS_AA (0..19=ACDEFGHIKLMNPQRSTVWY, 20=X, 21=-)
_HHBLITS_ID_TO_CHAR = np.array(
    list("ACDEFGHIKLMNPQRSTVWYX-XXXXX"), dtype="U1"
)

# Tien et al. (2013) empirical maximum ASA (A^2) per amino acid
MAX_ASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "E": 223.0, "Q": 225.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}

# Robinson & Robinson / BLOSUM62 background frequencies (order: ACDEFGHIKLMNPQRSTVWY)
BG_FREQ = np.array([
    0.078, 0.024, 0.052, 0.062, 0.039, 0.073, 0.023, 0.053, 0.058, 0.091,
    0.023, 0.043, 0.051, 0.041, 0.052, 0.071, 0.056, 0.064, 0.013, 0.033,
], dtype=np.float64)
BG_FREQ /= BG_FREQ.sum()

# Exact symmetric 20x20 BLOSUM62 (order: ACDEFGHIKLMNPQRSTVWY)
BLOSUM62 = np.array([
    [ 4,  0, -2, -1, -2,  0, -2, -1, -1, -1, -1, -2, -1, -1, -1,  1,  0,  0, -3, -2],
    [ 0,  9, -3, -4, -2, -3, -3, -1, -3, -1, -1, -3, -3, -3, -3, -1, -1, -1, -2, -2],
    [-2, -3,  6,  2, -3, -1, -1, -3, -1, -4, -3,  1, -1,  0, -2,  0, -1, -3, -4, -3],
    [-1, -4,  2,  5, -3, -2,  0, -3,  1, -3, -2,  0, -1,  2,  0,  0, -1, -2, -3, -2],
    [-2, -2, -3, -3,  6, -3, -1,  0, -3,  0,  0, -3, -4, -3, -3, -2, -2, -1,  1,  3],
    [ 0, -3, -1, -2, -3,  6, -2, -4, -2, -4, -3,  0, -2, -2, -2,  0, -2, -3, -2, -3],
    [-2, -3, -1,  0, -1, -2,  8, -3, -1, -3, -2,  1, -2,  0,  0, -1, -2, -3, -2,  2],
    [-1, -1, -3, -3,  0, -4, -3,  4, -3,  2,  1, -3, -3, -3, -3, -2, -1,  3, -3, -1],
    [-1, -3, -1,  1, -3, -2, -1, -3,  5, -2, -1,  0, -1,  1,  2,  0, -1, -2, -3, -2],
    [-1, -1, -4, -3,  0, -4, -3,  2, -2,  4,  2, -3, -3, -2, -2, -2, -1,  1, -2, -1],
    [-1, -1, -3, -2,  0, -3, -2,  1, -1,  2,  5, -2, -2,  0, -1, -1, -1,  1, -1, -1],
    [-2, -3,  1,  0, -3,  0,  1, -3,  0, -3, -2,  6, -2,  0,  0,  1,  0, -3, -4, -2],
    [-1, -3, -1, -1, -4, -2, -2, -3, -1, -3, -2, -2,  7, -1, -2, -1, -1, -2, -4, -3],
    [-1, -3,  0,  2, -3, -2,  0, -3,  1, -2,  0,  0, -1,  5,  1,  0, -1, -2, -2, -1],
    [-1, -3, -2,  0, -3, -2,  0, -3,  2, -2, -1,  0, -2,  1,  5, -1, -1, -3, -3, -2],
    [ 1, -1,  0,  0, -2,  0, -1, -2,  0, -2, -1,  1, -1,  0, -1,  4,  1, -2, -3, -2],
    [ 0, -1, -1, -1, -2, -2, -2, -1, -1, -1, -1,  0, -1, -1, -1,  1,  5,  0, -2, -2],
    [ 0, -1, -3, -2, -1, -3, -3,  3, -2,  1,  1, -3, -2, -2, -3, -2,  0,  4, -3, -1],
    [-3, -2, -4, -3,  1, -2, -2, -3, -3, -2, -1, -4, -4, -2, -3, -3, -2, -3, 11,  2],
    [-2, -2, -3, -2,  3, -3,  2, -1, -2, -1, -1, -2, -3, -1, -2, -2, -2, -1,  2,  7],
], dtype=np.float64)
BLOSUM62_DIAG = np.diag(BLOSUM62)

_STRIP_INSERT_RE = re.compile(r"[a-z.*]")
_R4S_LINE_RE = re.compile(
    r"^\s*(\d+)\s+([A-Za-z])\s+([-+0-9.eE]+)"
    r"(?:\s+\[\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\]\s+([-+0-9.eE]+))?"
)

_MONOMER_TRACK_CACHE: dict[tuple[str, bool, tuple[str, str]], dict] = {}
_MONOMER_TRACK_CACHE_MAX = 128


@dataclass(frozen=True)
class InterfaceConservationResult:
    henikoff_jsd_score: float
    consurf_evo_score: float
    neff_min: float
    rate4site_failed: bool = False


def _open_text_maybe_compressed(path: Path):
    name = path.name.lower()
    if name.endswith(".gz"):
        return gzip.open(path, "rt", errors="replace")
    if name.endswith(".xz"):
        return lzma.open(path, "rt", errors="replace")
    return path.open("rt", errors="replace")


def _open_binary_maybe_compressed(path: Path):
    name = path.name.lower()
    if name.endswith(".gz"):
        return gzip.open(path, "rb")
    if name.endswith(".xz"):
        return lzma.open(path, "rb")
    return path.open("rb")


def parse_a3m_clean(text: str, expected_len: int | None = None) -> list[tuple[str, str]]:
    """
    Parse A3M/FASTA text into ``(header, gap-aligned uppercase sequence)``.

    If the query (first) sequence contains ``-`` gap columns, projects every aligned
    row onto the non-gap query columns so residue indices always match the ungapped
    query sequence 1-for-1.
    """
    raw_out: list[tuple[str, str]] = []
    header: str | None = None
    parts: list[str] = []
    raw_target_len: int | None = None

    def _commit(h: str, p: list[str]) -> None:
        nonlocal raw_target_len
        seq = _STRIP_INSERT_RE.sub("", "".join(p)).upper()
        if not seq:
            return
        if raw_target_len is None:
            raw_target_len = len(seq)
        if len(seq) == raw_target_len:
            raw_out.append((h, seq))

    for raw_line in text.splitlines():
        if not raw_line or raw_line.startswith("#") or raw_line.startswith("\x00"):
            raw_line = raw_line.lstrip("\x00")
            if not raw_line or raw_line.startswith("#"):
                continue
        if raw_line.startswith(">"):
            if header is not None:
                _commit(header, parts)
            header = raw_line[1:].strip() or f"seq_{len(raw_out)}"
            parts = []
        else:
            s = raw_line.strip()
            if s:
                parts.append(s)
    if header is not None:
        _commit(header, parts)

    if not raw_out:
        return []
    q0 = raw_out[0][1]
    if "-" in q0:
        keep_idx = [i for i, ch in enumerate(q0) if ch != "-"]
        if not keep_idx:
            return []
        if expected_len is not None and len(keep_idx) != expected_len:
            return []
        return [(h, "".join(seq[i] for i in keep_idx)) for h, seq in raw_out]
    if expected_len is not None and len(q0) != expected_len:
        return []
    return raw_out


def align_struct_seq_to_monomer(seq_struct: str, seq_mono: str) -> np.ndarray | None:
    """Return index map ``(len(seq_struct),)`` into ``0..len(seq_mono)-1`` if exact or U->C/U-omission match."""
    if not seq_struct or not seq_mono:
        return None
    if len(seq_struct) == len(seq_mono):
        if seq_struct == seq_mono:
            return np.arange(len(seq_mono), dtype=np.int32)
        if all((a == b) or (b == "U" and a == "C") for a, b in zip(seq_struct, seq_mono)):
            return np.arange(len(seq_mono), dtype=np.int32)
    non_u_idx = [i for i, ch in enumerate(seq_mono) if ch != "U"]
    if len(non_u_idx) == len(seq_struct):
        if "".join(seq_mono[i] for i in non_u_idx) == seq_struct:
            return np.asarray(non_u_idx, dtype=np.int32)
    return None


def filter_and_subsample_msa_numpy(
    records: Sequence[tuple[str, str]],
    *,
    max_id: int = 90,
    min_cov: int = 70,
    min_qid: int = 30,
    max_keep: int = 2000,
    max_r4s_seqs: int = 250,
    subsample_mode: str = "diverse",
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """
    Pure-NumPy coverage, query-identity, and greedy redundancy filter + Rate4Site subsampler
    (zero ``hhfilter`` binary dependency).
    """
    if len(records) <= 1:
        recs = list(records)
        return recs, recs

    capped = list(records[:25000])
    L = len(capped[0][1])
    if L == 0:
        return [capped[0]], [capped[0]]

    raw = np.frombuffer(
        "".join(s for _, s in capped).encode("ascii", errors="replace"),
        dtype=np.uint8,
    ).reshape(len(capped), L)
    gap_byte = ord("-")
    non_gap = raw != gap_byte
    cov = non_gap.mean(axis=1)
    q_row = raw[0]
    non_gap_counts = np.maximum(1, non_gap.sum(axis=1))
    qid = ((raw == q_row[None, :]) & non_gap).sum(axis=1) / non_gap_counts

    pass_mask = (cov >= (min_cov / 100.0)) & (qid >= (min_qid / 100.0))
    pass_mask[0] = True
    cand_indices = np.flatnonzero(pass_mask)
    if cand_indices.size <= 1:
        fallback = [capped[0]] + [
            r for r in capped[1:]
            if (len(r[1]) - r[1].count("-")) / float(L) >= (min_cov / 100.0)
        ][:max_keep - 1]
        if len(fallback) <= 1:
            return [capped[0]], [capped[0]]
        cand_arr = np.frombuffer(
            "".join(s for _, s in fallback).encode("ascii", errors="replace"),
            dtype=np.uint8,
        ).reshape(len(fallback), L)
        cand_records = fallback
    else:
        # Cap candidate pool before greedy pairwise dedup so runtime is <15 ms
        if cand_indices.size > 6000:
            stride_idx = np.unique(np.r_[0, np.linspace(1, cand_indices.size - 1, 5999, dtype=int)])
            cand_indices = cand_indices[stride_idx]
        cand_arr = raw[cand_indices]
        cand_records = [capped[int(i)] for i in cand_indices]

    # Vectorized greedy sequence-identity deduplication (eliminates >= max_id% near-duplicates)
    max_id_frac = max_id / 100.0
    alive = np.ones(len(cand_records), dtype=bool)
    kept_local: list[int] = []
    cand_ng = cand_arr != gap_byte
    cand_len = np.maximum(1, cand_ng.sum(axis=1))

    for pos in range(len(cand_records)):
        if not alive[pos]:
            continue
        kept_local.append(pos)
        if len(kept_local) >= max_keep:
            break
        rem = np.flatnonzero(alive[pos + 1 :]) + (pos + 1)
        if rem.size == 0:
            break
        row_seq = cand_arr[pos]
        row_ng = cand_ng[pos]
        matches = ((cand_arr[rem] == row_seq[None, :]) & (cand_ng[rem] & row_ng[None, :])).sum(axis=1)
        denom = np.minimum(cand_len[pos], cand_len[rem])
        too_close = (matches / np.maximum(1, denom)) > max_id_frac
        if np.any(too_close):
            alive[rem[too_close]] = False

    filtered = [cand_records[i] for i in kept_local]
    if len(filtered) <= max_r4s_seqs:
        return filtered, filtered

    if subsample_mode == "uniform":
        idx = np.linspace(1, len(filtered) - 1, max_r4s_seqs - 1, dtype=int)
        chosen = [0] + sorted(set(int(x) for x in idx))
        return filtered, [filtered[i] for i in chosen]

    pool = filtered[: min(1500, len(filtered))]
    pool_arr = np.frombuffer(
        "".join(s for _, s in pool).encode("ascii", errors="replace"),
        dtype=np.uint8,
    ).reshape(len(pool), L)
    chosen = [0]
    total_dist = np.zeros(len(pool), dtype=np.float32)
    used = np.zeros(len(pool), dtype=bool)
    used[0] = True
    for _ in range(max_r4s_seqs - 1):
        last = pool_arr[chosen[-1]]
        total_dist += (pool_arr != last).mean(axis=1)
        scores = np.where(used, -1.0, total_dist)
        nxt = int(np.argmax(scores))
        if scores[nxt] < 0:
            break
        used[nxt] = True
        chosen.append(nxt)
    chosen.sort()
    return filtered, [pool[i] for i in chosen]


def compute_fast_msa_tracks(records: Sequence[tuple[str, str]]) -> dict[str, np.ndarray]:
    """Vectorized Henikoff-weighted JSD (Capra & Singh 2007), BLOSUM62 self-conservation, and N_eff(i)."""
    L = len(records[0][1])
    N = len(records)
    if N <= 1 or L == 0:
        return {
            "jsd": np.zeros(L, dtype=np.float32),
            "blosum": np.zeros(L, dtype=np.float32),
            "neff_pos": np.ones(L, dtype=np.float32),
            "gap_frac": np.zeros(L, dtype=np.float32),
        }

    lut = np.full(128, 20, dtype=np.int8)
    for aa, idx in AA_TO_IDX.items():
        lut[ord(aa)] = idx
    raw = np.frombuffer(
        "".join(s for _, s in records).encode("ascii", errors="replace"),
        dtype=np.uint8,
    ).reshape(N, L)
    mat = lut[np.minimum(raw, 127)]  # (N, L) in 0..20

    valid = mat < 20
    gap_frac = 1.0 - valid.mean(axis=0)
    non_gap_counts = valid.sum(axis=0).astype(np.float64)

    # Henikoff & Henikoff (1994) position-based sequence weights over 21 states incl. gap
    counts21 = np.zeros((21, L), dtype=np.float64)
    for c in range(21):
        counts21[c] = (mat == c).sum(axis=0)
    k_types = (counts21 > 0).sum(axis=0)
    denom = np.take_along_axis(counts21, mat.astype(np.intp), axis=0) * k_types[None, :]
    seq_w = (1.0 / np.maximum(denom, 1.0)).sum(axis=1)
    seq_w /= seq_w.sum()
    neff_global = 1.0 / float(np.sum(seq_w ** 2))
    neff_pos = (neff_global * (non_gap_counts / float(N))).astype(np.float32)

    aa_freq = np.zeros((L, 20), dtype=np.float64)
    for c in range(20):
        aa_freq[:, c] = ((mat == c) * seq_w[:, None]).sum(axis=0)
    col_mass = aa_freq.sum(axis=1, keepdims=True)
    pc = 1e-3 * BG_FREQ[None, :]
    p = (aa_freq + pc) / (col_mass + 1e-3)

    q = BG_FREQ[None, :]
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.log2(np.maximum(p, 1e-12) / m), axis=1)
    kl_qm = np.sum(q * np.log2(np.maximum(q, 1e-12) / m), axis=1)
    jsd_raw = 0.5 * (kl_pm + kl_qm)
    non_gap_weight = np.clip(col_mass[:, 0], 0.0, 1.0)
    jsd = (jsd_raw * non_gap_weight).astype(np.float32)

    num_b = np.einsum("li,ij,lj->l", p, BLOSUM62, p)
    den_b = np.maximum(p @ BLOSUM62_DIAG, 1.0)
    blosum = ((num_b / den_b) * non_gap_weight).astype(np.float32)

    return {
        "jsd": jsd,
        "blosum": blosum,
        "neff_pos": neff_pos,
        "gap_frac": gap_frac.astype(np.float32),
    }


def resolve_rate4site_binaries(
    rate4site_bin: str | Path | None = None,
    *,
    mode: str = "auto",
) -> tuple[Path, Path | None] | None:
    """Resolve optional ``rate4site`` (+ sibling ``rate4site_doublerep``) binary."""
    norm_mode = (mode or "auto").strip().lower()
    if norm_mode == "off":
        return None
    if norm_mode not in {"auto", "on"}:
        raise ValueError(f"rate4site mode must be 'auto', 'on', or 'off', got {mode!r}")

    cand_str = (
        str(rate4site_bin).strip()
        if rate4site_bin
        else os.environ.get("ALPHAJUDGE_RATE4SITE_BIN", "").strip()
    )
    resolved: Path | None = None
    if cand_str:
        p = Path(cand_str)
        if p.is_file() and os.access(p, os.X_OK):
            resolved = p.resolve()
        else:
            which_p = shutil.which(cand_str)
            if which_p:
                resolved = Path(which_p).resolve()
    else:
        which_p = shutil.which("rate4site")
        if which_p:
            resolved = Path(which_p).resolve()

    if resolved is None:
        if norm_mode == "on" or rate4site_bin:
            raise FileNotFoundError(
                f"Rate4Site binary not found ({cand_str or 'rate4site'}). "
                "Install rate4site on PATH, pass --rate4site-bin, or use --rate4site-mode off."
            )
        return None

    sibling = resolved.with_name(resolved.name + "_doublerep")
    dbl = sibling if (sibling.is_file() and os.access(sibling, os.X_OK)) else None
    return resolved, dbl


def _parse_r4s_file(path: Path, expected_len: int) -> tuple[np.ndarray, np.ndarray]:
    scores = np.full(expected_len, np.nan, dtype=np.float32)
    stds = np.full(expected_len, np.nan, dtype=np.float32)
    if not path.is_file():
        return scores, stds
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = _R4S_LINE_RE.match(line)
        if not m:
            continue
        pos = int(m.group(1)) - 1
        if 0 <= pos < expected_len:
            scores[pos] = float(m.group(3))
            stds[pos] = float(m.group(6)) if m.group(6) is not None else 0.0
    return scores, stds


def _run_rate4site_on_alignment(
    records: Sequence[tuple[str, str]],
    r4s_bin: Path,
    r4s_dbl_bin: Path | None = None,
    *,
    timeout_s: int = 240,
) -> dict[str, object]:
    L = len(records[0][1])
    if len(records) < 4 or L == 0:
        return {
            "has_r4s": 0,
            "failed": 0,
            "r4s_norm": np.zeros(L, dtype=np.float32),
            "r4s_std": np.full(L, 5.0, dtype=np.float32),
            "r4s_orig": np.ones(L, dtype=np.float32),
        }

    exes = [r4s_bin] + ([r4s_dbl_bin] if r4s_dbl_bin is not None else [])
    clean_re = re.compile(r"[^ACDEFGHIKLMNPQRSTVWY\-]")
    with tempfile.TemporaryDirectory(prefix="aj_r4s_") as td_str:
        td = Path(td_str)
        fas = td / "aln.fas"
        fas.write_text(
            "".join(f">s{idx}\n{clean_re.sub('X', seq)}\n" for idx, (_, seq) in enumerate(records))
        )
        for attempt_idx, exe in enumerate(exes):
            out_norm = td / f"norm_{attempt_idx}.res"
            out_orig = td / f"orig_{attempt_idx}.res"
            cmd = [
                str(exe), "-s", "aln.fas",
                "-o", out_norm.name, "-y", out_orig.name,
                "-ib", "-Mj", "-zj",
            ]
            try:
                proc = subprocess.run(
                    cmd, cwd=td, capture_output=True, text=True, timeout=timeout_s, check=False
                )
            except subprocess.TimeoutExpired:
                continue
            if proc.returncode == 0 and out_norm.is_file():
                norm_s, norm_std = _parse_r4s_file(out_norm, L)
                orig_s, _ = _parse_r4s_file(out_orig, L)
                if np.all(np.isfinite(norm_s)):
                    if not np.all(np.isfinite(orig_s)):
                        orig_s = np.nan_to_num(orig_s, nan=1.0)
                    return {
                        "has_r4s": 1,
                        "failed": 0,
                        "r4s_norm": norm_s,
                        "r4s_std": np.nan_to_num(norm_std, nan=1.0),
                        "r4s_orig": orig_s,
                    }

    return {
        "has_r4s": 0,
        "failed": 1,
        "r4s_norm": np.zeros(L, dtype=np.float32),
        "r4s_std": np.full(L, 5.0, dtype=np.float32),
        "r4s_orig": np.ones(L, dtype=np.float32),
    }


def _compute_monomer_profile(
    unpaired_records: Sequence[tuple[str, str]],
    r4s_bins: tuple[Path, Path | None] | None,
) -> dict:
    """Compute (and cache in memory) M2 and M3 pure-NumPy JSD/BLOSUM + optional Rate4Site tracks."""
    q_seq = unpaired_records[0][1]
    capped_records = unpaired_records[:25000]
    digest = hashlib.sha256()
    digest.update(f"n={len(capped_records)}\n".encode("ascii"))
    for _, s in capped_records:
        digest.update(s.encode("ascii", errors="replace"))
        digest.update(b"\n")
    use_r4s = r4s_bins is not None
    r4s_key = (str(r4s_bins[0]), str(r4s_bins[1] or "")) if r4s_bins is not None else ("", "")
    cache_key = (digest.hexdigest(), use_r4s, r4s_key)
    cached = _MONOMER_TRACK_CACHE.get(cache_key)
    if cached is not None:
        return cached

    L = len(q_seq)
    r4s_cap_m2 = 150 if L <= 500 else 100
    r4s_cap_m3 = 120 if L <= 500 else 90
    m2_2k, m2_r4s = filter_and_subsample_msa_numpy(
        unpaired_records, max_id=90, min_cov=70, min_qid=30, max_keep=2000, max_r4s_seqs=r4s_cap_m2, subsample_mode="diverse"
    )
    m3_2k, m3_r4s = filter_and_subsample_msa_numpy(
        unpaired_records, max_id=95, min_cov=35, min_qid=20, max_keep=2000, max_r4s_seqs=r4s_cap_m3, subsample_mode="uniform"
    )
    m2_fast = compute_fast_msa_tracks(m2_2k)
    m3_fast = compute_fast_msa_tracks(m3_2k)

    if r4s_bins is not None:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_m2 = pool.submit(_run_rate4site_on_alignment, m2_r4s, r4s_bins[0], r4s_bins[1])
            fut_m3 = pool.submit(_run_rate4site_on_alignment, m3_r4s, r4s_bins[0], r4s_bins[1])
            m2_rate = fut_m2.result()
            m3_rate = fut_m3.result()
    else:
        L = len(q_seq)
        empty_r = {
            "has_r4s": 0,
            "r4s_norm": np.zeros(L, dtype=np.float32),
            "r4s_std": np.full(L, 5.0, dtype=np.float32),
            "r4s_orig": np.ones(L, dtype=np.float32),
        }
        m2_rate = empty_r
        m3_rate = empty_r

    r4s_failed = bool(m2_rate.get("failed", 0)) or bool(m3_rate.get("failed", 0))
    profile = {
        "m2_jsd": m2_fast["jsd"],
        "m2_blosum": m2_fast["blosum"],
        "m2_neff_pos": m2_fast["neff_pos"],
        "m2_has_r4s": int(m2_rate["has_r4s"]),
        "m2_r4s_norm": m2_rate["r4s_norm"],
        "m2_r4s_orig": m2_rate["r4s_orig"],
        "m3_jsd": m3_fast["jsd"],
        "m3_neff_pos": m3_fast["neff_pos"],
        "m3_has_r4s": int(m3_rate["has_r4s"]),
        "m3_r4s_norm": m3_rate["r4s_norm"],
        "r4s_failed": int(r4s_failed),
    }
    if not r4s_failed:
        while len(_MONOMER_TRACK_CACHE) >= _MONOMER_TRACK_CACHE_MAX:
            del _MONOMER_TRACK_CACHE[next(iter(_MONOMER_TRACK_CACHE))]
        _MONOMER_TRACK_CACHE[cache_key] = profile
    return profile


def _chain_protein_residues_and_seq(chain_residues: Sequence) -> tuple[list, str]:
    kept = []
    chars = []
    for res in chain_residues:
        hetflag = res.id[0].strip()
        rname = res.get_resname().strip().upper()
        if rname in MSE_MAP:
            rname = MSE_MAP[rname]
        elif hetflag != "" or rname not in AA3_TO_1:
            continue
        has_heavy = any(
            getattr(a, "altloc", " ") in (" ", "", "A")
            and (getattr(a, "element", "") or "").strip().upper() != "H"
            and not a.id.strip().upper().startswith("H")
            for a in res
        )
        if has_heavy:
            kept.append(res)
            chars.append(AA3_TO_1[rname])
    return kept, "".join(chars)


_SAFE_PICKLE_GLOBALS: frozenset[tuple[str, str]] = frozenset({
    ("builtins", "dict"),
    ("builtins", "list"),
    ("builtins", "tuple"),
    ("builtins", "set"),
    ("builtins", "frozenset"),
    ("builtins", "bytes"),
    ("builtins", "bytearray"),
    ("builtins", "str"),
    ("builtins", "int"),
    ("builtins", "float"),
    ("builtins", "bool"),
    ("builtins", "complex"),
    ("builtins", "slice"),
    ("_codecs", "encode"),
    ("codecs", "encode"),
    ("collections", "OrderedDict"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy._core.numeric", "_frombuffer"),
})
_STUB_MODULE_PREFIXES: tuple[str, ...] = ("alphapulldown.", "alphafold.data.")
_STUB_EXACT_GLOBALS: frozenset[tuple[str, str]] = frozenset({
    ("pathlib", "PosixPath"),
    ("pathlib", "WindowsPath"),
    ("pathlib", "Path"),
})


class _FeatureObjectStub:
    """Passive stub allowing AlphaPulldown/AlphaFold objects to unpickle safely without code execution."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def __setstate__(self, state) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)


class _SafeFeatureUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if (module, name) in _SAFE_PICKLE_GLOBALS:
            return super().find_class(module, name)
        if (
            (module, name) in _STUB_EXACT_GLOBALS
            or module == "alphapulldown"
            or module.startswith(_STUB_MODULE_PREFIXES)
            or name.endswith("MonomericObject")
        ):
            return _FeatureObjectStub
        raise pickle.UnpicklingError(f"Disallowed pickle global: {module}.{name}")


def safe_pickle_load(handle):
    """Deserialize an AlphaFold/AlphaPulldown pickle using the restricted data-only unpickler."""
    return _SafeFeatureUnpickler(handle).load()


def _decode_feature_pkl_msa(pkl_path: Path) -> tuple[str, list[tuple[str, str]]] | None:
    try:
        with _open_binary_maybe_compressed(pkl_path) as fh:
            obj = safe_pickle_load(fh)
    except Exception:
        return None
    if isinstance(obj, _FeatureObjectStub):
        obj_d = getattr(obj, "__dict__", {})
        if isinstance(obj_d.get("feature_dict"), dict):
            feat = obj_d["feature_dict"]
        elif isinstance(obj_d.get("features"), dict):
            feat = obj_d["features"]
        else:
            feat = obj_d
    elif isinstance(obj, dict):
        if isinstance(obj.get("feature_dict"), dict):
            feat = obj["feature_dict"]
        elif isinstance(obj.get("features"), dict):
            feat = obj["features"]
        else:
            feat = obj
    else:
        return None
    msa = feat.get("msa")
    if msa is None:
        return None
    arr = np.asarray(msa)
    if arr.dtype == object or arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return None
    arr_clip = np.clip(arr.astype(np.int32), 0, len(_HHBLITS_ID_TO_CHAR) - 1)
    char_mat = _HHBLITS_ID_TO_CHAR[arr_clip]
    seqs = ["".join(row.tolist()) for row in char_mat[:25000]]
    q_seq = seqs[0].replace("-", "")
    if len(q_seq) != arr.shape[1]:
        return None
    raw_seq = feat.get("sequence")
    if isinstance(raw_seq, (list, tuple, np.ndarray)) and len(raw_seq) > 0:
        s0 = raw_seq[0]
        if isinstance(s0, (bytes, bytearray)):
            s0 = s0.decode("ascii", errors="ignore")
        if isinstance(s0, str) and len(s0) == len(q_seq):
            q_seq = s0
    return q_seq, [(f"s{i}", s) for i, s in enumerate(seqs)]


def _extract_name_tokens(run_name: str) -> list[str]:
    """Extract candidate monomer accession/gene tokens from a pair directory name."""
    norm = re.sub(r"(?i)_and_", "+", run_name.strip())
    parts = [p.strip() for p in re.split(r"[+:,;]+", norm) if p.strip()]
    tokens: list[str] = []
    for part in parts:
        if part not in tokens:
            tokens.append(part)
        # Strip optional residue-range suffixes like P12345_1-200 or P12345_A
        base = re.split(r"[_-](?:\d+[-_]\d+|[A-Za-z])$", part)[0]
        if base and base not in tokens:
            tokens.append(base)
    return tokens


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent)
        return True
    except ValueError:
        return False


def _trusted_sibling_features_dirs(
    resolved_run: Path,
    *,
    auto_features: bool = True,
) -> list[Path]:
    """
    Return trusted AlphaPulldown sibling ``../features`` / ``../../features`` directories.

    Rejects filesystem-root directories, world-writable directories, and (on POSIX)
    directories owned by another user so multi-user shared scratch spaces cannot inject
    unexpected pickles.
    """
    if not auto_features:
        return []
    out: list[Path] = []
    try:
        run_st = resolved_run.stat()
    except OSError:
        run_st = None
    euid = os.geteuid() if hasattr(os, "geteuid") else None

    for auto_feat in (resolved_run.parent.parent / "features", resolved_run.parent / "features"):
        try:
            if not auto_feat.is_dir():
                continue
            resolved_feat = auto_feat.resolve()
            if resolved_feat.parent == resolved_feat.parent.parent:
                continue  # Never probe /features at filesystem root
            st = resolved_feat.stat()
            if st.st_mode & 0o002:
                continue  # Reject world-writable shared directories
            if euid is not None:
                allowed_uids = {euid}
                if run_st is not None:
                    allowed_uids.add(run_st.st_uid)
                if st.st_uid not in allowed_uids:
                    continue
            if resolved_feat not in out:
                out.append(resolved_feat)
        except OSError:
            continue
    return out


def _enumerate_pkl_candidates(
    root: Path,
    name_tokens: Sequence[str],
    *,
    allow_broad_scan: bool,
) -> list[Path]:
    """Shared monomer feature-pickle candidate enumeration for discovery and cache validation."""
    if root.is_file():
        return [root] if ".pkl" in root.name.lower() else []
    if not root.is_dir():
        return []
    cand_pkls: list[Path] = []
    seen_pkls: set[Path] = set()
    for tok in name_tokens:
        for ext in (".pkl.xz", ".pkl.gz", ".pkl"):
            exact = root / f"{tok}{ext}"
            if exact.is_file() and exact not in seen_pkls:
                cand_pkls.append(exact)
                seen_pkls.add(exact)
        for pref in sorted(root.glob(f"{tok}*.pkl*"))[:8]:
            if pref.is_file() and not pref.name.startswith("result_") and pref not in seen_pkls:
                cand_pkls.append(pref)
                seen_pkls.add(pref)
    if allow_broad_scan:
        for pp in sorted(p for p in root.glob("*.pkl*") if not p.name.startswith("result_"))[:64]:
            if pp.is_file() and pp not in seen_pkls:
                cand_pkls.append(pp)
                seen_pkls.add(pp)
    return cand_pkls


def list_external_msa_candidate_files(
    run_dir: Path,
    msa_dirs: Sequence[str | Path] = (),
    *,
    auto_features: bool = True,
) -> list[Path]:
    """
    Enumerate external MSA files outside ``run_dir`` that ``discover_run_chain_msas``
    may inspect (from explicit ``msa_dirs`` or trusted sibling AlphaPulldown
    ``features/`` directories) so cache provenance tracks external MSA edits.
    """
    try:
        resolved_run = Path(run_dir).resolve()
    except OSError:
        resolved_run = Path(run_dir)

    name_tokens = _extract_name_tokens(resolved_run.name)
    candidates: list[Path] = []
    seen_resolved: set[Path] = set()

    def _add(path: Path) -> None:
        try:
            if not path.is_file():
                return
            rp = path.resolve()
        except OSError:
            return
        if _is_within(rp, resolved_run) or rp in seen_resolved:
            return
        seen_resolved.add(rp)
        candidates.append(rp)

    explicit_roots: list[Path] = []
    for extra in msa_dirs:
        if not extra:
            continue
        try:
            ep = Path(extra).expanduser().resolve()
        except OSError:
            continue
        if not ep.exists():
            continue
        if ep not in explicit_roots:
            explicit_roots.append(ep)
        if ep.is_file():
            _add(ep)
            continue
        if not ep.is_dir():
            continue

        # 1. AF3 *_data.json(.gz/.xz)
        for jp in sorted(ep.glob("*data*.json*")):
            if not jp.name.endswith(".meta.json"):
                _add(jp)

        # 2. A3M layouts (msas/<chain>/*.a3m*, msas/*.a3m*, top-level *.a3m*)
        msas_root = ep / "msas"
        if msas_root.is_dir():
            for sub in sorted(msas_root.iterdir()):
                if sub.is_dir():
                    for a3m_p in sorted(sub.glob("*.a3m*")):
                        _add(a3m_p)
            for a3m_p in sorted(msas_root.glob("*.a3m*")):
                _add(a3m_p)
        for a3m_p in sorted(ep.glob("*.a3m*")):
            _add(a3m_p)

        # 3. Feature pickles (*.pkl*) via shared candidate enumeration
        for pp in _enumerate_pkl_candidates(ep, name_tokens, allow_broad_scan=True):
            _add(pp)

    # 4. Trusted AlphaPulldown sibling features/ directories (token-matched only)
    for resolved_feat in _trusted_sibling_features_dirs(resolved_run, auto_features=auto_features):
        if any(resolved_feat == r for r in explicit_roots):
            continue
        for pp in _enumerate_pkl_candidates(resolved_feat, name_tokens, allow_broad_scan=False):
            _add(pp)

    candidates.sort(key=lambda p: str(p))
    return candidates


def discover_run_chain_msas(
    run_dir: Path,
    chains: Sequence,
    *,
    msa_dirs: Sequence[str | Path] = (),
    auto_features: bool = True,
) -> dict[str, tuple[list[tuple[str, str]], np.ndarray]]:
    """
    Auto-discover aligned monomer MSAs for each scored protein chain in ``chains``.

    Searches ``run_dir`` and optional ``msa_dirs`` across:
      1. AF3 ``*_data.json(.gz/.xz)`` (or a direct JSON file passed via ``msa_dirs``)
      2. AF2 / ColabFold / AlphaPulldown ``msas/<chain>/*.a3m*``, ``msas/*.a3m*``, ``*.a3m*``
      3. AlphaPulldown monomer feature pickles ``*.pkl(.gz/.xz)`` in explicit ``msa_dirs``
         or trusted sibling AlphaPulldown ``features/`` directories (disable via ``auto_features=False``)

    Explicit ``msa_dirs`` entries take precedence over local run files and deeper MSAs
    replace shallower matches; empty single-sequence entries (``len(recs) <= 1``) are
    ignored so missing MSAs yield ``NaN`` rather than blocking external sources.

    Returns ``{chain_id: (records, struct_to_msa_index_map)}`` for every chain with a verified MSA.
    """
    chain_targets: dict[str, str] = {}
    for ch in chains:
        cid = ch.id if hasattr(ch, "id") else (ch[0].get_parent().id if ch else "")
        residues = list(ch)
        _, seq = _chain_protein_residues_and_seq(residues)
        if cid and len(seq) >= 4:
            chain_targets[str(cid)] = seq

    try:
        resolved_run = Path(run_dir).resolve()
    except OSError:
        resolved_run = Path(run_dir)

    explicit_roots: list[Path] = []
    for extra in msa_dirs:
        if extra:
            try:
                ep = Path(extra).expanduser().resolve()
            except OSError:
                continue
            if ep.exists() and ep not in explicit_roots:
                explicit_roots.append(ep)

    # Search explicit msa_dirs (priority=1) and local run_dir (priority=0)
    search_roots: list[tuple[Path, int]] = [(ep, 1) for ep in explicit_roots]
    if resolved_run not in explicit_roots:
        search_roots.append((resolved_run, 0))

    found: dict[str, tuple[list[tuple[str, str]], np.ndarray, int]] = {}
    extra_monomers: dict[str, tuple[list[tuple[str, str]], int, tuple[str, ...]]] = {}

    def _try_register(
        cand_seq: str,
        recs: list[tuple[str, str]],
        preferred_cids: Sequence[str] = (),
        *,
        source_priority: int = 0,
        owned_by_run: bool = True,
    ) -> None:
        if len(recs) <= 1 or not cand_seq:
            return
        pref = [c for c in preferred_cids if c in chain_targets]
        rest = [c for c in chain_targets if c not in pref]
        check_order = [c for c in pref + rest if c not in found] + [
            c for c in pref + rest if c in found
        ]
        matched_any = False
        for cid in check_order:
            idx_map = align_struct_seq_to_monomer(chain_targets[cid], cand_seq)
            if idx_map is not None:
                matched_any = True
                prev = found.get(cid)
                if prev is None or (source_priority, len(recs)) > (prev[2], len(prev[0])):
                    found[cid] = (recs, idx_map, source_priority)
        if (not matched_any) and (owned_by_run or not chain_targets):
            prev_extra = extra_monomers.get(cand_seq)
            if prev_extra is None or (source_priority, len(recs)) > (prev_extra[1], len(prev_extra[0])):
                extra_monomers[cand_seq] = (
                    recs,
                    source_priority,
                    tuple(str(c) for c in preferred_cids if c),
                )

    # 1. AF3 *_data.json(.gz/.xz) or direct JSON file in --msa-dir
    for root, prio in search_roots:
        owned_root = (root == resolved_run) or root.is_file()
        if root.is_file():
            if ".json" not in root.name.lower() or root.name.endswith(".meta.json"):
                continue
            json_cands = [root]
        elif root.is_dir():
            json_cands = [jp for jp in sorted(root.glob("*data*.json*")) if not jp.name.endswith(".meta.json")]
        else:
            continue
        for jp in json_cands:
            try:
                with _open_text_maybe_compressed(jp) as fh:
                    obj = json.load(fh)
            except Exception:
                continue
            if not isinstance(obj, dict) or not isinstance(obj.get("sequences"), list):
                continue
            for entry in obj["sequences"]:
                if not isinstance(entry, dict):
                    continue
                prot = entry.get("protein") if isinstance(entry.get("protein"), dict) else entry
                seq = str(prot.get("sequence") or "").strip().upper()
                if not seq:
                    continue
                raw_id = prot.get("id")
                pref_ids = (
                    [str(x) for x in raw_id]
                    if isinstance(raw_id, (list, tuple))
                    else ([str(raw_id)] if raw_id is not None else [])
                )
                L = len(seq)
                unpaired = parse_a3m_clean(str(prot.get("unpairedMsa") or ""), L)
                paired = parse_a3m_clean(str(prot.get("pairedMsa") or ""), L)
                merged: list[tuple[str, str]] = [("query", seq)]
                seen_s = {seq}
                for _, s in (unpaired + paired):
                    if len(s) == L and s not in seen_s:
                        seen_s.add(s)
                        merged.append((f"h{len(merged)}", s))
                if len(merged) > 1:
                    _try_register(seq, merged, pref_ids, source_priority=prio, owned_by_run=owned_root)

    # 2. A3M directories & files (AF2 msas/<chain>/*.a3m*, ColabFold *.a3m*, --msa-dir *.a3m*)
    for root, prio in search_roots:
        owned_root = (root == resolved_run) or root.is_file()
        if root.is_file():
            if ".a3m" not in root.name.lower():
                continue
            try:
                with _open_text_maybe_compressed(root) as fh:
                    recs = parse_a3m_clean(fh.read())
                if len(recs) > 1 and "-" not in recs[0][1]:
                    _try_register(recs[0][1], recs, source_priority=prio, owned_by_run=True)
            except Exception:
                pass
            continue
        if not root.is_dir():
            continue

        msas_root = root / "msas"
        if msas_root.is_dir():
            # AF2 per-chain directory layout: msas/A/*.a3m
            for sub in sorted(msas_root.iterdir()):
                if sub.is_dir():
                    combined_recs: list[tuple[str, str]] = []
                    q_seq: str | None = None
                    seen_s: set[str] = set()
                    for a3m_p in sorted(sub.glob("*.a3m*")):
                        try:
                            with _open_text_maybe_compressed(a3m_p) as fh:
                                recs = parse_a3m_clean(fh.read(), len(q_seq) if q_seq else None)
                        except Exception:
                            continue
                        if not recs:
                            continue
                        if q_seq is None:
                            q_seq = recs[0][1]
                            if "-" in q_seq:
                                q_seq = None
                                continue
                            combined_recs.append(("query", q_seq))
                            seen_s.add(q_seq)
                        for _, s in recs:
                            if len(s) == len(q_seq) and s not in seen_s:
                                seen_s.add(s)
                                combined_recs.append((f"h{len(combined_recs)}", s))
                    if q_seq and len(combined_recs) > 1:
                        _try_register(
                            q_seq,
                            combined_recs,
                            [sub.name],
                            source_priority=prio,
                            owned_by_run=owned_root,
                        )

            # Flat msas/*.a3m layout (e.g. msas/A.a3m or ColabFold)
            for a3m_p in sorted(msas_root.glob("*.a3m*")):
                if not a3m_p.is_file():
                    continue
                try:
                    with _open_text_maybe_compressed(a3m_p) as fh:
                        recs = parse_a3m_clean(fh.read())
                except Exception:
                    continue
                if len(recs) > 1 and "-" not in recs[0][1]:
                    stem_cid = a3m_p.name.split(".")[0]
                    _try_register(
                        recs[0][1],
                        recs,
                        [stem_cid],
                        source_priority=prio,
                        owned_by_run=owned_root,
                    )

        # Top-level *.a3m* in run_dir or --msa-dir
        for a3m_p in sorted(root.glob("*.a3m*")):
            if not a3m_p.is_file():
                continue
            try:
                with _open_text_maybe_compressed(a3m_p) as fh:
                    recs = parse_a3m_clean(fh.read())
            except Exception:
                continue
            if len(recs) > 1 and "-" not in recs[0][1]:
                stem_cid = a3m_p.name.split(".")[0]
                _try_register(
                    recs[0][1],
                    recs,
                    [stem_cid],
                    source_priority=prio,
                    owned_by_run=owned_root,
                )

    # 3. AlphaPulldown monomer feature pickles (*.pkl*) in explicit --msa-dir or trusted sibling features/
    name_tokens = _extract_name_tokens(resolved_run.name)
    norm_run_name = re.sub(r"(?i)_and_", "+", resolved_run.name.strip())
    run_parts = [p.strip() for p in re.split(r"[+:,;]+", norm_run_name) if p.strip()]
    expected_monomers = max(len(chain_targets), len(run_parts) if len(run_parts) > 1 else 1)

    pkl_roots: list[tuple[Path, bool, int]] = [(ep, True, 1) for ep in explicit_roots]
    if len(found) + len(extra_monomers) < expected_monomers:
        for resolved_feat in _trusted_sibling_features_dirs(resolved_run, auto_features=auto_features):
            if all(resolved_feat != r for r, _, _ in pkl_roots):
                pkl_roots.append((resolved_feat, False, 0))

    for root, allow_broad_scan, prio in pkl_roots:
        if prio == 0 and chain_targets and len(found) >= expected_monomers:
            break
        token_matched_pkls = set(_enumerate_pkl_candidates(root, name_tokens, allow_broad_scan=False))
        cand_pkls = _enumerate_pkl_candidates(root, name_tokens, allow_broad_scan=allow_broad_scan)
        if not cand_pkls:
            continue

        for pp in cand_pkls:
            decoded = _decode_feature_pkl_msa(pp)
            if decoded is not None:
                is_owned_pkl = (pp in token_matched_pkls) or root.is_file()
                _try_register(
                    decoded[0],
                    decoded[1],
                    [pp.name.split(".")[0]],
                    source_priority=prio,
                    owned_by_run=is_owned_pkl,
                )
            if prio == 0 and chain_targets and len(found) >= expected_monomers:
                break

    out: dict[str, tuple[list[tuple[str, str]], np.ndarray]] = {
        cid: (recs, idx_map) for cid, (recs, idx_map, _) in found.items()
    }
    for cand_seq, (recs, _prio, pref_cids) in extra_monomers.items():
        if any(
            align_struct_seq_to_monomer(cand_seq, existing_recs[0][1].replace("-", "")) is not None
            for existing_recs, _ in out.values()
        ):
            continue
        fallback_key = next((c for c in pref_cids if c and c not in out), None)
        if fallback_key is None:
            seq_tag = hashlib.sha1(cand_seq.encode("ascii", errors="replace")).hexdigest()[:8]
            fallback_key = f"seq_{seq_tag}"
        out[fallback_key] = (recs, np.arange(len(cand_seq), dtype=np.int32))
    return out


discover_chain_msas = discover_run_chain_msas


def _extract_chain_id_and_seq_for_msa(
    chain_residues,
    *,
    chain_id: str | None = None,
) -> tuple[str, str]:
    if chain_residues is None:
        return "", ""
    if hasattr(chain_residues, "id") and not isinstance(chain_residues, (list, tuple)):
        cid = str(chain_id if chain_id is not None else chain_residues.id)
        residues = list(chain_residues)
    else:
        residues = list(chain_residues)
        if chain_id is not None:
            cid = str(chain_id)
        elif (
            residues
            and hasattr(residues[0], "get_parent")
            and residues[0].get_parent() is not None
        ):
            cid = str(residues[0].get_parent().id)
        else:
            cid = ""
    _, seq = _chain_protein_residues_and_seq(residues)
    if not seq and residues:
        # Fallback for lightweight mock residues lacking atom children in unit tests.
        chars: list[str] = []
        for res in residues:
            het = res.id[0].strip() if hasattr(res, "id") and isinstance(res.id, tuple) else ""
            raw_rn = (
                res.get_resname()
                if hasattr(res, "get_resname")
                else getattr(res, "resname", "")
            )
            rname = str(raw_rn).strip().upper()
            if rname in MSE_MAP:
                rname = MSE_MAP[rname]
            elif het != "" or rname not in AA3_TO_1:
                continue
            chars.append(AA3_TO_1[rname])
        seq = "".join(chars)
    return cid, seq


def _match_msa_entry_to_seq(seq: str, entry):
    if entry is None or not seq:
        return None
    if (
        isinstance(entry, tuple)
        and len(entry) == 2
        and isinstance(entry[0], Sequence)
        and not isinstance(entry[0], (str, bytes))
    ):
        recs, old_map = entry
        if not recs:
            return None
        first = recs[0]
        raw_q = first[1] if (isinstance(first, tuple) and len(first) >= 2) else str(first)
        q_seq = _STRIP_INSERT_RE.sub("", str(raw_q)).replace("-", "").upper()
        remap = align_struct_seq_to_monomer(seq, q_seq)
        if remap is None:
            return None
        if (
            isinstance(old_map, np.ndarray)
            and old_map.shape == remap.shape
            and np.array_equal(old_map, remap)
        ):
            resolved = entry
        else:
            resolved = (recs, remap)
        return (seq == q_seq, len(recs), resolved)

    if hasattr(entry, "query_sequence") or hasattr(entry, "sequences"):
        raw_q = getattr(entry, "query_sequence", None)
        seqs_attr = getattr(entry, "sequences", None)
        if not raw_q and seqs_attr:
            first = seqs_attr[0]
            raw_q = first[1] if (isinstance(first, tuple) and len(first) >= 2) else str(first)
        q_seq = _STRIP_INSERT_RE.sub("", str(raw_q or "")).replace("-", "").upper()
        remap = align_struct_seq_to_monomer(seq, q_seq)
        if remap is None:
            return None
        depth = len(seqs_attr) if isinstance(seqs_attr, Sequence) else 1
        return (seq == q_seq, depth, entry)

    if isinstance(entry, Sequence) and not isinstance(entry, (str, bytes)):
        if not entry:
            return None
        first = entry[0]
        raw_q = first[1] if (isinstance(first, tuple) and len(first) >= 2) else str(first)
        q_seq = _STRIP_INSERT_RE.sub("", str(raw_q)).replace("-", "").upper()
        remap = align_struct_seq_to_monomer(seq, q_seq)
        if remap is None:
            return None
        recs = [
            (str(r[0]), str(r[1])) if (isinstance(r, tuple) and len(r) >= 2) else (f"s{i}", str(r))
            for i, r in enumerate(entry)
        ]
        return (seq == q_seq, len(recs), (recs, remap))

    return None


def resolve_chain_msa(
    chain_residues,
    chain_msas: Mapping[str, object] | None,
    *,
    chain_id: str | None = None,
):
    """Resolve the monomer MSA for ``chain_residues`` by chain ID with sequence-verified fallback.

    Unrelaxed AF2 models in AlphaPulldown frequently shift chain IDs (e.g. ``9``, ``A``, ``8``,
    ``7``, ``6``), so a raw ``chain_msas.get(cid)`` lookup either misses or returns the wrong
    partner's MSA when ``A`` swaps onto the second chain. This helper verifies ``chain_msas[cid]``
    against the chain's extracted 1-letter protein sequence first, and on miss or mismatch scans
    all MSAs in ``chain_msas`` against their gap-stripped query sequences.
    """
    if not chain_msas:
        return None
    cid, seq = _extract_chain_id_and_seq_for_msa(chain_residues, chain_id=chain_id)
    if not seq:
        return None

    if cid and cid in chain_msas:
        direct = _match_msa_entry_to_seq(seq, chain_msas[cid])
        if direct is not None:
            return direct[2]

    best_match = None
    for cand_entry in chain_msas.values():
        matched = _match_msa_entry_to_seq(seq, cand_entry)
        if matched is None:
            continue
        if best_match is None or (matched[0], matched[1]) > (best_match[0], best_match[1]):
            best_match = matched
    return best_match[2] if best_match is not None else None


def _safe_mean(arr: np.ndarray, default: float = 0.0) -> float:
    if arr.size == 0:
        return default
    fin = arr[np.isfinite(arr)]
    return float(fin.mean()) if fin.size else default


def _safe_top_k(arr: np.ndarray, k: int, default: float = 0.0) -> float:
    if arr.size == 0:
        return default
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return default
    if fin.size <= k:
        return float(fin.mean())
    part = np.partition(fin, fin.size - k)[-k:]
    return float(part.mean())


def _seq_window_contrast(vals: np.ndarray, radius: int = 15) -> np.ndarray:
    L = len(vals)
    if L <= 7:
        return np.zeros(L, dtype=np.float32)
    csum = np.r_[0.0, np.cumsum(vals, dtype=np.float64)]
    idx = np.arange(L)
    lo_w = np.maximum(0, idx - radius)
    hi_w = np.minimum(L, idx + radius + 1)
    lo_in = np.maximum(0, idx - 2)
    hi_in = np.minimum(L, idx + 3)
    flank_sum = (csum[hi_w] - csum[lo_w]) - (csum[hi_in] - csum[lo_in])
    flank_cnt = np.maximum(1, (hi_w - lo_w) - (hi_in - lo_in))
    return (vals - (flank_sum / flank_cnt)).astype(np.float32)


def _surf_z(vec: np.ndarray, exposed: np.ndarray) -> np.ndarray:
    mu_e = float(vec[exposed].mean())
    sd_e = float(vec[exposed].std()) + 0.10
    return ((vec - mu_e) / sd_e).astype(np.float32)


_POPCOUNT_U8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)
_SPHERE_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, int, np.uint64]] = {}
_SASA_PAIR_CHUNK = 4096
_FAST_RADII_PROBE_140: dict[str, float] = {
    k: float(v) + 1.40 for k, v in _BIOPYTHON_ATOMIC_RADII.items()
}
_VALID_ALTLOCS = frozenset({" ", "", "A"})
_BACKBONE_ATOM_IDS = frozenset({"CA", "CB", "N", "C", "O"})


def _golden_spiral_sphere(n_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact Biopython ``ShrakeRupley._compute_sphere`` golden-section spiral unit points."""
    sphere64, u_norm2, _, _, _ = _sphere_pack_metadata(n_points)
    return sphere64, u_norm2


def _sphere_pack_metadata(
    n_points: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, np.uint64]:
    """Cached golden-spiral points plus 64-bit padded ``float32`` transpose and tail mask."""
    if n_points < 1:
        raise ValueError(f"Number of sphere points must be larger than 1: {n_points}")
    cached = _SPHERE_CACHE.get(n_points)
    if cached is not None:
        return cached

    dl = np.pi * (3 - 5**0.5)
    dz = 2.0 / n_points
    longitude = 0.0
    z = 1.0 - dz / 2.0
    coords32 = np.zeros((n_points, 3), dtype=np.float32)
    for k in range(n_points):
        r = (1.0 - z * z) ** 0.5
        coords32[k, 0] = math.cos(longitude) * r
        coords32[k, 1] = math.sin(longitude) * r
        coords32[k, 2] = z
        z -= dz
        longitude += dl

    sphere64 = coords32.astype(np.float64)
    u_norm2 = np.einsum("ij,ij->i", sphere64, sphere64)

    n_words = (n_points + 63) // 64
    n_pad = n_words * 64
    sp32_pad = np.zeros((n_pad, 3), dtype=np.float32)
    sp32_pad[:n_points] = coords32
    sp32_pad_t = np.ascontiguousarray(sp32_pad.T)

    rem = n_points % 64
    if rem == 0:
        tail_mask = np.uint64(0xFFFFFFFFFFFFFFFF)
    else:
        mask_bits = np.zeros(64, dtype=bool)
        mask_bits[:rem] = True
        tail_mask = np.packbits(mask_bits).view(np.uint64)[0]

    res = (sphere64, u_norm2, sp32_pad_t, n_words, tail_mask)
    _SPHERE_CACHE[n_points] = res
    return res


def _raw_sasa_candidate_pairs(coords32: np.ndarray, cutoff: float) -> np.ndarray:
    """Spatial KD-tree bounding-box candidate pair enumeration (unordered ``i < j``)."""
    if len(coords32) <= 1 or cutoff <= 0.0:
        return np.empty((0, 2), dtype=np.intp)
    return cKDTree(
        np.asarray(coords32, dtype=np.float64),
        leafsize=32,
        compact_nodes=False,
        balanced_tree=False,
    ).query_pairs(cutoff, output_type="ndarray")


def _accessible_counts_from_words(occ_words: list[np.ndarray], n_points: int) -> np.ndarray:
    n_atoms = len(occ_words[0])
    if len(occ_words) == 1:
        occluded = _POPCOUNT_U8[occ_words[0].view(np.uint8)].reshape(n_atoms, 8).sum(axis=1)
    else:
        stacked = np.column_stack(occ_words)
        occluded = _POPCOUNT_U8[stacked.view(np.uint8)].reshape(n_atoms, len(occ_words) * 8).sum(axis=1)
    return n_points - occluded


def _atomic_radii_array(
    elements: Sequence[str] | np.ndarray,
    *,
    probe_radius: float = 1.40,
    radii_dict: Mapping[str, float] | None = None,
) -> np.ndarray:
    if probe_radius <= 0.0:
        raise ValueError(f"Probe radius must be a positive number: {probe_radius} <= 0")
    rmap = _BIOPYTHON_ATOMIC_RADII.copy()
    if radii_dict is not None:
        rmap.update(radii_dict)
    radii = np.array([rmap[e] for e in elements], dtype=np.float64)
    radii += float(probe_radius)
    return radii


def compute_shrake_rupley_sasa(
    coords: np.ndarray,
    elements: Sequence[str] | np.ndarray,
    *,
    residue_indices: np.ndarray | None = None,
    n_residues: int | None = None,
    probe_radius: float = 1.40,
    n_points: int = 100,
    radii_dict: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Pure-NumPy vectorized Shrake-Rupley SASA matching Biopython ``ShrakeRupley``."""
    coords32 = np.ascontiguousarray(coords, dtype=np.float32)
    n_atoms = len(coords32)
    if n_atoms == 0:
        if residue_indices is not None:
            return np.zeros(int(n_residues or 0), dtype=np.float64)
        return np.empty(0, dtype=np.float64)

    _, _, sp32_pad_t, n_words, tail_mask = _sphere_pack_metadata(n_points)
    radii64 = _atomic_radii_array(elements, probe_radius=probe_radius, radii_dict=radii_dict)
    r32 = radii64.astype(np.float32)
    r2_32 = r32 * r32

    raw_pairs = _raw_sasa_candidate_pairs(coords32, float(2.0 * np.max(r32)))
    occ_words = [np.zeros(n_atoms, dtype=np.uint64) for _ in range(n_words)]
    n_raw = len(raw_pairs)
    if n_raw:
        half_r = np.float32(0.5) * r32
        inv_2r = np.float32(0.5) / r32
        pos_inf = np.float32(np.inf)
        neg_inf = np.float32(-np.inf)
        n_pad = n_words * 64
        bsz = min(_SASA_PAIR_CHUNK, n_raw)
        proj_buf = np.empty((bsz, n_pad), dtype=np.float32)
        cmp_buf = np.empty((bsz, n_pad), dtype=bool)
        dc_buf = np.empty((bsz, 3), dtype=np.float32)
        d2_buf = np.empty(bsz, dtype=np.float32)
        tmp_buf = np.empty(bsz, dtype=np.float32)
        ta_buf = np.empty(bsz, dtype=np.float32)
        tb_buf = np.empty(bsz, dtype=np.float32)

        for s in range(0, n_raw, _SASA_PAIR_CHUNK):
            e = min(s + _SASA_PAIR_CHUNK, n_raw)
            k = e - s
            rp_c = raw_pairs[s:e]
            ia = np.ascontiguousarray(rp_c[:, 0], dtype=np.int32)
            ib = np.ascontiguousarray(rp_c[:, 1], dtype=np.int32)

            dc = dc_buf[:k]
            np.subtract(coords32[ib], coords32[ia], out=dc)
            d2 = d2_buf[:k]
            tm = tmp_buf[:k]
            np.multiply(dc[:, 0], dc[:, 0], out=d2)
            np.multiply(dc[:, 1], dc[:, 1], out=tm)
            d2 += tm
            np.multiply(dc[:, 2], dc[:, 2], out=tm)
            d2 += tm

            np.add(r32[ia], r32[ib], out=tm)
            np.multiply(tm, tm, out=tm)
            in_rad = d2 < tm

            ta = ta_buf[:k]
            np.subtract(d2, r2_32[ib], out=ta)
            ta *= inv_2r[ia]
            ta += half_r[ia]

            tb = tb_buf[:k]
            np.subtract(d2, r2_32[ia], out=tb)
            tb *= inv_2r[ib]
            tb += half_r[ib]
            np.negative(tb, out=tb)

            if not np.all(in_rad):
                inactive = ~in_rad
                ta[inactive] = pos_inf
                tb[inactive] = neg_inf

            proj = proj_buf[:k]
            np.matmul(dc, sp32_pad_t, out=proj)
            cb = cmp_buf[:k]
            np.greater_equal(proj, ta[:, None], out=cb)
            wa = np.packbits(cb, axis=1).view(np.uint64)
            wa[:, -1] &= tail_mask

            np.less_equal(proj, tb[:, None], out=cb)
            wb = np.packbits(cb, axis=1).view(np.uint64)
            wb[:, -1] &= tail_mask

            if n_words == 1:
                np.bitwise_or.at(occ_words[0], ia, wa.ravel())
                np.bitwise_or.at(occ_words[0], ib, wb.ravel())
            else:
                for wi in range(n_words):
                    np.bitwise_or.at(occ_words[wi], ia, np.ascontiguousarray(wa[:, wi]))
                    np.bitwise_or.at(occ_words[wi], ib, np.ascontiguousarray(wb[:, wi]))

    accessible = _accessible_counts_from_words(occ_words, n_points)
    atom_sasa = accessible * (radii64 * radii64 * (4.0 * np.pi / n_points))
    if residue_indices is None:
        return atom_sasa
    owners = np.asarray(residue_indices, dtype=np.intp)
    minlen = int(n_residues) if n_residues is not None else (int(owners.max()) + 1 if owners.size else 0)
    return np.bincount(owners, weights=atom_sasa, minlength=minlen)


def shrake_rupley_residue_sasa(
    entity_or_residues,
    *,
    probe_radius: float = 1.40,
    n_points: int = 100,
    radii_dict: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Vectorized per-residue Shrake-Rupley SASA for a ``Bio.PDB`` entity or residue sequence."""
    if hasattr(entity_or_residues, "get_residues"):
        residues = list(entity_or_residues.get_residues())
    elif getattr(entity_or_residues, "level", None) == "R":
        residues = [entity_or_residues]
    else:
        residues = list(entity_or_residues)

    if not residues:
        return np.empty(0, dtype=np.float64)

    coords_list: list[np.ndarray] = []
    elems_list: list[str] = []
    owners_list: list[int] = []
    for r_idx, res in enumerate(residues):
        atoms = getattr(res, "child_list", None) or res.get_atoms()
        for atom in atoms:
            coords_list.append(atom.coord)
            elems_list.append(atom.element)
            owners_list.append(r_idx)

    if not coords_list:
        return np.zeros(len(residues), dtype=np.float64)

    return compute_shrake_rupley_sasa(
        np.array(coords_list, dtype=np.float32),
        elems_list,
        residue_indices=np.asarray(owners_list, dtype=np.intp),
        n_residues=len(residues),
        probe_radius=probe_radius,
        n_points=n_points,
        radii_dict=radii_dict,
    )


def _extract_two_chain_sasa_and_contacts(residues1: Sequence, residues2: Sequence) -> dict | None:
    """Extract clean 2-chain heavy-atom coordinates, single-pass vectorized Shrake-Rupley RSA/dSASA, & contacts."""
    cb_coords_by_chain: list[np.ndarray] = []
    heavy_coords_by_chain: list[np.ndarray] = []
    heavy_radii_by_chain: list[np.ndarray] = []
    heavy_owners_by_chain: list[np.ndarray] = []
    aa1_by_chain: list[list[str]] = []
    seqs: list[str] = []

    valid_alt = _VALID_ALTLOCS
    aa_map = AA3_TO_1
    mse_map = MSE_MAP
    rad_map = _FAST_RADII_PROBE_140
    bb_ids = _BACKBONE_ATOM_IDS

    for residues in (residues1, residues2):
        if not residues:
            return None
        cbs: list[np.ndarray] = []
        h_pts: list[np.ndarray] = []
        h_rads: list[float] = []
        h_own: list[int] = []
        aas: list[str] = []
        r_idx = 0
        cbs_ap = cbs.append
        hpts_ap = h_pts.append
        hrads_ap = h_rads.append
        hown_ap = h_own.append
        aas_ap = aas.append
        aa_get = aa_map.get
        rad_get = rad_map.get

        fast_bio = hasattr(residues[0], "child_list") and hasattr(residues[0], "resname")
        for orig_res in residues:
            raw_rn = orig_res.resname if fast_bio else orig_res.get_resname()
            aa1 = aa_get(raw_rn)
            if aa1 is not None:
                het = orig_res.id[0]
                if het != " " and het != "" and het.strip() != "":
                    continue
            else:
                rn = raw_rn.strip().upper()
                if rn in mse_map:
                    aa1 = aa_map[mse_map[rn]]
                elif orig_res.id[0].strip() == "" and rn in aa_map:
                    aa1 = aa_map[rn]
                else:
                    continue

            ca_xyz = None
            cb_xyz = None
            first_xyz = None
            has_heavy = False
            atoms = orig_res.child_list if fast_bio else orig_res
            for atom in atoms:
                elem = atom.element if fast_bio else (getattr(atom, "element", "") or "")
                if elem == "H":
                    continue
                alt = atom.altloc if fast_bio else getattr(atom, "altloc", " ")
                if alt not in valid_alt:
                    continue
                aid = atom.id
                rad = rad_get(elem)
                if rad is None:
                    es = (elem or "").strip().upper()
                    if es == "H":
                        continue
                    if not es or es == "X":
                        an_u = aid.strip().upper()
                        if an_u.startswith("H"):
                            continue
                        es = an_u[0]
                    rad = rad_get(es, 3.40)
                elif aid and aid[0] == "H":
                    if aid.strip().upper().startswith("H"):
                        continue

                coord = atom.coord
                if first_xyz is None:
                    first_xyz = coord
                if aid == "CA":
                    ca_xyz = coord
                elif aid == "CB":
                    cb_xyz = coord
                elif aid not in bb_ids and (ca_xyz is None or cb_xyz is None):
                    au = aid.strip().upper()
                    if au == "CA":
                        ca_xyz = coord
                    elif au == "CB":
                        cb_xyz = coord
                hpts_ap(coord)
                hrads_ap(rad)
                hown_ap(r_idx)
                has_heavy = True

            if not has_heavy:
                continue
            aas_ap(aa1)
            cbs_ap(cb_xyz if cb_xyz is not None else (ca_xyz if ca_xyz is not None else first_xyz))
            r_idx += 1

        if not aas:
            return None
        seqs.append("".join(aas))
        aa1_by_chain.append(aas)
        cb_coords_by_chain.append(np.array(cbs, dtype=np.float32))
        heavy_coords_by_chain.append(np.array(h_pts, dtype=np.float32))
        heavy_radii_by_chain.append(np.array(h_rads, dtype=np.float64))
        heavy_owners_by_chain.append(np.array(h_own, dtype=np.int32))

    n_points = 48
    _, _, sp32_pad_t, _, tail_mask = _sphere_pack_metadata(n_points)
    n_a = len(heavy_coords_by_chain[0])
    coords_all = np.vstack((heavy_coords_by_chain[0], heavy_coords_by_chain[1]))
    radii64 = np.concatenate((heavy_radii_by_chain[0], heavy_radii_by_chain[1]))
    r32 = radii64.astype(np.float32)
    r2_32 = r32 * r32
    half_r = np.float32(0.5) * r32
    inv_2r = np.float32(0.5) / r32
    n_total = len(coords_all)

    raw_pairs = _raw_sasa_candidate_pairs(coords_all, float(2.0 * np.max(r32)))
    occ_mono_w0 = np.zeros(n_total, dtype=np.uint64)
    n_raw = len(raw_pairs)
    inter_ia_parts: list[np.ndarray] = []
    inter_ib_parts: list[np.ndarray] = []
    pos_inf = np.float32(np.inf)
    neg_inf = np.float32(-np.inf)

    if n_raw:
        bsz = min(_SASA_PAIR_CHUNK, n_raw)
        proj_buf = np.empty((bsz, 64), dtype=np.float32)
        cmp_buf = np.empty((bsz, 64), dtype=bool)
        dc_buf = np.empty((bsz, 3), dtype=np.float32)
        d2_buf = np.empty(bsz, dtype=np.float32)
        tmp_buf = np.empty(bsz, dtype=np.float32)
        ta_buf = np.empty(bsz, dtype=np.float32)
        tb_buf = np.empty(bsz, dtype=np.float32)

        for s in range(0, n_raw, _SASA_PAIR_CHUNK):
            e = min(s + _SASA_PAIR_CHUNK, n_raw)
            k = e - s
            rp_c = raw_pairs[s:e]
            ia = np.ascontiguousarray(rp_c[:, 0], dtype=np.int32)
            ib = np.ascontiguousarray(rp_c[:, 1], dtype=np.int32)

            dc = dc_buf[:k]
            np.subtract(coords_all[ib], coords_all[ia], out=dc)
            d2 = d2_buf[:k]
            tm = tmp_buf[:k]
            np.multiply(dc[:, 0], dc[:, 0], out=d2)
            np.multiply(dc[:, 1], dc[:, 1], out=tm)
            d2 += tm
            np.multiply(dc[:, 2], dc[:, 2], out=tm)
            d2 += tm

            np.add(r32[ia], r32[ib], out=tm)
            np.multiply(tm, tm, out=tm)
            in_rad = d2 < tm
            same_ch = (ia < n_a) == (ib < n_a)

            ta = ta_buf[:k]
            np.subtract(d2, r2_32[ib], out=ta)
            ta *= inv_2r[ia]
            ta += half_r[ia]

            tb = tb_buf[:k]
            np.subtract(d2, r2_32[ia], out=tb)
            tb *= inv_2r[ib]
            tb += half_r[ib]
            np.negative(tb, out=tb)

            inactive = ~(in_rad & same_ch)
            if np.any(inactive):
                ta[inactive] = pos_inf
                tb[inactive] = neg_inf
                inter_act = in_rad & (~same_ch)
                if np.any(inter_act):
                    inter_ia_parts.append(ia[inter_act])
                    inter_ib_parts.append(ib[inter_act])

            proj = proj_buf[:k]
            np.matmul(dc, sp32_pad_t, out=proj)
            cb = cmp_buf[:k]
            np.greater_equal(proj, ta[:, None], out=cb)
            wa = np.packbits(cb, axis=1).view(np.uint64).ravel()
            wa &= tail_mask
            np.bitwise_or.at(occ_mono_w0, ia, wa)

            np.less_equal(proj, tb[:, None], out=cb)
            wb = np.packbits(cb, axis=1).view(np.uint64).ravel()
            wb &= tail_mask
            np.bitwise_or.at(occ_mono_w0, ib, wb)

    occ_comp_w0 = occ_mono_w0.copy()
    if inter_ia_parts:
        ia_inter = np.concatenate(inter_ia_parts)
        ib_inter = np.concatenate(inter_ib_parts)
        dc_i = coords_all[ib_inter] - coords_all[ia_inter]
        d2_i = dc_i[:, 0] * dc_i[:, 0] + dc_i[:, 1] * dc_i[:, 1] + dc_i[:, 2] * dc_i[:, 2]
        ta_i = half_r[ia_inter] + (d2_i - r2_32[ib_inter]) * inv_2r[ia_inter]
        tb_i = -(half_r[ib_inter] + (d2_i - r2_32[ia_inter]) * inv_2r[ib_inter])
        p_i = dc_i @ sp32_pad_t
        wa_i = np.packbits(p_i >= ta_i[:, None], axis=1).view(np.uint64).ravel()
        wb_i = np.packbits(p_i <= tb_i[:, None], axis=1).view(np.uint64).ravel()
        wa_i &= tail_mask
        wb_i &= tail_mask
        np.bitwise_or.at(occ_comp_w0, ia_inter, wa_i)
        np.bitwise_or.at(occ_comp_w0, ib_inter, wb_i)
    else:
        ia_inter = ib_inter = np.empty(0, dtype=np.int32)

    area_scale = radii64 * radii64 * (4.0 * np.pi / n_points)
    atom_mono = (
        n_points - _POPCOUNT_U8[occ_mono_w0.view(np.uint8)].reshape(n_total, 8).sum(axis=1)
    ) * area_scale
    atom_comp = (
        n_points - _POPCOUNT_U8[occ_comp_w0.view(np.uint8)].reshape(n_total, 8).sum(axis=1)
    ) * area_scale

    ownA = heavy_owners_by_chain[0]
    ownB = heavy_owners_by_chain[1]
    L_A = len(aa1_by_chain[0])
    L_B = len(aa1_by_chain[1])
    sasa_mono = [
        np.bincount(ownA, weights=atom_mono[:n_a], minlength=L_A),
        np.bincount(ownB, weights=atom_mono[n_a:], minlength=L_B),
    ]
    sasa_comp = [
        np.bincount(ownA, weights=atom_comp[:n_a], minlength=L_A),
        np.bincount(ownB, weights=atom_comp[n_a:], minlength=L_B),
    ]

    rsa_m: list[np.ndarray] = []
    rsa_c: list[np.ndarray] = []
    dsasa: list[np.ndarray] = []
    deg10: list[np.ndarray] = []

    for c_idx, L in ((0, L_A), (1, L_B)):
        max_asa_arr = np.array([MAX_ASA[aa1] for aa1 in aa1_by_chain[c_idx]], dtype=np.float64)
        sm_arr = sasa_mono[c_idx]
        sc_arr = sasa_comp[c_idx]
        rsa_m.append(np.minimum(1.5, sm_arr / max_asa_arr).astype(np.float32))
        rsa_c.append(np.minimum(1.5, sc_arr / max_asa_arr).astype(np.float32))
        dsasa.append(np.maximum(0.0, sm_arr - sc_arr).astype(np.float32))
        cb_arr = cb_coords_by_chain[c_idx]
        if L > 1:
            cp = cKDTree(cb_arr, leafsize=24, compact_nodes=False, balanced_tree=False).query_pairs(
                10.0, output_type="ndarray"
            )
            cnts = np.bincount(cp.ravel(), minlength=L) if cp.size else np.zeros(L, dtype=np.int32)
            deg10.append(np.clip(cnts, 0, 255).astype(np.int32))
        else:
            deg10.append(np.zeros(L, dtype=np.int32))

    # Inter-chain Cb <= 8.0 A pairs with AABB bounding-box pruning
    cbA, cbB = cb_coords_by_chain[0], cb_coords_by_chain[1]
    cb_lo = np.maximum(cbA.min(axis=0), cbB.min(axis=0)) - np.float32(8.0)
    cb_hi = np.minimum(cbA.max(axis=0), cbB.max(axis=0)) + np.float32(8.0)
    c_inA = np.flatnonzero(
        (cbA[:, 0] >= cb_lo[0])
        & (cbA[:, 0] <= cb_hi[0])
        & (cbA[:, 1] >= cb_lo[1])
        & (cbA[:, 1] <= cb_hi[1])
        & (cbA[:, 2] >= cb_lo[2])
        & (cbA[:, 2] <= cb_hi[2])
    ).astype(np.int32)
    c_inB = np.flatnonzero(
        (cbB[:, 0] >= cb_lo[0])
        & (cbB[:, 0] <= cb_hi[0])
        & (cbB[:, 1] >= cb_lo[1])
        & (cbB[:, 1] <= cb_hi[1])
        & (cbB[:, 2] >= cb_lo[2])
        & (cbB[:, 2] <= cb_hi[2])
    ).astype(np.int32)
    if c_inA.size and c_inB.size:
        cb_pairs = cKDTree(
            cbB[c_inB], leafsize=24, compact_nodes=False, balanced_tree=False
        ).query_ball_point(cbA[c_inA], 8.0)
        pi_cb8 = np.array(
            [c_inA[i_a] for i_a, nbrs in enumerate(cb_pairs) if nbrs for _ in nbrs], dtype=np.int32
        )
        pj_cb8 = np.array(
            [c_inB[j_b] for nbrs in cb_pairs if nbrs for j_b in nbrs], dtype=np.int32
        )
    else:
        pi_cb8 = pj_cb8 = np.empty(0, dtype=np.int32)

    # Inter-chain heavy-atom <= 5.0 A and <= 4.0 A residue pairs
    if ia_inter.size:
        dc_inter64 = (
            coords_all[ib_inter].astype(np.float64) - coords_all[ia_inter].astype(np.float64)
        )
        d2_inter64 = np.einsum("ij,ij->i", dc_inter64, dc_inter64)
        m5 = d2_inter64 <= 25.0
        if np.any(m5):
            ia5 = ia_inter[m5]
            ib5 = ib_inter[m5]
            d2_5 = d2_inter64[m5]
            a_first = ia5 < n_a
            at_a = np.where(a_first, ia5, ib5)
            at_b = np.where(a_first, ib5 - n_a, ia5 - n_a)
            ra5 = ownA[at_a].astype(np.int64)
            rb5 = ownB[at_b].astype(np.int64)
            u5 = np.unique(ra5 * L_B + rb5)
            pi_h5 = (u5 // L_B).astype(np.int32)
            pj_h5 = (u5 % L_B).astype(np.int32)
            m4 = d2_5 <= 16.0
            if np.any(m4):
                u4 = np.unique(ra5[m4] * L_B + rb5[m4])
                pi_h4 = (u4 // L_B).astype(np.int32)
                pj_h4 = (u4 % L_B).astype(np.int32)
            else:
                pi_h4 = pj_h4 = np.empty(0, dtype=np.int32)
        else:
            pi_h5 = pj_h5 = pi_h4 = pj_h4 = np.empty(0, dtype=np.int32)
    else:
        pi_h5 = pj_h5 = pi_h4 = pj_h4 = np.empty(0, dtype=np.int32)

    return {
        "seq_A": seqs[0], "seq_B": seqs[1],
        "rsa_mono_A": rsa_m[0], "rsa_mono_B": rsa_m[1],
        "rsa_comp_A": rsa_c[0], "rsa_comp_B": rsa_c[1],
        "dsasa_A": dsasa[0], "dsasa_B": dsasa[1],
        "cb_deg10_A": deg10[0], "cb_deg10_B": deg10[1],
        "pi_cb8": pi_cb8, "pj_cb8": pj_cb8,
        "pi_h5": pi_h5, "pj_h5": pj_h5,
        "pi_h4": pi_h4, "pj_h4": pj_h4,
    }


def score_interface_conservation(
    residues1: Sequence,
    residues2: Sequence,
    msa1_entry: tuple[Sequence[tuple[str, str]], np.ndarray] | None,
    msa2_entry: tuple[Sequence[tuple[str, str]], np.ndarray] | None,
    *,
    rate4site_bin: str | Path | None = None,
    rate4site_mode: str = "auto",
) -> InterfaceConservationResult:
    """
    Compute pure-NumPy Henikoff-JSD/BLOSUM62 core-enriched interface conservation (``zerotree_jsd_blosum_oring``)
    and optional Rate4Site ConSurf Empirical Bayes (``s6_sig44_lowpack_3dcore_1dslim``)
    for one scored protein interface.

    Returns ``NaN`` fields cleanly when MSAs are unavailable for either chain.
    """
    nan_res = InterfaceConservationResult(float("nan"), float("nan"), float("nan"))
    if msa1_entry is None or msa2_entry is None:
        return nan_res
    recs1, mapA = msa1_entry
    recs2, mapB = msa2_entry
    if not recs1 or not recs2:
        return nan_res

    geom = _extract_two_chain_sasa_and_contacts(residues1, residues2)
    if geom is None:
        return nan_res
    if len(geom["seq_A"]) != len(mapA) or len(geom["seq_B"]) != len(mapB):
        # Re-verify alignment directly against clean protein residue sequence
        remapA = align_struct_seq_to_monomer(geom["seq_A"], recs1[0][1])
        remapB = align_struct_seq_to_monomer(geom["seq_B"], recs2[0][1])
        if remapA is None or remapB is None:
            return nan_res
        mapA, mapB = remapA, remapB

    r4s_bins = resolve_rate4site_binaries(rate4site_bin, mode=rate4site_mode)
    profA = _compute_monomer_profile(recs1, r4s_bins)
    profB = _compute_monomer_profile(recs2, r4s_bins)

    rsa_mA, rsa_mB = geom["rsa_mono_A"], geom["rsa_mono_B"]
    rsa_cA, rsa_cB = geom["rsa_comp_A"], geom["rsa_comp_B"]
    dsA, dsB = geom["dsasa_A"], geom["dsasa_B"]
    deg10A, deg10B = geom["cb_deg10_A"], geom["cb_deg10_B"]

    expA = rsa_mA >= 0.20
    if expA.sum() < 5:
        expA = np.ones(len(rsa_mA), dtype=bool)
    expB = rsa_mB >= 0.20
    if expB.sum() < 5:
        expB = np.ones(len(rsa_mB), dtype=bool)

    neffA = profA["m2_neff_pos"][mapA].astype(np.float32)
    neffB = profB["m2_neff_pos"][mapB].astype(np.float32)
    med_nA = float(np.median(neffA)) if neffA.size else 1.0
    med_nB = float(np.median(neffB)) if neffB.size else 1.0
    neff_min = min(med_nA, med_nB)

    pi_h5, pj_h5 = geom["pi_h5"], geom["pj_h5"]
    pi_h4, pj_h4 = geom["pi_h4"], geom["pj_h4"]
    pi_cb8, pj_cb8 = geom["pi_cb8"], geom["pj_cb8"]
    rA_h5 = np.unique(pi_h5) if pi_h5.size else np.empty(0, dtype=np.int32)
    rB_h5 = np.unique(pj_h5) if pj_h5.size else np.empty(0, dtype=np.int32)

    core_mA = (dsA >= 5.0) & (rsa_cA < 0.07)
    core_mB = (dsB >= 5.0) & (rsa_cB < 0.07)
    rim_mA = (dsA >= 1.0) & (~core_mA)
    rim_mB = (dsB >= 1.0) & (~core_mB)

    # 1. Pure-NumPy Zero-Tree Henikoff JSD + BLOSUM62 core-enriched interface conservation score
    m2_jsd_szA = _surf_z(profA["m2_jsd"][mapA], expA)
    m2_jsd_szB = _surf_z(profB["m2_jsd"][mapB], expB)
    m2_blo_szA = _surf_z(profA["m2_blosum"][mapA], expA)
    m2_blo_szB = _surf_z(profB["m2_blosum"][mapB], expB)

    jsd_intf_A = _safe_mean(m2_jsd_szA[rA_h5], -1.0)
    jsd_intf_B = _safe_mean(m2_jsd_szB[rB_h5], -1.0)
    jsd_core_A = _safe_mean(m2_jsd_szA[core_mA], jsd_intf_A)
    jsd_core_B = _safe_mean(m2_jsd_szB[core_mB], jsd_intf_B)
    jsd_top10_pairs = (
        _safe_top_k(0.5 * (m2_jsd_szA[pi_cb8] + m2_jsd_szB[pj_cb8]), 10, -1.0)
        if pi_cb8.size
        else -1.0
    )
    blosum_min_ab = min(_safe_mean(m2_blo_szA[rA_h5], -1.0), _safe_mean(m2_blo_szB[rB_h5], -1.0))

    dcA = jsd_core_A - jsd_intf_A
    dcB = jsd_core_B - jsd_intf_B
    shrink = max(0.0, neff_min) / (max(0.0, neff_min) + 20.0)
    henikoff_jsd_score = float(
        shrink
        * (
            0.40 * jsd_top10_pairs
            + 0.35 * (0.60 * min(dcA, dcB) + 0.40 * 0.5 * (dcA + dcB))
            + 0.25 * blosum_min_ab
        )
    )

    # 2. Optional Rate4Site Empirical Bayes s6_sig44_lowpack_3dcore_1dslim score
    consurf_evo_score = float("nan")
    if r4s_bins is not None and (profA["m2_has_r4s"] == 1 or profA["m3_has_r4s"] == 1) and (
        profB["m2_has_r4s"] == 1 or profB["m3_has_r4s"] == 1
    ):
        r4s_m2_nA = profA["m2_r4s_norm"][mapA] if profA["m2_has_r4s"] else profA["m3_r4s_norm"][mapA]
        r4s_m2_nB = profB["m2_r4s_norm"][mapB] if profB["m2_has_r4s"] else profB["m3_r4s_norm"][mapB]
        r4s_m3_nA = profA["m3_r4s_norm"][mapA] if profA["m3_has_r4s"] else r4s_m2_nA
        r4s_m3_nB = profB["m3_r4s_norm"][mapB] if profB["m3_has_r4s"] else r4s_m2_nB

        m2_szA = _surf_z(-r4s_m2_nA, expA)
        m2_szB = _surf_z(-r4s_m2_nB, expB)
        m3_szA = _surf_z(-r4s_m3_nA, expA)
        m3_szB = _surf_z(-r4s_m3_nB, expB)
        m2_orA = -np.log(np.maximum(profA["m2_r4s_orig"][mapA], 0.02))
        m2_orB = -np.log(np.maximum(profB["m2_r4s_orig"][mapB], 0.02))

        n_core_A = float(core_mA.sum())
        n_core_B = float(core_mB.sum())
        frac_idr = 0.0
        if rA_h5.size + rB_h5.size > 0:
            frac_idr = float(
                ((deg10A[rA_h5] <= 10).sum() + (deg10B[rB_h5] <= 10).sum())
                / float(rA_h5.size + rB_h5.size)
            )

        cmrA = _safe_mean(m2_szA[core_mA], 0.0) - _safe_mean(m2_szA[rim_mA], 0.0)
        cmrB = _safe_mean(m2_szB[core_mB], 0.0) - _safe_mean(m2_szB[rim_mB], 0.0)
        pmin_h4 = _safe_top_k(np.minimum(m2_szA[pi_h4], m2_szB[pj_h4]), 5, -1.5) if pi_h4.size else -1.5
        orig_core_A = _safe_mean(m2_orA[core_mA], _safe_mean(m2_orA[rA_h5], 0.0))
        orig_core_B = _safe_mean(m2_orB[core_mB], _safe_mean(m2_orB[rB_h5], 0.0))

        islA = _seq_window_contrast(m3_szA, 15)
        islB = _seq_window_contrast(m3_szB, 15)
        idrA_idx = rA_h5[deg10A[rA_h5] <= 11] if rA_h5.size else np.empty(0, dtype=np.int32)
        idrB_idx = rB_h5[deg10B[rB_h5] <= 11] if rB_h5.size else np.empty(0, dtype=np.int32)
        seqwin_A = _safe_top_k(islA[rA_h5], 5, 0.0)
        seqwin_B = _safe_top_k(islB[rB_h5], 5, 0.0)
        idr_mot_A = _safe_top_k(islA[idrA_idx], 5, 0.0)
        idr_mot_B = _safe_top_k(islB[idrB_idx], 5, 0.0)
        m3_neff_A = _safe_mean(profA["m3_neff_pos"][mapA][rA_h5], 1.0)
        m3_neff_B = _safe_mean(profB["m3_neff_pos"][mapB][rB_h5], 1.0)

        gate = min(
            1.0,
            max(
                0.0,
                0.70 / (1.0 + math.exp(-(min(1.0, max(0.0, frac_idr)) - 0.44) / 0.10))
                + 0.30 * math.exp(-min(max(0.0, n_core_A), max(0.0, n_core_B)) / 4.0),
            ),
        )
        glob_term = (
            0.38 * min(cmrA, cmrB)
            + 0.10 * 0.5 * (cmrA + cmrB)
            + 0.24 * pmin_h4
            + 0.18 * min(jsd_core_A, jsd_core_B)
            + 0.10 * min(orig_core_A, orig_core_B)
        )
        loc_shrink = min(
            max(0.0, m3_neff_A) / (max(0.0, m3_neff_A) + 25.0),
            max(0.0, m3_neff_B) / (max(0.0, m3_neff_B) + 25.0),
        )
        slim_term = loc_shrink * (
            0.65 * min(idr_mot_A, idr_mot_B) + 0.35 * (min(seqwin_A, seqwin_B) - 0.50)
        )
        consurf_evo_score = float((1.0 - 0.65 * gate) * glob_term + (0.15 + 0.85 * gate) * slim_term)

    return InterfaceConservationResult(
        henikoff_jsd_score=henikoff_jsd_score,
        consurf_evo_score=consurf_evo_score,
        neff_min=float(neff_min),
        rate4site_failed=bool(profA.get("r4s_failed", 0) or profB.get("r4s_failed", 0)),
    )
