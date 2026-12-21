from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np


AF2_DISTOGRAM_CONTACT_CUTOFF = 8.0
AF_STANDARD_64_BIN_EDGES = np.linspace(2.3125, 21.6875, 63, dtype=float)

AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: idx for idx, aa in enumerate(AA20)}

THREE_TO_ONE = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
    "MSE": "M", "SEC": "C", "PYL": "K", "CSO": "C", "CYX": "C", "CYM": "C",
    "HSD": "H", "HSE": "H", "HSP": "H", "HID": "H", "HIE": "H", "HIP": "H",
    "ASH": "D", "GLH": "E", "LYN": "K", "SEP": "S", "TPO": "T", "PTR": "Y",
    "HYP": "P",
}


def _build_biophysical_pair_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 21x21 -> 0..210 symmetric AA-pair index and fixed biophysical prior tables."""
    pair_idx = np.full((21, 21), 210, dtype=np.int32)
    delta_tight = np.zeros((21, 21), dtype=np.float64)  # d_Cb <= 4.8125 A
    delta_med = np.zeros((21, 21), dtype=np.float64)    # 4.8125 < d_Cb <= 7.9375 A
    w_ext10 = np.zeros((21, 21), dtype=np.float64)      # 7.9375 < d_Cb <= 10.125 A

    k = 0
    for i in range(20):
        for j in range(i, 20):
            pair_idx[i, j] = pair_idx[j, i] = k
            k += 1

            ra, rb = AA20[i], AA20[j]
            s = {ra, rb}
            dt, dm, we = 0.0, 0.0, 0.0

            if ra == "C" and rb == "C":
                dt, dm, we = 1.10, 0.35, 0.00
            elif ra in "DE" and rb in "DE":
                dt, dm, we = -0.95, -0.70, 0.00
            elif ra in "KR" and rb in "KR":
                if ra == "R" and rb == "R":
                    dt, dm, we = -0.75, -0.50, 0.00
                else:
                    dt, dm, we = -0.85, -0.65, 0.00
            elif (ra in "RK" and rb in "DE") or (rb in "RK" and ra in "DE"):
                dt, dm, we = 0.35, 0.60, 0.25
            elif (ra == "H" and rb in "DE") or (rb == "H" and ra in "DE"):
                dt, dm, we = 0.20, 0.30, 0.10
            elif (ra in "RK" and rb in "WYF") or (rb in "RK" and ra in "WYF"):
                if "R" in s:
                    dt, dm, we = 0.30, 0.65, 0.30
                else:
                    dt, dm, we = 0.20, 0.45, 0.20
            elif ra in "FYW" and rb in "FYW":
                dt, dm, we = 0.25, 0.70, 0.30
            elif (ra == "H" and rb in "FYW") or (rb == "H" and ra in "FYW"):
                dt, dm, we = 0.15, 0.35, 0.15
            elif (ra in "LIVM" and rb in "LIVMFYW") or (rb in "LIVM" and ra in "LIVMFYW"):
                dt, dm = 0.45, 0.55
                we = 0.15 if (ra in "FYW" or rb in "FYW") else 0.05
            elif ra in "GP" and rb in "GP":
                dt, dm, we = -0.55, -0.55, 0.00
            elif (ra == "P" and rb in "WYF") or (rb == "P" and ra in "WYF"):
                dt, dm, we = 0.10, 0.15, 0.05
            elif ra == "G" or rb == "G":
                dt, dm, we = -0.30, -0.30, 0.00
            elif ra == "P" or rb == "P":
                dt, dm, we = -0.25, -0.25, 0.00
            elif (ra in "AC" and rb in "LIVMFYW") or (rb in "AC" and ra in "LIVMFYW"):
                dt, dm, we = 0.25, 0.25, 0.00
            elif ra in "AC" and rb in "AC":
                dt, dm, we = 0.20, 0.15, 0.00
            elif (ra in "STNQ" and rb in "STNQDEKRHYW") or (rb in "STNQ" and ra in "STNQDEKRHYW"):
                dt, dm, we = 0.10, 0.15, 0.00

            delta_tight[i, j] = delta_tight[j, i] = dt
            delta_med[i, j] = delta_med[j, i] = dm
            w_ext10[i, j] = w_ext10[j, i] = we

    return pair_idx, delta_tight, delta_med, w_ext10


PAIR_IDX_21, DELTA_TIGHT, DELTA_MED, W_EXT10 = _build_biophysical_pair_tables()


@lru_cache(maxsize=4)
def _load_frozen_nb_llr(backend: str | None) -> np.ndarray | None:
    import gzip
    pkg_dir = Path(__file__).resolve().parent
    gz_path = pkg_dir / "meta_score_v4_params.json.gz"
    json_path = pkg_dir / "meta_score_v4_params.json"
    try:
        if gz_path.is_file():
            with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
                payload = json.load(fh)
        elif json_path.is_file():
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        else:
            return None
    except (OSError, ValueError):
        return None
    models = payload.get("frozen_models") or {}
    b_key = (backend or "").strip().lower()
    if b_key not in models:
        b_key = "pooled"
    raw = models.get(b_key, {}).get("naive_bayes_top10_llr_211")
    if not raw:
        raw = models.get("pooled", {}).get("naive_bayes_top10_llr_211")
    if not raw or len(raw) != 211:
        return None
    return np.asarray(raw, dtype=np.float64)


def contact_probs_from_distogram(
    logits,
    bin_edges,
    contact_cutoff: float = AF2_DISTOGRAM_CONTACT_CUTOFF,
) -> np.ndarray:
    """
    Convert AlphaFold distogram logits into P(distance < contact_cutoff).

    AlphaFold distogram ``bin_edges`` are the finite upper bin boundaries and
    the final logit is the overflow bin above the last boundary. The bin mask
    mirrors AlphaPulldown diagnostics: upper bounds are filtered with a strict
    distance cutoff, clipped to the 3-20 A range used for contact maps.
    """
    logits_arr = np.asarray(logits)
    if not np.issubdtype(logits_arr.dtype, np.floating):
        logits_arr = logits_arr.astype(np.float32)
    edges = np.asarray(bin_edges, dtype=float).ravel()

    if logits_arr.ndim != 3:
        raise ValueError(f"distogram logits must be 3D, got shape {logits_arr.shape}")
    if edges.size != logits_arr.shape[-1] - 1:
        raise ValueError(
            "distogram bin_edges length must be one less than logits bins "
            f"(got {edges.size} edges for {logits_arr.shape[-1]} bins)"
        )

    clipped_cutoff = float(np.clip(float(contact_cutoff), 3.0, 20.0))
    upper_bounds = np.concatenate([edges, np.array([np.inf], dtype=float)])
    contact_bins = upper_bounds < clipped_cutoff
    if not np.any(contact_bins):
        contact_bins[0] = True

    n_rows, n_cols, _ = logits_arr.shape
    out = np.empty((n_rows, n_cols), dtype=np.float64)
    chunk = 256
    for start in range(0, n_rows, chunk):
        stop = min(start + chunk, n_rows)
        sl = logits_arr[start:stop]
        shifted = sl - np.nanmax(sl, axis=-1, keepdims=True)
        exp_logits = np.exp(shifted, out=shifted)
        numerator = np.sum(exp_logits[..., contact_bins], axis=-1, dtype=np.float64)
        denominator = np.sum(exp_logits, axis=-1, dtype=np.float64)
        out[start:stop] = numerator / denominator
    return out


def distogram_shells_from_logits(
    logits,
    bin_edges=None,
    *,
    contact_cutoff: float = AF2_DISTOGRAM_CONTACT_CUTOFF,
    chunk_rows: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract multi-shell distogram probabilities in one memory-safe chunked softmax pass:
      - ``p_cp8``   : P(d < contact_cutoff; default < 8.0 A, bins 0..18)
      - ``p_tight`` : P(d <= 4.85 A; bins 0..8)
      - ``p_med``   : P(4.85 < d < contact_cutoff; bins 9..18)
      - ``p_ext10`` : P(contact_cutoff <= d <= 10.15 A; bins 19..25)
    """
    logits_arr = np.asarray(logits)
    if not np.issubdtype(logits_arr.dtype, np.floating):
        logits_arr = logits_arr.astype(np.float32)
    if logits_arr.ndim != 3:
        raise ValueError(f"distogram logits must be 3D, got shape {logits_arr.shape}")

    n_bins = logits_arr.shape[-1]
    if bin_edges is None:
        if n_bins != 64:
            raise ValueError(f"bin_edges required unless distogram has 64 bins, got {n_bins}")
        edges = AF_STANDARD_64_BIN_EDGES
    else:
        edges = np.asarray(bin_edges, dtype=float).ravel()
        if edges.size != n_bins - 1:
            raise ValueError(
                "distogram bin_edges length must be one less than logits bins "
                f"(got {edges.size} edges for {n_bins} bins)"
            )

    clipped_cutoff = float(np.clip(float(contact_cutoff), 3.0, 20.0))
    upper_bounds = np.concatenate([edges, np.array([np.inf], dtype=float)])
    cp8_mask = upper_bounds < clipped_cutoff
    if not np.any(cp8_mask):
        cp8_mask[0] = True
    tight_mask = cp8_mask & (upper_bounds <= 4.85)
    if not np.any(tight_mask):
        tight_mask[0] = True
    med_mask = cp8_mask & (~tight_mask)
    ext10_mask = (~cp8_mask) & (upper_bounds <= 10.15)

    n_rows, n_cols, _ = logits_arr.shape
    p_cp8 = np.empty((n_rows, n_cols), dtype=np.float64)
    p_tight = np.empty((n_rows, n_cols), dtype=np.float32)
    p_med = np.empty((n_rows, n_cols), dtype=np.float32)
    p_ext10 = np.empty((n_rows, n_cols), dtype=np.float32)

    step = max(1, int(chunk_rows))
    for start in range(0, n_rows, step):
        stop = min(start + step, n_rows)
        sl = logits_arr[start:stop]
        shifted = sl - np.nanmax(sl, axis=-1, keepdims=True)
        exp_logits = np.exp(shifted, out=shifted)
        denom = np.sum(exp_logits, axis=-1, dtype=np.float64)
        inv_z = 1.0 / denom
        p_cp8[start:stop] = np.sum(exp_logits[..., cp8_mask], axis=-1, dtype=np.float64) * inv_z
        p_tight[start:stop] = (np.sum(exp_logits[..., tight_mask], axis=-1, dtype=np.float64) * inv_z).astype(np.float32)
        p_med[start:stop] = (np.sum(exp_logits[..., med_mask], axis=-1, dtype=np.float64) * inv_z).astype(np.float32)
        p_ext10[start:stop] = (np.sum(exp_logits[..., ext10_mask], axis=-1, dtype=np.float64) * inv_z).astype(np.float32)

    return p_cp8, p_tight, p_med, p_ext10


def symmetrize_contact_probs(matrix) -> tuple[np.ndarray, float]:
    """
    Return a symmetrized contact-probability matrix and max asymmetry.

    The contact relation is undirected. AF3 native contact_probs and AF2
    distogram logits should already be symmetric, but averaging makes downstream
    interface summaries robust to tiny numerical or exporter differences.
    """
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"contact probability matrix must be square, got {arr.shape}")

    forward, reverse = np.isfinite(arr), np.isfinite(arr.T)
    both = forward & reverse
    max_delta = float(np.max(np.abs(arr[both] - arr.T[both]))) if np.any(both) else 0.0

    sym = np.full(arr.shape, np.nan, dtype=float)
    sym[both] = 0.5 * (arr[both] + arr.T[both])
    sym[forward & ~reverse] = arr[forward & ~reverse]
    sym[reverse & ~forward] = arr.T[reverse & ~forward]
    return sym, max_delta


def _symmetrized_interchain_block(matrix, idx1_arr: np.ndarray, idx2_arr: np.ndarray) -> np.ndarray | None:
    if matrix is None or idx1_arr.size == 0 or idx2_arr.size == 0:
        return None
    arr = np.asarray(matrix, dtype=np.float64)
    try:
        ab = arr[np.ix_(idx1_arr, idx2_arr)]
        ba_t = arr[np.ix_(idx2_arr, idx1_arr)].T
    except IndexError:
        return None
    f_ab, f_ba = np.isfinite(ab), np.isfinite(ba_t)
    both = f_ab & f_ba
    if not np.any(f_ab | f_ba):
        return None
    out = np.full(ab.shape, np.nan, dtype=np.float64)
    out[both] = 0.5 * (ab[both] + ba_t[both])
    out[f_ab & ~f_ba] = ab[f_ab & ~f_ba]
    out[f_ba & ~f_ab] = ba_t[f_ba & ~f_ab]
    return out


def _topk_mean(values_2d: np.ndarray, k: int = 10) -> float:
    flat = values_2d.ravel()
    flat = flat[np.isfinite(flat)]
    n = flat.size
    if n == 0:
        return float("nan")
    if n <= k:
        return float(np.mean(flat, dtype=np.float64))
    part = np.partition(flat, n - k)[n - k :]
    return float(np.mean(part, dtype=np.float64))


def summarize_contact_prob_block(
    matrix,
    idx1,
    idx2,
    *,
    top_n: int = 10,
) -> tuple[float, float, float]:
    """Return max, top-N mean, and expected contacts for one inter-chain block."""
    missing = (float("nan"),) * 3
    if matrix is None:
        return missing

    idx1_arr = np.asarray(idx1, dtype=int)
    idx2_arr = np.asarray(idx2, dtype=int)
    if idx1_arr.size == 0 or idx2_arr.size == 0:
        return missing

    try:
        vals = np.asarray(matrix, dtype=float)[np.ix_(idx1_arr, idx2_arr)].ravel()
    except IndexError:
        return missing

    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return missing

    max_prob = float(np.max(vals))
    n = min(int(top_n), vals.size)
    top_vals = np.partition(vals, vals.size - n)[-n:]
    top_mean = float(np.mean(top_vals))
    expected_contacts = float(np.sum(vals))
    return max_prob, top_mean, expected_contacts


def compute_actifptm_pgated(
    pae_matrix,
    contact_prob_matrix,
    idx1,
    idx2,
) -> float:
    """
    Peak-contact-probability-gated Actual Interface pTM (``actifptm_pgated``;
    Varga, Ovchinnikov & Schueler-Furman, Bioinformatics 2025, btaf107).

    Weights expected pairwise TM-score ``1 / (1 + (PAE_ij / d0(L_AB))^2)`` across
    the inter-chain residue block by predicted contact probability ``P(d_Cb < 8 A)``
    and multiplies the best interface residue's weighted TM by ``max_{i,j} P_ij``
    so low-probability background rows cannot inflate decoy interfaces.
    Returns ``NaN`` when contact probabilities are unavailable.
    """
    if pae_matrix is None or contact_prob_matrix is None:
        return float("nan")
    idx1_arr = np.asarray(idx1, dtype=int)
    idx2_arr = np.asarray(idx2, dtype=int)
    if idx1_arr.size == 0 or idx2_arr.size == 0:
        return float("nan")

    w_12 = _symmetrized_interchain_block(contact_prob_matrix, idx1_arr, idx2_arr)
    if w_12 is None:
        return float("nan")
    w_12 = np.where(np.isfinite(w_12), np.clip(w_12, 0.0, 1.0), 0.0)
    max_p = float(np.max(w_12)) if w_12.size else 0.0
    if max_p <= 0.0:
        return 0.0

    l_pair = max(int(idx1_arr.size + idx2_arr.size), 19)
    d0 = 1.24 * ((l_pair - 15.0) ** (1.0 / 3.0)) - 1.8

    pae_arr = np.asarray(pae_matrix, dtype=np.float64)
    t_12 = 1.0 / (1.0 + (pae_arr[np.ix_(idx1_arr, idx2_arr)] / d0) ** 2)
    t_21 = 1.0 / (1.0 + (pae_arr[np.ix_(idx2_arr, idx1_arr)] / d0) ** 2)

    row_1 = np.sum(t_12 * (w_12 / (1e-8 + np.sum(w_12, axis=1, keepdims=True))), axis=1)
    w_21 = w_12.T
    row_2 = np.sum(t_21 * (w_21 / (1e-8 + np.sum(w_21, axis=1, keepdims=True))), axis=1)
    actifptm_probs = max(float(np.max(row_1)), float(np.max(row_2)))
    return float(max_p * actifptm_probs)


def _residues_to_aa_indices(residues: Sequence) -> np.ndarray:
    out = np.full(len(residues), 20, dtype=np.int32)
    for k, res in enumerate(residues):
        rname = res.get_resname().strip().upper()
        aa1 = THREE_TO_ONE.get(rname, "X")
        out[k] = AA_TO_IDX.get(aa1, 20)
    return out


def summarize_typed_distogram_block(
    contact_prob_matrix,
    idx1,
    idx2,
    residues1: Sequence,
    residues2: Sequence,
    *,
    p_tight_matrix=None,
    p_med_matrix=None,
    p_ext10_matrix=None,
    backend: str | None = None,
    llr_211: Sequence[float] | None = None,
    top_n: int = 10,
) -> tuple[float, float]:
    """
    Compute ``(bayesian_prior_cp, naive_bayes_top10_cp)`` for one protein interface:
      1. ``bayesian_prior_cp``: parameter-free biophysical prior posterior contact
         probability across short (<4.85 A), medium (4.85-8.0 A), and long-sidechain
         (8.0-10.15 A) distogram shells, seamlessly falling back to the <8 A prior
         update when only 2D ``contact_probs`` is available.
      2. ``naive_bayes_top10_cp``: 210-amino-acid-pair hierarchical Empirical-Bayes
         log-likelihood-ratio update over the top-64 candidate interface pairs.
    """
    missing = (float("nan"), float("nan"))
    if contact_prob_matrix is None:
        return missing

    idx1_arr = np.asarray(idx1, dtype=int)
    idx2_arr = np.asarray(idx2, dtype=int)
    if (
        idx1_arr.size == 0
        or idx2_arr.size == 0
        or len(residues1) != idx1_arr.size
        or len(residues2) != idx2_arr.size
    ):
        return missing

    aa_a = _residues_to_aa_indices(residues1)
    aa_b = _residues_to_aa_indices(residues2)
    # Require protein residues on both sides (nucleic-acid-only chains map entirely to 20).
    if np.all(aa_a == 20) or np.all(aa_b == 20):
        return missing

    p_cp8 = _symmetrized_interchain_block(contact_prob_matrix, idx1_arr, idx2_arr)
    if p_cp8 is None:
        return missing

    dt_mat = DELTA_TIGHT[aa_a[:, None], aa_b[None, :]]
    dm_mat = DELTA_MED[aa_a[:, None], aa_b[None, :]]

    p_tight = _symmetrized_interchain_block(p_tight_matrix, idx1_arr, idx2_arr)
    p_med = _symmetrized_interchain_block(p_med_matrix, idx1_arr, idx2_arr)
    p_ext10 = _symmetrized_interchain_block(p_ext10_matrix, idx1_arr, idx2_arr)

    if p_tight is not None and p_med is not None:
        # Self-consistent <8 A probability from the 64-bin distogram shells
        # (AF3 confidences.json rounds contact_probs to 2 decimals, e.g. 0.00 when p_tight+p_med=0.004).
        p_cp8_base = np.clip(p_tight + p_med, 0.0, 1.0)
        if p_ext10 is not None:
            we_mat = W_EXT10[aa_a[:, None], aa_b[None, :]]
            p_ext_contrib = we_mat * p_ext10
        else:
            p_ext_contrib = 0.0
        p_eff = np.clip(p_cp8_base + p_ext_contrib, 0.0, 1.0 - 1e-6)
        delta = np.clip(
            (p_tight * dt_mat + (p_med + p_ext_contrib) * dm_mat) / (p_eff + 1e-8),
            -20.0,
            20.0,
        )
        lr = np.exp(delta)
        p_bayes = (lr * p_eff) / (lr * p_eff + (1.0 - p_eff))
        rank_flat = (p_cp8_base + (0.35 * p_ext10 if p_ext10 is not None else 0.0)).ravel()
    else:
        # 2D <8 A contact_probs fallback (e.g. AF3 confidences.json without 64-bin .npz)
        p_cp8_base = p_cp8
        p_cp8_c = np.clip(p_cp8_base, 0.0, 1.0 - 1e-6)
        delta8 = 0.25 * dt_mat + 0.75 * dm_mat
        lr8 = np.exp(delta8)
        p_bayes = (lr8 * p_cp8_c) / (lr8 * p_cp8_c + (1.0 - p_cp8_c))
        rank_flat = p_cp8_base.ravel()

    bayes_prior_score = _topk_mean(p_bayes, int(top_n))

    llr_arr = np.asarray(llr_211, dtype=np.float64) if llr_211 is not None else _load_frozen_nb_llr(backend)
    if llr_arr is None or llr_arr.size != 211:
        return bayes_prior_score, float("nan")

    rank_clean = np.where(np.isfinite(rank_flat), rank_flat, -1.0)
    k_cand = min(64, rank_clean.size)
    if rank_clean.size > k_cand:
        cand_idx = np.argpartition(rank_clean, rank_clean.size - k_cand)[-k_cand:]
    else:
        cand_idx = np.arange(rank_clean.size)

    ia, ib = np.unravel_index(cand_idx, p_cp8_base.shape)
    p8_sub = p_cp8_base[ia, ib]
    fin = np.isfinite(p8_sub)
    if not np.any(fin):
        return bayes_prior_score, float("nan")

    pidx_sub = PAIR_IDX_21[aa_a[ia[fin]], aa_b[ib[fin]]]
    lr_emp = np.exp(llr_arr[pidx_sub])
    p8_c = np.clip(p8_sub[fin], 0.0, 1.0 - 1e-6)
    post = (lr_emp * p8_c) / (lr_emp * p8_c + (1.0 - p8_c))
    n_k = min(int(top_n), post.size)
    top_post = np.partition(post, post.size - n_k)[-n_k:] if post.size > n_k else post
    nb_top10_score = float(np.mean(top_post, dtype=np.float64))
    return bayes_prior_score, nb_top10_score
