from __future__ import annotations

import numpy as np


AF2_DISTOGRAM_CONTACT_CUTOFF = 8.0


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
    AlphaJudge 2D PAE-matrix approximation to contact-weighted Actual Interface pTM
    (``actifptm_pgated``), inspired by Varga, Ovchinnikov & Schueler-Furman
    (Bioinformatics 2025, btaf107).

    Evaluates the TM kernel ``1 / (1 + (PAE_ij / d0(L_AB))^2)`` on the 2D mean PAE
    matrix (rather than integrating over raw 64-bin PAE logits, which are omitted by
    AF3 ``confidences.json`` and standard AF2 outputs), weights rows by symmetrized
    inter-chain contact probabilities ``P(d_Cb < 8 A)``, and multiplies the best
    interface residue's weighted TM by ``max_{i,j} P_ij`` so low-probability
    background rows cannot inflate decoy interfaces.
    Returns ``NaN`` when PAE or contact probabilities are unavailable.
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
