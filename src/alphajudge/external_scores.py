"""Optional external structural scorers: Foldseek-Multimer and VoroIF-GNN-v2."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from functools import lru_cache
import importlib.util
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

logger = logging.getLogger(__name__)

_MSE_TO_STD = {"MSE": "MET", "SEC": "CYS", "PYL": "LYS"}

V2_RAW_COLS_TO_COEFF = (
    "adjacency", "boundary", "VE", "VESSa", "VESSb", "MVE", "MVESSa", "MVESSb",
    "AKBP_kbp1_obs_pdb_aa", "AKBP_kbp1_exp_pdb_aa", "AKBP_kbp1_pdb_aa",
    "AKBP_kbp2_obs_pdb_aa", "AKBP_kbp2_exp_pdb_aa", "AKBP_kbp2_pdb_aa",
    "AKBP_kbp1_obs_pdb_rr", "AKBP_kbp1_exp_pdb_rr", "AKBP_kbp1_pdb_rr",
    "AKBP_kbp2_obs_pdb_rr", "AKBP_kbp2_exp_pdb_rr", "AKBP_kbp2_pdb_rr",
    "AKBP_kbp2_obs_pdb_rrfaa", "AKBP_kbp2_exp_pdb_rrfaa", "AKBP_kbp2_pdb_rrfaa",
    "AKBP_kbp1_obs_idp_rr", "AKBP_kbp1_exp_idp_rr", "AKBP_kbp1_idp_rr",
    "AKBP_kbp2_obs_idp_rr", "AKBP_kbp2_exp_idp_rr", "AKBP_kbp2_idp_rr",
    "AKBP_kbp1_obs_revoromqa_aa", "AKBP_kbp1_exp_revoromqa_aa", "AKBP_kbp1_revoromqa_aa",
    "AKBP_kbp1_obs_pdb_aa_solvated", "AKBP_kbp1_exp_pdb_aa_solvated", "AKBP_kbp1_pdb_aa_solvated",
    "AKBP_kbp2_obs_pdb_aa_solvated", "AKBP_kbp2_exp_pdb_aa_solvated", "AKBP_kbp2_pdb_aa_solvated",
    "AKBP_kbp1_obs_pdb_rr_solvated", "AKBP_kbp1_exp_pdb_rr_solvated", "AKBP_kbp1_pdb_rr_solvated",
    "AKBP_kbp2_obs_pdb_rr_solvated", "AKBP_kbp2_exp_pdb_rr_solvated", "AKBP_kbp2_pdb_rr_solvated",
    "AKBP_kbp2_obs_pdb_rrfaa_solvated", "AKBP_kbp2_exp_pdb_rrfaa_solvated", "AKBP_kbp2_pdb_rrfaa_solvated",
    "AKBP_kbp1_obs_idp_rr_solvated", "AKBP_kbp1_exp_idp_rr_solvated", "AKBP_kbp1_idp_rr_solvated",
    "AKBP_kbp2_obs_idp_rr_solvated", "AKBP_kbp2_exp_idp_rr_solvated", "AKBP_kbp2_idp_rr_solvated",
    "AKBP_kbp1_obs_revoromqa_aa_solvated", "AKBP_kbp1_exp_revoromqa_aa_solvated", "AKBP_kbp1_revoromqa_aa_solvated",
)

V2_LINK_COLS = ("edge_value", "angle_value", "self_edge_value", "self_angle_value")

V2_AREA_MEAN = 11.319268357067
V2_AREA_SD = 9.53314111525015
V2_GOOD_MEAN = -4.84478461812419
V2_GOOD_SD = 44.1986710154664


def _atom_is_hydrogen(atom) -> bool:
    elem = (getattr(atom, "element", "") or "").strip().upper()
    if elem == "H":
        return True
    name = atom.id.strip().upper()
    return name.startswith("H") and elem not in {"HG", "HF", "HO", "HE"}


def write_two_chain_interface_pdb(
    residues1: Sequence,
    residues2: Sequence,
    out_pdb: str | Path,
) -> bool:
    """Export two interface chains as a standardized 2-chain (``A``, ``B``) heavy-atom PDB."""
    out_path = Path(out_pdb)
    lines: list[str] = []
    serial = 0
    chain_counts = [0, 0]

    for idx_c, (cid, chain_residues) in enumerate((("A", residues1), ("B", residues2))):
        r_seq = 0
        for residue in chain_residues:
            hetflag = residue.id[0].strip()
            raw_rn = residue.get_resname().strip().upper()
            resname = _MSE_TO_STD.get(raw_rn, raw_rn)
            if hetflag != "" and raw_rn not in _MSE_TO_STD:
                continue
            res_atoms = [
                atom
                for atom in residue
                if getattr(atom, "altloc", " ") in (" ", "", "A") and not _atom_is_hydrogen(atom)
            ]
            if not res_atoms:
                continue
            r_seq += 1
            chain_counts[idx_c] += 1
            rseq_mod = r_seq if r_seq <= 9999 else (r_seq % 10000)
            for atom in res_atoms:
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
                    f"ATOM  {serial_mod:5d} {atom_field} {resname[:3]:>3s} {cid}{rseq_mod:4d}    "
                    f"{float(xyz[0]):8.3f}{float(xyz[1]):8.3f}{float(xyz[2]):8.3f}"
                    f"{occ:6.2f}{bfac:6.2f}          {elem[:2]:>2s}\n"
                )
        lines.append("TER\n")

    if chain_counts[0] == 0 or chain_counts[1] == 0:
        return False
    lines.append("END\n")
    out_path.write_text("".join(lines))
    return True


# ---------------------------------------------------------------------------
# Foldseek-Multimer (`fs_multimer_remote_cotm`)
# ---------------------------------------------------------------------------

def resolve_foldseek_db_prefix(db_path: str | Path) -> Path:
    """Resolve a Foldseek database prefix from either ``/dir/pdb`` or ``/dir``."""
    p = Path(db_path).expanduser().resolve()
    if Path(f"{p}.dbtype").is_file():
        return p
    if p.is_dir():
        dbtypes = sorted(
            cand for cand in p.glob("*.dbtype")
            if not any(
                cand.stem.endswith(suf)
                for suf in ("_ca", "_ss", "_h", "_aln", "_seq", "_pad")
            )
        )
        if (p / "pdb.dbtype").is_file():
            return p / "pdb"
        if len(dbtypes) == 1:
            return p / dbtypes[0].stem
    raise FileNotFoundError(
        f"Foldseek database not found at {db_path!r} (expected <prefix>.dbtype). "
        "Download one with: foldseek databases PDB /path/to/pdb_db/pdb /tmp/fs_tmp"
    )


def resolve_foldseek_binary(foldseek_bin: str | Path | None = None) -> Path:
    cand = str(foldseek_bin or os.environ.get("ALPHAJUDGE_FOLDSEEK_BIN") or "foldseek").strip()
    p = Path(cand)
    if p.is_file() and os.access(p, os.X_OK):
        return p.resolve()
    which_p = shutil.which(cand)
    if which_p:
        return Path(which_p).resolve()
    raise FileNotFoundError(
        f"Foldseek executable not found ({cand!r}). Install Foldseek (>= v9/v10 with "
        "easy-multimersearch) on PATH or pass --foldseek-bin."
    )


def parse_foldseek_multimer_hits_for_remote_cotm(
    hits_tsv: Path,
    query_ids: Sequence[str],
    *,
    report_tsv: Path | None = None,
    max_fident: float = 0.25,
) -> dict[str, float]:
    """
    Compute ``fs_multimer_remote_cotm`` (2nd-chain rigid-body co-superposition excess
    weighted by ``prob_A * prob_B * log1p(min(bits_A, bits_B))`` across remote PDB
    complex hits with ``fident_A <= 0.25`` and ``fident_B <= 0.25``).
    """
    qid_set = set(query_ids)
    scores: dict[str, float] = {qid: 0.0 for qid in query_ids}
    if not hits_tsv.is_file():
        raise FileNotFoundError(f"Foldseek multimer hits TSV missing: {hits_tsv}")
    if hits_tsv.stat().st_size == 0:
        return scores

    report_chains: dict[tuple[str, int], list[str]] = {}
    rep_path = report_tsv if report_tsv is not None else Path(str(hits_tsv) + "_report")
    if rep_path.is_file():
        with rep_path.open(errors="replace") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 9:
                    try:
                        aid = int(parts[8])
                    except ValueError:
                        continue
                    t_chs = [x.strip() for x in parts[3].split(",") if x.strip()]
                    report_chains[(parts[0], aid)] = t_chs

    grouped: dict[tuple[str, int], dict[str, tuple]] = defaultdict(dict)
    corrupt_qids: set[str] = set()
    unattributed_corrupt = 0
    non_empty_lines = 0
    parsed_lines = 0
    with hits_tsv.open(errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            non_empty_lines += 1
            p = line.rstrip("\n").split("\t")
            qf = p[0] if p else ""
            if qf.endswith("_A"):
                cand_qid, qch = qf[:-2], "A"
            elif qf.endswith("_B"):
                cand_qid, qch = qf[:-2], "B"
            else:
                cand_qid, qch = "", ""

            if len(p) < 24 or not qch:
                if cand_qid in qid_set:
                    corrupt_qids.add(cand_qid)
                else:
                    unattributed_corrupt += 1
                continue
            try:
                aid = int(p[11])
                rec = (
                    p[1],            # 0: target
                    float(p[2]),     # 1: fident
                    float(p[5]),     # 2: bits
                    float(p[7]),     # 3: qtmscore
                    float(p[9]),     # 4: complexqtmscore
                    int(p[15]),      # 5: qlen
                    float(p[17]),    # 6: prob
                )
            except (ValueError, IndexError):
                if cand_qid in qid_set:
                    corrupt_qids.add(cand_qid)
                else:
                    unattributed_corrupt += 1
                continue
            parsed_lines += 1
            if cand_qid not in qid_set:
                continue
            prev = grouped[(cand_qid, aid)].get(qch)
            if prev is None or rec[2] > prev[2]:
                grouped[(cand_qid, aid)][qch] = rec
    if non_empty_lines > 0 and parsed_lines == 0:
        raise ValueError(
            f"Malformed Foldseek multimer hits TSV (0 valid rows out of {non_empty_lines}): {hits_tsv}"
        )
    if unattributed_corrupt > 0:
        logger.warning(
            "Foldseek TSV %s contained %d unattributed malformed row(s); marking batch scores NaN",
            hits_tsv,
            unattributed_corrupt,
        )
        return {qid: float("nan") for qid in query_ids}

    for (qid, aid), ch_dict in grouped.items():
        if "A" not in ch_dict or "B" not in ch_dict:
            continue
        ra, rb = ch_dict["A"], ch_dict["B"]
        if ra[0] == rb[0]:
            continue
        if (qid, aid) in report_chains:
            t_chs = report_chains[(qid, aid)]
            if len(t_chs) < 2 or len(set(t_chs)) < 2:
                continue

        fid_a = ra[1] / 100.0 if ra[1] > 1.0001 else ra[1]
        fid_b = rb[1] / 100.0 if rb[1] > 1.0001 else rb[1]
        if fid_a > max_fident or fid_b > max_fident:
            continue

        c_qtm = max(0.0, 0.5 * (ra[4] + rb[4]))
        prob_ab = max(0.0, ra[6]) * max(0.0, rb[6])
        min_bits = max(0.0, min(ra[2], rb[2]))
        la, lb = max(1, ra[5]), max(1, rb[5])
        tot_cpx_res = (la + lb) * c_qtm
        max_single_res = 1.05 * max(la * ra[3], lb * rb[3])
        co_tm = max(0.0, min(1.0, (tot_cpx_res - max_single_res) / min(la, lb)))
        s_cotm = float(co_tm * prob_ab * math.log1p(min_bits))
        if s_cotm > scores[qid]:
            scores[qid] = s_cotm

    for bad_q in corrupt_qids:
        logger.warning("Foldseek TSV %s had malformed row(s) for query %s; returning NaN", hits_tsv, bad_q)
        scores[bad_q] = float("nan")

    return scores


def score_foldseek_multimer_interfaces(
    items: Sequence[tuple[str, Sequence, Sequence]],
    foldseek_pdb_db: str | Path,
    *,
    foldseek_bin: str | Path | None = None,
    threads: int = 1,
) -> dict[str, float]:
    """Batch-score ``(key, residues1, residues2)`` interfaces with ``foldseek easy-multimersearch``."""
    if not items:
        return {}
    db_prefix = resolve_foldseek_db_prefix(foldseek_pdb_db)
    fs_exe = resolve_foldseek_binary(foldseek_bin)

    out: dict[str, float] = {key: float("nan") for key, _, _ in items}
    with tempfile.TemporaryDirectory(prefix="aj_foldseek_") as td_str:
        td = Path(td_str)
        q_dir = td / "queries"
        q_dir.mkdir()
        qid_to_key: dict[str, str] = {}
        for idx, (key, res1, res2) in enumerate(items):
            qid = f"q{idx:06d}"
            if write_two_chain_interface_pdb(res1, res2, q_dir / f"{qid}.pdb"):
                qid_to_key[qid] = key

        if not qid_to_key:
            return out

        hits_tsv = td / "multimer_hits.tsv"
        search_tmp = td / "tmp_search"
        cmd = [
            str(fs_exe),
            "easy-multimersearch",
            str(q_dir),
            str(db_prefix),
            str(hits_tsv),
            str(search_tmp),
            "--threads", str(max(1, int(threads))),
            "-s", "7.5",
            "--max-seqs", "1000",
            "-e", "10.0",
            "--min-assigned-chains-ratio", "0.99",
            "--monomer-include-mode", "1",
            "--multimer-report-mode", "1",
            "--remove-tmp-files", "1",
            "--format-output",
            "query,target,fident,alnlen,evalue,bits,alntmscore,qtmscore,ttmscore,"
            "complexqtmscore,complexttmscore,complexassignid,lddt,qcov,tcov,"
            "qlen,tlen,prob,rmsd,nident,qstart,qend,tstart,tend",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"foldseek easy-multimersearch failed (exit {proc.returncode}): "
                f"{(proc.stderr or proc.stdout or '').strip()[-500:]}"
            )
        parsed = parse_foldseek_multimer_hits_for_remote_cotm(hits_tsv, list(qid_to_key))
        for qid, val in parsed.items():
            out[qid_to_key[qid]] = float(val)
    return out


# ---------------------------------------------------------------------------
# VoroIF-GNN-v2 (`voroif_top30_pcad`, optional `alphajudge[voroif]`)
# ---------------------------------------------------------------------------

def resolve_voroif_app_dir(voroif_dir: str | Path | None = None) -> Path | None:
    """Locate ``voroif-gnn-v2-app`` bundle directory, or return ``None`` if unavailable."""
    cand_strs = []
    if voroif_dir:
        cand_strs.append(str(voroif_dir).strip())
    env_dir = os.environ.get("ALPHAJUDGE_VOROIF_DIR", "").strip()
    if env_dir:
        cand_strs.append(env_dir)

    which_bin = shutil.which("voronota-js-fast-iface-data-graph-v2")
    if which_bin:
        cand_strs.append(str(Path(which_bin).resolve().parent))

    for c in cand_strs:
        p = Path(c).expanduser().resolve()
        if p.is_file() and p.name == "voronota-js-fast-iface-data-graph-v2":
            p = p.parent
        if (
            (p / "voronota-js-fast-iface-data-graph-v2").is_file()
            and (p / "statistical_data/voromqalike_area_kbps_raw").is_file()
            and (p / "trained_gnn_models/set1").is_dir()
            and (p / "trained_gnn_models/set2").is_dir()
        ):
            return p
    return None


def voroif_runtime_available(voroif_dir: str | Path | None = None) -> bool:
    """Whether ``torch``, ``torch_geometric``, and ``voroif-gnn-v2-app`` are all installed."""
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("torch_geometric") is None:
        return False
    return resolve_voroif_app_dir(voroif_dir) is not None


def _read_whitespace_table(path: Path) -> dict[str, list[str]]:
    if not path.is_file() or path.stat().st_size == 0:
        return {}
    lines = [ln.strip() for ln in path.read_text(errors="replace").splitlines() if ln.strip()]
    if len(lines) < 2:
        return {}
    headers = lines[0].split()
    cols: dict[str, list[str]] = {h: [] for h in headers}
    n_h = len(headers)
    for ln in lines[1:]:
        parts = ln.split()
        if len(parts) < n_h:
            continue
        for idx, h in enumerate(headers):
            cols[h].append(parts[idx])
    return cols


def _load_stats_table(path: Path) -> dict[str, tuple[float, float]]:
    cols = _read_whitespace_table(path)
    if not cols or "name" not in cols:
        raise ValueError(f"Malformed VoroIF statistics table: {path}")
    return {
        name: (float(m), float(sd))
        for name, m, sd in zip(cols["name"], cols["mean"], cols["sd"])
    }


@lru_cache(maxsize=2)
def _load_voroif_v2_bundle(v2_dir_str: str):
    import torch

    v2_dir = Path(v2_dir_str)
    py_dir = str(v2_dir / "python_code")
    if py_dir not in sys.path:
        sys.path.insert(0, py_dir)
    from custom_gnn_va import CustomGNNvA  # type: ignore[import-not-found]

    device = torch.device("cpu")
    models_all6 = []
    for sub in ("trained_gnn_models/set1", "trained_gnn_models/set2"):
        sub_dir = v2_dir / sub
        if not sub_dir.is_dir():
            raise FileNotFoundError(f"Missing VoroIF-GNN-v2 model directory: {sub_dir}")
        for sf in sorted(sub_dir.rglob("*.state")):
            params = list(map(float, Path(str(sf) + ".params").read_text().strip().split()))
            m = CustomGNNvA(
                input_size=int(params[0]),
                num_of_conv_layers=int(params[1]),
                hidden_size1=int(params[2]),
                hidden_size2=int(params[3]),
                attention_heads=int(params[4]),
                dropout_rate=float(params[5]),
            )
            m.load_state_dict(torch.load(sf, map_location=device))
            m.to(device)
            m.eval()
            models_all6.append(m)
    if len(models_all6) != 6:
        raise RuntimeError(
            f"Expected 6 VoroIF-GNN-v2 checkpoints across set1/set2 in {v2_dir}, found {len(models_all6)}"
        )

    node_stats = _load_stats_table(v2_dir / "statistical_data/data_graph_statistics_from_training_nodes")
    link_stats = _load_stats_table(v2_dir / "statistical_data/data_graph_statistics_from_training_links")
    return models_all6, node_stats, link_stats


def score_single_voroif_v2_graph(
    nodes_path: Path,
    links_path: Path,
    node_stats: dict[str, tuple[float, float]],
    link_stats: dict[str, tuple[float, float]],
    models_all6: Sequence,
) -> float:
    """Evaluate 6-model VoroIF-GNN-v2 ensemble and return ``voroif_top30_pcad`` (0.0 on valid 0-contact graph, NaN on missing/malformed output)."""
    if not nodes_path.is_file():
        logger.warning("VoroIF node table missing (voronota failed on structure): %s", nodes_path)
        return float("nan")
    raw_lines = [ln.strip() for ln in nodes_path.read_text(errors="replace").splitlines() if ln.strip()]
    if not raw_lines:
        logger.warning("VoroIF node table is empty (missing header): %s", nodes_path)
        return float("nan")
    headers = raw_lines[0].split()
    required_cols = {"area", *V2_RAW_COLS_TO_COEFF}
    if not required_cols.issubset(headers):
        logger.warning("Malformed VoroIF node table header in %s: missing %s", nodes_path, sorted(required_cols - set(headers)))
        return float("nan")
    if len(raw_lines) == 1:
        # Valid schema header with zero Voronoi contact rows -> genuine 0-contact interface
        return 0.0
    dt = _read_whitespace_table(nodes_path)
    if not dt or not dt.get("area"):
        logger.warning("Malformed VoroIF node table (0 parseable data rows) in %s", nodes_path)
        return float("nan")

    import torch

    device = torch.device("cpu")
    try:
        raw_area = np.asarray([float(v) for v in dt["area"]], dtype=np.float64)
        if not np.all(np.isfinite(raw_area)):
            raise ValueError("non-finite area value")
        safe_area = np.where(raw_area > 0.0, raw_area, 1e-12)

        m_a, sd_a = node_stats["area"]
        area_z = np.clip((raw_area - m_a) / sd_a, -5.0, 5.0)
        feat_arrays = [area_z]

        raw_cache: dict[str, np.ndarray] = {}
        for c in V2_RAW_COLS_TO_COEFF:
            vals = np.asarray([float(v) for v in dt[c]], dtype=np.float64)
            if not np.all(np.isfinite(vals)):
                raise ValueError(f"non-finite {c} value")
            raw_cache[c] = vals
            mc, sdc = node_stats[c]
            feat_arrays.append(np.clip((vals - mc) / sdc, -5.0, 5.0))

        for c in V2_RAW_COLS_TO_COEFF:
            mc, sdc = node_stats[f"{c}_coeff"]
            vals = raw_cache[c] / safe_area
            feat_arrays.append(np.clip((vals - mc) / sdc, -5.0, 5.0))

        x_t = torch.from_numpy(np.column_stack(feat_arrays).astype(np.float32)).to(device)

        dl = _read_whitespace_table(links_path)
        if dl and dl.get("ir_contact_index1"):
            n_nodes = int(x_t.size(0))
            e0 = [int(v) for v in dl["ir_contact_index1"]]
            e1 = [int(v) for v in dl["ir_contact_index2"]]
            if any(idx < 0 or idx >= n_nodes for idx in (*e0, *e1)):
                raise ValueError("edge index out of node bounds")
            edge_index = torch.tensor([e0, e1], dtype=torch.long, device=device)
            e_cols = []
            for c in V2_LINK_COLS:
                mc, sdc = link_stats[c]
                vals = np.asarray([float(v) for v in dl[c]], dtype=np.float64)
                if not np.all(np.isfinite(vals)):
                    raise ValueError(f"non-finite link {c} value")
                e_cols.append(np.clip((vals - mc) / sdc, -5.0, 5.0))
            edge_attr = torch.from_numpy(np.column_stack(e_cols).astype(np.float32)).to(device)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
            edge_attr = torch.empty((0, 4), dtype=torch.float32, device=device)
    except (ValueError, KeyError, IndexError) as exc:
        logger.warning("Malformed VoroIF graph data in %s: %s", nodes_path, exc)
        return float("nan")

    area_post = np.maximum(1e-5, area_z * V2_AREA_SD + V2_AREA_MEAN)
    with torch.no_grad():
        acc = torch.zeros(x_t.size(0), dtype=torch.float32, device=device)
        for m in models_all6:
            acc += m(x_t, edge_index, edge_attr).view(-1)
        pred = np.round((acc / len(models_all6)).cpu().numpy().astype(np.float64), 5)

    pgood = pred * V2_GOOD_SD + V2_GOOD_MEAN
    pgood_avg = pgood / area_post
    pcad = (np.tanh((pgood_avg + 0.2) / 1.2 - 1.0) + 1.0) / 2.0
    pcad_sorted = np.sort(pcad)[::-1]
    return float(np.sum(pcad_sorted[:30]) / 30.0)


def score_voroif_gnn_interfaces(
    items: Sequence[tuple[str, Sequence, Sequence]],
    *,
    voroif_dir: str | Path | None = None,
    threads: int = 1,
) -> dict[str, float]:
    """Batch-score ``(key, residues1, residues2)`` interfaces with VoroIF-GNN-v2 (``voroif_top30_pcad``)."""
    if not items:
        return {}
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("torch_geometric") is None:
        raise RuntimeError(
            "VoroIF-GNN-v2 requires PyTorch and PyTorch Geometric. "
            "Install optional dependencies with: pip install 'alphajudge[voroif]'"
        )
    v2_dir = resolve_voroif_app_dir(voroif_dir)
    if v2_dir is None:
        raise FileNotFoundError(
            "voroif-gnn-v2-app directory not found. Pass --voroif-dir <PATH>, set "
            "ALPHAJUDGE_VOROIF_DIR, or place voronota-js-fast-iface-data-graph-v2 on PATH."
        )

    import torch

    torch.set_num_threads(min(4, max(1, int(threads))))
    models_all6, node_stats, link_stats = _load_voroif_v2_bundle(str(v2_dir))
    out: dict[str, float] = {key: float("nan") for key, _, _ in items}

    with tempfile.TemporaryDirectory(prefix="aj_voroif_") as td_str:
        td = Path(td_str)
        pdb_dir = td / "pdbs"
        pdb_dir.mkdir()
        raw_v2 = td / "raw_v2"
        raw_v2.mkdir()

        qid_to_key: dict[str, str] = {}
        pdb_paths: list[str] = []
        for idx, (key, res1, res2) in enumerate(items):
            qid = f"q{idx:06d}"
            p_out = pdb_dir / f"{qid}.pdb"
            if write_two_chain_interface_pdb(res1, res2, p_out):
                qid_to_key[qid] = key
                pdb_paths.append(str(p_out))

        if not pdb_paths:
            return out

        lst = td / "input_pdbs.txt"
        lst.write_text("\n".join(pdb_paths) + "\n")
        env = os.environ.copy()
        env["PATH"] = f"{v2_dir}:{env.get('PATH', '')}"

        with lst.open() as stdin_fh:
            proc = subprocess.run(
                [
                    str(v2_dir / "voronota-js-fast-iface-data-graph-v2"),
                    "--config-akbps", str(v2_dir / "statistical_data/voromqalike_area_kbps_raw"),
                    "--input", "_list",
                    "--processors", str(max(1, int(threads))),
                    "--output-data-prefix", str(raw_v2) + "/",
                ],
                stdin=stdin_fh,
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
        if proc.returncode != 0:
            raise RuntimeError(
                f"voronota-js-fast-iface-data-graph-v2 failed (exit {proc.returncode}): "
                f"{(proc.stderr or proc.stdout or '').strip()[-500:]}"
            )

        for qid, key in qid_to_key.items():
            bname = f"{qid}.pdb"
            out[key] = score_single_voroif_v2_graph(
                raw_v2 / f"{bname}_nodes",
                raw_v2 / f"{bname}_links",
                node_stats,
                link_stats,
                models_all6,
            )
    return out
