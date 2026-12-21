from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import csv
import logging
import re
import numpy as np
from . import BaseParser, ParseOptions, Run
from ..confidence import SCOPE_INCLUDES_EXCLUDED_TOKENS, SCOPE_SCORED_RESIDUES, Confidence
from ..contact_probs import distogram_shells_from_logits
from ..geometry import is_pae_token_residue

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _ResidueTokens:
    """Where each scored residue sits in AF3's token-by-token matrices."""

    residue_count: int
    # Size the token matrices must have; None when token metadata is unusable.
    token_count: int | None
    # Token of each scored residue in cid order; None when unmappable.
    index: np.ndarray | None

    @property
    def excludes_tokens(self) -> bool:
        """Whether the token matrices also carry tokens that are not scored."""
        return self.token_count is not None and self.token_count > self.residue_count

    def select(self, token_matrix: np.ndarray) -> np.ndarray | None:
        """The residue-by-residue block of a token matrix, or None."""
        n = self.token_count
        if self.index is None or token_matrix.shape != (n, n):
            return None
        return token_matrix[np.ix_(self.index, self.index)]

    def select_3d(self, token_tensor: np.ndarray) -> np.ndarray | None:
        """The residue-by-residue-by-bins block of a 3D token tensor, or None."""
        n = self.token_count
        if self.index is None or token_tensor.ndim != 3 or token_tensor.shape[:2] != (n, n):
            return None
        return token_tensor[np.ix_(self.index, self.index)]


class AF3Parser(BaseParser):
    name = "af3"

    @staticmethod
    def detect(d: Path) -> bool:
        return AF3Parser._ranking_scores_file(d) is not None

    def parse_run(self, d: Path, *, options: ParseOptions = ParseOptions()) -> Run:
        ranking_file = self._ranking_scores_file(d)
        if ranking_file is None:
            raise ValueError(f"AF3 ranking scores file not found in {d}")
        order, ranking_scores = self._read_csv_order(ranking_file)
        job_prefix = self._job_prefix_from_ranking_file(ranking_file)
        structure_files = {}

        def load_model(model: str):
            is_best_model = bool(order and model == order[0])
            structure_path = Path(self._guess_af3_struct(d, model, job_prefix, is_best_model))
            struct = self._load_structure(structure_path)
            structure_files[model] = str(structure_path.relative_to(d))
            chains, rim, cid = self._maps(struct)

            summary_path = self._find_af3_json(d, model, "summary_confidences", job_prefix, is_best_model)
            summary = self._read_json(summary_path)
            if not isinstance(summary, dict):
                raise ValueError(f"{summary_path}: expected a JSON object")
            matrix_path = self._find_af3_json(d, model, "confidences", job_prefix, is_best_model)
            if not matrix_path.exists() and any(summary.get(key) is not None for key in ("pae", "predicted_aligned_error")):
                # Some combined exports carry the actual full matrix here.
                # Chain-pair minima alone cannot replace a missing PAE file.
                matrix, matrix_path = summary, summary_path
            else:
                matrix = self._read_json(matrix_path, required=True)
            if not isinstance(matrix, dict):
                raise ValueError(f"{matrix_path}: expected a JSON object carrying full PAE")

            iptm = self._safe_float(summary.get("iptm"))
            ptm = self._safe_float(summary.get("ptm"))
            ranking_score = self._safe_float(summary.get("ranking_score"))
            if ranking_score is None:
                ranking_score = ranking_scores.get(model)
            iptm_ptm = 0.2 * ptm + 0.8 * iptm if (iptm is not None and ptm is not None) else None

            chain_pair_iptm_raw = summary.get("chain_pair_iptm")
            chain_pair_iptm = None
            if isinstance(chain_pair_iptm_raw, (list, tuple)):
                chain_pair_iptm = [list(r) if isinstance(r, (list, tuple)) else [] for r in chain_pair_iptm_raw]

            token_chain_ids = matrix.get("token_chain_ids")
            summary_chain_ids = (
                list(dict.fromkeys(str(c) for c in token_chain_ids))
                if isinstance(token_chain_ids, (list, tuple))
                else [str(c.id) for c in chains]
            )
            if chain_pair_iptm is not None and (
                len(chain_pair_iptm) != len(summary_chain_ids)
                or any(len(row) != len(summary_chain_ids) for row in chain_pair_iptm)
            ):
                logger.warning("chain_pair_iptm dimensions do not match the source chains; skipping pair ipTM.")
                chain_pair_iptm = None

            try:
                pae, max_pae, residue_tokens = self._normalize_pae_af3(matrix, chains, cid)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{matrix_path}: {exc}") from exc
            contact_probs = self._normalize_contact_probs_af3(matrix, residue_tokens)
            cp_source = "af3_contact_probs" if contact_probs is not None else None
            p_cp8_npz, p_tight, p_med, p_ext10 = self._load_optional_distogram_af3(
                d, model, job_prefix, is_best_model, residue_tokens
            )
            if contact_probs is None and p_cp8_npz is not None:
                contact_probs = p_cp8_npz
                cp_source = "af3_distogram_npz"
            plddt = self._plddt(chains, rim)
            global_scope = (
                SCOPE_INCLUDES_EXCLUDED_TOKENS
                if residue_tokens.excludes_tokens
                else SCOPE_SCORED_RESIDUES
            )

            return struct, Confidence(
                pae_matrix=pae, max_pae=max_pae,
                iptm=iptm, ptm=ptm, iptm_ptm=iptm_ptm, confidence_score=ranking_score,
                plddt_residue=plddt, chain_pair_iptm=chain_pair_iptm,
                contact_prob_matrix=contact_probs,
                contact_prob_source=cp_source,
                chain_pair_iptm_chain_ids=summary_chain_ids,
                global_confidence_scope=global_scope,
                distogram_tight_matrix=p_tight,
                distogram_med_matrix=p_med,
                distogram_ext10_matrix=p_ext10,
                source_backend="af3",
            )
        return Run(order=order, source="af3", load_model=load_model, structure_files=structure_files)

    # ---- AF3-specific helpers ----
    @staticmethod
    def _ranking_scores_file(d: Path) -> Path | None:
        plain = d / "ranking_scores.csv"
        if plain.exists():
            return plain
        hits = sorted(d.glob("*_ranking_scores.csv"))
        return hits[0] if hits else None

    @staticmethod
    def _job_prefix_from_ranking_file(p: Path) -> str | None:
        if p.name == "ranking_scores.csv":
            return None
        suffix = "_ranking_scores"
        if p.stem.endswith(suffix):
            return p.stem[: -len(suffix)]
        return None

    @staticmethod
    def _read_csv_order(p: Path) -> tuple[list[str], dict[str, float]]:
        """Models in a ranking_scores CSV, best first, and their finite scores."""
        with p.open(newline="") as f:
            rows = list(csv.DictReader(f))

        def score(row: dict) -> float:
            try:
                return float(row.get("ranking_score"))
            except (TypeError, ValueError):
                return float("nan")

        def rank(row: dict) -> float:
            # Missing and non-finite scores rank last, matching the scores below.
            value = score(row)
            return value if np.isfinite(value) else -np.inf

        order: list[str] = []
        scores: dict[str, float] = {}
        for r in sorted(rows, key=rank, reverse=True):
            if "seed" not in r or "sample" not in r:
                continue
            model = f"seed-{r['seed']}_sample-{r['sample']}"
            order.append(model)
            value = score(r)
            if np.isfinite(value):
                scores[model] = value
        return order, scores

    @classmethod
    def _find_af3_json(
        cls,
        d: Path,
        model: str,
        kind: str,
        job_prefix: str | None,
        is_best_model: bool,
    ) -> Path:
        model_dir = d / model

        # Exact-name candidates, each also tried with .xz/.gz so that
        # AlphaPulldown's slim/minimal storage modes (which compress per-sample
        # confidences.json) are read transparently.
        exact = [model_dir / f"{kind}.json"]
        if job_prefix:
            exact.append(model_dir / f"{job_prefix}_{model}_{kind}.json")
            if is_best_model:
                exact.append(d / f"{job_prefix}_{kind}.json")
        if is_best_model:
            exact.append(d / f"ranked_0_{kind}.json")

        candidates: list[Path] = []
        for base in exact:
            candidates.append(base)
            candidates.append(base.with_name(base.name + ".xz"))
            candidates.append(base.with_name(base.name + ".gz"))

        def _is_summary(name: str) -> bool:
            base = name
            for ext in (".xz", ".gz"):
                if base.endswith(ext):
                    base = base[: -len(ext)]
            return base == "summary_confidences.json" or base.endswith("_summary_confidences.json")

        if model_dir.is_dir():
            for pattern in (f"*_{kind}.json", f"*_{kind}.json.xz", f"*_{kind}.json.gz"):
                for hit in sorted(model_dir.glob(pattern)):
                    if kind == "confidences" and _is_summary(hit.name):
                        continue
                    candidates.append(hit)

        return cls._first_existing(candidates) or candidates[0]

    @classmethod
    def _load_optional_distogram_af3(
        cls,
        d: Path,
        model: str,
        job_prefix: str | None,
        is_best_model: bool,
        residue_tokens: _ResidueTokens,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Load optional AF3 64-bin distogram .npz if saved alongside confidences."""
        missing = (None, None, None, None)
        model_dir = d / model
        this_model = re.compile(rf"{re.escape(model)}(?!\d)")
        candidates: list[Path] = [model_dir / "distogram.npz"]
        if job_prefix:
            candidates.append(model_dir / f"{job_prefix}_{model}_distogram.npz")
            if is_best_model:
                candidates.append(d / f"{job_prefix}_distogram.npz")
        if is_best_model:
            candidates.append(d / "ranked_0_distogram.npz")
            candidates.append(d / "distogram.npz")
        if model_dir.is_dir():
            candidates.extend(sorted(model_dir.glob("*distogram*.npz")))
        candidates.extend(sorted(p for p in d.glob("*distogram*.npz") if this_model.search(p.name)))
        seed_prefix = model.split("_sample-")[0] if "_sample-" in model else None
        if seed_prefix:
            seed_dir = d / f"{seed_prefix}_distogram"
            if job_prefix:
                candidates.append(seed_dir / f"{job_prefix}_{seed_prefix}_distogram.npz")
                candidates.append(d / f"{job_prefix}_{seed_prefix}_distogram.npz")
            if seed_dir.is_dir():
                candidates.extend(sorted(seed_dir.glob("*.npz")))
            this_seed = re.compile(rf"{re.escape(seed_prefix)}(?!\d)")
            candidates.extend(sorted(p for p in d.glob("*distogram*.npz") if this_seed.search(p.name)))
        elif is_best_model:
            seed_dirs = sorted(p for p in d.glob("seed-*_distogram") if p.is_dir())
            if len(seed_dirs) == 1:
                candidates.extend(sorted(seed_dirs[0].glob("*.npz")))

        npz_path = cls._first_existing(candidates)
        if npz_path is None:
            return missing

        try:
            with np.load(npz_path) as z:
                key = "distogram" if "distogram" in z else (z.files[0] if z.files else None)
                if key is None:
                    return missing
                raw_logits = np.asarray(z[key])
                edges = np.asarray(z["bin_edges"], dtype=float) if "bin_edges" in z else None
        except Exception as exc:
            logger.warning("could not read optional AF3 distogram %s: %s", npz_path, exc)
            return missing

        aligned = residue_tokens.select_3d(raw_logits)
        if aligned is None:
            logger.warning(
                "AF3 distogram %s shape %s cannot align to %d scored residues; skipping multi-shell distogram.",
                npz_path, raw_logits.shape, residue_tokens.residue_count,
            )
            return missing

        try:
            return distogram_shells_from_logits(aligned, edges)
        except Exception as exc:
            logger.warning("could not decode AF3 distogram %s: %s", npz_path, exc)
            return missing

    @classmethod
    def _guess_af3_struct(
        cls,
        d: Path,
        model: str,
        job_prefix: str | None,
        is_best_model: bool,
    ) -> str:
        model_dir = d / model
        # "seed-1_sample-1" must not pick up "seed-1_sample-10".
        this_model = re.compile(rf"{re.escape(model)}(?!\d)")

        def model_files(directory: Path, pattern: str) -> list[Path]:
            return sorted(p for p in directory.glob(pattern) if this_model.search(p.name))

        candidates: list[Path] = []
        for ext in ("cif", "pdb"):
            candidates.append(model_dir / f"model.{ext}")
            if job_prefix:
                candidates.append(model_dir / f"{job_prefix}_{model}_model.{ext}")
        if model_dir.is_dir():
            for ext in ("cif", "pdb"):
                candidates.extend(model_files(model_dir, f"*{model}*_model.{ext}"))
                candidates.extend(sorted(model_dir.glob(f"*.{ext}")))
        if job_prefix and is_best_model:
            for ext in ("cif", "pdb"):
                candidates.append(d / f"{job_prefix}_model.{ext}")
        for ext in ("cif", "pdb"):
            candidates.extend(model_files(d, f"*{model}*.{ext}"))
        found = cls._first_existing(candidates)
        if found is not None:
            return str(found)
        raise ValueError(f"struct for model {model} not found")

    @staticmethod
    def _normalize_pae_af3(matrix: dict, chains, cid) -> tuple[np.ndarray, float, _ResidueTokens]:
        """Residue-level PAE, its maximum, and the residue-to-token map used.

        The map is returned so the other token matrices reuse it.
        """
        raw = matrix.get("predicted_aligned_error", matrix.get("pae"))
        if raw is None:
            if "chain_pair_pae_min" in matrix:
                raise ValueError(
                    "AF3 confidences contain only chain-pair minima, not residue-level PAE; "
                    "provide the full confidences.json to compute interface scores."
                )
            raise ValueError(
                "unknown AF3 confidences schema: expected residue-level PAE "
                "in predicted_aligned_error or pae"
            )

        tokens = np.asarray(raw, dtype=float)
        if tokens.ndim != 2 or tokens.shape[0] != tokens.shape[1] or not tokens.size:
            raise ValueError(f"AF3 PAE must be a nonempty square matrix, got {tokens.shape}.")
        residue_tokens = AF3Parser._residue_tokens_af3(matrix, chains, cid)
        total = residue_tokens.residue_count
        expected_shape = (total, total)
        pae = residue_tokens.select(tokens)
        if pae is None:
            raise ValueError(
                f"Cannot align AF3 PAE shape {tokens.shape} to {expected_shape}: "
                "token chain/residue identifiers must map each scored residue unambiguously. "
                "Chain-pair minima cannot substitute for residue-level PAE."
            )
        if not np.all(np.isfinite(pae)) or np.any(pae < 0):
            raise ValueError("Aligned AF3 PAE contains non-finite or negative values.")
        if tokens.shape != expected_shape:
            logger.info(
                "Aligned %d AF3 PAE tokens to %d scored residues; excluded %d tokens.",
                len(tokens), total, len(tokens) - total,
            )
        max_pae = float(matrix.get("max_predicted_aligned_error", np.nan))
        if not np.isfinite(max_pae):
            max_pae = float(np.max(pae))
        return pae, float(max_pae), residue_tokens

    @staticmethod
    def _normalize_contact_probs_af3(matrix: dict, residue_tokens: _ResidueTokens) -> np.ndarray | None:
        raw = matrix.get("contact_probs")
        if raw is None:
            return None

        expected_shape = (residue_tokens.residue_count,) * 2
        contact_probs = np.asarray(raw, dtype=float)
        if contact_probs.ndim != 2:
            logger.warning(
                f"contact_probs must be a 2D matrix, got shape {contact_probs.shape}; "
                "skipping contact probabilities."
            )
            return None

        aligned = residue_tokens.select(contact_probs)
        if aligned is None:
            logger.warning(
                f"Cannot align contact_probs shape {contact_probs.shape} to {expected_shape}; "
                "skipping contact probabilities."
            )
        return aligned

    @staticmethod
    def _residue_tokens_af3(matrix: dict, chains, cid) -> _ResidueTokens:
        """Find the token of each scored residue in AF3's token matrices.

        Supplied residue identifiers are authoritative: a failed match never
        falls back to positional assignment. Without them each retained chain
        must match by chain ID with one token per residue, and without any
        token metadata the matrices must already be in residue order.
        """
        total = sum(len(cid[c.id]) for c in chains)
        if "token_chain_ids" not in matrix:
            # Legacy residue matrices without token metadata are already ordered.
            return _ResidueTokens(total, total, np.arange(total))
        token_chain_ids = matrix["token_chain_ids"]
        if not isinstance(token_chain_ids, (list, tuple)):
            return _ResidueTokens(total, None, None)
        ids = [str(x) for x in token_chain_ids]
        unmappable = _ResidueTokens(total, len(ids), None)
        token_res_ids = matrix.get("token_res_ids", matrix.get("token_residue_ids"))
        if token_res_ids is not None and (
            not isinstance(token_res_ids, (list, tuple)) or len(token_res_ids) != len(ids)
        ):
            return unmappable

        index = np.full(total, -1, dtype=int)
        if token_res_ids is None:
            for chain in chains:
                residues = cid.get(chain.id, [])
                if not residues:
                    continue
                tokens = [k for k, chain_id in enumerate(ids) if chain_id == str(chain.id)]
                if len(tokens) != len(residues):
                    return unmappable
                index[residues] = tokens
        else:
            # Several tokens share an ID on ligands (discarded) and on modified
            # residues, which AF3 tokenizes per atom (resolved by _residue_token).
            tokens_by_residue: dict[tuple[str, int], list[int]] = {}
            for token, (chain_id, raw_res_id) in enumerate(zip(ids, token_res_ids)):
                try:
                    res_id = int(raw_res_id)
                except (TypeError, ValueError):
                    continue
                tokens_by_residue.setdefault((chain_id, res_id), []).append(token)
            for chain in chains:
                residues = cid.get(chain.id, [])
                if not residues:
                    continue
                kept = [res for res in chain if is_pae_token_residue(res)]
                if len(kept) != len(residues):
                    return unmappable
                tokens = [
                    AF3Parser._residue_token(
                        res, tokens_by_residue.get((str(chain.id), int(res.id[1])), [])
                    )
                    for res in kept
                ]
                if None in tokens or len(set(tokens)) != len(tokens):
                    return unmappable
                index[residues] = tokens
        if (index < 0).any():
            return unmappable
        return _ResidueTokens(total, len(ids), index)
