from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
import gzip
import json
import lzma
from pathlib import Path
import re
from typing import Any

from Bio.PDB import MMCIFParser, PDBParser

from ..confidence import Confidence
from ..geometry import is_pae_token_residue, representative_atom


@dataclass(frozen=True)
class ParseOptions:
    structure_preference: str = "relaxed"

    def __post_init__(self):
        if self.structure_preference not in {"relaxed", "unrelaxed", "prefer-relaxed"}:
            raise ValueError(
                "Structure preference must be 'relaxed', 'unrelaxed', or 'prefer-relaxed'"
            )


@dataclass
class Run:
    order: list[str]
    source: str
    load_model: Callable[[str], tuple[Any, Confidence]]
    structure_files: dict[str, str] = field(default_factory=dict)
    n_distinct_seeds: int = 1
    best_per_seed: list[str] = field(default_factory=list)


class BaseParser(ABC):
    name: str = "base"

    @staticmethod
    @abstractmethod
    def detect(d: Path) -> bool: ...

    @abstractmethod
    def parse_run(self, d: Path, *, options: ParseOptions = ParseOptions()) -> Run: ...

    def cache_options(self, options: ParseOptions) -> ParseOptions | None:
        """Only options used by this parser belong in the scoring cache."""
        return None

    # Compression magic numbers (file header bytes).
    _MAGIC = ((b"\xfd7zXZ\x00", lzma.open), (b"\x1f\x8b", gzip.open))

    @classmethod
    def _open_maybe_compressed(cls, p: Path, mode: str = "rt"):
        """Open ``p`` for reading, detecting xz/gz by its magic bytes.

        Compression is identified from the file header rather than the
        extension, so a compressed file is handled regardless of how it is
        named.
        """
        with p.open("rb") as fh:
            head = fh.read(6)
        for magic, opener in cls._MAGIC:
            if head.startswith(magic):
                return opener(p, mode)
        return p.open(mode)

    @classmethod
    def _read_json(cls, p: Path, *, required: bool = False) -> Any:
        """Read a JSON file, transparently handling xz/gz compression.

        AlphaPulldown's ``--storage_mode slim/minimal`` may store large JSON
        sidecars (e.g. AF3 per-sample ``confidences.json``) compressed. If the
        plain path does not exist, fall back to a ``.xz`` or ``.gz`` sibling so
        scoring is unaffected by the storage mode. Compression is detected from
        the file's magic bytes, not its extension.
        """
        target = cls._first_existing(
            [p, p.with_name(p.name + ".xz"), p.with_name(p.name + ".gz")]
        )
        if target is None:
            if required:
                raise FileNotFoundError(f"Required JSON file not found: {p} (or .xz/.gz sibling)")
            return {}
        try:
            with cls._open_maybe_compressed(target) as fh:
                return json.load(fh)
        except (OSError, EOFError, ValueError, lzma.LZMAError) as exc:
            raise ValueError(f"Could not read JSON {target}: {exc}") from exc

    @staticmethod
    def _first_existing(paths) -> Path | None:
        return next((p for p in paths if p.exists()), None)

    @staticmethod
    def _load_structure(path: str):
        p = Path(path)
        parser = MMCIFParser(QUIET=True) if p.suffix.lower() == ".cif" else PDBParser(QUIET=True)
        return parser.get_structure("complex", str(p))

    @staticmethod
    def _guess_struct(
        d: Path,
        model: str,
        rank: int | None = None,
        *,
        options: ParseOptions = ParseOptions(),
    ) -> str:
        """Resolve an AF2 structure file according to ``options.structure_preference``.

        Prefer CIF to PDB *within* each category. Decorated names matching the
        exact model token boundary are checked as fallbacks within each state.
        """
        pref = options.structure_preference
        pattern = re.compile(r"(?:^|[_\-.])" + re.escape(model) + r"(?:$|[_\-.])")

        def _decorated_hits() -> list[Path]:
            if not d.is_dir():
                return []
            return [
                p
                for p in d.iterdir()
                if p.suffix.lower() in (".cif", ".pdb") and pattern.search(p.stem)
            ]

        if pref == "relaxed":
            states = ("relaxed_", "unrelaxed_")
            candidates = [
                d / f"{prefix}{model}.{ext}"
                for prefix in (*states, "")
                for ext in ("cif", "pdb")
            ]
            candidates.extend(d / model / f"model.{ext}" for ext in ("cif", "pdb"))
            if rank is not None:
                candidates.extend(d / f"ranked_{rank}.{ext}" for ext in ("cif", "pdb"))
            exact = BaseParser._first_existing(candidates)
            if exact is not None:
                return str(exact)
            hits = _decorated_hits()
            if hits:
                def priority(p: Path):
                    kind = next((i for i, state in enumerate(states) if p.name.startswith(state)), 2)
                    return kind, p.suffix.lower() != ".cif", p.name

                return str(sorted(hits, key=priority)[0])
            raise ValueError(f"structure for model {model} not found in {d}")

        hits = _decorated_hits()
        cif_then_name = lambda p: (p.suffix.lower() != ".cif", p.name)
        relaxed_hits = sorted((p for p in hits if p.name.startswith("relaxed_")), key=cif_then_name)
        unrelaxed_hits = sorted((p for p in hits if p.name.startswith("unrelaxed_")), key=cif_then_name)
        other_hits = sorted(
            (p for p in hits if not p.name.startswith(("relaxed_", "unrelaxed_"))),
            key=cif_then_name,
        )

        if pref == "prefer-relaxed":
            candidates = [
                *(d / f"relaxed_{model}.{ext}" for ext in ("cif", "pdb")),
                *relaxed_hits,
            ]
            if rank == 0:
                candidates.extend(d / f"ranked_0.{ext}" for ext in ("cif", "pdb"))
            candidates.extend(d / f"unrelaxed_{model}.{ext}" for ext in ("cif", "pdb"))
            candidates.extend(unrelaxed_hits)
            candidates.extend(d / f"{model}.{ext}" for ext in ("cif", "pdb"))
            candidates.extend(d / model / f"model.{ext}" for ext in ("cif", "pdb"))
            if rank is not None:
                candidates.extend(d / f"ranked_{rank}.{ext}" for ext in ("cif", "pdb"))
            candidates.extend(other_hits)
            found = BaseParser._first_existing(candidates)
            if found is not None:
                return str(found)
            raise ValueError(f"structure for model {model} not found in {d}")

        # pref == "unrelaxed": check unrelaxed_<model> and ranked_<rank> before relaxed_<model>
        candidates = [
            *(d / f"unrelaxed_{model}.{ext}" for ext in ("cif", "pdb")),
            *unrelaxed_hits,
            *(d / f"{model}.{ext}" for ext in ("cif", "pdb")),
            *(d / model / f"model.{ext}" for ext in ("cif", "pdb")),
        ]
        if rank is not None:
            candidates.extend(d / f"ranked_{rank}.{ext}" for ext in ("cif", "pdb"))
        candidates.extend(other_hits)
        candidates.extend(d / f"relaxed_{model}.{ext}" for ext in ("cif", "pdb"))
        candidates.extend(relaxed_hits)
        found = BaseParser._first_existing(candidates)
        if found is not None:
            return str(found)
        raise ValueError(f"structure for model {model} not found in {d}")

    @staticmethod
    def _maps(struct):
        # Index PAE-token residues only (proteins with CA, nucleics with C1').
        # This keeps `rim` / `cid` aligned with the residue-by-residue PAE matrix
        # and with Complex._build_maps(), so plddt_residue[i] and pae_matrix[i, :]
        # refer to the same residue.
        model = next(struct.get_models())
        chains = list(model.get_chains())
        rim, cid, idx = {}, {}, 0
        for ch in chains:
            idxs: list[int] = []
            for res in ch:
                if not is_pae_token_residue(res):
                    continue
                rim[(ch.id, res.id)] = idx
                idxs.append(idx)
                idx += 1
            # Always register the chain so AF3 PAE normalisation can iterate over
            # `chains` and call cid[c.id] without KeyError; empty list is fine.
            cid[ch.id] = idxs
        return chains, rim, cid

    @staticmethod
    def _plddt(chains, rim) -> list[float]:
        # Use representative_atom (CB->CA for proteins, C1' for nucleics) so this
        # matches Interface._avg_plddt_union(): same residue, same B-factor.
        n = len(rim)
        out = [float("nan")] * n
        for ch in chains:
            for res in ch:
                i = rim.get((ch.id, res.id))
                if i is None:
                    continue
                try:
                    out[i] = float(representative_atom(res).get_bfactor())
                except (KeyError, AttributeError):
                    continue
        return out

    @staticmethod
    def _residue_token(residue, token_indices: list[int]) -> int | None:
        """The token carrying a scored residue's PAE row, or None if ambiguous.

        AF3 and Boltz-2 give a standard residue one token centred on CA
        (protein) or C1' (nucleic acid), but a modified residue one token per
        atom, in the residue's atom order. Take the per-atom token of that same
        centre atom, and only when the tokens and the residue's atoms
        correspond one to one.
        """
        if len(token_indices) == 1:
            return token_indices[0]
        atom_names = [atom.get_id() for atom in residue]
        if len(token_indices) != len(atom_names):
            return None
        for centre in ("CA", "C1'"):
            if centre in atom_names:
                return token_indices[atom_names.index(centre)]
        return None

    @staticmethod
    def _safe_float(x):
        try:
            return float(x)
        except Exception:
            return None
