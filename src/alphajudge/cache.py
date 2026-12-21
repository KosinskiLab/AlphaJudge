"""Versioned provenance for per-run CSV reuse.

Input metadata is checked by default; content validation hashes compressed
inputs as stored. Package source (including calibration) and CSV output are
always hashed. Missing/old manifests are cache misses.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import sys
import tempfile

from .parsers import ParseOptions

SCHEMA_VERSION = 3
_INPUT_SUFFIXES = (
    ".json", ".json.gz", ".json.xz",
    ".pkl", ".pkl.gz", ".pkl.xz",
    ".npz", ".cif", ".pdb",
    ".a3m", ".a3m.gz", ".a3m.xz",
)


@dataclass(frozen=True)
class ScoringSettings:
    contact_thresh: float = 8.0
    pae_filter: float = 100.0
    models_to_analyse: str = "best"
    ipsae_pae_cutoff: float = 10.0
    skip_biophysical_scores: bool = False
    metascore_prior: float = 0.01
    parser_options: ParseOptions | None = None
    sc_backend: str = "scasa"
    msa_dirs: tuple[str, ...] = ()
    rate4site_bin: str = ""
    foldseek_pdb_db: str = ""
    voroif_enabled: bool = False
    ccp4_sc_bin: str = ""
    foldseek_bin: str = ""
    voroif_dir: str = ""
    auto_features: bool = True
    mode: str = "standard"
    skip_conservation: bool = False
    external_models: str = "best"

    def __post_init__(self) -> None:
        import math
        if not (
            isinstance(self.metascore_prior, (int, float))
            and not isinstance(self.metascore_prior, bool)
            and math.isfinite(self.metascore_prior)
            and 0.0 < self.metascore_prior < 1.0
        ):
            raise ValueError(
                f"metascore_prior must lie strictly in (0, 1), got {self.metascore_prior!r}"
            )
        if self.sc_backend not in {"scasa", "ccp4"}:
            raise ValueError(f"sc_backend must be 'scasa' or 'ccp4', got {self.sc_backend!r}")
        if self.models_to_analyse not in {"auto", "best", "all"}:
            raise ValueError(
                f"models_to_analyse must be 'auto', 'best', or 'all', got {self.models_to_analyse!r}"
            )
        norm_mode = (self.mode or "standard").strip().lower()
        if norm_mode == "thorough":
            norm_mode = "slow"
        if norm_mode not in {"fast", "standard", "slow"}:
            raise ValueError(
                f"mode must be 'fast', 'standard', 'slow', or 'thorough', got {self.mode!r}"
            )
        if norm_mode != self.mode:
            object.__setattr__(self, "mode", norm_mode)
        if self.external_models not in {"best", "all"}:
            raise ValueError(
                f"external_models must be 'best' or 'all', got {self.external_models!r}"
            )


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_path(csv_path: Path) -> Path:
    return csv_path.with_name(csv_path.name + ".meta.json")


def file_fingerprint(path: Path) -> dict[str, int]:
    """Cheap change detection, including file replacements.

    ctime supplements mtime, but coarse/preserved timestamps can still hide
    same-size rewrites. Use content validation when metadata is insufficient.
    The device number is not part of it: a shared filesystem (BeeGFS) reports
    another st_dev for the same file on each cluster node.
    """
    stat = path.stat()
    return {
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "ctime_ns": stat.st_ctime_ns,
        "inode": stat.st_ino,
    }


@lru_cache(maxsize=4)
def _cached_software_identity(aj_pkg_version: str, aj_dunder_version: str) -> dict:
    root = Path(__file__).parent
    dependencies = {"alphajudge": aj_dunder_version or aj_pkg_version}
    for package in ("numpy", "scipy", "biopython", "matplotlib"):
        try:
            dependencies[package] = version(package)
        except PackageNotFoundError:
            dependencies[package] = "uninstalled"
    tracked_files = [
        p
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and (
            p.suffix in {".py", ".json"}
            or p.name.endswith(".json.gz")
        )
    ]
    return {
        "python": platform.python_version(),
        "packages": dependencies,
        "source": {str(p.relative_to(root)): file_digest(p) for p in tracked_files},
    }


def software_identity() -> dict:
    try:
        aj_pkg_ver = version("alphajudge")
    except PackageNotFoundError:
        aj_pkg_ver = "uninstalled"
    aj_mod = sys.modules.get("alphajudge")
    aj_dunder_ver = str(getattr(aj_mod, "__version__", "") or "")
    return _cached_software_identity(aj_pkg_ver, aj_dunder_ver)


software_identity.cache_clear = _cached_software_identity.cache_clear  # type: ignore[attr-defined]
software_identity.cache_info = _cached_software_identity.cache_info  # type: ignore[attr-defined]


def request_identity(
    directory: Path,
    csv_path: Path,
    *,
    settings: ScoringSettings = ScoringSettings(),
    cache_validation: str = "stat",
) -> dict:
    if cache_validation not in {"stat", "content"}:
        raise ValueError("cache_validation must be 'stat' or 'content'")
    inputs = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path == csv_path or path.name.endswith(".meta.json"):
            continue
        if path.name.endswith(_INPUT_SUFFIXES) or path.name.endswith("ranking_scores.csv"):
            inputs[str(path.relative_to(directory))] = (
                file_digest(path) if cache_validation == "content" else file_fingerprint(path)
            )
    from .biophysics.conservation import list_external_msa_candidate_files

    def _fp(p: Path):
        return file_digest(p) if cache_validation == "content" else file_fingerprint(p)

    external_inputs = {}
    if not settings.skip_conservation:
        for ext_path in list_external_msa_candidate_files(
            directory, settings.msa_dirs, auto_features=settings.auto_features
        ):
            external_inputs[str(ext_path)] = _fp(ext_path)

    external_tools = {}
    tool_files: list[Path] = []
    for raw_tool in (settings.rate4site_bin, settings.ccp4_sc_bin, settings.foldseek_bin):
        if raw_tool:
            tp = Path(raw_tool)
            if tp.is_file():
                tool_files.append(tp.resolve())
    if settings.foldseek_pdb_db:
        db_t = Path(f"{settings.foldseek_pdb_db}.dbtype")
        if db_t.is_file():
            tool_files.append(db_t.resolve())
    if settings.voroif_enabled and settings.voroif_dir:
        vd = Path(settings.voroif_dir)
        if vd.is_dir():
            vbin = vd / "voronota-js-fast-iface-data-graph-v2"
            if vbin.is_file():
                tool_files.append(vbin.resolve())
            for sub in ("trained_gnn_models/set1", "trained_gnn_models/set2"):
                sd = vd / sub
                if sd.is_dir():
                    for sf in sorted(sd.rglob("*.state*")):
                        if sf.is_file():
                            tool_files.append(sf.resolve())
    for tf in sorted(set(tool_files), key=lambda p: str(p)):
        try:
            external_tools[str(tf)] = _fp(tf)
        except OSError:
            continue

    return {
        "schema": SCHEMA_VERSION,
        "directory": str(directory.resolve()),
        "cache_validation": cache_validation,
        "settings": json.loads(json.dumps(asdict(settings))),
        "inputs": inputs,
        "external_inputs": external_inputs,
        "external_tools": external_tools,
        "software": software_identity(),
    }


@contextmanager
def atomic_text(path: Path):
    """Publish a complete file with a same-directory atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        newline="",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            yield handle
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_manifest(
    csv_path: Path,
    request: dict,
    *,
    csv_sha256: str,
    complete: bool,
    backend: str,
    models: list[str],
    structure_files: dict[str, str],
    pae_pngs: dict | None = None,
    models_loaded: int | None = None,
    chain_pair_slots: list[dict[str, str]] | None = None,
) -> None:
    manifest = {
        "request": request,
        "complete": complete,
        "csv_sha256": csv_sha256,
        "backend": backend,
        "models": models,
        "structure_files": structure_files,
        "pae_pngs": pae_pngs or {},
    }
    if models_loaded is not None:
        manifest["models_loaded"] = int(models_loaded)
    if chain_pair_slots is not None:
        manifest["chain_pair_slots"] = list(chain_pair_slots)
    _write_manifest_data(csv_path, manifest)


def _write_manifest_data(csv_path: Path, manifest: dict) -> None:
    with atomic_text(manifest_path(csv_path)) as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")


def read_manifest(csv_path: Path) -> dict:
    return json.loads(manifest_path(csv_path).read_text())


def update_pae_pngs(csv_path: Path, request: dict, pngs: dict) -> None:
    """Update optional plots without certifying new CSV bytes or scoring options."""
    manifest = read_manifest(csv_path)
    if manifest.get("request") == request:
        manifest["pae_pngs"] = pngs
        _write_manifest_data(csv_path, manifest)


def matches(csv_path: Path, request: dict) -> bool:
    try:
        manifest = read_manifest(csv_path)
        return (
            manifest.get("complete") is True
            and manifest.get("request") == request
            and manifest.get("csv_sha256") == file_digest(csv_path)
        )
    except (OSError, ValueError, AttributeError):
        return False
