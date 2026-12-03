"""
synapse.graph
=============

Phase 2: Repo-wide dependency graph.

Responsible for:
  1. Discovering all .py files in a repo (respecting ignore rules).
  2. Building a "dotted module path -> file path" index, mirroring how
     Python's own import system would resolve names, based on directory
     structure.
  3. Resolving each file's ImportRecords (from Phase 1) against that index
     to produce actual file-to-file edges — distinguishing LOCAL deps
     (resolved to a real file in this repo) from EXTERNAL deps (stdlib/
     third-party, which we can't and don't want to trace into).

This module does NOT do chain extraction (Phase 3) or token counting
(Phase 4). It only produces the graph structure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from synapse.parser import FileSymbolMap, ImportRecord, parse_file

DEFAULT_IGNORE_DIRS = {
    ".git", "__pycache__", ".venv", "venv", "env",
    "node_modules", ".mypy_cache", ".pytest_cache",
    "build", "dist", ".tox", ".synapse",
}


@dataclass
class Edge:
    """A single resolved (or unresolved) dependency edge from one file."""

    from_file: Path
    to_file: Path | None       # None if this import could not be resolved locally (external)
    imported_names: list[str]  # symbols imported, e.g. ["helpers"] or [] for whole-module import
    is_external: bool          # True = stdlib/third-party, not traced further
    lineno: int
    module_name: str = ""      # normalized import target for diagnostics (e.g. "requests", ".missing")
    is_type_checking: bool = False  # True if edge originates inside `if TYPE_CHECKING:`


@dataclass
class DependencyGraph:
    """Full repo graph: every parsed file + every resolved/unresolved edge."""

    root: Path
    nodes: dict[Path, FileSymbolMap] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)
    module_index: dict[str, Path] = field(default_factory=dict)
    namespace_packages: set[str] = field(default_factory=set)
    _from_index: dict[Path, list[Edge]] | None = field(default=None, init=False, repr=False, compare=False)
    _to_index: dict[Path, list[Edge]] | None = field(default=None, init=False, repr=False, compare=False)
    _indexed_edge_count: int = field(default=-1, init=False, repr=False, compare=False)

    def _ensure_edge_indexes(self) -> None:
        if self._from_index is not None and self._to_index is not None and self._indexed_edge_count == len(self.edges):
            return
        from_idx: dict[Path, list[Edge]] = {}
        to_idx: dict[Path, list[Edge]] = {}
        for e in self.edges:
            from_idx.setdefault(e.from_file, []).append(e)
            if e.to_file is not None:
                to_idx.setdefault(e.to_file, []).append(e)
        self._from_index = from_idx
        self._to_index = to_idx
        self._indexed_edge_count = len(self.edges)

    def edges_from(self, file_path: Path) -> list[Edge]:
        self._ensure_edge_indexes()
        assert self._from_index is not None
        return self._from_index.get(file_path, [])

    def edges_to(self, file_path: Path) -> list[Edge]:
        self._ensure_edge_indexes()
        assert self._to_index is not None
        return self._to_index.get(file_path, [])


def discover_python_files(root: str | Path, ignore_dirs: set[str] | None = None) -> list[Path]:
    """
    Recursively find all .py files under root, skipping known noise directories.

    Design decision: we prune ignored directories DURING the walk (not filter
    after), because walking into a real .venv can mean tens of thousands of
    files — pruning early is a meaningful performance difference on real repos,
    not just a style choice.
    """
    root = Path(root).resolve()
    ignore = ignore_dirs if ignore_dirs is not None else DEFAULT_IGNORE_DIRS
    results: list[Path] = []
    visited_dirs: set[Path] = {root}

    def walk(dir_path: Path) -> None:
        try:
            entries = list(dir_path.iterdir())
        except OSError:
            return
        for entry in entries:
            if entry.is_dir():
                if entry.name in ignore:
                    continue
                try:
                    resolved_dir = entry.resolve()
                except OSError:
                    continue
                if resolved_dir in visited_dirs:
                    continue
                visited_dirs.add(resolved_dir)
                walk(entry)
            elif entry.is_file() and entry.suffix == ".py":
                results.append(entry)

    walk(root)
    return sorted(results)


def _detect_src_layout(root: Path, files: list[Path]) -> bool:
    """Return True if repo uses a `src/` layout (non-package `src/` directory containing Python files)."""
    src_dir = root / "src"
    if not src_dir.is_dir() or (src_dir / "__init__.py").exists():
        return False
    return any(f.relative_to(root).parts[:1] == ("src",) for f in files)


def _rel_parts_for_module(file_path: Path, root: Path, src_layout: bool) -> list[str]:
    """Return relative path parts, stripping leading `src` for src-layout packages."""
    parts = list(file_path.relative_to(root).parts)
    if src_layout and len(parts) > 1 and parts[0] == "src":
        return parts[1:]
    return parts


def _file_to_module_path(file_path: Path, root: Path, src_layout: bool = False) -> str:
    """
    Convert a file path to its dotted module path relative to root (or root/src).

    e.g. root/pkg/sub/mod.py         -> "pkg.sub.mod"
         root/pkg/sub/__init__.py    -> "pkg.sub"        (package itself, not "pkg.sub.__init__")
         root/standalone.py          -> "standalone"
    """
    parts = _rel_parts_for_module(file_path, root, src_layout)
    if parts[-1] == "__init__.py":
        parts = parts[:-1]
    else:
        parts[-1] = parts[-1][:-3]  # strip ".py"
    return ".".join(parts)


def build_module_index(root: Path, files: list[Path], src_layout: bool | None = None) -> dict[str, Path]:
    """Map every discoverable dotted module path -> its file path."""
    if src_layout is None:
        src_layout = _detect_src_layout(root, files)
    index: dict[str, Path] = {}
    for f in files:
        module_path = _file_to_module_path(f, root, src_layout=src_layout)
        if module_path:  # skip the pathological empty case
            index[module_path] = f
    return index


def _build_namespace_packages(module_index: dict[str, Path]) -> set[str]:
    """Identify dotted package prefixes that exist on disk without an `__init__.py`."""
    ns: set[str] = set()
    for mod in module_index:
        parts = mod.split(".")
        for i in range(1, len(parts)):
            prefix = ".".join(parts[:i])
            if prefix not in module_index:
                ns.add(prefix)
    return ns


def _importing_file_package(file_path: Path, root: Path, src_layout: bool = False) -> list[str]:
    """
    Get the package path (as list of parts) that `file_path` resides in,
    used as the anchor for resolving relative imports.
    """
    parts = _rel_parts_for_module(file_path, root, src_layout)
    return parts[:-1]  # drop filename (or __init__.py), keep containing directory chain


def _resolve_relative_import(
    file_path: Path, imp: ImportRecord, root: Path, src_layout: bool = False
) -> str | None:
    """
    Resolve a relative import (level > 0) to an absolute dotted module path,
    anchored at the importing file's package.
    """
    package_parts = _importing_file_package(file_path, root, src_layout=src_layout)

    # level=1 means "current package" -> climb 0 extra levels from package_parts
    climb = imp.level - 1
    if climb > len(package_parts):
        return None
    anchor_parts = package_parts[: len(package_parts) - climb] if climb else package_parts

    if imp.module:
        anchor_parts = anchor_parts + imp.module.split(".")

    return ".".join(anchor_parts) if anchor_parts else None


def _resolve_import(
    file_path: Path,
    imp: ImportRecord,
    root: Path,
    module_index: dict[str, Path],
    src_layout: bool = False,
) -> Path | None:
    """
    Resolve a single ImportRecord to its primary local file path, or None if not found.
    """
    if imp.is_relative:
        dotted = _resolve_relative_import(file_path, imp, root, src_layout=src_layout)
        if dotted is None:
            return None
        submodule_candidates = [f"{dotted}.{name}" if dotted else name for name in imp.names if name != "*"]
        candidates = submodule_candidates + [dotted]
    else:
        submodule_candidates = [
            f"{imp.module}.{name}" if imp.module else name for name in imp.names if name != "*"
        ]
        candidates = submodule_candidates + [imp.module]

    for candidate in candidates:
        if candidate in module_index:
            return module_index[candidate]
    return None


def _ancestor_init_files(
    source_file: Path,
    target_file: Path,
    module_index: dict[str, Path],
    file_to_module: dict[Path, str],
    nodes: dict[Path, FileSymbolMap],
) -> list[Path]:
    """Return non-empty ancestor `__init__.py` files executed before importing `target_file`."""
    dotted = file_to_module.get(target_file, "")
    if "." not in dotted:
        return []
    parts = dotted.split(".")
    ancestors: list[Path] = []
    for i in range(1, len(parts)):
        anc_dotted = ".".join(parts[:i])
        anc_file = module_index.get(anc_dotted)
        if anc_file is None or anc_file == source_file or anc_file == target_file:
            continue
        anc_map = nodes.get(anc_file)
        if anc_map is not None and anc_map.has_code:
            ancestors.append(anc_file)
    return ancestors


def _follow_reexports(
    init_file: Path,
    symbol_names: list[str],
    root: Path,
    module_index: dict[str, Path],
    file_to_module: dict[Path, str],
    nodes: dict[Path, FileSymbolMap],
    src_layout: bool,
    visited: set[tuple[Path, str]] | None = None,
) -> list[Path]:
    """Trace names imported from an `__init__.py` to the submodules that define/re-export them."""
    if visited is None:
        visited = set()
    init_map = nodes.get(init_file)
    if init_map is None or init_map.parse_error:
        return []

    init_dotted = file_to_module.get(init_file, "")
    if symbol_names == ["*"]:
        if init_map.all_exports is not None:
            requested = list(init_map.all_exports)
        else:
            requested = [
                (i.alias or n)
                for i in init_map.imports
                for n in i.names
                if n != "*" and not (i.alias or n).startswith("_")
            ]
    else:
        requested = [n for n in symbol_names if n != "*"]

    targets: list[Path] = []
    for sym in requested:
        key = (init_file, sym)
        if key in visited:
            continue
        visited.add(key)

        # Direct submodule under package (e.g. __all__ = ["sub"] where pkg/sub.py exists)
        sub_mod = f"{init_dotted}.{sym}" if init_dotted else sym
        if sub_mod in module_index:
            sub_file = module_index[sub_mod]
            if sub_file not in targets:
                targets.append(sub_file)
            continue

        # Re-exported from an import statement inside __init__.py
        for re_imp in init_map.imports:
            exported_names = [re_imp.alias or n for n in re_imp.names]
            if sym not in exported_names:
                continue
            resolved = _resolve_import(init_file, re_imp, root, module_index, src_layout=src_layout)
            if resolved is None:
                continue
            if resolved not in targets:
                targets.append(resolved)
            if resolved.name == "__init__.py" and resolved != init_file:
                for deeper in _follow_reexports(
                    resolved, [sym], root, module_index, file_to_module, nodes, src_layout, visited
                ):
                    if deeper not in targets:
                        targets.append(deeper)
    return targets


def _resolve_import_targets(
    file_path: Path,
    imp: ImportRecord,
    root: Path,
    module_index: dict[str, Path],
    file_to_module: dict[Path, str],
    namespace_packages: set[str],
    nodes: dict[Path, FileSymbolMap],
    src_layout: bool,
) -> tuple[list[Path], bool]:
    """
    Resolve an ImportRecord into `(local_target_files, is_external)`.
    Namespace-package imports return `([], False)`.
    """
    if imp.is_relative:
        base_dotted = _resolve_relative_import(file_path, imp, root, src_layout=src_layout)
        if base_dotted is None:
            return [], True
    else:
        base_dotted = imp.module

    primary = _resolve_import(file_path, imp, root, module_index, src_layout=src_layout)
    if primary is None:
        if not imp.names and base_dotted in namespace_packages:
            return [], False
        return [], True

    targets: list[Path] = [primary]
    for anc in _ancestor_init_files(file_path, primary, module_index, file_to_module, nodes):
        if anc not in targets:
            targets.append(anc)

    if primary.name == "__init__.py" and imp.names and primary == module_index.get(base_dotted):
        for re_target in _follow_reexports(
            primary, imp.names, root, module_index, file_to_module, nodes, src_layout
        ):
            if re_target not in targets:
                targets.append(re_target)

    return targets, False


def _format_import_module(imp: ImportRecord) -> str:
    """Return a non-empty module identifier for an ImportRecord."""
    if not imp.is_relative:
        return imp.module
    prefix = "." * imp.level
    if imp.module:
        return f"{prefix}{imp.module}"
    if imp.names:
        return f"{prefix}{imp.names[0]}"
    return prefix


def assemble_graph(root: Path, files: list[Path], nodes: dict[Path, FileSymbolMap]) -> DependencyGraph:
    """
    Build a DependencyGraph from an ALREADY-PARSED set of files.

    Split out from build_dependency_graph() so that Phase 6's caching layer
    can supply a mix of freshly-parsed and cache-loaded FileSymbolMaps here
    without duplicating the module-index/edge-resolution logic. This is the
    "cheap" half of graph construction — no filesystem reads or AST work,
    just dictionary lookups against the module index — which is precisely
    why it's safe to always re-run this in full even when parsing was
    skipped for most files via cache.
    """
    src_layout = _detect_src_layout(root, files)
    module_index = build_module_index(root, files, src_layout=src_layout)
    file_to_module = {p: m for m, p in module_index.items()}
    namespace_packages = _build_namespace_packages(module_index)
    graph = DependencyGraph(
        root=root,
        module_index=module_index,
        namespace_packages=namespace_packages,
        nodes=dict(nodes),
    )

    for f in files:
        symbol_map = nodes[f]
        if symbol_map.parse_error:
            continue  # can't extract edges from a file that failed to parse

        for imp in symbol_map.imports:
            targets, is_external = _resolve_import_targets(
                f, imp, root, module_index, file_to_module, namespace_packages, nodes, src_layout
            )
            mod_name = _format_import_module(imp)
            if not targets:
                graph.edges.append(
                    Edge(
                        from_file=f,
                        to_file=None,
                        imported_names=list(imp.names),
                        is_external=is_external,
                        lineno=imp.lineno,
                        module_name=mod_name,
                        is_type_checking=imp.is_type_checking,
                    )
                )
            else:
                for target_file in targets:
                    graph.edges.append(
                        Edge(
                            from_file=f,
                            to_file=target_file,
                            imported_names=list(imp.names),
                            is_external=False,
                            lineno=imp.lineno,
                            module_name=mod_name,
                            is_type_checking=imp.is_type_checking,
                        )
                    )

    graph._ensure_edge_indexes()
    return graph


def build_dependency_graph(root: str | Path) -> DependencyGraph:
    """
    Entry point for Phase 2: parse every file in the repo and resolve
    every import into a graph edge (local or external).

    This always parses fresh (no cache) — see synapse.cache for the
    cache-aware equivalent used by the CLI by default.
    """
    root = Path(root).resolve()
    files = discover_python_files(root)
    nodes = {f: parse_file(f) for f in files}
    return assemble_graph(root, files, nodes)

