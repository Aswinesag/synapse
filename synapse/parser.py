"""
synapse.parser
==============

Phase 1: Single-file AST parsing.

Responsible for turning one Python source file into a structured,
serializable representation of:
  - every top-level and nested definition (functions, classes, methods)
  - every import statement (stdlib / third-party / local, unresolved at this phase)

This module does NOT resolve imports to file paths (that's Phase 2),
and does NOT compute tokens (Phase 4). It only builds the raw symbol map.
"""

from __future__ import annotations

import ast
import tokenize
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ImportRecord:
    """A single import statement, normalized regardless of import style."""

    module: str            # e.g. "os.path" or "mypackage.utils"
    names: list[str]       # e.g. ["join"] for `from os.path import join`; [] for `import os.path`
    alias: str | None      # e.g. "np" for `import numpy as np`
    lineno: int
    is_relative: bool      # True for `from . import foo` / `from ..pkg import bar`
    level: int             # relative import level (0 = absolute)


@dataclass
class DefinitionRecord:
    """A function, method, or class definition."""

    name: str
    kind: str               # "function" | "async_function" | "class" | "method" | "async_method"
    lineno: int
    end_lineno: int | None
    parent: str | None      # enclosing class name, if this is a method; else None
    decorators: list[str]   # decorator names as source-like strings, e.g. "staticmethod"
    docstring: str | None


@dataclass
class FileSymbolMap:
    """Full symbol map for a single source file."""

    path: Path
    imports: list[ImportRecord] = field(default_factory=list)
    definitions: list[DefinitionRecord] = field(default_factory=list)
    parse_error: str | None = None  # populated if the file failed to parse (e.g. SyntaxError)


def _decorator_to_str(node: ast.expr) -> str:
    """Best-effort stringification of a decorator node without using ast.unparse
    quirks for complex cases; falls back to unparse for anything non-trivial."""
    try:
        return ast.unparse(node)
    except Exception:
        return "<decorator>"


def _get_docstring(node: ast.AST) -> str | None:
    doc = ast.get_docstring(node, clean=True)
    return doc


def read_python_source(path: str | Path) -> str:
    """Read a Python source file honoring UTF-8 BOMs and PEP 263 coding cookies."""
    with tokenize.open(path) as f:
        return f.read()


def parse_file(path: str | Path) -> FileSymbolMap:
    """
    Parse a single Python file and extract its import + definition symbol map.

    This is intentionally the ONLY function in Phase 1 that touches the filesystem.
    Everything else in this module operates on already-parsed AST nodes, which
    keeps the extraction logic testable without real files.
    """
    path = Path(path)
    try:
        source = read_python_source(path)
    except (OSError, UnicodeDecodeError, LookupError) as e:
        return FileSymbolMap(path=path, parse_error=f"read_error: {e}")
    except SyntaxError as e:
        return FileSymbolMap(path=path, parse_error=f"syntax_error: {e}")

    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as e:
        return FileSymbolMap(path=path, parse_error=f"syntax_error: {e}")

    symbol_map = FileSymbolMap(path=path)
    symbol_map.imports = _extract_imports(tree)
    symbol_map.definitions = _extract_definitions(tree)
    return symbol_map


def _extract_imports(tree: ast.Module) -> list[ImportRecord]:
    """
    Walk the FULL tree (not just top-level) for import statements.

    Design decision: imports nested inside functions (lazy imports / conditional
    imports) are still real dependencies of the file, so we use ast.walk here
    rather than only scanning tree.body. This matters for dependency tracing —
    missing a lazy import would silently break the dependency graph in Phase 2.
    """
    imports: list[ImportRecord] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(
                    ImportRecord(
                        module=alias.name,
                        names=[],
                        alias=alias.asname,
                        lineno=node.lineno,
                        is_relative=False,
                        level=0,
                    )
                )
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                imports.append(
                    ImportRecord(
                        module=module,
                        names=[alias.name],
                        alias=alias.asname,
                        lineno=node.lineno,
                        is_relative=node.level > 0,
                        level=node.level,
                    )
                )

    return imports


def _extract_definitions(tree: ast.Module) -> list[DefinitionRecord]:
    """
    Walk the tree for function/class definitions, tracking parent class context
    so methods are distinguishable from free functions.

    Design decision: we do a manual recursive walk here instead of ast.walk()
    because we need PARENT context (is this def inside a ClassDef?) which
    ast.walk() does not give you — it flattens the tree and loses the
    parent/child relationship. This is the key architectural difference
    between "walk for imports" (order/nesting doesn't matter) and
    "walk for definitions" (nesting IS the signal that separates a method
    from a function).
    """
    definitions: list[DefinitionRecord] = []

    def visit(node: ast.AST, parent_class: str | None) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                definitions.append(
                    DefinitionRecord(
                        name=child.name,
                        kind="class",
                        lineno=child.lineno,
                        end_lineno=getattr(child, "end_lineno", None),
                        parent=parent_class,
                        decorators=[_decorator_to_str(d) for d in child.decorator_list],
                        docstring=_get_docstring(child),
                    )
                )
                # Recurse into the class body with parent context set
                visit(child, child.name)

            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                is_async = isinstance(child, ast.AsyncFunctionDef)
                if parent_class is not None:
                    kind = "async_method" if is_async else "method"
                else:
                    kind = "async_function" if is_async else "function"

                definitions.append(
                    DefinitionRecord(
                        name=child.name,
                        kind=kind,
                        lineno=child.lineno,
                        end_lineno=getattr(child, "end_lineno", None),
                        parent=parent_class,
                        decorators=[_decorator_to_str(d) for d in child.decorator_list],
                        docstring=_get_docstring(child),
                    )
                )
                # Recurse into the function body. A function/method nested inside
                # another function is never itself a "method" — parent_class only
                # applies to direct class-body members — so we always pass None here,
                # regardless of what parent_class was at this level.
                visit(child, None)

            else:
                visit(child, parent_class)

    visit(tree, None)
    return definitions
