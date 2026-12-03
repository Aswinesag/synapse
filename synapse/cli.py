"""
synapse.cli
===========

Phase 5: CLI entry point.

Two commands:
  synapse map <root>                 - scan a repo, print a structural summary
  synapse pack <target> [options]    - extract a surgical dependency chain,
                                        count tokens, and output packed source

Design rule enforced throughout: diagnostics/summaries go to STDERR, only
the actual packed code content goes to STDOUT. This keeps `synapse pack
file.py > context.txt` (or piping into another tool) clean.
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from importlib.metadata import PackageNotFoundError, version as pkg_version
from pathlib import Path
from typing import Optional

import typer

from synapse.cache import build_dependency_graph_cached
from synapse.chain import extract_chain
from synapse.clipboard import copy_to_clipboard
from synapse.graph import build_dependency_graph
from synapse.symbols import extract_symbol_chain
from synapse.tokens import compute_chain_tokens, compute_sources_tokens

app = typer.Typer(help="synapse: surgical dependency-chain extraction for AI coding agents.")

VALID_PACK_FORMATS = ("text", "markdown", "xml", "json")


def _get_version() -> str:
    try:
        return pkg_version("synapse-ast")
    except PackageNotFoundError:
        return "0.1.0"


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"synapse {_get_version()}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show version and exit.",
    ),
) -> None:
    """synapse CLI root callback."""


def _configure_stdio() -> None:
    """Prevent UnicodeEncodeError crashes on legacy Windows console encodings (e.g. cp1252)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(errors="replace")
            except Exception:
                pass


def _err(msg: str) -> None:
    typer.secho(msg, err=True)


def _format_packed_output(
    output_format: str,
    root: Path,
    target: Path,
    depth: int,
    truncated: bool,
    report,
    symbol_labels: dict[Path, list[str]],
) -> str:
    """Render packed chain sources in the requested format."""
    if output_format == "text":
        parts = [
            f"# ===== FILE: {f.file.relative_to(root)} (depth={f.depth}) =====\n{f.stripped_source}"
            for f in report.files
        ]
        return "\n\n".join(parts)

    if output_format == "markdown":
        blocks = []
        for f in report.files:
            rel = f.file.relative_to(root).as_posix()
            fence = "````" if "```" in f.stripped_source else "```"
            blocks.append(f"### `{rel}` (depth={f.depth})\n\n{fence}python\n{f.stripped_source}\n{fence}")
        return "\n\n".join(blocks)

    if output_format == "xml":
        root_el = ET.Element(
            "synapse_pack",
            {
                "target": target.relative_to(root).as_posix(),
                "depth": str(depth),
                "total_stripped": str(report.total_stripped),
                "total_raw": str(report.total_raw),
                "truncated": str(truncated).lower(),
            },
        )
        for f in report.files:
            attrs = {
                "path": f.file.relative_to(root).as_posix(),
                "depth": str(f.depth),
                "stripped_tokens": str(f.stripped_tokens.count),
                "raw_tokens": str(f.raw_tokens.count),
            }
            if f.file in symbol_labels:
                attrs["symbols"] = ",".join(symbol_labels[f.file])
            el = ET.SubElement(root_el, "file", attrs)
            el.text = f.stripped_source
        ET.indent(root_el)
        return ET.tostring(root_el, encoding="unicode")

    if output_format == "json":
        payload = {
            "target": target.relative_to(root).as_posix(),
            "depth": depth,
            "total_raw": report.total_raw,
            "total_stripped": report.total_stripped,
            "truncated": truncated,
            "approximate": report.any_approximate,
            "files": [
                {
                    "path": f.file.relative_to(root).as_posix(),
                    "depth": f.depth,
                    "raw_tokens": f.raw_tokens.count,
                    "stripped_tokens": f.stripped_tokens.count,
                    **({"symbols": symbol_labels[f.file]} if f.file in symbol_labels else {}),
                    "content": f.stripped_source,
                }
                for f in report.files
            ],
        }
        return json.dumps(payload, indent=2)

    raise ValueError(f"Unsupported format: {output_format}")


@app.command()
def map(
    root: Path = typer.Argument(Path("."), help="Repo root to scan."),
    no_cache: bool = typer.Option(False, "--no-cache", help="Force a full re-parse, ignoring the cache."),
    json_output: bool = typer.Option(False, "--json", help="Print structural summary as JSON."),
) -> None:
    """Scan a repository and print a structural summary (files, edges, errors)."""
    _configure_stdio()
    root = root.resolve()
    if not root.exists():
        _err(f"Error: path does not exist: {root}")
        raise typer.Exit(code=1)

    if no_cache:
        graph = build_dependency_graph(root)
    else:
        graph, stats = build_dependency_graph_cached(root)
        _err(f"cache: {stats.hits} hit, {stats.touched} touched, {stats.misses} reparsed, {stats.dropped} dropped")
        if stats.gitignore_updated:
            _err("  + added .synapse/ to .gitignore")

    parse_errors = [(p, m.parse_error) for p, m in graph.nodes.items() if m.parse_error]
    local_edges = [e for e in graph.edges if not e.is_external]
    external_edges = [e for e in graph.edges if e.is_external]

    if json_output:
        typer.echo(
            json.dumps(
                {
                    "root": str(root),
                    "files_scanned": len(graph.nodes),
                    "local_edges": len(local_edges),
                    "external_imports": len(external_edges),
                    "parse_errors": [
                        {"path": p.relative_to(root).as_posix(), "error": err}
                        for p, err in parse_errors
                    ],
                },
                indent=2,
            )
        )
        return

    typer.secho(f"synapse map: {root}", bold=True)
    typer.echo(f"  files scanned:     {len(graph.nodes)}")
    typer.echo(f"  local edges:       {len(local_edges)}")
    typer.echo(f"  external imports:  {len(external_edges)}")
    typer.echo(f"  parse errors:      {len(parse_errors)}")

    if parse_errors:
        typer.secho("\n  Files with parse errors (excluded from graph edges):", fg=typer.colors.YELLOW)
        for path, error in parse_errors:
            typer.echo(f"    {path.relative_to(root)}: {error}")


@app.command()
def pack(
    target: Path = typer.Argument(..., help="Target file to extract a dependency chain from."),
    root: Path = typer.Option(Path("."), "--root", help="Repo root (defaults to current directory)."),
    depth: int = typer.Option(2, "--depth", "-d", help="Max traversal depth for local dependencies."),
    budget: Optional[int] = typer.Option(None, "--budget", "-b", help="Token budget; warns if exceeded."),
    output: str = typer.Option("stdout", "--output", "-o", help="stdout | clipboard | file"),
    out_file: Optional[Path] = typer.Option(None, "--out-file", help="Path to write when --output file."),
    output_format: str = typer.Option("text", "--format", "-f", help="text | markdown | xml | json"),
    strip_comments: bool = typer.Option(True, "--strip-comments/--keep-comments"),
    strip_docstrings: bool = typer.Option(True, "--strip-docstrings/--keep-docstrings"),
    strip_blank_lines: bool = typer.Option(True, "--strip-blank/--keep-blank"),
    include_type_checking: bool = typer.Option(
        True,
        "--include-type-checking/--exclude-type-checking",
        help="Include or exclude imports inside `if TYPE_CHECKING:` blocks.",
    ),
    symbols: bool = typer.Option(
        False,
        "--symbols/--full-files",
        help="Extract only referenced functions/classes from dependency files instead of full files.",
    ),
    no_cache: bool = typer.Option(False, "--no-cache", help="Force a full re-parse, ignoring the cache."),
) -> None:
    """Extract a surgical dependency chain from a target file and output packed source."""
    _configure_stdio()
    if depth < 0:
        _err("Error: --depth must be >= 0")
        raise typer.Exit(code=1)
    if budget is not None and budget < 0:
        _err("Error: --budget must be >= 0")
        raise typer.Exit(code=1)
    if output_format not in VALID_PACK_FORMATS:
        _err(f"Error: unknown --format value '{output_format}' (expected {'|'.join(VALID_PACK_FORMATS)})")
        raise typer.Exit(code=1)

    root = root.resolve()
    if target.is_absolute():
        target = target.resolve()
    elif target.exists():
        target = target.resolve()
    else:
        target = (root / target).resolve()

    if not target.exists():
        _err(f"Error: target file does not exist: {target}")
        raise typer.Exit(code=1)

    if no_cache:
        graph = build_dependency_graph(root)
    else:
        graph, cache_stats = build_dependency_graph_cached(root)
        _err(
            f"cache: {cache_stats.hits} hit, {cache_stats.touched} touched, "
            f"{cache_stats.misses} reparsed, {cache_stats.dropped} dropped"
        )
        if cache_stats.gitignore_updated:
            _err("  + added .synapse/ to .gitignore")

    if target not in graph.nodes:
        _err(f"Error: target file not found under repo root during scan: {target}")
        _err(f"(root scanned was: {root})")
        raise typer.Exit(code=1)

    target_map = graph.nodes[target]
    if target_map.parse_error:
        _err(f"Warning: target has a parse error ({target_map.parse_error}); dependencies could not be traced.")

    symbol_labels: dict[Path, list[str]] = {}
    try:
        if symbols:
            sym_chain = extract_symbol_chain(
                graph,
                target,
                max_depth=depth,
                include_type_checking=include_type_checking,
            )
            truncated = sym_chain.truncated
            symbol_labels = {
                item.file: item.symbols for item in sym_chain.items if not item.is_full_file
            }
            report = compute_sources_tokens(
                sym_chain.target,
                [(item.file, item.depth, item.source) for item in sym_chain.items],
                budget=budget,
                strip_comments=strip_comments,
                strip_docstrings=strip_docstrings,
                strip_blank_lines=strip_blank_lines,
            )
        else:
            chain = extract_chain(
                graph,
                target,
                max_depth=depth,
                include_type_checking=include_type_checking,
            )
            truncated = chain.truncated
            report = compute_chain_tokens(
                chain,
                budget=budget,
                strip_comments=strip_comments,
                strip_docstrings=strip_docstrings,
                strip_blank_lines=strip_blank_lines,
            )
    except ValueError as e:
        _err(f"Error: {e}")
        raise typer.Exit(code=1)

    # One-time approximation warning, per the user-specified format.
    if report.any_approximate:
        _err("⚠ tiktoken unreachable — using approximate token counts (~4 chars/token)")

    # Summary table -> stderr only.
    _err(f"\nsynapse pack: {target.relative_to(root)}  (depth={depth})")
    for f in report.files:
        marker = "*" if f.depth == 0 else " "
        sym_suffix = ""
        if f.file in symbol_labels:
            syms = symbol_labels[f.file]
            preview = ",".join(syms[:5]) + (f",+{len(syms) - 5}" if len(syms) > 5 else "")
            sym_suffix = f"  symbols={preview}"
        _err(
            f"  {marker} [{f.depth}] {f.file.relative_to(root)}"
            f"  raw={f.raw_tokens.count}  stripped={f.stripped_tokens.count}{sym_suffix}"
        )
    if truncated:
        _err(f"  (chain truncated at depth={depth} — some files have unexplored local deps; increase --depth)")

    budget_line = f"\n  total: {report.total_stripped} tokens (stripped), {report.total_raw} raw"
    if report.budget is not None:
        budget_line += f"  |  budget={report.budget}"
    _err(budget_line)

    if report.over_budget:
        _err(f"  ⚠ OVER BUDGET by {report.total_stripped - report.budget} tokens")

    packed_content = _format_packed_output(
        output_format=output_format,
        root=root,
        target=target,
        depth=depth,
        truncated=truncated,
        report=report,
        symbol_labels=symbol_labels,
    )

    if output == "stdout":
        typer.echo(packed_content)
    elif output == "clipboard":
        success, message = copy_to_clipboard(packed_content)
        _err(message)
        if not success:
            _err("Falling back: printing to stdout instead.")
            typer.echo(packed_content)
    elif output == "file":
        if out_file is None:
            _err("Error: --output file requires --out-file <path>")
            raise typer.Exit(code=1)
        try:
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(packed_content, encoding="utf-8")
        except OSError as e:
            _err(f"Error: could not write to {out_file}: {e}")
            raise typer.Exit(code=1)
        _err(f"Written to {out_file.resolve()}")
    else:
        _err(f"Error: unknown --output value '{output}' (expected stdout|clipboard|file)")
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
