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

import sys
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


@app.command()
def map(
    root: Path = typer.Argument(Path("."), help="Repo root to scan."),
    no_cache: bool = typer.Option(False, "--no-cache", help="Force a full re-parse, ignoring the cache."),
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

    # Build the actual packed content reusing stripped sources computed above.
    packed_parts = []
    for f in report.files:
        rel = f.file.relative_to(root)
        packed_parts.append(f"# ===== FILE: {rel} (depth={f.depth}) =====\n{f.stripped_source}")

    packed_content = "\n\n".join(packed_parts)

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
