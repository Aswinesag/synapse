"""CLI integration tests via Typer CliRunner."""
from pathlib import Path

from typer.testing import CliRunner

from synapse.cli import app

runner = CliRunner()
DEMO_REPO = Path(__file__).resolve().parent.parent / "test_fixtures" / "demo_repo"


def test_cli_help() -> None:
    res = runner.invoke(app, ["--help"])
    assert res.exit_code == 0
    assert "map" in res.output
    assert "pack" in res.output


def test_cli_map_no_cache() -> None:
    res = runner.invoke(app, ["map", str(DEMO_REPO), "--no-cache"])
    assert res.exit_code == 0
    assert "files scanned:" in res.output
    assert "local edges:" in res.output


def test_cli_pack_stdout_and_file(tmp_path: Path) -> None:
    target = DEMO_REPO / "main.py"
    res = runner.invoke(app, ["pack", str(target), "--root", str(DEMO_REPO), "--depth", "2", "--no-cache"])
    assert res.exit_code == 0
    assert "# ===== FILE: main.py (depth=0) =====" in res.stdout
    assert "service.py (depth=1)" in res.stdout
    assert "core.py (depth=2)" in res.stdout

    out_file = tmp_path / "packed.txt"
    res_file = runner.invoke(
        app,
        [
            "pack",
            str(target),
            "--root",
            str(DEMO_REPO),
            "--depth",
            "1",
            "--no-cache",
            "--output",
            "file",
            "--out-file",
            str(out_file),
        ],
    )
    assert res_file.exit_code == 0
    assert out_file.exists()
    content = out_file.read_text(encoding="utf-8")
    assert "main.py (depth=0)" in content
    assert "service.py (depth=1)" in content
    assert "core.py" not in content


def test_cli_error_exit_codes(tmp_path: Path) -> None:
    res_missing_root = runner.invoke(app, ["map", str(tmp_path / "nope")])
    assert res_missing_root.exit_code == 1

    res_missing_target = runner.invoke(app, ["pack", str(tmp_path / "missing.py"), "--root", str(tmp_path)])
    assert res_missing_target.exit_code == 1

    f = tmp_path / "a.py"
    f.write_text("x = 1\n", encoding="utf-8")
    res_bad_out = runner.invoke(app, ["pack", str(f), "--root", str(tmp_path), "--no-cache", "-o", "file"])
    assert res_bad_out.exit_code == 1

    res_bad_mode = runner.invoke(app, ["pack", str(f), "--root", str(tmp_path), "--no-cache", "-o", "invalid"])
    assert res_bad_mode.exit_code == 1

    res_neg_depth = runner.invoke(app, ["pack", str(f), "--root", str(tmp_path), "--no-cache", "--depth", "-1"])
    assert res_neg_depth.exit_code == 1


def test_cli_pack_broken_syntax_file_does_not_crash() -> None:
    broken = Path(__file__).resolve().parent.parent / "test_fixtures" / "broken.py"
    res = runner.invoke(app, ["pack", str(broken), "--no-cache"])
    assert res.exit_code == 0
    assert "def broken(:" in res.stdout
    assert "parse error" in res.stderr.lower()


def test_cli_pack_relative_target_from_cwd_with_root_option(tmp_path: Path, monkeypatch) -> None:
    sub = tmp_path / "repo"
    sub.mkdir()
    (sub / "main.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    res = runner.invoke(app, ["pack", "repo/main.py", "--root", "repo", "--no-cache"])
    assert res.exit_code == 0
    assert "main.py (depth=0)" in res.stdout


def test_cli_pack_out_file_creates_parent_dirs(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    nested_out = tmp_path / "nested" / "dir" / "packed.txt"
    res = runner.invoke(
        app,
        ["pack", str(tmp_path / "a.py"), "--root", str(tmp_path), "--no-cache", "-o", "file", "--out-file", str(nested_out)],
    )
    assert res.exit_code == 0
    assert nested_out.exists()


def test_cli_pack_cp1252_console_encoding_does_not_crash(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys

    f = tmp_path / "unicode_src.py"
    f.write_text('MSG = "\u26a0 warning — emdash"\n', encoding="utf-8")
    repo_root = Path(__file__).resolve().parent.parent
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONPATH": str(repo_root)}
    proc = subprocess.run(
        [sys.executable, "-m", "synapse.cli", "pack", str(f), "--root", str(tmp_path), "--budget", "1", "--no-cache"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
    )
    assert proc.returncode == 0, proc.stderr.decode("cp1252", errors="replace")


def test_cli_pack_exclude_type_checking_flag(tmp_path: Path) -> None:
    (tmp_path / "types_mod.py").write_text("class Heavy: pass\n", encoding="utf-8")
    (tmp_path / "main.py").write_text(
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    import types_mod\n",
        encoding="utf-8",
    )
    res_inc = runner.invoke(app, ["pack", str(tmp_path / "main.py"), "--root", str(tmp_path), "--no-cache"])
    assert res_inc.exit_code == 0
    assert "types_mod.py" in res_inc.stdout

    res_exc = runner.invoke(
        app,
        ["pack", str(tmp_path / "main.py"), "--root", str(tmp_path), "--no-cache", "--exclude-type-checking"],
    )
    assert res_exc.exit_code == 0
    assert "types_mod.py" not in res_exc.stdout


def test_cli_pack_symbols_flag_slices_unused_definitions(tmp_path: Path) -> None:
    (tmp_path / "lib.py").write_text(
        "def used_fn():\n"
        "    return 1\n"
        "\n"
        "def huge_unused_fn():\n"
        "    return 2\n",
        encoding="utf-8",
    )
    (tmp_path / "main.py").write_text("from lib import used_fn\nprint(used_fn())\n", encoding="utf-8")

    res_full = runner.invoke(app, ["pack", str(tmp_path / "main.py"), "--root", str(tmp_path), "--no-cache"])
    assert res_full.exit_code == 0
    assert "huge_unused_fn" in res_full.stdout

    res_sym = runner.invoke(
        app,
        ["pack", str(tmp_path / "main.py"), "--root", str(tmp_path), "--no-cache", "--symbols"],
    )
    assert res_sym.exit_code == 0
    assert "def used_fn():" in res_sym.stdout
    assert "huge_unused_fn" not in res_sym.stdout


def test_cli_version_flag() -> None:
    for flag in ("--version", "-V"):
        res = runner.invoke(app, [flag])
        assert res.exit_code == 0
        assert "synapse" in res.stdout
        assert "0." in res.stdout


def test_cli_pack_output_formats(tmp_path: Path) -> None:
    import json
    import xml.etree.ElementTree as ET

    (tmp_path / "dep.py").write_text("VAL = 'a < b & c'\n", encoding="utf-8")
    (tmp_path / "main.py").write_text("from dep import VAL\n", encoding="utf-8")
    base_args = ["pack", str(tmp_path / "main.py"), "--root", str(tmp_path), "--no-cache"]

    res_md = runner.invoke(app, [*base_args, "--format", "markdown"])
    assert res_md.exit_code == 0
    assert "```python" in res_md.stdout
    assert "dep.py" in res_md.stdout

    res_xml = runner.invoke(app, [*base_args, "--format", "xml"])
    assert res_xml.exit_code == 0
    root_el = ET.fromstring(res_xml.stdout)
    assert root_el.tag == "synapse_pack"
    file_els = root_el.findall("file")
    assert [el.attrib["path"] for el in file_els] == ["main.py", "dep.py"]
    assert "a < b & c" in (file_els[1].text or "")

    res_json = runner.invoke(app, [*base_args, "--format", "json"])
    assert res_json.exit_code == 0
    data = json.loads(res_json.stdout)
    assert data["target"] == "main.py"
    assert [f["path"] for f in data["files"]] == ["main.py", "dep.py"]
    assert data["total_stripped"] > 0

    res_bad = runner.invoke(app, [*base_args, "--format", "yaml"])
    assert res_bad.exit_code == 1


def test_cli_map_json() -> None:
    import json

    res = runner.invoke(app, ["map", str(DEMO_REPO), "--no-cache", "--json"])
    assert res.exit_code == 0
    data = json.loads(res.stdout)
    assert data["files_scanned"] >= 5
    assert data["local_edges"] >= 3
    assert data["external_imports"] >= 1
    assert data["parse_errors"] == []
