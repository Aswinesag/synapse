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
