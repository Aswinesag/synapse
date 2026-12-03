"""Repository hygiene checks."""
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_gitignore_ignores_python_cache_and_build_artifacts() -> None:
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    lines = {line.strip() for line in gitignore.splitlines() if line.strip() and not line.startswith("#")}
    for expected in (".synapse/", "__pycache__/", "*.py[cod]", ".pytest_cache/"):
        assert expected in lines, f"Missing {expected!r} in .gitignore"


def test_no_pyc_files_tracked_in_git() -> None:
    res = subprocess.run(
        ["git", "ls-files", "*.pyc", "*__pycache__*"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    tracked = [line for line in res.stdout.splitlines() if line.strip()]
    assert tracked == [], f"Compiled bytecode tracked in git: {tracked}"


def test_license_and_packaging_metadata_present() -> None:
    license_file = REPO_ROOT / "LICENSE"
    assert license_file.exists(), "Missing LICENSE file"
    assert "MIT License" in license_file.read_text(encoding="utf-8")

    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'license = "MIT"' in pyproject
    assert 'license-files = ["LICENSE"]' in pyproject
    assert "classifiers = [" in pyproject


def test_readme_documents_cli_flags_and_behavior() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for token in (
        "--symbols",
        "--format",
        "--exclude-type-checking",
        "--no-cache",
        "--json",
        "--version",
        "tiktoken",
        ".synapse/",
    ):
        assert token in readme, f"README.md missing documentation for {token!r}"
