"""
synapse.clipboard
==================

Platform-aware clipboard writer.

The tricky case is WSL2: it's Linux under the hood, so naive detection via
sys.platform says "linux" and would route to xclip/xsel — but WSL2 has no
X server by default, so those fail. WSL2 provides interop access to Windows
executables on PATH, so the correct approach is to shell out to Windows'
own clip.exe, which expects UTF-16LE encoded input on stdin (Windows'
clipboard text format), not UTF-8.

HONESTY NOTE: the WSL2 path below is built from documented WSL interop
behavior and clip.exe's known encoding requirement, but this module was
developed and tested in a plain Linux container — NOT real WSL2 — so the
clip.exe branch itself has not been executed end-to-end. The stdout/file
output paths in the CLI are the verified fallback if this doesn't behave
as expected on your actual machine.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys


def _is_wsl() -> bool:
    """Detect WSL by checking for 'microsoft' in the kernel release string,
    which is how both WSL1 and WSL2 self-identify."""
    try:
        with open("/proc/version") as f:
            return "microsoft" in f.read().lower()
    except FileNotFoundError:
        return False


def copy_to_clipboard(text: str) -> tuple[bool, str]:
    """
    Attempt to copy text to the system clipboard.

    Returns (success, message) rather than raising, because clipboard
    failure should never crash the CLI — it should fall back to telling
    the user to redirect output manually.
    """
    system = platform.system()

    if system == "Linux" and _is_wsl():
        if shutil.which("clip.exe") is None:
            return False, "clip.exe not found on PATH (WSL interop may be disabled)"
        try:
            subprocess.run(
                ["clip.exe"],
                input=text.encode("utf-16-le"),
                check=True,
            )
            return True, "Copied to clipboard via clip.exe (WSL interop)"
        except (subprocess.CalledProcessError, OSError) as e:
            return False, f"clip.exe invocation failed: {e}"

    if system == "Darwin":
        try:
            subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True)
            return True, "Copied to clipboard via pbcopy"
        except (subprocess.CalledProcessError, OSError, FileNotFoundError) as e:
            return False, f"pbcopy failed: {e}"

    if system == "Linux":
        for tool, args in (("xclip", ["xclip", "-selection", "clipboard"]), ("xsel", ["xsel", "--clipboard", "--input"])):
            if shutil.which(tool):
                try:
                    subprocess.run(args, input=text.encode("utf-8"), check=True)
                    return True, f"Copied to clipboard via {tool}"
                except (subprocess.CalledProcessError, OSError):
                    continue
        return False, "No clipboard tool found (tried xclip, xsel) — install one, or use --output stdout/file"

    if system == "Windows":
        try:
            subprocess.run(["clip"], input=text.encode("utf-16-le"), check=True, shell=False)
            return True, "Copied to clipboard via clip"
        except (subprocess.CalledProcessError, OSError) as e:
            return False, f"clip invocation failed: {e}"

    return False, f"Unsupported platform for clipboard: {system}"
