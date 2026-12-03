"""Tests for synapse.clipboard (with mocked OS/subprocess)."""
import subprocess

import synapse.clipboard as cb


def test_clipboard_windows_success(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(cb.platform, "system", lambda: "Windows")
    monkeypatch.setattr(cb.subprocess, "run", lambda args, **kw: calls.append((args, kw)))

    ok, msg = cb.copy_to_clipboard("hello")
    assert ok is True
    assert "clip" in msg
    assert calls[0][0] == ["clip"]
    assert calls[0][1]["input"] == "hello".encode("utf-16-le")


def test_clipboard_wsl_missing_clip_exe(monkeypatch) -> None:
    monkeypatch.setattr(cb.platform, "system", lambda: "Linux")
    monkeypatch.setattr(cb, "_is_wsl", lambda: True)
    monkeypatch.setattr(cb.shutil, "which", lambda name: None)

    ok, msg = cb.copy_to_clipboard("hello")
    assert ok is False
    assert "clip.exe not found" in msg


def test_clipboard_linux_xclip_fallback(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(cb.platform, "system", lambda: "Linux")
    monkeypatch.setattr(cb, "_is_wsl", lambda: False)
    monkeypatch.setattr(cb.shutil, "which", lambda name: "/usr/bin/xclip" if name == "xclip" else None)
    monkeypatch.setattr(cb.subprocess, "run", lambda args, **kw: calls.append((args, kw)))

    ok, msg = cb.copy_to_clipboard("hello")
    assert ok is True
    assert "xclip" in msg
    assert calls[0][1]["input"] == b"hello"


def test_clipboard_failure_returns_false(monkeypatch) -> None:
    monkeypatch.setattr(cb.platform, "system", lambda: "Darwin")

    def boom(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "pbcopy")

    monkeypatch.setattr(cb.subprocess, "run", boom)
    ok, msg = cb.copy_to_clipboard("hello")
    assert ok is False
    assert "pbcopy failed" in msg
