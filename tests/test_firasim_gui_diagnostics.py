from __future__ import annotations

from types import SimpleNamespace

import pytest

from tools import firasim_gui_diagnostics as gui


def test_mapped_firasim_window_requires_matching_pid_and_viewable(monkeypatch):
    monkeypatch.setattr(gui, "_window_candidates", lambda: ["0x100001", "0x100002"])

    def fake_run(command, **_kwargs):
        if command[:3] == ["xprop", "-id", "0x100001"]:
            return SimpleNamespace(returncode=0, stdout='WM_NAME(STRING) = "Other"\n_NET_WM_PID(CARDINAL) = 7', stderr="")
        if command[:3] == ["xprop", "-id", "0x100002"]:
            return SimpleNamespace(
                returncode=0,
                stdout='WM_NAME(STRING) = "FIRASim - [Simulator]"\nWM_CLASS(STRING) = "FIRASim", "grSim"\n_NET_WM_PID(CARDINAL) = 42',
                stderr="",
            )
        return SimpleNamespace(
            returncode=0,
            stdout="Width: 1900\nHeight: 1100\nMap State: IsViewable\n",
            stderr="",
        )

    monkeypatch.setattr(gui, "_run", fake_run)
    result = gui._mapped_window(42)
    assert result["mapped"] is True
    assert result["width"] == 1900
    assert result["height"] == 1100
    assert result["pid"] == 42


def test_renderer_identifies_software_fallback(monkeypatch):
    monkeypatch.setattr(
        gui,
        "_run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=0,
            stdout=(
                "direct rendering: Yes\n"
                "OpenGL vendor string: Mesa\n"
                "OpenGL renderer string: llvmpipe (LLVM)\n"
                "OpenGL version string: 4.5\n"
            ),
            stderr="",
        ),
    )
    result = gui._renderer()
    assert result["available"]
    assert result["software_renderer"] is True
    assert "llvmpipe" in result["renderer"]


def test_diagnose_rejects_unvalidated_renderer(tmp_path, monkeypatch):
    pid_file = tmp_path / "firasim.pid"
    pid_file.write_text("42", encoding="utf-8")
    monkeypatch.setattr(gui, "_process", lambda _pid: {"pid": 42})
    monkeypatch.setattr(gui, "_mapped_window", lambda _pid: {"mapped": True})
    monkeypatch.setattr(
        gui, "_renderer", lambda: {"available": False, "error": "no GLX"}
    )
    with pytest.raises(gui.GuiDiagnosticError, match="renderização não validada"):
        gui.diagnose_gui(pid_file, include_vision=False)
