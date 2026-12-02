#!/usr/bin/env python3
"""Valida processo, janela Qt/X11, renderizador e visão do FIRASim gráfico."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PID_FILE = ROOT / "logs" / "external_training_queue" / "firasim_gui.pid"
EXPECTED_BINARY = ROOT / "third_party" / "FIRASim" / "bin" / "FIRASim"


class GuiDiagnosticError(RuntimeError):
    pass


def _run(command: list[str], *, timeout: float = 5.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command, capture_output=True, text=True, timeout=timeout, check=False
    )


def _process(pid: int) -> dict[str, Any]:
    process_dir = Path("/proc") / str(pid)
    if not process_dir.is_dir():
        raise GuiDiagnosticError(f"PID FIRASim não está ativo: {pid}")
    executable = (process_dir / "exe").resolve()
    expected = EXPECTED_BINARY.resolve()
    if executable != expected:
        raise GuiDiagnosticError(f"PID {pid} não executa FIRASim esperado: {executable}")
    command = (process_dir / "cmdline").read_bytes().replace(b"\0", b" ").decode(
        "utf-8", errors="replace"
    ).strip()
    if "--headless" in command or " -H" in command:
        raise GuiDiagnosticError("FIRASim ativo está em modo headless")
    return {"pid": pid, "executable": str(executable), "command": command}


def _window_candidates() -> list[str]:
    if not os.environ.get("DISPLAY"):
        raise GuiDiagnosticError("DISPLAY ausente; sessão gráfica não está acessível")
    result = _run(["xprop", "-root", "_NET_CLIENT_LIST"])
    candidates = re.findall(r"0x[0-9a-fA-F]+", result.stdout)
    if candidates:
        return candidates
    # O Weston/WSLg pode não publicar _NET_CLIENT_LIST, embora as janelas Xwayland
    # estejam mapeadas. A árvore X11 é a fonte de fallback observada no WSLg.
    tree = _run(["xwininfo", "-root", "-tree"])
    if tree.returncode:
        raise GuiDiagnosticError(
            "desktop X11 não acessível por xprop nem xwininfo: "
            f"{result.stderr.strip()} {tree.stderr.strip()}"
        )
    return list(dict.fromkeys(re.findall(r"^\s*(0x[0-9a-fA-F]+)\s", tree.stdout, re.M)))


def _mapped_window(pid: int) -> dict[str, Any]:
    inspected: list[dict[str, str]] = []
    for window_id in _window_candidates():
        properties = _run(
            ["xprop", "-id", window_id, "WM_NAME", "_NET_WM_NAME", "WM_CLASS", "_NET_WM_PID"]
        )
        text = properties.stdout
        pid_match = re.search(r"_NET_WM_PID\([^)]*\)\s*=\s*(\d+)", text)
        name_match = re.search(r"(?:_NET_WM_NAME|WM_NAME)\([^)]*\)\s*=\s*(.+)", text)
        inspected.append({"id": window_id, "properties": text.strip()})
        identifies_firasim = "firasim" in text.lower() or "grsim" in text.lower()
        identifies_pid = pid_match is not None and int(pid_match.group(1)) == pid
        if not (identifies_firasim and identifies_pid):
            continue
        info = _run(["xwininfo", "-id", window_id])
        if info.returncode:
            raise GuiDiagnosticError(f"xwininfo falhou para {window_id}")
        mapped = "Map State: IsViewable" in info.stdout
        width = re.search(r"Width:\s*(\d+)", info.stdout)
        height = re.search(r"Height:\s*(\d+)", info.stdout)
        if not mapped:
            raise GuiDiagnosticError(f"janela FIRASim não está visível: {window_id}")
        return {
            "id": window_id,
            "title": name_match.group(1).strip() if name_match else None,
            "pid": int(pid_match.group(1)),
            "mapped": True,
            "width": int(width.group(1)) if width else None,
            "height": int(height.group(1)) if height else None,
        }
    raise GuiDiagnosticError(
        f"nenhuma janela FIRASim mapeada para PID {pid}; "
        f"janelas inspecionadas={len(inspected)}"
    )


def _renderer() -> dict[str, Any]:
    result = _run(["glxinfo", "-B"], timeout=10.0)
    if result.returncode:
        return {"available": False, "error": result.stderr.strip()}
    values: dict[str, str] = {}
    for line in result.stdout.splitlines():
        if ":" in line:
            name, value = line.split(":", 1)
            values[name.strip().lower()] = value.strip()
    renderer = values.get("opengl renderer string")
    lower = (renderer or "").lower()
    return {
        "available": True,
        "direct_rendering": values.get("direct rendering"),
        "vendor": values.get("opengl vendor string"),
        "renderer": renderer,
        "version": values.get("opengl version string"),
        "software_renderer": any(name in lower for name in ("llvmpipe", "softpipe")),
    }


def _vision() -> dict[str, Any]:
    from vsss_ai.firasim_client import FIRASimClient

    with FIRASimClient(default_timeout=3.0) as client:
        first = client.receive_frame(timeout=3.0)
        second = client.receive_frame(after_step=first.step, timeout=3.0)
    return {
        "first_step": first.step,
        "second_step": second.step,
        "advancing": second.step != first.step,
        "blue_robots": len(second.blue),
        "yellow_robots": len(second.yellow),
        "commands_sent": 0,
    }


def diagnose_gui(pid_file: Path = DEFAULT_PID_FILE, *, include_vision: bool = True) -> dict[str, Any]:
    if not pid_file.is_file():
        raise GuiDiagnosticError(f"PID file ausente: {pid_file}")
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
    except (OSError, ValueError) as exc:
        raise GuiDiagnosticError(f"PID file inválido: {pid_file}") from exc
    renderer = _renderer()
    if not renderer.get("available"):
        raise GuiDiagnosticError(
            "OpenGL/GLX não pôde ser consultado; renderização não validada: "
            f"{renderer.get('error')}"
        )
    document = {
        "schema_version": 1,
        "wsl": "microsoft" in Path("/proc/version").read_text().lower(),
        "display": os.environ.get("DISPLAY"),
        "wayland_display": os.environ.get("WAYLAND_DISPLAY"),
        "xdg_runtime_dir": os.environ.get("XDG_RUNTIME_DIR"),
        "process": _process(pid),
        "window": _mapped_window(pid),
        "renderer": renderer,
        "vision": _vision() if include_vision else None,
        "success": True,
    }
    return document


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pid-file", type=Path, default=DEFAULT_PID_FILE)
    parser.add_argument("--window-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        document = diagnose_gui(
            args.pid_file.resolve(), include_vision=not args.window_only
        )
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(document, indent=2), encoding="utf-8")
        print(json.dumps(document, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"success": False, "error": str(exc)}, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
