#!/usr/bin/env python3
"""Verificação da máquina de destino para o piloto 20B (somente leitura; não treina).

Verifica, separadamente:
  1. Python, pacotes, projeto instalado;
  2. integridade dos arquivos científicos transferidos (SHA-256);
  3. PyTorch/CUDA e custo das REDES (atualizações DDPG sintéticas) em CPU e CUDA;
  4. FIRASim (binário, sessão gráfica) e, com --with-firasim, instância única,
     janela, quadros e o ritmo da SIMULAÇÃO num passo curto do ambiente.

O ritmo físico é limitado pelo intervalo de controle de 0,1 s em tempo real;
uma GPU não acelera o FIRASim. A decisão de dispositivo usa as duas medidas.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = {"torch": "2.12.1", "numpy": "2.3.4", "gymnasium": "1.2.2", "protobuf": "4.21.12", "matplotlib": "3.11.2"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_python() -> dict[str, Any]:
    result: dict[str, Any] = {"python": platform.python_version(), "python_ok": sys.version_info >= (3, 12),
                              "platform": platform.platform(), "machine": platform.machine(),
                              "cpu_count": os.cpu_count(), "packages": {}}
    for name, expected in REQUIRED.items():
        module_name = "google.protobuf" if name == "protobuf" else name
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "?")
            result["packages"][name] = {"version": version, "expected": expected,
                                        "matches": version.split("+")[0] == expected}
        except ImportError as error:
            result["packages"][name] = {"error": str(error)}
    try:
        importlib.import_module("vsss_ai.env")
        result["project_importable"] = True
    except Exception as error:  # noqa: BLE001
        result["project_importable"] = f"{type(error).__name__}: {error}"
    return result


def check_integrity() -> dict[str, Any]:
    protocol_path = ROOT / "configs" / "stage20b_pilot_protocol_v1.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    files = {"actor": (protocol["actor"]["checkpoint"], protocol["actor"]["sha256"]),
             "warmup_dataset": (protocol["warmup_dataset"]["path"], protocol["warmup_dataset"]["sha256"]),
             "evaluation_scenarios": (protocol["evaluation"]["scenarios"], protocol["evaluation"]["scenarios_sha256"])}
    for variant, info in protocol["variants"].items():
        files[f"profile_{variant}"] = (info["profile"], info["profile_sha256"])
        files[f"guard_{variant}"] = (info["guard"], info["guard_sha256"])
    report: dict[str, Any] = {"protocol_sha256": sha256(protocol_path), "files": {}}
    for name, (relative, expected) in files.items():
        path = ROOT / relative
        actual = sha256(path) if path.exists() else None
        report["files"][name] = {"path": relative, "present": path.exists(), "matches": actual == expected}
    manifest = ROOT / "PACKAGE_MANIFEST.sha256.json"
    if manifest.exists():
        entries = json.loads(manifest.read_text(encoding="utf-8"))["files"]
        bad = [e["path"] for e in entries if not (ROOT / e["path"]).exists() or sha256(ROOT / e["path"]) != e["sha256"]]
        report["package_manifest"] = {"files": len(entries), "mismatches": bad[:20], "ok": not bad}
    report["ok"] = all(item["matches"] for item in report["files"].values()) and report.get("package_manifest", {}).get("ok", True)
    return report


def benchmark_networks(updates: int) -> dict[str, Any]:
    import torch

    from vsss_ai.ddpg.agent import DDPGAgent
    from vsss_ai.ddpg.config import DDPGConfig
    from vsss_ai.ddpg.replay_buffer import ReplayBuffer
    import numpy as np

    result: dict[str, Any] = {"torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
                              "cuda_version": torch.version.cuda,
                              "cuda_devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                              if torch.cuda.is_available() else [], "ms_per_ddpg_update": {}}
    rng = np.random.default_rng(0)
    replay = ReplayBuffer(16, 1, 5000, seed=0)
    for _ in range(2000):
        replay.add(rng.normal(size=16), rng.uniform(-3, 3, size=1), float(rng.normal()), rng.normal(size=16), False, False)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for device in devices:
        agent = DDPGAgent(DDPGConfig(), seed=0, device=device)
        for _ in range(10):
            agent.update(replay)
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(updates):
            agent.update(replay)
        if device == "cuda":
            torch.cuda.synchronize()
        result["ms_per_ddpg_update"][device] = 1000 * (time.perf_counter() - start) / updates
    return result


def check_firasim(with_simulator: bool, steps: int) -> dict[str, Any]:
    binary = ROOT / "third_party" / "FIRASim" / "bin" / "FIRASim"
    result: dict[str, Any] = {"binary_present": binary.exists(), "binary_executable": os.access(binary, os.X_OK),
                              "display": os.environ.get("DISPLAY"), "wayland_display": os.environ.get("WAYLAND_DISPLAY"),
                              "protobuf_generated": (ROOT / "protocol" / "generated" / "packet_pb2.py").exists(),
                              "xdpyinfo_available": shutil.which("xdpyinfo") is not None}
    if not with_simulator:
        return result
    sys.path.insert(0, str(ROOT / "tools"))
    from firasim_gui_diagnostics import diagnose_gui  # noqa: E402

    result["gui"] = diagnose_gui()
    if not result["gui"].get("success"):
        return result
    import numpy as np

    from vsss_ai.experiment_config import load_experiment_profile
    from vsss_ai.env import VSSSNavigationEnv

    profile = load_experiment_profile(ROOT / "configs" / "stage20b_pilot_base_v1.json")
    config = profile.environment_config()
    scenario = json.loads((ROOT / "configs" / "stage20b_pilot_evaluation_scenarios_v1.json").read_text(encoding="utf-8"))["scenarios"][0]
    env = VSSSNavigationEnv(config=config)
    try:
        started = time.perf_counter()
        observation, info = env.reset(seed=int(scenario["seed"]), options={"scenario": scenario})
        reset_s = time.perf_counter() - started
        times = []
        for _ in range(steps):
            heading = float(np.arctan2(observation[9], observation[8]))
            t0 = time.perf_counter()
            observation, _r, terminated, truncated, step_info = env.step(np.array([heading], np.float32))
            times.append(time.perf_counter() - t0)
            if terminated or truncated:
                break
        result["simulation"] = {"collision_model": info["methodology"]["collision_model"], "reset_s": reset_s,
                                "steps": len(times), "mean_step_s": sum(times) / len(times),
                                "max_step_s": max(times), "control_interval_s": config.control_interval_s,
                                "last_reason": step_info.get("termination_reason"),
                                "client_stats": {"valid_frames": env.client.stats.valid_frames,
                                                 "stale_or_repeated_frames": env.client.stats.stale_or_repeated_frames}}
    finally:
        env.close()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-firasim", action="store_true", help="exige FIRASim gráfico já iniciado")
    parser.add_argument("--network-updates", type=int, default=200)
    parser.add_argument("--simulation-steps", type=int, default=20)
    parser.add_argument("--output", type=Path, default=ROOT / "logs" / "remote_environment_check.json")
    args = parser.parse_args()
    report: dict[str, Any] = {"root": str(ROOT), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    report["python"] = check_python()
    report["integrity"] = check_integrity()
    report["networks"] = benchmark_networks(args.network_updates)
    report["firasim"] = check_firasim(args.with_firasim, args.simulation_steps)
    net = report["networks"]["ms_per_ddpg_update"]
    sim = report["firasim"].get("simulation")
    if sim:
        per_step_s = sim["mean_step_s"]
        report["device_recommendation"] = {
            "network_ms_per_update": net,
            "simulation_s_per_step": per_step_s,
            "network_fraction_of_step_cpu": (net["cpu"] / 1000) / (per_step_s + net["cpu"] / 1000),
            "rule": "use cuda só se a fração de rede em CPU for relevante (> 0,2) e cuda for mais rápida",
            "recommended": "cuda" if "cuda" in net and net["cuda"] < net["cpu"] and (net["cpu"] / 1000) / per_step_s > 0.2 else "cpu",
        }
    checks = {
        "python>=3.12": report["python"]["python_ok"],
        "packages_match": all(p.get("matches") for p in report["python"]["packages"].values()),
        "project_importable": report["python"]["project_importable"] is True,
        "integrity": report["integrity"]["ok"],
        "firasim_binary": report["firasim"]["binary_present"] and report["firasim"]["binary_executable"],
        "graphical_session": bool(report["firasim"]["display"] or report["firasim"]["wayland_display"]),
    }
    if args.with_firasim:
        checks["firasim_gui_and_frames"] = bool(report["firasim"].get("gui", {}).get("success"))
        checks["simulation_v2"] = bool(sim) and sim["collision_model"] == "v2_physical_contact"
    report["checks"] = checks
    report["ready"] = all(checks.values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"checks": checks, "ready": report["ready"], "networks": report["networks"],
                      "simulation": sim, "device_recommendation": report.get("device_recommendation")},
                     indent=2, ensure_ascii=False, default=str))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
