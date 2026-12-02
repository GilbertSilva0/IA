#!/usr/bin/env python3
"""Regenera gráficos científicos a partir dos logs brutos da avaliação UVF."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

from vsss_ai.config import UVFConfig
from vsss_ai.uvf import UnivectorField


PHYSICAL_CONTACT_DISTANCE_M = 0.060


def load_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def row_has_target_contact(row: dict) -> bool:
    """Usa a geometria registrada; logs legados caem no diagnóstico de 6 cm."""

    value = row.get("target_contact")
    if value not in (None, ""):
        return str(value).strip().lower() in ("1", "true", "yes")
    return float(row["distance_to_target"]) < PHYSICAL_CONTACT_DISTANCE_M


def save_field(report: dict, output: Path) -> None:
    scenario = next(
        item["scenario"]
        for item in report["episodes"]
        if item["category"] == "three_obstacles"
    )
    config = UVFConfig(**report["uvf_parameters"])
    field = UnivectorField(config)
    xs = np.linspace(-0.68, 0.68, 25)
    ys = np.linspace(-0.58, 0.58, 21)
    xx, yy = np.meshgrid(xs, ys)
    uu = np.zeros_like(xx)
    vv = np.zeros_like(yy)
    target = (scenario["target"]["x"], scenario["target"]["y"])
    obstacles = [(item["x"], item["y"]) for item in scenario["obstacles"]]
    for row in range(xx.shape[0]):
        for column in range(xx.shape[1]):
            direction = field.direction(
                (float(xx[row, column]), float(yy[row, column])), target, obstacles
            ).direction
            uu[row, column], vv[row, column] = direction
    fig, axis = plt.subplots(figsize=(9, 7))
    axis.quiver(xx, yy, uu, vv, color="#2f5d8a", alpha=0.75, pivot="mid")
    axis.add_patch(Rectangle((-0.75, -0.65), 1.5, 1.3, fill=False, linewidth=2))
    for obstacle in obstacles:
        axis.add_patch(Circle(obstacle, 0.0375, color="#d95f02", alpha=0.75))
    axis.scatter(*target, marker="*", s=220, color="#1b9e77", label="Alvo")
    axis.scatter(
        scenario["agent"]["x"], scenario["agent"]["y"],
        marker="o", s=90, color="#7570b3", label="Início",
    )
    axis.set(title=f"Campo vetorial UVF — {scenario['scenario_id']}", xlabel="x (m)", ylabel="y (m)")
    axis.set_aspect("equal")
    axis.legend()
    axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def save_trajectories(report: dict, rows: list[dict], output: Path) -> None:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["scenario_id"]].append(row)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
    for axis, category in zip(axes, ("clear", "three_obstacles")):
        episodes = [item for item in report["episodes"] if item["category"] == category]
        for episode in episodes:
            trajectory = grouped[episode["scenario_id"]]
            x = [float(item["robot_x"]) for item in trajectory]
            y = [float(item["robot_y"]) for item in trajectory]
            color = "#1b9e77" if episode["success"] else "#d95f02"
            axis.plot(x, y, color=color, alpha=0.65, linewidth=1.2)
            axis.scatter(x[0], y[0], color="#7570b3", s=10)
            axis.scatter(
                episode["scenario"]["target"]["x"],
                episode["scenario"]["target"]["y"],
                marker="*", color="#1b9e77", s=30,
            )
        axis.add_patch(Rectangle((-0.75, -0.65), 1.5, 1.3, fill=False))
        axis.set_title(
            "Sem obstrução nominal"
            if category == "clear"
            else "Três obstáculos como bloqueadores parciais"
        )
        axis.set_xlabel("x (m)")
        axis.grid(alpha=0.2)
        axis.set_aspect("equal")
    axes[0].set_ylabel("y (m)")
    fig.suptitle("Trajetórias reais no FIRASim (verde=sucesso, laranja=falha)")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def save_trajectories_until_contact(report: dict, rows: list[dict], output: Path) -> None:
    """Mostra somente a navegação até o primeiro contato físico diagnóstico."""

    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["scenario_id"]].append(row)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
    for axis, category in zip(axes, ("clear", "three_obstacles")):
        episodes = [item for item in report["episodes"] if item["category"] == category]
        for episode in episodes:
            trajectory = grouped[episode["scenario_id"]]
            contact_index = next(
                (
                    index
                    for index, item in enumerate(trajectory)
                    if row_has_target_contact(item)
                ),
                len(trajectory) - 1,
            )
            segment = trajectory[: contact_index + 1]
            x = [float(item["robot_x"]) for item in segment]
            y = [float(item["robot_y"]) for item in segment]
            axis.plot(x, y, color="#2f5d8a", alpha=0.75, linewidth=1.2)
            axis.scatter(x[0], y[0], color="#7570b3", s=10)
            axis.scatter(x[-1], y[-1], color="#d95f02", s=10)
            axis.scatter(
                episode["scenario"]["target"]["x"],
                episode["scenario"]["target"]["y"],
                marker="*", color="#1b9e77", s=30,
            )
        axis.add_patch(Rectangle((-0.75, -0.65), 1.5, 1.3, fill=False))
        axis.set_title(
            "Sem obstrução nominal"
            if category == "clear"
            else "Três obstáculos como bloqueadores parciais"
        )
        axis.set_xlabel("x (m)")
        axis.grid(alpha=0.2)
        axis.set_aspect("equal")
    axes[0].set_ylabel("y (m)")
    fig.suptitle(
        "Trajetórias até contato geométrico ou término sem sucesso"
    )
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def save_rates(report: dict, output: Path) -> None:
    episodes = report["episodes"]
    total = len(episodes)
    counts = [
        sum(item["success"] for item in episodes),
        sum(item["obstacle_collision"] for item in episodes),
        sum(item["wall_collision"] for item in episodes),
    ]
    labels = ["Sucesso", "Colisão obstáculo", "Colisão parede"]
    fig, axis = plt.subplots(figsize=(8, 5))
    bars = axis.bar(labels, [100.0 * value / total for value in counts], color=["#1b9e77", "#d95f02", "#7570b3"])
    axis.bar_label(bars, labels=[f"{value}/{total}" for value in counts])
    axis.set_ylim(0, 100)
    axis.set_ylabel("Taxa (%)")
    axis.set_title("Taxas observadas — baseline UVF puro")
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def save_steps(report: dict, output: Path) -> None:
    successful_steps = [item["steps"] for item in report["episodes"] if item["success"]]
    fig, axis = plt.subplots(figsize=(8, 5))
    if successful_steps:
        bins = min(12, max(3, len(set(successful_steps))))
        axis.hist(successful_steps, bins=bins, color="#2f5d8a", edgecolor="white")
        axis.axvline(np.mean(successful_steps), color="#d95f02", linestyle="--", label=f"média={np.mean(successful_steps):.1f}")
        axis.legend()
    else:
        axis.text(0.5, 0.5, "Nenhum sucesso observado", ha="center", va="center", transform=axis.transAxes)
    axis.set_xlabel("Passos até o alvo")
    axis.set_ylabel("Episódios")
    axis.set_title("Distribuição de passos dos episódios bem-sucedidos")
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def save_contact_steps(rows: list[dict], output: Path) -> None:
    """Distribuição do primeiro contato quadrado-círculo registrado."""

    first_contact: dict[str, int] = {}
    for row in rows:
        scenario_id = row["scenario_id"]
        if (
            scenario_id not in first_contact
            and row_has_target_contact(row)
        ):
            first_contact[scenario_id] = int(row["step"])
    steps = list(first_contact.values())
    fig, axis = plt.subplots(figsize=(8, 5))
    if steps:
        bins = min(12, max(3, len(set(steps))))
        axis.hist(steps, bins=bins, color="#2f5d8a", edgecolor="white")
        axis.axvline(
            np.mean(steps),
            color="#d95f02",
            linestyle="--",
            label=f"média={np.mean(steps):.1f}",
        )
        axis.legend()
    else:
        axis.text(
            0.5, 0.5, "Nenhum contato físico observado",
            ha="center", va="center", transform=axis.transAxes,
        )
    axis.set_xlabel("Passos até o primeiro contato geométrico")
    axis.set_ylabel("Episódios")
    axis.set_title(
        f"Contato físico quadrado-círculo ({len(steps)} episódios)"
    )
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    report = json.loads(args.summary.read_text(encoding="utf-8"))
    rows = load_rows(Path(report["trajectory_csv"]))
    output_dir = args.output_dir or args.summary.with_suffix("")
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "uvf_field": output_dir / "uvf_field.png",
        "trajectories": output_dir / "trajectories.png",
        "trajectories_until_physical_contact": output_dir / "trajectories_until_physical_contact.png",
        "rates": output_dir / "rates.png",
        "steps_to_target": output_dir / "steps_to_target.png",
        "steps_to_physical_contact": output_dir / "steps_to_physical_contact.png",
    }
    save_field(report, outputs["uvf_field"])
    save_trajectories(report, rows, outputs["trajectories"])
    save_trajectories_until_contact(
        report, rows, outputs["trajectories_until_physical_contact"]
    )
    save_rates(report, outputs["rates"])
    save_steps(report, outputs["steps_to_target"])
    save_contact_steps(rows, outputs["steps_to_physical_contact"])
    manifest = output_dir / "plots_manifest.json"
    manifest.write_text(json.dumps({key: str(value) for key, value in outputs.items()}, indent=2), encoding="utf-8")
    print(json.dumps({key: str(value) for key, value in outputs.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

