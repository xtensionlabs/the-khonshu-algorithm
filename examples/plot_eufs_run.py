"""Plot EUFS pose traces, track cones, and the Stage C global racing line."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def _load_run(run_dir: Path) -> dict[str, object]:
    pose_rows = _read_csv(run_dir / "poses.csv")
    if not pose_rows:
        raise ValueError(f"No pose samples found in {run_dir / 'poses.csv'}")
    groups: dict[tuple[int, str], list[dict[str, float]]] = {}
    for row in pose_rows:
        point = {
            "time": float(row["sim_time_s"]),
            "lap": int(row["lap"]),
            "stage": row["stage"],
            "x": float(row["x_m"]),
            "y": float(row["y_m"]),
            "yaw": float(row["yaw_rad"]),
            "speed": float(row["speed_mps"]),
        }
        if not all(math.isfinite(value) for value in point.values() if isinstance(value, float)):
            continue
        groups.setdefault((point["lap"], point["stage"]), []).append(point)

    cone_rows = _read_csv(run_dir / "track_cones.csv")
    cones: dict[str, np.ndarray] = {}
    for color in ("blue", "yellow", "orange", "big_orange", "unknown"):
        points = [
            (float(row["x_m"]), float(row["y_m"]))
            for row in cone_rows
            if row["color"] == color
        ]
        if points:
            cones[color] = np.asarray(points, dtype=float)

    line_rows = _read_csv(run_dir / "stage_c_racing_line.csv")
    racing_line = np.asarray(
        [(float(row["x_m"]), float(row["y_m"])) for row in line_rows],
        dtype=float,
    )
    if racing_line.ndim != 2 or racing_line.shape[1:] != (2,):
        racing_line = np.zeros((0, 2), dtype=float)
    return {"dir": run_dir, "groups": groups, "cones": cones, "line": racing_line}


def _trace_metrics(points: list[dict[str, float]], line: np.ndarray) -> dict[str, float]:
    xy = np.asarray([(point["x"], point["y"]) for point in points], dtype=float)
    segments = np.diff(xy, axis=0)
    distance = float(np.linalg.norm(segments, axis=1).sum())
    speeds = np.asarray([point["speed"] for point in points], dtype=float)
    metrics = {
        "samples": float(len(points)),
        "path_length_m": distance,
        "speed_median_mps": float(np.median(speeds)),
        "speed_p95_mps": float(np.percentile(speeds, 95)),
        "speed_max_mps": float(np.max(speeds)),
        "mean_distance_to_stage_c_line_m": math.nan,
        "p95_distance_to_stage_c_line_m": math.nan,
        "minimum_cone_footprint_clearance_m": math.nan,
    }
    if len(line) > 0:
        distances, _ = cKDTree(line).query(xy, k=1)
        metrics["mean_distance_to_stage_c_line_m"] = float(np.mean(distances))
        metrics["p95_distance_to_stage_c_line_m"] = float(np.percentile(distances, 95))
    return metrics


def _minimum_cone_footprint_clearance(
    points: list[dict[str, float]], cones: dict[str, np.ndarray]
) -> float:
    cone_groups = [array for array in cones.values() if len(array)]
    if not cone_groups:
        return math.nan
    cone_xy = np.vstack(cone_groups)
    half_length, half_width, cone_radius = 1.2, 0.7, 0.15
    minimum = math.inf
    for point in points:
        dx = cone_xy[:, 0] - point["x"]
        dy = cone_xy[:, 1] - point["y"]
        cosine, sine = math.cos(point["yaw"]), math.sin(point["yaw"])
        along = dx * cosine + dy * sine
        lateral = -dx * sine + dy * cosine
        outside = np.hypot(
            np.maximum(np.abs(along) - half_length, 0.0),
            np.maximum(np.abs(lateral) - half_width, 0.0),
        )
        minimum = min(minimum, float(np.min(outside - cone_radius)))
    return minimum


def _write_metrics(runs: list[dict[str, object]], output_path: Path) -> None:
    fields = (
        "run",
        "lap",
        "stage",
        "samples",
        "path_length_m",
        "speed_median_mps",
        "speed_p95_mps",
        "speed_max_mps",
        "mean_distance_to_stage_c_line_m",
        "p95_distance_to_stage_c_line_m",
        "minimum_cone_footprint_clearance_m",
    )
    with output_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            groups = run["groups"]
            line = run["line"]
            for (lap, stage), points in sorted(groups.items()):
                metrics = _trace_metrics(points, line if stage == "stage_c" else np.zeros((0, 2)))
                metrics["minimum_cone_footprint_clearance_m"] = (
                    _minimum_cone_footprint_clearance(points, run["cones"])
                )
                writer.writerow(
                    {
                        "run": run["dir"].name,
                        "lap": lap,
                        "stage": stage,
                        **{
                            key: f"{value:.4f}" if math.isfinite(value) else ""
                            for key, value in metrics.items()
                        },
                    }
                )


def plot_runs(run_dirs: list[Path], output: Path | None = None) -> Path:
    runs = [_load_run(run_dir) for run_dir in run_dirs]
    if output is None:
        output = runs[0]["dir"] / "path_comparison.png"
    output.parent.mkdir(parents=True, exist_ok=True)

    figure, (map_axis, speed_axis) = plt.subplots(
        2,
        1,
        figsize=(11, 12),
        gridspec_kw={"height_ratios": [3.3, 1.0]},
        constrained_layout=True,
    )
    stage_colors = {"stage_a": "#137c8b", "stage_c": "#d1495b"}
    cone_colors = {"blue": "#2864dc", "yellow": "#e6b800"}
    metric_rows = []

    for run_index, run in enumerate(runs):
        run_name = run["dir"].name
        for color, points in run["cones"].items():
            map_axis.scatter(
                points[:, 0],
                points[:, 1],
                s=10,
                c=cone_colors.get(color, "#777777"),
                alpha=0.55,
                linewidths=0,
                label=f"{color.title()} boundary cones" if run_index == 0 else None,
                zorder=1,
            )

        line = run["line"]
        if len(line):
            closed_line = np.vstack((line, line[0]))
            map_axis.plot(
                closed_line[:, 0],
                closed_line[:, 1],
                color="#202020",
                linestyle=(0, (4, 3)),
                linewidth=1.7,
                alpha=0.85,
                label="Stage C C1 minimum-curvature reference",
                zorder=2,
            )

        for (lap, stage), points in sorted(run["groups"].items()):
            if len(points) < 2:
                continue
            xy = np.asarray([(point["x"], point["y"]) for point in points])
            color = stage_colors.get(stage, "#888888")
            label = f"{run_name}: lap {lap} {stage.replace('_', ' ')}"
            map_axis.plot(
                xy[:, 0],
                xy[:, 1],
                color=color,
                linewidth=2.1,
                alpha=0.85,
                label=label,
                zorder=3,
            )
            map_axis.scatter(xy[0, 0], xy[0, 1], marker="o", s=24, color=color, zorder=4)
            metrics = _trace_metrics(
                points, line if stage == "stage_c" else np.zeros((0, 2))
            )
            metrics["minimum_cone_footprint_clearance_m"] = (
                _minimum_cone_footprint_clearance(points, run["cones"])
            )
            metric_rows.append((run_name, lap, stage, metrics))

            delta = np.diff(xy, axis=0)
            cumulative_distance = np.concatenate(
                ([0.0], np.cumsum(np.linalg.norm(delta, axis=1)))
            )
            speeds = [point["speed"] for point in points]
            speed_axis.plot(
                cumulative_distance,
                speeds,
                color=color,
                linewidth=1.6,
                label=f"lap {lap} {stage.replace('_', ' ')}",
            )

    map_axis.set_title("EUFS driven traces against Stage C global racing line")
    map_axis.set_xlabel("Map X (m)")
    map_axis.set_ylabel("Map Y (m)")
    map_axis.set_aspect("equal", adjustable="datalim")
    map_axis.grid(True, alpha=0.2)
    map_axis.legend(loc="best", fontsize=8)
    speed_axis.set_title("Measured speed along each lap")
    speed_axis.set_xlabel("Distance along recorded trace (m)")
    speed_axis.set_ylabel("Speed (m/s)")
    speed_axis.grid(True, alpha=0.25)
    speed_axis.legend(loc="best", fontsize=8)

    stage_c_metrics = [
        metrics
        for _, _, stage, metrics in metric_rows
        if stage == "stage_c" and math.isfinite(metrics["mean_distance_to_stage_c_line_m"])
    ]
    if stage_c_metrics:
        mean_deviation = float(
            np.mean([metric["mean_distance_to_stage_c_line_m"] for metric in stage_c_metrics])
        )
        p95_deviation = float(
            np.mean([metric["p95_distance_to_stage_c_line_m"] for metric in stage_c_metrics])
        )
        figure.suptitle(
            "Stage C actual trace to C1 reference: "
            f"mean {mean_deviation:.2f} m, p95 {p95_deviation:.2f} m",
            fontsize=10,
        )
    figure.savefig(output, dpi=180)
    plt.close(figure)

    metrics_path = output.parent / "metrics.csv"
    _write_metrics(runs, metrics_path)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path, help="One or more EUFS output folders")
    parser.add_argument("--output", type=Path, help="Optional PNG path for comparisons across runs")
    args = parser.parse_args()
    output = plot_runs(args.run_dirs, args.output)
    print(f"Saved EUFS path comparison: {output}")


if __name__ == "__main__":
    main()
