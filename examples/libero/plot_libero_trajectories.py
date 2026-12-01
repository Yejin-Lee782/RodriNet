#!/usr/bin/env python3
"""Compare two *executed* LIBERO rollouts at the EEF and joint levels.

Usage:
  python plot_libero_trajectories.py \
    --baseline data/libero/trajectories/baseline/libero_spatial/task_00/ep_0000.npz \
    --rodrinet data/libero/trajectories/rodrinet/libero_spatial/task_00/ep_0000.npz \
    --out-dir data/libero/trajectory_comparisons

Required NPZ keys:
    eef_pos   (T+1,3) -- world-frame observed EEF positions (m)
    joint_pos (T+1,7) -- observed arm joint positions (rad)
Optional keys:
    eef_quat  (T+1,4) -- observed EEF quaternion [x,y,z,w]
    actions   (T,7)   -- executed policy actions
    task_suite, task_id, episode_idx, seed, init_state_idx,
    replan_steps, success

No paired-time interpolation is performed: each rollout is plotted at its own
simulator control-step index, and is allowed to terminate at a different step.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")  # Save figures on headless evaluation servers.
import matplotlib.pyplot as plt
import numpy as np


def _load(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as data:
        rec = {key: np.array(data[key]) for key in data.files}
    for key, width in (("eef_pos", 3), ("joint_pos", 7)):
        if key not in rec or rec[key].ndim != 2 or rec[key].shape[1] != width:
            raise ValueError(f"{path}: expected {key} to have shape (T+1, {width})")
    if len(rec["eef_pos"]) != len(rec["joint_pos"]):
        raise ValueError(f"{path}: EEF and joint trajectory lengths differ")
    if len(rec["eef_pos"]) < 1:
        raise ValueError(f"{path}: empty trajectory")
    if "eef_quat" in rec and rec["eef_quat"].shape != (len(rec["eef_pos"]), 4):
        raise ValueError(f"{path}: quaternion must have shape (T+1, 4)")
    if "actions" in rec and len(rec["actions"]) != len(rec["eef_pos"]) - 1:
        raise ValueError(f"{path}: actions should have one fewer element than states")
    return rec


def _scalar(record: dict, key: str):
    if key not in record:
        return None
    a = np.asarray(record[key])
    if a.size != 1:
        return None
    return a.item()


def _path_length(p: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def _rotation_from_start_deg(quats: np.ndarray) -> np.ndarray:
    q = np.asarray(quats, dtype=np.float64).copy()
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    dot = np.abs(q @ q[0])
    return np.degrees(2.0 * np.arccos(np.clip(dot, 0.0, 1.0)))


def _metrics(label: str, rec: dict) -> dict:
    p = rec["eef_pos"]
    dq = np.diff(rec["joint_pos"], axis=0)
    speed_step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    return {
        "policy": label,
        "task_suite": _scalar(rec, "task_suite"),
        "task_id": _scalar(rec, "task_id"),
        "episode_idx": _scalar(rec, "episode_idx"),
        "success": _scalar(rec, "success"),
        "steps": len(p) - 1,
        "eef_path_length_m": _path_length(p),
        "eef_displacement_m": float(np.linalg.norm(p[-1] - p[0])),
        "eef_mean_step_displacement_m": float(speed_step.mean()) if len(speed_step) else 0.,
        "joint_total_abs_change_rad": float(np.abs(dq).sum()),
        "joint_mean_step_change_rad": float(np.linalg.norm(dq, axis=1).mean()) if len(dq) else 0.,
    }


def _identity_check(a: dict, b: dict, *, atol: float, require_match: bool) -> None:
    for field in ("task_suite", "task_id", "episode_idx", "init_state_idx", "seed", "replan_steps"):
        left, right = _scalar(a, field), _scalar(b, field)
        if left is not None and right is not None and left != right:
            msg = f"Metadata mismatch: {field}: baseline={left}, rodrinet={right}"
            if require_match:
                raise ValueError(msg)
            warnings.warn(msg, stacklevel=2)
    start_dist = float(np.linalg.norm(a["eef_pos"][0] - b["eef_pos"][0]))
    joint_start_err = float(np.max(np.abs(a["joint_pos"][0] - b["joint_pos"][0])))
    if start_dist > atol or joint_start_err > atol:
        msg = (f"Different starting states (EEF distance={start_dist:.6g} m, "
               f"max joint error={joint_start_err:.6g} rad, tolerance={atol:g}). "
               "Check fixed init state and no-op settling steps.")
        if require_match:
            raise ValueError(msg)
        warnings.warn(msg, stacklevel=2)
    else:
        print(f"[PASS] Matched initial state: EEF={start_dist:.2e}m, max_joint={joint_start_err:.2e}rad")


def _equal_xyz(ax, trajectories: list[np.ndarray]) -> None:
    xyz = np.concatenate(trajectories, axis=0)
    mins, maxs = xyz.min(axis=0), xyz.max(axis=0)
    middle = (mins + maxs) / 2
    radius = max(float(np.max(maxs - mins)) * 0.55, 1e-3)
    for set_lim, center in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), middle):
        set_lim(center - radius, center + radius)
    if hasattr(ax, "set_box_aspect"):
        ax.set_box_aspect((1, 1, 1))


def _save_eef_figure(a: dict, b: dict, out: Path) -> None:
    fig = plt.figure(figsize=(13.5, 9.6), constrained_layout=True)
    axes3d = fig.add_subplot(2, 2, 1, projection="3d")
    axesxy = fig.add_subplot(2, 2, 2)
    axstep = fig.add_subplot(2, 2, 3)
    axrot = fig.add_subplot(2, 2, 4)

    for name, rec, color in (("Baseline", a, "tab:blue"), ("+ RodriNet", b, "tab:orange")):
        pos = rec["eef_pos"]
        axes3d.plot(*pos.T, color=color, lw=2, label=name)
        axes3d.scatter(*pos[0], s=56, color="black", marker="o", zorder=5)
        axes3d.scatter(*pos[-1], s=78, color=color, marker="X", zorder=6)
        axesxy.plot(pos[:, 0], pos[:, 1], lw=2, color=color, label=name)
        axesxy.scatter(pos[0, 0], pos[0, 1], s=40, color="black")
        axesxy.scatter(pos[-1, 0], pos[-1, 1], s=65, color=color, marker="X")
        axstep.plot(np.arange(1, len(pos)), np.linalg.norm(np.diff(pos, axis=0), axis=1),
                    color=color, label=name)
        if "eef_quat" in rec:
            axrot.plot(np.arange(len(pos)), _rotation_from_start_deg(rec["eef_quat"]),
                       color=color, label=name)

    axes3d.set_title("Executed EEF path (world coordinates)")
    axes3d.set_xlabel("X (m)")
    axes3d.set_ylabel("Y (m)")
    axes3d.set_zlabel("Z (m)")
    _equal_xyz(axes3d, [a["eef_pos"], b["eef_pos"]])
    axes3d.legend()

    axesxy.set_title("Top-down XY view")
    axesxy.set_xlabel("X (m)")
    axesxy.set_ylabel("Y (m)")
    axesxy.set_aspect("equal", adjustable="datalim")
    axesxy.grid(True, alpha=0.25)
    axesxy.legend()

    axstep.set_title("EEF travel per control step (not m/s)")
    axstep.set_xlabel("Executed control step")
    axstep.set_ylabel("Step displacement (m)")
    axstep.grid(True, alpha=0.25)
    axstep.legend()

    axrot.set_title("EEF rotation relative to each rollout's start")
    axrot.set_xlabel("Executed control step")
    axrot.set_ylabel("Rotation from start (deg)")
    axrot.grid(True, alpha=0.25)
    if "eef_quat" not in a or "eef_quat" not in b:
        axrot.text(0.5, 0.5, "eef_quat unavailable in one or both files", ha="center", va="center", transform=axrot.transAxes)
    else:
        axrot.legend()
    fig.suptitle("LIBERO: baseline vs Rodrigues residual policy\nBlack circles: starts; X markers: ends", fontsize=13)
    fig.savefig(out, dpi=190, bbox_inches="tight")
    plt.close(fig)


def _save_joint_figure(a: dict, b: dict, out: Path) -> None:
    fig, axs = plt.subplots(4, 2, figsize=(13, 12), sharex=True, constrained_layout=True)
    for j, ax in enumerate(axs.flat):
        if j >= 7:
            ax.axis("off")
            continue
        for name, rec, color in (("Baseline", a, "tab:blue"), ("+ RodriNet", b, "tab:orange")):
            ax.plot(np.arange(len(rec["joint_pos"])), rec["joint_pos"][:, j], label=name, color=color, lw=1.7)
        ax.set_title(f"Joint {j+1}")
        ax.set_ylabel("Angle (rad)")
        ax.grid(True, alpha=0.25)
        if j == 0:
            ax.legend()
    axs[3, 0].set_xlabel("Executed control step")
    axs[2, 1].set_xlabel("Executed control step")
    fig.suptitle("Actual robot joint positions across two LIBERO rollouts", fontsize=14)
    fig.savefig(out, dpi=190, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", required=True, type=Path, help="Baseline rollout NPZ")
    parser.add_argument("--rodrinet", required=True, type=Path, help="RodriNet rollout NPZ")
    parser.add_argument("--out-dir", type=Path, default=Path("data/libero/trajectory_comparisons"))
    parser.add_argument("--start-atol", type=float, default=1e-4, help="Matching tolerance in meters and radians")
    parser.add_argument("--allow-start-mismatch", action="store_true", help="Warn instead of failing if initial states differ")
    args = parser.parse_args()
    a, b = _load(args.baseline), _load(args.rodrinet)
    _identity_check(a, b, atol=args.start_atol, require_match=not args.allow_start_mismatch)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _save_eef_figure(a, b, args.out_dir / "eef_trajectory_comparison.png")
    _save_joint_figure(a, b, args.out_dir / "joint_trajectory_comparison.png")
    stats = [_metrics("baseline", a), _metrics("rodrinet", b)]
    with (args.out_dir / "trajectory_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats[0].keys()))
        writer.writeheader()
        writer.writerows(stats)
    for row in stats:
        print(row)
    for name in ("eef_trajectory_comparison.png", "joint_trajectory_comparison.png", "trajectory_metrics.csv"):
        print("Saved:", args.out_dir / name)
    print("NOTE: Shorter/smoother trajectory alone does not prove higher task success.")


if __name__ == "__main__":
    main()