"""Tiny LIBERO rollout recorder for examples/libero/main.py.

Place alongside `examples/libero/main.py` and import TrajectoryRecorder.

The first state must be recorded *after* LIBERO's initial no-op stabilization
steps and *before* the first policy action. Subsequent states are recorded
immediately after env.step(action). This yields T+1 states and T actions.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class TrajectoryRecorder:
    def __init__(
        self,
        output_root: str | Path,
        policy_name: str,
        task_suite: str,
        task_id: int,
        episode_idx: int,
        seed: int,
        replan_steps: int,
        *,
        init_state_idx: int | None = None,
        task_description: str = "",
    ) -> None:
        self.output_root = Path(output_root)
        self.policy_name = policy_name
        self.task_suite = task_suite
        self.task_id = int(task_id)
        self.episode_idx = int(episode_idx)
        self.init_state_idx = int(init_state_idx if init_state_idx is not None else episode_idx)
        self.seed = int(seed)
        self.replan_steps = int(replan_steps)
        self.task_description = task_description
        self.eef_pos: list[np.ndarray] = []
        self.eef_quat: list[np.ndarray] = []
        self.joint_pos: list[np.ndarray] = []
        self.gripper_qpos: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []

    @property
    def has_started(self) -> bool:
        return len(self.eef_pos) > 0

    def _add_observation(self, obs: dict) -> None:
        def get(name: str, shape: tuple[int, ...]) -> np.ndarray:
            value = np.asarray(obs[name], dtype=np.float32).copy()
            if value.shape != shape:
                raise ValueError(f"{name}: expected {shape}, got {value.shape}")
            return value

        self.eef_pos.append(get("robot0_eef_pos", (3,)))
        self.eef_quat.append(get("robot0_eef_quat", (4,)))
        self.joint_pos.append(get("robot0_joint_pos", (7,)))
        self.gripper_qpos.append(np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(-1).copy())

    def start(self, obs: dict) -> None:
        """Capture the shared start state immediately before policy control."""
        if self.has_started:
            raise RuntimeError("The trajectory has already been started")
        self._add_observation(obs)

    def record_step(self, action: np.ndarray, next_obs: dict) -> None:
        """Capture one executed action and its resulting state."""
        if not self.has_started:
            raise RuntimeError("Call recorder.start(obs) before record_step")
        action_array = np.asarray(action, dtype=np.float32).reshape(-1).copy()
        self.actions.append(action_array)
        self._add_observation(next_obs)

    def save(self, *, success: bool) -> Path | None:
        """Write a compressed NPZ; do not interpret status beyond caller-provided success."""
        if not self.has_started:
            return None
        directory = (
            self.output_root
            / self.policy_name
            / self.task_suite
            / f"task_{self.task_id:02d}"
        )
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"ep_{self.episode_idx:04d}.npz"
        if len(self.eef_pos) != len(self.actions) + 1:
            raise RuntimeError("Invalid recorder state: require T+1 observations and T actions")
        np.savez_compressed(
            path,
            eef_pos=np.stack(self.eef_pos),
            eef_quat=np.stack(self.eef_quat),
            joint_pos=np.stack(self.joint_pos),
            gripper_qpos=np.stack(self.gripper_qpos),
            actions=np.stack(self.actions) if self.actions else np.empty((0, 7), dtype=np.float32),
            policy_name=np.array(self.policy_name),
            task_suite=np.array(self.task_suite),
            task_id=np.array(self.task_id),
            episode_idx=np.array(self.episode_idx),
            init_state_idx=np.array(self.init_state_idx),
            seed=np.array(self.seed),
            replan_steps=np.array(self.replan_steps),
            task_description=np.array(self.task_description),
            success=np.array(bool(success)),
        )
        return path