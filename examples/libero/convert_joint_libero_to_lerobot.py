"""Convert joint-augmented LIBERO HDF5 demonstrations to a local LeRobot dataset.

Run from the OpenPI repository root, for example::

    export HF_LEROBOT_HOME="$PWD/data/lerobot"
    uv run python examples/libero/joint_to_lerobot.py \
        --data-dir "$PWD/data/raw/libero_spatial_joint_128" \
        --repo-name local/libero_spatial_joint_128 \
        --fps 20

The default 180-degree image rotation matches OpenPI's LIBERO evaluation code.
Only demos already present in the regenerated HDF5 files are converted. This
script does not claim that their task-success labels or trajectories were
independently audited. It does not remove or overwrite existing output.

The extra joint fields are *stored*, but OpenPI needs corresponding changes to
its data transforms and model before the Rodrigues branch can consume them.
"""

import argparse
from pathlib import Path

import h5py
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import numpy as np


IMAGE_SIZE = (128, 128, 3)


def _features() -> dict:
    return {
        "image": {
            "dtype": "image",
            "shape": IMAGE_SIZE,
            "names": ["height", "width", "channel"],
        },
        "wrist_image": {
            "dtype": "image",
            "shape": IMAGE_SIZE,
            "names": ["height", "width", "channel"],
        },
        "state": {"dtype": "float32", "shape": (8,), "names": ["state"]},
        "actions": {"dtype": "float32", "shape": (7,), "names": ["actions"]},
        "joint_state": {
            "dtype": "float32",
            "shape": (7,),
            "names": ["joint_state"],
        },
        "joint_delta": {
            "dtype": "float32",
            "shape": (7,),
            "names": ["joint_delta"],
        },
        "joint_delta_valid": {
            "dtype": "float32",
            "shape": (1,),
            "names": ["joint_delta_valid"],
        },
    }


def _demo_names(data: h5py.Group) -> list[str]:
    names = list(data.keys())
    if any(not name.startswith("demo_") or not name[5:].isdigit() for name in names):
        raise ValueError(f"Unexpected episode names: {names[:10]}")
    return sorted(names, key=lambda name: int(name[5:]))


def _validate_layout(files: list[Path]) -> int:
    """Validate shapes before creating the output directory; do not load images."""
    total = 0
    for path in files:
        with h5py.File(path, "r") as h5:
            if "data" not in h5:
                raise ValueError(f"{path}: missing 'data' group")
            for name in _demo_names(h5["data"]):
                demo = h5["data"][name]
                expected = {
                    "actions": (7,),
                    "obs/ee_states": (6,),
                    "obs/gripper_states": (2,),
                    "obs/joint_states": (7,),
                    "obs/agentview_rgb": IMAGE_SIZE,
                    "obs/eye_in_hand_rgb": IMAGE_SIZE,
                }
                n = None
                for key, trailing_shape in expected.items():
                    if key not in demo:
                        raise ValueError(f"{path.name}/{name}: missing {key}")
                    shape = demo[key].shape
                    if len(shape) != len(trailing_shape) + 1 or shape[1:] != trailing_shape:
                        raise ValueError(f"{path.name}/{name}/{key}: unexpected shape {shape}")
                    if n is None:
                        n = shape[0]
                    elif shape[0] != n:
                        raise ValueError(f"{path.name}/{name}/{key}: inconsistent length {shape[0]} != {n}")
                if n is None or n < 2:
                    raise ValueError(f"{path.name}/{name}: at least two frames are required")
                total += 1
    return total


def _image(frame: np.ndarray, rotate_images: bool) -> np.ndarray:
    if frame.dtype != np.uint8 or frame.shape != IMAGE_SIZE:
        raise ValueError(f"Expected uint8 image of shape {IMAGE_SIZE}; got {frame.dtype}, {frame.shape}")
    # Rotating both spatial axes by 180 degrees preserves RGB channel order.
    return np.ascontiguousarray(frame[::-1, ::-1] if rotate_images else frame)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing *_demo.hdf5 files")
    parser.add_argument("--repo-name", default="local/libero_spatial_joint_128")
    parser.add_argument("--fps", type=int, default=20, help="Nominal recorded control frequency")
    parser.add_argument(
        "--no-rotate-images",
        action="store_true",
        help="Keep HDF5 camera orientation instead of matching OpenPI LIBERO evaluation",
    )
    parser.add_argument("--max-episodes", type=int, help="Convert only this many episodes for a smoke test")
    args = parser.parse_args()

    if args.fps <= 0:
        parser.error("--fps must be positive")
    if args.max_episodes is not None and args.max_episodes <= 0:
        parser.error("--max-episodes must be positive")
    if not args.data_dir.is_dir():
        parser.error(f"Not a directory: {args.data_dir}")

    files = sorted(args.data_dir.glob("*_demo.hdf5"))
    if not files:
        parser.error(f"No *_demo.hdf5 files in {args.data_dir}")
    if Path(args.repo_name).is_absolute() or ".." in Path(args.repo_name).parts:
        parser.error("--repo-name must be a relative dataset identifier, e.g. local/libero_spatial_joint_128")

    output_path = HF_LEROBOT_HOME / args.repo_name
    if output_path.exists():
        parser.error(f"Output already exists: {output_path}. Choose a new --repo-name; nothing was deleted.")

    total = _validate_layout(files)
    print(f"Validated {total} HDF5 demos in {len(files)} task files")
    print(f"Output: {output_path}; fps={args.fps}; rotate_180={not args.no_rotate_images}")

    dataset = LeRobotDataset.create(
        repo_id=args.repo_name,
        robot_type="panda",
        fps=args.fps,
        features=_features(),
        image_writer_threads=4,
        image_writer_processes=0,
    )

    converted = 0
    frames = 0
    for path in files:
        # Spatial LIBERO filenames match the task language after replacing underscores.
        # Check task strings against the benchmark if using another suite.
        task = path.stem.removesuffix("_demo").replace("_", " ")
        with h5py.File(path, "r") as h5:
            for name in _demo_names(h5["data"]):
                demo = h5["data"][name]
                obs = demo["obs"]
                actions = demo["actions"][()].astype(np.float32)
                joints = obs["joint_states"][()].astype(np.float32)
                ee = obs["ee_states"][()].astype(np.float32)
                gripper = obs["gripper_states"][()].astype(np.float32)
                state = np.concatenate((ee, gripper), axis=-1)
                if any(not np.isfinite(x).all() for x in (actions, joints, state)):
                    raise ValueError(f"{path.name}/{name}: non-finite action or state; partial output is {output_path}")

                # Observation q[t] precedes action[t]. No q[T] is stored after
                # the last action, so mark its zero placeholder as INVALID.
                joint_delta = np.zeros_like(joints)
                joint_delta[:-1] = joints[1:] - joints[:-1]
                joint_delta_valid = np.ones((len(joints), 1), dtype=np.float32)
                joint_delta_valid[-1] = 0.0

                for t in range(len(actions)):
                    dataset.add_frame(
                        {
                            "image": _image(obs["agentview_rgb"][t], not args.no_rotate_images),
                            "wrist_image": _image(obs["eye_in_hand_rgb"][t], not args.no_rotate_images),
                            "state": state[t],
                            "actions": actions[t],
                            "joint_state": joints[t],
                            "joint_delta": joint_delta[t],
                            "joint_delta_valid": joint_delta_valid[t],
                            "task": task,
                        }
                    )
                dataset.save_episode()
                converted += 1
                frames += len(actions)
                print(f"{converted}/{total}: {path.name}/{name} ({len(actions)} frames)", flush=True)
                if args.max_episodes is not None and converted >= args.max_episodes:
                    print(f"Smoke test complete: {converted} episodes, {frames} frames -> {output_path}")
                    return

    print(f"Done: {converted} episodes, {frames} frames -> {output_path}")


if __name__ == "__main__":
    main()
