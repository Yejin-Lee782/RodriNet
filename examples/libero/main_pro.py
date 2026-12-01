"""OpenPI LIBERO / LIBERO-PRO evaluator, adapted from the supplied main.py.

Save as examples/libero/main_pro.py in your existing modified OpenPI checkout.
Use your WORKING policy server command and its checkpoint/config assets.
This client does not construct, load, or verify the LoRA/Rodrigues architecture.
No extra residual is applied by the client.

In the existing LIBERO evaluator Python environment, from your OpenPI root:

  # First verify the downloaded files (no WebSocket connection or rollouts).
  python examples/libero/main_pro.py --libero-pro-root /absolute/LIBERO-PRO \
      --task-suite-name libero_spatial --perturbation position \
      --num-trials-per-task 5 --check-only

  # With your baseline server running on port 8000:
  python examples/libero/main_pro.py --libero-pro-root /absolute/LIBERO-PRO \
      --task-suite-name libero_spatial --perturbation position \
      --model-tag baseline --checkpoint-label BASELINE_STEP \
      --num-trials-per-task 50 --replan-steps 5 --seed 7

  # Restart the server with your RodriNet checkpoint, then repeat with:
  # --model-tag rodrinet --checkpoint-label RODRINET_STEP
  # Both runs save trajectory NPZ files under --trajectory-out-dir.

--perturbation: original, position, object, language, task, environment.
Select a BASE task suite, e.g. libero_spatial, not libero_spatial_swap.
Uses the published pre-generated suites; does not generate custom perturbations
or depend on evaluation_config.yaml. Combined perturbations are not supported.
Use the same checkout and data files for both models, including original runs.

joint_state remains raw float32 robot0_joint_pos, unbatched, in simulator order.
--no-send-joint-state is available only if your baseline server requires omission.
State/image/action transforms and checkpoint normalization stay on your server
as in the existing pipeline. Returned actions must have shape (horizon, 7).

Each run saves manifest.json, episodes.jsonl, summary.json, optional videos, and
per-episode executed EEF/joint trajectories (compressed NPZ when enabled).
--checkpoint-label is descriptive metadata only, not a checkpoint selector.
--check-only validates files/state counts, not rendering or policy inference.
Validation here covers syntax and mocked rollouts; real rollout validation needs
your simulation installation, modified model server, and checkpoint.
"""

import collections
import dataclasses
import datetime
import hashlib
import importlib
import os
import subprocess
import sys
import tempfile
import json
import logging
import math
import pathlib
import random
import re

import imageio
import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy
import tqdm
import tyro
from trajectory_recorder import TrajectoryRecorder

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256
PERTURBATION_SUFFIX = {
    "original": "", "position": "swap", "object": "object",
    "language": "lan", "task": "task", "environment": "env",
}

MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


@dataclasses.dataclass
class Args:
    host: str = "127.0.0.1"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5
    task_suite_name: str = "libero_spatial"
    # Select a base suite and one published, pre-generated PRO condition.
    perturbation: str = "original"
    libero_pro_root: str = ""
    model_tag: str = "model"
    checkpoint_label: str = ""  # Metadata only; the server loads the checkpoint.
    check_only: bool = False
    send_joint_state: bool = True
    num_steps_wait: int = 10
    num_trials_per_task: int = 50
    # Comma-separated unique substrings of LIBERO task names. Empty = all tasks.
    task_filters: str = ""
    video_out_path: str = "data/libero/videos"
    seed: int = 7
    joint_state_key: str = "joint_state"
    # Errors abort by default; --no-fail-fast records them and continues.
    fail_fast: bool = True
    save_videos: bool = True
    trajectory_out_dir: str = "data/libero/trajectories"
    save_trajectories: bool = True  # Disable with --no-save-trajectories.


def _validate_args(args):
    if args.task_suite_name not in MAX_STEPS:
        raise ValueError("Unknown task suite: %s" % args.task_suite_name)
    if args.perturbation not in PERTURBATION_SUFFIX:
        raise ValueError("perturbation must be one of: %s" % sorted(PERTURBATION_SUFFIX))
    if args.perturbation != "original" and args.task_suite_name == "libero_90":
        raise ValueError("Published PRO conditions cover spatial/object/goal/10, not libero_90")
    if args.perturbation != "original" and not args.libero_pro_root:
        raise ValueError("PRO evaluation requires --libero-pro-root /absolute/path/LIBERO-PRO")
    for name in ("resize_size", "replan_steps", "num_trials_per_task"):
        if getattr(args, name) <= 0:
            raise ValueError("%s must be positive" % name)
    if args.num_steps_wait < 0:
        raise ValueError("num_steps_wait must be nonnegative")
    if not args.model_tag.strip():
        raise ValueError("model_tag must be nonempty; use baseline or rodrinet")
    if not 1 <= args.port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    reserved = {"observation/image", "observation/wrist_image", "observation/state", "prompt"}
    if args.send_joint_state and (not args.joint_state_key or args.joint_state_key in reserved):
        raise ValueError("joint_state_key must be a distinct, nonempty field name")


def _resolve_suite(args):
    suffix = PERTURBATION_SUFFIX[args.perturbation]
    return args.task_suite_name + ("_" + suffix if suffix else "")


def _safe_tag(value):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_")[:80] or "model"


def _load_backend(args):
    """Select the checkout and private path config BEFORE importing LIBERO."""
    global benchmark, get_libero_path, OffScreenRenderEnv
    config_temp = None
    if args.libero_pro_root:
        root = pathlib.Path(args.libero_pro_root).expanduser().resolve()
        module_root = root / "libero" / "libero"
        if not (module_root / "benchmark" / "__init__.py").is_file():
            raise ValueError("Not a LIBERO-PRO checkout: %s" % root)
        if "libero" in sys.modules:
            raise RuntimeError("LIBERO was imported before checkout selection; run this evaluator in a fresh process")
        sys.path.insert(0, str(root))
        # Avoid reading or changing the existing ~/.libero/config.yaml.
        config_temp = tempfile.TemporaryDirectory(prefix="openpi_liberopro_")
        config = {
            "benchmark_root": str(module_root),
            "bddl_files": str(module_root / "bddl_files"),
            "init_states": str(module_root / "init_files"),
            "datasets": str(root / "libero" / "datasets"),
            "assets": str(module_root / "assets"),
        }
        # JSON is valid YAML and avoids requiring yaml merely to prepare paths.
        (pathlib.Path(config_temp.name) / "config.yaml").write_text(json.dumps(config))
        os.environ["LIBERO_CONFIG_PATH"] = config_temp.name
    module = importlib.import_module("libero.libero")
    benchmark = importlib.import_module("libero.libero.benchmark")
    get_libero_path = module.get_libero_path
    OffScreenRenderEnv = importlib.import_module("libero.libero.envs").OffScreenRenderEnv
    if args.libero_pro_root:
        actual = pathlib.Path(benchmark.__file__).resolve()
        if module_root not in actual.parents:
            raise RuntimeError("Wrong LIBERO import: %s; expected checkout %s" % (actual, root))
    return config_temp


def _file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _select_task_ids(args, suite):
    """Resolve comma-separated task-name fragments, refusing ambiguous matches."""
    if not args.task_filters.strip():
        return list(range(suite.n_tasks))
    fragments = [part.strip().lower() for part in args.task_filters.split(",")]
    if not fragments or any(not part for part in fragments):
        raise ValueError("--task-filters must be comma-separated nonempty name fragments")
    selected = []
    for fragment in fragments:
        matches = [
            task_id for task_id in range(suite.n_tasks)
            if fragment in str(suite.get_task(task_id).name).lower()
        ]
        if len(matches) != 1:
            options = [f"{i}: {suite.get_task(i).name}" for i in range(suite.n_tasks)]
            raise ValueError(
                f"Task filter {fragment!r} matched {len(matches)} tasks, expected 1. "
                f"Available tasks: {options}"
            )
        selected.append(matches[0])
    if len(set(selected)) != len(selected):
        raise ValueError("--task-filters selected a task more than once")
    return sorted(selected)


def _build_manifest(args, suite, task_ids):
    tasks = []
    for task_id in task_ids:
        task = suite.get_task(task_id)
        bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        init_file = pathlib.Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
        for path in (bddl, init_file):
            if not path.is_file():
                raise FileNotFoundError("Missing evaluation file: %s. Download the official BDDL/init files into the selected checkout." % path)
        tasks.append({
            "task_id": task_id, "name": str(task.name), "language": str(task.language),
            "bddl_file": str(bddl.resolve()), "bddl_sha256": _file_sha256(bddl),
            "init_file": str(init_file.resolve()), "init_sha256": _file_sha256(init_file),
        })
    revision = None
    if args.libero_pro_root:
        try:
            revision = subprocess.check_output(
                ["git", "-C", str(pathlib.Path(args.libero_pro_root).expanduser()), "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL, universal_newlines=True,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return {
        "args": dataclasses.asdict(args), "resolved_task_suite": _resolve_suite(args),
        "benchmark_module": str(benchmark.__file__), "libero_pro_revision": revision,
        "max_policy_steps": MAX_STEPS[args.task_suite_name],
        "evaluation_scope": "selected_tasks" if args.task_filters.strip() else "full_suite",
        "selected_task_ids": list(task_ids),
        "tasks": tasks,
    }


def _task_success(env, done):
    # Check the task predicate when the installed wrapper exposes it.
    # Keep done-based compatibility with the supplied older LIBERO wrapper.
    checker = getattr(env, "check_success", None)
    if callable(checker):
        return bool(checker())
    checker = getattr(getattr(env, "env", None), "_check_success", None)
    if callable(checker):
        return bool(checker())
    return bool(done)


def _quat2axisangle(quat):
    """Convert robosuite's xyzw quaternion without modifying the observation."""
    quat = np.array(quat, dtype=np.float64, copy=True)
    if quat.shape != (4,) or not np.isfinite(quat).all():
        raise ValueError("Expected a finite xyzw quaternion of shape (4,)")
    w = float(np.clip(quat[3], -1.0, 1.0))
    den = math.sqrt(max(0.0, 1.0 - w * w))
    if math.isclose(den, 0.0, abs_tol=1e-8):
        return np.zeros(3, dtype=np.float32)
    return np.asarray(quat[:3] * (2.0 * math.acos(w) / den), dtype=np.float32)


def _prepare_images(obs, resize_size):
    # Match the supplied evaluator's 180-degree training orientation.
    def prepare(key):
        image = np.ascontiguousarray(obs[key][::-1, ::-1])
        return np.ascontiguousarray(image_tools.convert_to_uint8(
            image_tools.resize_with_pad(image, resize_size, resize_size)
        ))

    return prepare("agentview_image"), prepare("robot0_eye_in_hand_image")


def _build_policy_input(obs, img, wrist_img, task_description, args):
    state = np.concatenate((
        np.asarray(obs["robot0_eef_pos"], dtype=np.float32),
        _quat2axisangle(obs["robot0_eef_quat"]),
        np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32),
    )).astype(np.float32)
    if state.shape != (8,) or not np.isfinite(state).all():
        raise ValueError("Expected finite LIBERO proprioceptive state (8,), got %s" % (state.shape,))
    element = {
        "observation/image": img,
        "observation/wrist_image": wrist_img,
        "observation/state": state,
        "prompt": str(task_description),
    }
    if args.send_joint_state:
        joints = np.array(obs["robot0_joint_pos"], dtype=np.float32, copy=True)
        if joints.ndim != 1 or joints.size == 0 or not np.isfinite(joints).all():
            raise ValueError("robot0_joint_pos must be a finite, nonempty 1D array")
        element[args.joint_state_key] = joints
    return element


def _validate_action_chunk(response, replan_steps):
    if not isinstance(response, dict) or "actions" not in response:
        raise ValueError("Inference response must contain an 'actions' array")
    actions = np.asarray(response["actions"], dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != 7:
        raise ValueError(
            "Expected unbatched, unnormalized LIBERO actions (horizon, 7), got %s. "
            "Check the server's output transforms; padded model actions must be "
            "converted to LIBERO actions on the server." % (actions.shape,)
        )
    if actions.shape[0] < replan_steps:
        raise ValueError("Policy predicts %d steps, but replan_steps=%d" % (actions.shape[0], replan_steps))
    if not np.isfinite(actions).all():
        raise ValueError("Inference returned NaN or infinite actions")
    return actions[:replan_steps].copy()


def _get_libero_env(task, resolution, seed):
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(
        bddl_file_name=task_bddl_file,
        camera_heights=resolution,
        camera_widths=resolution,
    )
    env.seed(seed)
    return env, task.language


def _save_video(run_dir, task_id, episode_idx, description, status, frames):
    if not frames:
        return None
    segment = re.sub(r"[^A-Za-z0-9_-]+", "_", str(description)).strip("_")[:100] or "task"
    path = run_dir / ("task_%02d_episode_%03d_%s_%s.mp4" % (task_id, episode_idx, segment, status))
    try:
        imageio.mimwrite(path, frames, fps=10)
        return str(path)
    except Exception:
        # Video encoding errors should not alter the benchmark outcome.
        logging.exception("Could not save replay video: %s", path)
        return None


def _write_summary(run_dir, args, records, task_count, completed):
    valid = [record for record in records if record["status"] != "error"]
    successes = sum(record["status"] == "success" for record in valid)
    errors = len(records) - len(valid)
    summary = {
        "args": dataclasses.asdict(args),
        "resolved_task_suite": _resolve_suite(args),
        "manifest": "manifest.json",
        "completed": completed,
        "evaluation_scope": "selected_tasks" if args.task_filters.strip() else "full_suite",
        "selected_task_ids": sorted({r["task_id"] for r in records}),
        "planned_episodes": task_count * args.num_trials_per_task,
        "attempted_episodes": len(records),
        "valid_episodes": len(valid),
        "successes": successes,
        "errors": errors,
        # Errors are NOT silently treated as policy failures.
        "success_rate_valid_episodes": successes / len(valid) if valid else None,
        # A full-benchmark rate requires every task and every requested episode.
        "benchmark_success_rate": (
            successes / len(valid) if completed and not errors and valid
            and not args.task_filters.strip() else None
        ),
        "selected_task_success_rate": (
            successes / len(valid) if completed and not errors and valid else None
        ),
        "per_task": [],
    }
    for task_id in sorted({record["task_id"] for record in records}):
        subset = [record for record in records if record["task_id"] == task_id]
        task_valid = [record for record in subset if record["status"] != "error"]
        task_successes = sum(record["status"] == "success" for record in task_valid)
        summary["per_task"].append({
            "task_id": task_id,
            "attempted": len(subset),
            "valid": len(task_valid),
            "errors": len(subset) - len(task_valid),
            "successes": task_successes,
            "success_rate_valid_episodes": task_successes / len(task_valid) if task_valid else None,
        })
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def eval_libero(args):
    _validate_args(args)
    np.random.seed(args.seed)
    random.seed(args.seed)
    config_temp = _load_backend(args)
    # Keep the private LIBERO config alive for the duration of this process.
    globals()["_LIBERO_CONFIG_TEMP"] = config_temp
    resolved_suite = _resolve_suite(args)
    suites = benchmark.get_benchmark_dict()
    if resolved_suite not in suites:
        raise ValueError("Suite %s is not registered. Imported benchmark: %s" % (
            resolved_suite, benchmark.__file__,
        ))
    task_suite = suites[resolved_suite]()
    if task_suite.n_tasks == 0:
        raise ValueError("Suite %s contains no tasks" % resolved_suite)
    selected_task_ids = _select_task_ids(args, task_suite)
    task_count = len(selected_task_ids)
    manifest = _build_manifest(args, task_suite, selected_task_ids)
    # Check only the selected task initial-state files; IDs remain native IDs.
    all_initial_states = {
        task_id: task_suite.get_task_init_states(task_id)
        for task_id in selected_task_ids
    }
    for task_id, states in all_initial_states.items():
        if args.num_trials_per_task > len(states):
            raise ValueError("Task %d has %d initial states; requested %d trials" % (
                task_id, len(states), args.num_trials_per_task,
            ))

    manifest["initial_state_counts"] = {
        str(task_id): len(states) for task_id, states in all_initial_states.items()
    }
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = pathlib.Path(args.video_out_path) / ("%s_%s_seed%d_%s" % (_safe_tag(args.model_tag), resolved_suite, args.seed, stamp))
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    if args.check_only:
        logging.info("File checks passed: suite=%s tasks=%d initial states=%s", resolved_suite, task_count, manifest["initial_state_counts"])
        logging.info("Benchmark module: %s", benchmark.__file__)
        logging.info("Manifest: %s", run_dir / "manifest.json")
        return
    records = []
    completed = False
    logging.info("Task suite: %s | model: %s | results: %s", resolved_suite, args.model_tag, run_dir)
    logging.info("Joint input: %s", args.joint_state_key if args.send_joint_state else "disabled")
    trajectory_run_root = pathlib.Path(args.trajectory_out_dir) / run_dir.name
    if args.save_trajectories:
        logging.info("Trajectory output: %s", trajectory_run_root)

    try:
        client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
        for task_id in tqdm.tqdm(selected_task_ids, desc="Tasks"):
            task = task_suite.get_task(task_id)
            env, description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)
            try:
                for episode_idx in tqdm.tqdm(range(args.num_trials_per_task), desc="Episodes", leave=False):
                    success = False
                    error = None
                    steps = 0
                    replay_images = []
                    action_plan = collections.deque()
                    recorder = None
                    try:
                        env.reset()
                        obs = env.set_init_state(all_initial_states[task_id][episode_idx])
                        for _ in range(args.num_steps_wait):
                            obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                            if done:
                                raise RuntimeError("Episode terminated during stabilization before policy execution")

                        # Save the shared initial robot state after stabilization,
                        # immediately before the first policy action.
                        if args.save_trajectories:
                            recorder = TrajectoryRecorder(
                                output_root=trajectory_run_root,
                                policy_name=_safe_tag(args.model_tag),
                                task_suite=resolved_suite,  # differentiates LIBERO-PRO conditions
                                task_id=task_id,
                                episode_idx=episode_idx,
                                seed=args.seed,
                                replan_steps=args.replan_steps,
                                init_state_idx=episode_idx,
                                task_description=str(description),
                            )
                            recorder.start(obs)

                        for _ in range(MAX_STEPS[args.task_suite_name]):
                            img, wrist_img = _prepare_images(obs, args.resize_size)
                            if args.save_videos:
                                replay_images.append(img)
                            if not action_plan:
                                element = _build_policy_input(obs, img, wrist_img, description, args)
                                response = client.infer(element)
                                action_plan.extend(_validate_action_chunk(response, args.replan_steps))
                            action = action_plan.popleft()
                            obs, _, done, _ = env.step(action.tolist())
                            steps += 1
                            # Executed robot trajectory, not the predicted action chunk.
                            if recorder is not None:
                                recorder.record_step(action, obs)
                            success = _task_success(env, done)
                            if success or done:
                                break
                    except Exception as exc:
                        error = "%s: %s" % (type(exc).__name__, exc)
                        logging.exception("Evaluation error: task=%d episode=%d", task_id, episode_idx)
                        if args.fail_fast:
                            raise
                    finally:
                        status = "error" if error else ("success" if success else "failure")
                        trajectory = None
                        trajectory_error = None
                        if recorder is not None and recorder.has_started:
                            try:
                                trajectory_path = recorder.save(
                                    success=(status == "success")
                                )
                                trajectory = str(trajectory_path) if trajectory_path else None
                            except Exception as save_exc:
                                trajectory_error = f"{type(save_exc).__name__}: {save_exc}"
                                # Recording failures do not silently alter policy success.
                                logging.exception("Could not save trajectory: task=%d episode=%d", task_id, episode_idx)
                        video = _save_video(run_dir, task_id, episode_idx, description, status, replay_images) if args.save_videos else None
                        record = {
                            "task_id": task_id,
                            "episode_idx": episode_idx,
                            "initial_state_idx": episode_idx,
                            "task_description": str(description),
                            "task_name": str(task.name),
                            "resolved_task_suite": resolved_suite,
                            "status": status,
                            "policy_steps": steps,
                            "error": error,
                            "video": video,
                            "trajectory": trajectory,
                            "trajectory_error": trajectory_error,
                        }
                        records.append(record)
                        with (run_dir / "episodes.jsonl").open("a") as stream:
                            stream.write(json.dumps(record, allow_nan=False) + "\n")
                    logging.info("Task %d episode %d: %s (%d policy steps)", task_id, episode_idx, status, steps)
            finally:
                env.close()
        completed = True
    finally:
        summary = _write_summary(run_dir, args, records, task_count, completed)
        logging.info("Valid episodes=%d | successes=%d | errors=%d | completed=%s",
                     summary["valid_episodes"], summary["successes"], summary["errors"], completed)
        if args.task_filters.strip():
            if summary["selected_task_success_rate"] is not None:
                logging.info("Selected-task success rate: %.2f%%", 100 * summary["selected_task_success_rate"])
            else:
                logging.warning("No complete selected-task rate: evaluation is incomplete or contains errors")
        elif summary["benchmark_success_rate"] is not None:
            logging.info("Full-suite success rate: %.2f%%", 100 * summary["benchmark_success_rate"])
        else:
            logging.warning("No complete benchmark rate: evaluation is incomplete or contains errors")
        logging.info("Results saved to %s", run_dir / "summary.json")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    eval_libero(tyro.cli(Args))