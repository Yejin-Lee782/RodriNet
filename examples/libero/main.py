"""LIBERO WebSocket evaluator for your modified OpenPI + Rodrigues model.

Replace examples/libero/main.py with this file. Run from your OpenPI root:

  # Terminal 1: use the SAME config name used by train_pytorch.py.
  # Replace TRAIN_CONFIG and CHECKPOINT_STEP_DIR with your actual values.
  uv run scripts/serve_policy.py --port 8000 policy:checkpoint \
      --policy.config TRAIN_CONFIG --policy.dir CHECKPOINT_STEP_DIR

  # Terminal 2: use your existing LIBERO Python environment.
  python examples/libero/main.py --host 127.0.0.1 --port 8000 \
      --task-suite-name libero_spatial --num-trials-per-task 50 --replan-steps 5

CHECKPOINT_STEP_DIR is the numbered directory containing model.safetensors
and assets/, rather than the experiment's parent directory. No optimizer or
metadata checkpoint is needed by this evaluation client.

Server prerequisites (main.py alone cannot implement or verify these):
  1. Construct the SAME modified PI0Pytorch architecture as in training.
     Apply the SAME LoRA configuration BEFORE loading the FULL checkpoint.
     Load with safetensors.torch.load_model(..., strict=True), so missing
     flow_residual_head/LoRA parameters cannot silently remain uninitialized.
  2. Retain the joint_state field through LiberoInputs, any model transforms,
     Observation.from_dict/to_dict, and device/batch conversion. The upstream
     LiberoInputs does not retain this extra field. Use the exact joint order,
     units, normalization, and field name used in YOUR training pipeline.
  3. model.sample_actions must execute the trained Rodrigues residual branch
     at the same point in the flow as the training forward implementation.
     model.eval() and inference/no-grad mode belong on the server.
  4. Use this checkpoint's normalization assets and return unnormalized LIBERO
     actions of shape (horizon, 7). LIBERO uses Cartesian delta pose + gripper
     actions; joint_state is auxiliary input, not a joint-position command.

The attached trainer does not define the Rodrigues head, observation schema,
or sample_actions. This client preserves your supplied joint_state contract:
raw robot0_joint_pos, float32, unbatched, in simulator order (normally 7 joints).
If your model uses a different wire key, set --joint-state-key accordingly;
changing the key here also requires matching the server-side transform.
The evaluator does not apply another residual to returned actions.

Validation: syntax and mocked client/environment checks; a real rollout
requires your modified repository, LIBERO installation, and trained checkpoint.
"""

import collections
import dataclasses
import datetime
import json
import logging
import math
import pathlib
import random
import re

import imageio
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy
import tqdm
import tyro


LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256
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
    num_steps_wait: int = 10
    num_trials_per_task: int = 50
    video_out_path: str = "data/libero/videos"
    seed: int = 7
    joint_state_key: str = "joint_state"
    # Errors abort by default; --no-fail-fast records them and continues.
    fail_fast: bool = True
    save_videos: bool = True


def _validate_args(args):
    if args.task_suite_name not in MAX_STEPS:
        raise ValueError("Unknown task suite: %s" % args.task_suite_name)
    for name in ("resize_size", "replan_steps", "num_trials_per_task"):
        if getattr(args, name) <= 0:
            raise ValueError("%s must be positive" % name)
    if args.num_steps_wait < 0:
        raise ValueError("num_steps_wait must be nonnegative")
    if not 1 <= args.port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    reserved = {"observation/image", "observation/wrist_image", "observation/state", "prompt"}
    if not args.joint_state_key or args.joint_state_key in reserved:
        raise ValueError("joint_state_key must be a distinct, nonempty field name")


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
    joints = np.array(obs["robot0_joint_pos"], dtype=np.float32, copy=True)
    if state.shape != (8,) or not np.isfinite(state).all():
        raise ValueError("Expected finite LIBERO proprioceptive state (8,), got %s" % (state.shape,))
    if joints.ndim != 1 or joints.size == 0 or not np.isfinite(joints).all():
        raise ValueError("robot0_joint_pos must be a finite, nonempty 1D array")
    # Send unbatched arrays; the OpenPI Policy adds the batch dimension.
    return {
        "observation/image": img,
        "observation/wrist_image": wrist_img,
        "observation/state": state,
        args.joint_state_key: joints,
        "prompt": str(task_description),
    }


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
        "completed": completed,
        "planned_episodes": task_count * args.num_trials_per_task,
        "attempted_episodes": len(records),
        "valid_episodes": len(valid),
        "successes": successes,
        "errors": errors,
        # Errors are NOT silently treated as policy failures.
        "success_rate_valid_episodes": successes / len(valid) if valid else None,
        # A benchmark rate is publishable only if every requested episode is valid.
        "benchmark_success_rate": successes / len(valid) if completed and not errors and valid else None,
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
    task_suite = benchmark.get_benchmark_dict()[args.task_suite_name]()
    task_count = task_suite.n_tasks
    # Fail early rather than repeat initial states and change the benchmark.
    all_initial_states = [task_suite.get_task_init_states(task_id) for task_id in range(task_count)]
    for task_id, states in enumerate(all_initial_states):
        if args.num_trials_per_task > len(states):
            raise ValueError("Task %d has %d initial states; requested %d trials" % (
                task_id, len(states), args.num_trials_per_task,
            ))

    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = pathlib.Path(args.video_out_path) / ("%s_seed%d_%s" % (args.task_suite_name, args.seed, stamp))
    run_dir.mkdir(parents=True, exist_ok=False)
    records = []
    completed = False
    logging.info("Task suite: %s | results: %s", args.task_suite_name, run_dir)
    logging.info("Joint input: %s (raw float32 simulator joint positions)", args.joint_state_key)

    try:
        client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
        for task_id in tqdm.tqdm(range(task_count), desc="Tasks"):
            task = task_suite.get_task(task_id)
            env, description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)
            try:
                for episode_idx in tqdm.tqdm(range(args.num_trials_per_task), desc="Episodes", leave=False):
                    success = False
                    error = None
                    steps = 0
                    replay_images = []
                    action_plan = collections.deque()
                    try:
                        env.reset()
                        obs = env.set_init_state(all_initial_states[task_id][episode_idx])
                        for _ in range(args.num_steps_wait):
                            obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                            if done:
                                raise RuntimeError("Episode terminated during stabilization before policy execution")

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
                            # LIBERO's completion flag indicates task success,
                            # as in the supplied evaluator.
                            if done:
                                success = True
                                break
                    except Exception as exc:
                        error = "%s: %s" % (type(exc).__name__, exc)
                        logging.exception("Evaluation error: task=%d episode=%d", task_id, episode_idx)
                        if args.fail_fast:
                            raise
                    finally:
                        status = "error" if error else ("success" if success else "failure")
                        video = _save_video(run_dir, task_id, episode_idx, description, status, replay_images)
                        record = {
                            "task_id": task_id,
                            "episode_idx": episode_idx,
                            "initial_state_idx": episode_idx,
                            "task_description": str(description),
                            "status": status,
                            "policy_steps": steps,
                            "error": error,
                            "video": video,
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
        if summary["benchmark_success_rate"] is not None:
            logging.info("Total success rate: %.2f%%", 100 * summary["benchmark_success_rate"])
        else:
            logging.warning("No complete benchmark rate: evaluation is incomplete or contains errors")
        logging.info("Results saved to %s", run_dir / "summary.json")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    eval_libero(tyro.cli(Args))