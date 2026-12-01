#!/usr/bin/env python3
"""Extract paired flow-level correction data for chosen LIBERO tasks/episodes.

Run from open_rod root. Requires PI0Pytorch.forward() to save v_base,
delta_v, v_final, v_target, time, joint_state as batch_XXXXXX.npz when
model.save_alignment_data is True.

No edits to OpenPI training/data_loader.py required. The original
LeRobot dataset's action chunking and OpenPI transforms are retained.
"""
import argparse
import dataclasses
import json
import logging
import random
from pathlib import Path

import jax
import numpy as np
import safetensors.torch
import torch

import openpi.models.pi0_config as _pi_config
import openpi.models_pytorch.pi0_pytorch as _pi
import openpi.models_pytorch.lora_pytorch as _lora
import openpi.training.config as _config
import openpi.training.data_loader as _data


def resolve_checkpoint(path: Path) -> Path:
    if (path / 'model.safetensors').is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f'Checkpoint directory not found: {path}')
    candidates = sorted((x for x in path.iterdir() if x.is_dir() and x.name.isdigit()),
                        key=lambda x: int(x.name))
    if not candidates or not (candidates[-1] / 'model.safetensors').is_file():
        raise FileNotFoundError(f'No model.safetensors in checkpoint directory: {path}')
    return candidates[-1]


def create_model(config, device):
    if not isinstance(config.model, _pi_config.Pi0Config):
        cfg = _pi_config.Pi0Config(
            dtype=config.pytorch_training_precision,
            action_dim=config.model.action_dim,
            action_horizon=config.model.action_horizon,
            max_token_len=config.model.max_token_len,
            paligemma_variant=getattr(config.model, 'paligemma_variant', 'gemma_2b'),
            action_expert_variant=getattr(config.model, 'action_expert_variant', 'gemma_300m'),
            pi05=getattr(config.model, 'pi05', False),
        )
    else:
        cfg = dataclasses.replace(config.model, dtype=config.pytorch_training_precision)
    model = _pi.PI0Pytorch(cfg)
    lc = getattr(config, 'lora_config', None)
    if lc is not None and lc.enabled:
        logging.info('Applying LoRA BEFORE restoring checkpoint')
        _lora.apply_lora_to_pi0_pytorch(model, lc)
    return model.to(device)


def parse_ids(value):
    if value is None:
        return None
    parts = [x.strip() for x in value.split(',')]
    if not parts or any(not x for x in parts):
        raise ValueError('Specify comma-separated integer IDs, e.g. 0,1,2')
    return set(int(x) for x in parts)


def make_filtered_loader(config, task_index, episode_ids, max_batches):
    """Preserve the standard LeRobot action chunking and OpenPI transforms.

    Returns (DataLoaderImpl, ordered per-sample provenance list, selection count).
    """
    data_config = config.data.create(config.assets_dirs, config.model)
    if data_config.rlds_data_dir is not None:
        raise ValueError('Episode filtering currently supports LeRobot, not RLDS.')
    source = _data.create_torch_dataset(data_config, config.model.action_horizon, config.model)
    raw = source
    # PromptFromLeRobotTask wraps the dataset with TransformedDataset.
    while isinstance(raw, _data.TransformedDataset):
        raw = raw._dataset
    if not hasattr(raw, 'hf_dataset'):
        raise RuntimeError('LeRobotDataset.hf_dataset not found; cannot verify episode/task indices')
    hf = raw.hf_dataset
    required = {'episode_index', 'task_index', 'frame_index'}
    missing = required - set(hf.column_names)
    if missing:
        raise RuntimeError(f'Dataset lacks provenance columns: {missing}')

    eps = np.asarray(hf['episode_index'], dtype=np.int64)
    tasks = np.asarray(hf['task_index'], dtype=np.int64)
    frames = np.asarray(hf['frame_index'], dtype=np.int64)
    mask = np.ones(len(eps), dtype=bool)
    if task_index is not None:
        mask &= (tasks == task_index)
    if episode_ids is not None:
        mask &= np.isin(eps, list(episode_ids))
    selected = np.flatnonzero(mask).tolist()
    if not selected:
        raise ValueError('No samples match selected task/episodes; check task_index and episode IDs')

    unique_tasks = sorted(set(tasks[selected].tolist()))
    unique_episodes = sorted(set(eps[selected].tolist()))
    logging.info('Selected %d frames, tasks=%s, episodes=%s', len(selected), unique_tasks,
                 unique_episodes[:30] if len(unique_episodes) > 30 else unique_episodes)
    # OpenPI TorchDataLoader repeats the dataset indefinitely when num_batches
    # exceeds the number of full batches; cap the extraction to one pass.
    full_batches = len(selected) // config.batch_size
    if full_batches == 0:
        raise RuntimeError(
            f'Only {len(selected)} selected frames; need at least batch_size={config.batch_size}'
        )
    effective_batches = min(max_batches, full_batches)
    if effective_batches < max_batches:
        logging.warning('Requested %d batches, but only %d full batches available. Limiting to one pass.',
                        max_batches, full_batches)
    subset = torch.utils.data.Subset(source, selected)
    transformed = _data.transform_dataset(subset, data_config)
    # Uses the exact same TorchDataLoader + DataLoaderImpl conversion as OpenPI.
    dl = _data.TorchDataLoader(
        transformed, local_batch_size=config.batch_size,
        sharding=None, shuffle=False, sampler=None,
        num_batches=effective_batches, num_workers=config.num_workers,
        seed=config.seed, framework='pytorch',
    )
    loader = _data.DataLoaderImpl(data_config, dl)
    provenance = [dict(dataset_index=int(i), task_index=int(tasks[i]),
                       episode_index=int(eps[i]), frame_index=int(frames[i]))
                  for i in selected]
    return loader, provenance, len(selected), effective_batches


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config-name', required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--task-index', type=int, default=None)
    p.add_argument('--episode-indices', default=None, help='Comma-separated episode IDs, e.g. 0,1,2,3,4')
    p.add_argument('--max-batches', type=int, default=50)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--output-dir', type=Path,
                   default=Path('experiments/residual_alignment/eval_npz'))
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    if args.max_batches < 1:
        p.error('--max-batches must be >=1')
    if not Path('src/openpi').is_dir():
        p.error('Run from the OpenPI project root')
    ids = parse_ids(args.episode_indices)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not hasattr(_config, 'get_config'):
        raise RuntimeError('Expected openpi.training.config.get_config(name)')
    config = _config.get_config(args.config_name)
    checkpoint = resolve_checkpoint(args.checkpoint)

    # Current modified PI0Pytorch.forward writes to a fixed relative path.
    hardcoded = (Path.cwd() / 'experiments/residual_alignment/eval_npz').resolve()
    output_dir = args.output_dir.resolve()
    if output_dir != hardcoded:
        p.error('pi0_pytorch.py has a fixed output path: use default --output-dir')
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = list(output_dir.glob('batch_*.npz'))
    if existing and not args.overwrite:
        p.error('Existing batch_*.npz detected; use --overwrite to replace')
    if args.overwrite:
        for f in existing:
            f.unlink()

    # Validate and select data BEFORE spending GPU memory on the model.
    loader, provenance, selected_count, effective_batches = make_filtered_loader(
        config, args.task_index, ids, args.max_batches)
    if args.task_index is None and ids is None:
        logging.warning('No task/episode filters supplied. Samples may span multiple tasks.')
    if len(provenance) < config.batch_size:
        raise RuntimeError(f'Selected {len(provenance)} samples, fewer than batch_size={config.batch_size}')

    device = torch.device(args.device)
    model = create_model(config, device)
    missing, unexpected = safetensors.torch.load_model(
        model, str(checkpoint / 'model.safetensors'), strict=False, device=str(device))
    if missing or unexpected:
        raise RuntimeError(f'Checkpoint/model mismatch: missing={missing[:15]}, unexpected={unexpected[:15]}')
    model.eval()
    model.save_alignment_data = True
    model._alignment_step = 0

    count = 0
    sample_offset = 0
    try:
        with torch.inference_mode():
            for obs, actions in loader:
                if count >= effective_batches:
                    break
                obs = jax.tree.map(lambda x: x.to(device) if isinstance(x, torch.Tensor) else x, obs)
                actions = actions.float().to(device)
                if getattr(obs, 'joint_state', None) is None:
                    raise RuntimeError('Observation.joint_state not found')
                _ = model(obs, actions)
                shard = output_dir / f'batch_{count:06d}.npz'
                if not shard.is_file():
                    raise RuntimeError(f'Forward did not create {shard}')
                with np.load(shard, allow_pickle=False) as z:
                    saved = {k: z[k] for k in z.files}
                b = int(actions.shape[0])
                selection = provenance[sample_offset:sample_offset + b]
                if len(selection) != b:
                    raise RuntimeError('Provenance-to-batch alignment failed')
                for key in ('v_base', 'delta_v', 'v_final', 'v_target'):
                    if key not in saved or saved[key].shape[0] != b:
                        raise RuntimeError(f'{key} missing or batch size mismatch')
                for key in ('dataset_index', 'task_index', 'episode_index', 'frame_index'):
                    saved[key] = np.asarray([row[key] for row in selection], dtype=np.int64)
                saved['flow_time'] = np.asarray(saved['time']).reshape(-1)
                np.savez_compressed(shard, **saved)
                sample_offset += b
                count += 1
                logging.info('Batch %d/%d saved (%s), task=%s episode=%s',
                             count, effective_batches, shard.name,
                             sorted(set(saved['task_index'].tolist())),
                             sorted(set(saved['episode_index'].tolist())))
    finally:
        model.save_alignment_data = False

    manifest = dict(config_name=args.config_name, checkpoint=str(checkpoint),
                    task_index=args.task_index,
                    episode_indices=sorted(ids) if ids is not None else None,
                    selected_frames=selected_count, extracted_samples=sample_offset,
                    batches=count, requested_batches=args.max_batches, effective_batches=effective_batches,
                    seed=args.seed, shuffle=False,
                    held_out_verified=False,
                    note='Dataset comes from TrainConfig unless separately held out; metrics are flow-level.')
    (output_dir.parent / 'extraction_manifest.json').write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
