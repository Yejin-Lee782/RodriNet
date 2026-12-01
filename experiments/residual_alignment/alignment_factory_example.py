"""Template ONLY: customize for your project's train_pytorch.py APIs.

Place next to extract_residual_alignment.py; replace the NotImplementedError
with actual checkpoint and DataLoader construction from your repository.
"""

def build(args):
    # 1. Parse args.config_name via the SAME OpenPI training configuration used
    #    for pi05_libero_all_joint_rodrigues_pytorch.
    # 2. Build PI0Pytorch and apply LoRA with same rank as checkpoint.
    # 3. Load the FULL trained RodriNet checkpoint (not only baseline weights).
    # 4. Build held-out eval loader using the SAME LeRobot transforms,
    #    action normalization/padding, and joint_state repacking as training.
    # 5. Return (model, eval_dataloader) yielding (Observation, actions).
    # Do not silently evaluate on training batches.
    raise NotImplementedError(
        'Copy model/LoRA/checkpoint and data loader setup from your '
        'scripts/train_pytorch.py here; API details were not supplied.'
    )
