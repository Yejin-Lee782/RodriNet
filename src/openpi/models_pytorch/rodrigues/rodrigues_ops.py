import torch


def rodrigues_transform_multi(
    link_features: torch.Tensor,
    joint_features: torch.Tensor,
    kernel: torch.Tensor,
) -> torch.Tensor:
    """
    Pure PyTorch implementation.

    link_features:
        [B, DoF, C_in, 4, 4]

    joint_features:
        [B, DoF, K]

    kernel:
        [DoF, C_out, C_in, 2*K, 4, 4]

    output:
        [B, DoF, C_out, 4, 4]
    """
    joint_dim = joint_features.shape[-1]

    right_kernel = kernel[..., :joint_dim, :, :]
    left_kernel = kernel[..., joint_dim:, :, :]

    joint_features = joint_features[:, :, None, None, :, None, None]

    right_transform = (right_kernel * joint_features).sum(dim=4)
    left_transform = (left_kernel * joint_features).sum(dim=4)

    right_output = torch.einsum(
        "bdipq,bdoiqr->bdopr",
        link_features,
        right_transform,
    )

    left_output = torch.einsum(
        "bdoipq,bdiqr->bdopr",
        left_transform,
        link_features,
    )

    return right_output + left_output