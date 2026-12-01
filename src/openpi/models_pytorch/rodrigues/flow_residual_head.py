from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from .rodrigues_network import RodriguesNetwork


class SinusoidalTimeEmbedding(nn.Module):
    """Embed a scalar flow-matching timestep."""

    def __init__(self, dim: int, max_period: float = 10_000.0):
        super().__init__()
        if dim < 2:
            raise ValueError("time embedding dimension must be at least 2")
        self.dim = dim
        self.max_period = max_period

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        timestep = timestep.reshape(-1).float()
        half = self.dim // 2
        exponent = -math.log(self.max_period) * torch.arange(
            half, device=timestep.device, dtype=torch.float32
        ) / max(half - 1, 1)
        angles = timestep[:, None] * torch.exp(exponent)[None, :]
        embedding = torch.cat((angles.sin(), angles.cos()), dim=-1)
        if self.dim % 2:
            embedding = torch.cat((embedding, embedding.new_zeros((embedding.shape[0], 1))), dim=-1)
        return embedding


class FlowResidualHead(nn.Module):
    """Kinematics-aware residual for the OpenPI flow velocity.

    The kinematic graph is fixed for a robot and is represented by
    ``link_parent`` and ``joint_parent``.  The current joint angles are passed
    at every forward call.
    """

    def __init__(
        self,
        *,
        link_parent: torch.Tensor,
        joint_parent: torch.Tensor,
        action_hidden_dim: int,
        action_dim: int = 32,
        robot_action_dim: int = 7,
        num_layers: int = 4,
        link_channels: int = 8,
        joint_channels: int = 1,
        global_token_dim: int = 256,
        time_embed_dim: int = 64,
        attention_dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.0,
        initial_alpha: float = 1.0e-2,
        alpha_schedule: str = "constant",
    ):
        super().__init__()
        if joint_channels != 1:
            raise ValueError("joint_channels must be 1 when raw joint angles q are used")
        if not 0.0 < initial_alpha < 1.0:
            raise ValueError("initial_alpha must lie strictly between 0 and 1")
        if not 0 < robot_action_dim <= action_dim:
            raise ValueError("robot_action_dim must be in [1, action_dim]")
        if alpha_schedule not in {"constant", "linear_t"}:
            raise ValueError("alpha_schedule must be 'constant' or 'linear_t'")

        link_parent = torch.as_tensor(link_parent, dtype=torch.long)
        joint_parent = torch.as_tensor(joint_parent, dtype=torch.long)
        self.dof = int(joint_parent.numel())
        if link_parent.numel() != self.dof + 1:
            raise ValueError("link_parent must contain dof + 1 entries")
        if robot_action_dim != self.dof:
            raise ValueError("robot_action_dim must equal the graph DoF")

        self.action_dim = action_dim
        self.robot_action_dim = robot_action_dim
        self.link_channels = link_channels
        self.global_token_dim = global_token_dim
        self.time_embed_dim = time_embed_dim
        self.alpha_schedule = alpha_schedule

        self.register_buffer("link_parent", link_parent.clone(), persistent=True)
        self.register_buffer("joint_parent", joint_parent.clone(), persistent=True)
        action_mask = torch.zeros(action_dim, dtype=torch.float32)
        action_mask[:robot_action_dim] = 1.0
        self.register_buffer("action_mask", action_mask, persistent=True)

        self.time_embedding = SinusoidalTimeEmbedding(time_embed_dim)
        self.global_in = nn.Sequential(
            nn.Linear(action_hidden_dim + action_dim + time_embed_dim, global_token_dim),
            nn.SiLU(),
            nn.LayerNorm(global_token_dim),
        )

        # A learnable identity-like seed for every link/channel.  It may be
        # replaced per call by geometric link features supplied by the caller.
        seed = torch.zeros(self.dof + 1, link_channels, 4, 4)
        eye = torch.eye(4).view(1, 1, 4, 4)
        seed.copy_(eye.expand_as(seed))
        self.link_seed = nn.Parameter(seed)

        self.rodrigues = RodriguesNetwork(
            link_parent=self.link_parent,
            joint_parent=self.joint_parent,
            num_layers=num_layers,
            link_channels=link_channels,
            joint_channels=joint_channels,
            global_token_dim=global_token_dim,
            use_global_token=True,
            use_rodrigues_layer=True,
            use_joint_layer=True,
            use_self_attention_layer=True,
            attention_dim=attention_dim,
            num_heads=num_heads,
            dropout=dropout,
        )

        self.residual_out = nn.Linear(global_token_dim, action_dim)
        self.joint_delta_out = nn.Linear(global_token_dim + self.dof * joint_channels, self.dof)

        # sigmoid(logit) gives a small, nonzero initial scale, preserving
        # gradients through the residual branch from the first update.
        alpha_logit = math.log(initial_alpha / (1.0 - initial_alpha))
        self.alpha_logit = nn.Parameter(torch.tensor(alpha_logit, dtype=torch.float32))

    def _expand_joint_state(self, q: torch.Tensor, batch_size: int, horizon: int) -> torch.Tensor:
        if q.ndim == 2 and q.shape == (batch_size, self.dof):
            q = q[:, None, :].expand(-1, horizon, -1)
        elif q.ndim != 3 or q.shape != (batch_size, horizon, self.dof):
            raise ValueError(
                f"q must have shape [B, {self.dof}] or [B, H, {self.dof}], got {tuple(q.shape)}"
            )
        return q.reshape(batch_size * horizon, self.dof, 1)

    def _expand_timestep(
        self, timestep: torch.Tensor, batch_size: int, horizon: int, device: torch.device
    ) -> torch.Tensor:
        timestep = torch.as_tensor(timestep, device=device)
        if timestep.numel() == 1:
            timestep = timestep.reshape(1, 1).expand(batch_size, horizon)
        elif timestep.ndim == 1 and timestep.shape[0] == batch_size:
            timestep = timestep[:, None].expand(-1, horizon)
        elif timestep.shape != (batch_size, horizon):
            raise ValueError("timestep must be scalar, [B], or [B, H]")
        return timestep.reshape(batch_size * horizon)

    def _expand_link_features(
        self,
        link_features: Optional[torch.Tensor],
        batch_size: int,
        horizon: int,
    ) -> torch.Tensor:
        if link_features is None:
            link_features = self.link_seed
        expected = (self.dof + 1, self.link_channels, 4, 4)
        if link_features.ndim == 4 and tuple(link_features.shape) == expected:
            link_features = link_features[None, None].expand(batch_size, horizon, *expected)
        elif link_features.ndim == 5 and tuple(link_features.shape[1:]) == expected:
            if link_features.shape[0] != batch_size:
                raise ValueError("batched link_features has the wrong batch size")
            link_features = link_features[:, None].expand(-1, horizon, *expected)
        elif link_features.ndim != 6 or tuple(link_features.shape) != (batch_size, horizon, *expected):
            raise ValueError("link_features must be [L,C,4,4], [B,L,C,4,4], or [B,H,L,C,4,4]")
        return link_features.reshape(batch_size * horizon, *expected)

    def forward(
        self,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
        action_hidden: torch.Tensor,
        joint_state: torch.Tensor,
        link_features: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Return R, alpha, and the auxiliary joint-delta prediction.

        Shapes:
            noisy_actions: [B,H,A]
            action_hidden: [B,H,D]
            joint_state: [B,DoF] or [B,H,DoF]
            flow_residual: [B,H,A]
            joint_delta_pred: [B,H,DoF]
        """
        if noisy_actions.ndim != 3 or noisy_actions.shape[-1] != self.action_dim:
            raise ValueError(f"noisy_actions must be [B, H, {self.action_dim}]")
        if action_hidden.ndim != 3 or action_hidden.shape[:2] != noisy_actions.shape[:2]:
            raise ValueError("action_hidden must have the same [B, H] axes as noisy_actions")

        batch_size, horizon, _ = noisy_actions.shape
        compute_dtype = self.global_in[0].weight.dtype
        flat_t = self._expand_timestep(timestep, batch_size, horizon, noisy_actions.device)
        flat_q = self._expand_joint_state(joint_state, batch_size, horizon).to(dtype=compute_dtype)
        flat_links = self._expand_link_features(link_features, batch_size, horizon).to(dtype=compute_dtype)

        flat_action = noisy_actions.reshape(batch_size * horizon, self.action_dim).to(dtype=compute_dtype)
        flat_hidden = action_hidden.reshape(batch_size * horizon, -1).to(dtype=compute_dtype)
        time_embedding = self.time_embedding(flat_t).to(dtype=compute_dtype)
        global_token = self.global_in(torch.cat((flat_hidden, flat_action, time_embedding), dim=-1))

        joint_features, _, global_token = self.rodrigues(flat_q, flat_links, global_token)

        residual = self.residual_out(global_token)
        residual = residual * self.action_mask.to(dtype=residual.dtype)
        residual = residual.reshape(batch_size, horizon, self.action_dim)

        joint_readout = torch.cat((global_token, joint_features.flatten(1)), dim=-1)
        joint_delta = self.joint_delta_out(joint_readout)
        joint_delta = joint_delta.reshape(batch_size, horizon, self.dof)

        alpha = torch.sigmoid(self.alpha_logit).to(dtype=residual.dtype)
        if self.alpha_schedule == "linear_t":
            alpha_effective = alpha * flat_t.to(dtype=residual.dtype).reshape(batch_size, horizon, 1)
        else:
            alpha_effective = alpha

        return {
            "flow_residual": residual,
            "joint_delta_pred": joint_delta,
            "alpha": alpha_effective,
        }