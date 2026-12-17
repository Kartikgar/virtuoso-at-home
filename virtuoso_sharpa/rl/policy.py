"""Policy and Critic networks for Virtuoso BPTT Actor-Critic.

- `VirtuosoPolicy`: `RunningNormalizer(1754)` + `1754 -> 1536 -> 1536 -> 1536 -> 56`
  (`Linear -> LayerNorm -> GELU`) + `tanh` output in `[-1, 1]`.
- `VirtuosoCritic`: `RunningNormalizer(1754)` + `1754 -> 1024 -> 1024 -> 1024 -> 1`
  (`Linear -> LayerNorm -> GELU`).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from virtuoso_sharpa.rl.world_model import RunningNormalizer, _LNMLP
from virtuoso_sharpa.spec import ACTION_DIM, OBS_DIM


class VirtuosoPolicy(nn.Module):
    """Deterministic `tanh`-bounded policy MLP with in-place observation normalizer."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        action_dim: int = ACTION_DIM,
        hidden_dim: int = 1536,
        num_layers: int = 3,
        use_bf16: bool = True,
        out_gain: float = 0.01,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.use_bf16 = bool(use_bf16)

        self.obs_norm = RunningNormalizer(self.obs_dim)
        self.mlp = _LNMLP(
            in_dim=self.obs_dim,
            hidden_dims=tuple([hidden_dim] * num_layers),
            out_dim=self.action_dim,
            out_gain=out_gain,
        )

    @torch.no_grad()
    def update_normalizer(self, obs: torch.Tensor) -> None:
        self.obs_norm.update(obs)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        norm_obs = self.obs_norm(obs)
        amp_enabled = self.use_bf16 and obs.is_cuda
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            raw = self.mlp(norm_obs)
        return torch.tanh(raw.to(dtype=torch.float32))

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class VirtuosoCritic(nn.Module):
    """State-value critic MLP with in-place observation normalizer."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        hidden_dim: int = 1024,
        num_layers: int = 3,
        use_bf16: bool = True,
        out_gain: float = 0.01,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.use_bf16 = bool(use_bf16)

        self.obs_norm = RunningNormalizer(self.obs_dim)
        self.mlp = _LNMLP(
            in_dim=self.obs_dim,
            hidden_dims=tuple([hidden_dim] * num_layers),
            out_dim=1,
            out_gain=out_gain,
        )

    @torch.no_grad()
    def update_normalizer(self, obs: torch.Tensor) -> None:
        self.obs_norm.update(obs)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        norm_obs = self.obs_norm(obs)
        amp_enabled = self.use_bf16 and obs.is_cuda
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            raw = self.mlp(norm_obs)
        return raw.to(dtype=torch.float32).squeeze(-1)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
