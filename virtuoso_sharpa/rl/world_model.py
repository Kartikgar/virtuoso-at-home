"""Split Differentiable World Model (Virtuoso / SuperMimic).

Components:
  - `RunningNormalizer`: In-place FP32 running mean/std normalizer modeled after
    SuperMimic's `_CudaGraphNormalization` (zero tensor allocation on update).
  - `RobotNetwork`: Residual MLP (`202 -> 1664x4 -> 146`) predicting arm/finger/tip
    deltas in bfloat16 autocast.
  - `KeyNetwork`: Shared per-key residual MLP (`27 -> 256x3 -> 2`) evaluated across
    all 88 keys in parallel using the 4 nearest fingertips (detached indices,
    fully differentiable relative positions and velocities).
  - `VirtuosoWorldModel`: Full split step + exact 5-component weighted K-step
    autoregressive rollout loss (`compute_wm_loss`).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from virtuoso_sharpa.spec import (
    ACTION_DIM,
    DT_CTRL,
    NUM_FINGERTIPS,
    NUM_KEYS,
    NUM_ROBOT_JOINTS,
    STATE_DIM,
    TIP_POS_DIM,
    VirtuosoConfig,
    pack_state,
    unpack_state,
)


def _init_mlp_weights(module: nn.Module, out_gain: float = 0.01) -> None:
    """Orthogonal/Kaiming init for Linear layers with small output gain for residual stability."""
    linears = [m for m in module.modules() if isinstance(m, nn.Linear)]
    for i, lin in enumerate(linears):
        is_last = i == len(linears) - 1
        if is_last:
            nn.init.orthogonal_(lin.weight, gain=out_gain)
            if lin.bias is not None:
                nn.init.zeros_(lin.bias)
        else:
            nn.init.orthogonal_(lin.weight, gain=math.sqrt(2.0))
            if lin.bias is not None:
                nn.init.zeros_(lin.bias)


def soft_bound_key_pos(
    p: torch.Tensor,
    lo_margin: float = 0.05,
    hi_margin: float = 0.15,
) -> torch.Tensor:
    """C1-smooth bounding of normalized key depression to `(-lo_margin, 1 + hi_margin)`.

    Exact identity on `[0, 1]`, smoothly saturating to `-0.05` below `0` and
    `1.15` above `1` so BPTT gradients stay smooth and never explode or vanish.
    """
    low = -lo_margin * torch.tanh((-p) / lo_margin)
    high = 1.0 + hi_margin * torch.tanh((p - 1.0) / hi_margin)
    return torch.where(p < 0.0, low, torch.where(p > 1.0, high, p))


def soft_bound_symmetric(x: torch.Tensor, linear_limit: float, max_margin: float) -> torch.Tensor:
    """Exact identity on `[-linear_limit, linear_limit]`, smooth tanh saturation beyond."""
    abs_x = x.abs()
    excess = abs_x - linear_limit
    bounded_abs = linear_limit + max_margin * torch.tanh(excess / max_margin)
    return torch.where(abs_x > linear_limit, torch.sign(x) * bounded_abs, x)


class RunningNormalizer(nn.Module):
    """In-place FP32 running mean/variance normalizer (SuperMimic-style).

    All buffer mutations happen in-place (`.copy_`, `.add_`, `.mul_`, `.sqrt_`)
    so it is safe inside compiled/CUDA-graphed loops and avoids allocator churn.
    """

    def __init__(
        self,
        dim: int,
        eps: float = 1e-5,
        clip: float | None = None,
        max_count: float = 1e8,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.clip = clip
        self.max_count = float(max_count)

        self.register_buffer("mean", torch.zeros(self.dim, dtype=torch.float32))
        self.register_buffer("var", torch.ones(self.dim, dtype=torch.float32))
        self.register_buffer("std", torch.ones(self.dim, dtype=torch.float32))
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))
        # Scratch buffers for zero-allocation in-place parallel Welford updates
        self.register_buffer("_delta", torch.zeros(self.dim, dtype=torch.float32), persistent=False)
        self.register_buffer("_batch_mean", torch.zeros(self.dim, dtype=torch.float32), persistent=False)
        self.register_buffer("_batch_var", torch.zeros(self.dim, dtype=torch.float32), persistent=False)

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        """Update running mean/var/std in-place from tensor `[..., dim]`."""
        if x.numel() == 0:
            return
        flat = x.detach().reshape(-1, self.dim).to(dtype=torch.float32)
        batch_n = float(flat.shape[0])
        if batch_n <= 0:
            return

        # Compute batch stats into pre-allocated scratch buffers
        torch.mean(flat, dim=0, out=self._batch_mean)
        # Centered variance without allocating a full new stat buffer
        torch.var(flat, dim=0, unbiased=False, out=self._batch_var)

        old_n = float(self.count.item())
        if old_n < 1.0:
            self.mean.copy_(self._batch_mean)
            self.var.copy_(self._batch_var)
            self.count.fill_(batch_n)
        else:
            # Cap effective old_n to prevent numerical stagnation on very long runs
            eff_old_n = min(old_n, self.max_count)
            new_n = eff_old_n + batch_n
            w_old = eff_old_n / new_n
            w_new = batch_n / new_n

            # delta = batch_mean - mean
            torch.sub(self._batch_mean, self.mean, out=self._delta)
            # mean += delta * w_new
            self.mean.add_(self._delta, alpha=w_new)
            # var = w_old * var + w_new * batch_var + w_old * w_new * delta^2
            self.var.mul_(w_old)
            self.var.add_(self._batch_var, alpha=w_new)
            self._delta.mul_(self._delta)
            self.var.add_(self._delta, alpha=w_old * w_new)
            self.count.fill_(min(old_n + batch_n, self.max_count))

        # std = sqrt(clamp(var, min=0) + eps)
        self.var.clamp_(min=0.0)
        torch.add(self.var, self.eps, out=self.std)
        self.std.sqrt_()

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        out = (x - self.mean) / self.std
        if self.clip is not None:
            out = out.clamp(-self.clip, self.clip)
        return out

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.std + self.mean

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.normalize(x)


class _LNMLP(nn.Module):
    """`Linear -> LayerNorm -> GELU` MLP backbone."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: tuple[int, ...],
        out_dim: int,
        out_gain: float = 0.01,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.GELU())
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)
        _init_mlp_weights(self.net, out_gain=out_gain)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RobotNetwork(nn.Module):
    """Residual dynamics model for the 58-DoF robot + 10 fingertips.

    Architecture: `202 -> 1664 -> 1664 -> 1664 -> 1664 -> 146` (`Linear -> LayerNorm -> GELU`).
    Predicts scaled residual `(dq_robot_delta, ddq_robot_delta, dx_tip_delta)` added to
    `(q_robot, dq_robot, x_tip)`.
    """

    INPUT_DIM: int = NUM_ROBOT_JOINTS + NUM_ROBOT_JOINTS + TIP_POS_DIM + ACTION_DIM  # 202
    OUTPUT_DIM: int = NUM_ROBOT_JOINTS + NUM_ROBOT_JOINTS + TIP_POS_DIM  # 146

    def __init__(
        self,
        hidden_dim: int = 1664,
        num_layers: int = 4,
        use_bf16: bool = True,
        sigma_q: float = 0.02,
        sigma_dq: float = 2.0,
        sigma_x_tip: float = 0.003,
    ) -> None:
        super().__init__()
        self.use_bf16 = bool(use_bf16)
        self.input_norm = RunningNormalizer(self.INPUT_DIM)
        self.mlp = _LNMLP(
            in_dim=self.INPUT_DIM,
            hidden_dims=tuple([hidden_dim] * num_layers),
            out_dim=self.OUTPUT_DIM,
            out_gain=0.01,
        )
        # Fixed physics output scales matching Virtuoso loss sigmas so every output
        # channel has O(1) unit variance with respect to the weighted rollout loss.
        out_scale = torch.cat(
            [
                torch.full((NUM_ROBOT_JOINTS,), sigma_q, dtype=torch.float32),
                torch.full((NUM_ROBOT_JOINTS,), sigma_dq, dtype=torch.float32),
                torch.full((TIP_POS_DIM,), sigma_x_tip, dtype=torch.float32),
            ],
            dim=0,
        )
        self.register_buffer("out_scale", out_scale)

    def forward(
        self,
        q_robot: torch.Tensor,
        dq_robot: torch.Tensor,
        x_tip: torch.Tensor,
        action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict next `(q_robot_next, dq_robot_next, x_tip_next)` in FP32."""
        inp = torch.cat([q_robot, dq_robot, x_tip, action], dim=-1)
        norm_inp = self.input_norm(inp)

        amp_enabled = self.use_bf16 and inp.is_cuda
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            raw_delta = self.mlp(norm_inp)

        delta = raw_delta.to(dtype=torch.float32) * self.out_scale
        dq_delta = delta[..., :NUM_ROBOT_JOINTS]
        ddq_delta = delta[..., NUM_ROBOT_JOINTS : 2 * NUM_ROBOT_JOINTS]
        dx_tip_delta = delta[..., 2 * NUM_ROBOT_JOINTS :]

        q_next = q_robot + dq_delta
        dq_next = soft_bound_symmetric(dq_robot + ddq_delta, linear_limit=40.0, max_margin=20.0)
        x_tip_next = x_tip + dx_tip_delta
        return q_next, dq_next, x_tip_next


class KeyNetwork(nn.Module):
    """Shared per-key contact dynamics model evaluated across all 88 keys in parallel.

    Input per key (27-D):
      - `p_j` (1): current normalized key depression
      - `v_j` (1): current key velocity (rad/s)
      - `is_black_j` (1): 0.0 white / 1.0 black
      - `rel_tip_pos` (4 * 3 = 12): `x_tip_next[nearest_4] - key_press_pos[j]`
      - `rel_tip_vel` (4 * 3 = 12): `(x_tip_next[nearest_4] - x_tip_curr[nearest_4]) / dt`

    Architecture: `27 -> 256 -> 256 -> 256 -> 2` (~0.14M params).
    """

    NUM_NEAREST_TIPS: int = 4
    INPUT_DIM: int = 3 + NUM_NEAREST_TIPS * 3 + NUM_NEAREST_TIPS * 3  # 27
    OUTPUT_DIM: int = 2

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 3,
        use_bf16: bool = True,
        sigma_p_key: float = 0.25,
        sigma_v_key: float = 3.0,
    ) -> None:
        super().__init__()
        self.use_bf16 = bool(use_bf16)
        self.input_norm = RunningNormalizer(self.INPUT_DIM)
        self.mlp = _LNMLP(
            in_dim=self.INPUT_DIM,
            hidden_dims=tuple([hidden_dim] * num_layers),
            out_dim=self.OUTPUT_DIM,
            out_gain=0.01,
        )
        self.register_buffer(
            "out_scale",
            torch.tensor([sigma_p_key, sigma_v_key], dtype=torch.float32),
        )

    def forward(
        self,
        key_features: torch.Tensor,
        p_key: torch.Tensor,
        v_key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict next `(p_key_next, v_key_next)` from `[B, 88, 27]` features."""
        norm_feat = self.input_norm(key_features)

        amp_enabled = self.use_bf16 and key_features.is_cuda
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            raw_delta = self.mlp(norm_feat)

        delta = raw_delta.to(dtype=torch.float32) * self.out_scale
        dp = delta[..., 0]
        dv = delta[..., 1]

        p_next = soft_bound_key_pos(p_key + dp, lo_margin=0.05, hi_margin=0.15)
        v_next = soft_bound_symmetric(v_key + dv, linear_limit=25.0, max_margin=15.0)
        return p_next, v_next


class VirtuosoWorldModel(nn.Module):
    """Split Differentiable World Model (`RobotNetwork` + shared `KeyNetwork`)."""

    def __init__(
        self,
        key_press_pos: torch.Tensor,
        key_is_black: torch.Tensor,
        cfg: VirtuosoConfig | None = None,
        robot_hidden_dim: int = 1664,
        robot_layers: int = 4,
        key_hidden_dim: int = 256,
        key_layers: int = 3,
        use_bf16: bool = True,
    ) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else VirtuosoConfig()
        self.dt = float(self.cfg.dt_ctrl)

        key_press_pos = torch.as_tensor(key_press_pos, dtype=torch.float32)
        key_is_black = torch.as_tensor(key_is_black, dtype=torch.float32)
        assert key_press_pos.shape == (NUM_KEYS, 3), f"Expected (88, 3), got {key_press_pos.shape}"
        assert key_is_black.shape == (NUM_KEYS,), f"Expected (88,), got {key_is_black.shape}"

        self.register_buffer("key_press_pos", key_press_pos)  # [88, 3]
        self.register_buffer("key_is_black", key_is_black)    # [88]

        self.robot_net = RobotNetwork(
            hidden_dim=robot_hidden_dim,
            num_layers=robot_layers,
            use_bf16=use_bf16,
            sigma_q=self.cfg.wm_sigma_q_robot,
            sigma_dq=self.cfg.wm_sigma_dq_robot,
            sigma_x_tip=self.cfg.wm_sigma_x_tip,
        )
        self.key_net = KeyNetwork(
            hidden_dim=key_hidden_dim,
            num_layers=key_layers,
            use_bf16=use_bf16,
            sigma_p_key=self.cfg.wm_sigma_p_key,
            sigma_v_key=self.cfg.wm_sigma_v_key,
        )

    def build_key_features(
        self,
        p_key: torch.Tensor,
        v_key: torch.Tensor,
        x_tip_curr: torch.Tensor,
        x_tip_next: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble per-key 27-D features `[B, 88, 27]` with full gradients into fingertips.

        The 4 nearest fingertips to each `key_press_pos[j]` are chosen with detached
        indices so `torch.topk` never causes nondifferentiable index issues, while
        `x_tip_next - key_press_pos[j]` and `(x_tip_next - x_tip_curr) / dt` carry
        full gradients back into `RobotNetwork` and `Policy`!
        """
        B = p_key.shape[0]
        tip_curr_xyz = x_tip_curr.reshape(B, NUM_FINGERTIPS, 3)
        tip_next_xyz = x_tip_next.reshape(B, NUM_FINGERTIPS, 3)
        tip_vel_xyz = (tip_next_xyz - tip_curr_xyz) / self.dt  # [B, 10, 3]

        key_pos = self.key_press_pos.view(1, NUM_KEYS, 1, 3)  # [1, 88, 1, 3]
        with torch.no_grad():
            diff_det = tip_next_xyz.detach().unsqueeze(1) - key_pos  # [B, 88, 10, 3]
            dist_sq = (diff_det * diff_det).sum(dim=-1)  # [B, 88, 10]
            _, nearest_idx = torch.topk(
                dist_sq, k=KeyNetwork.NUM_NEAREST_TIPS, dim=-1, largest=False
            )  # [B, 88, 4]

        k_near = KeyNetwork.NUM_NEAREST_TIPS
        flat_idx = nearest_idx.reshape(B, NUM_KEYS * k_near, 1).expand(B, NUM_KEYS * k_near, 3)
        near_pos = torch.gather(tip_next_xyz, dim=1, index=flat_idx).reshape(B, NUM_KEYS, k_near, 3)
        near_vel = torch.gather(tip_vel_xyz, dim=1, index=flat_idx).reshape(B, NUM_KEYS, k_near, 3)

        rel_pos = (near_pos - key_pos).reshape(B, NUM_KEYS, k_near * 3)  # [B, 88, 12]
        rel_vel = near_vel.reshape(B, NUM_KEYS, k_near * 3)              # [B, 88, 12]
        is_black = self.key_is_black.view(1, NUM_KEYS, 1).expand(B, NUM_KEYS, 1)

        return torch.cat(
            [
                p_key.unsqueeze(-1),
                v_key.unsqueeze(-1),
                is_black,
                rel_pos,
                rel_vel,
            ],
            dim=-1,
        )  # [B, 88, 27]

    @torch.no_grad()
    def update_normalizers(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        next_state: torch.Tensor | None = None,
    ) -> None:
        """Update `RobotNetwork` and `KeyNetwork` input normalizers in-place from real data."""
        u = unpack_state(state)
        robot_inp = torch.cat([u.q_robot, u.dq_robot, u.x_tip, action], dim=-1)
        self.robot_net.input_norm.update(robot_inp)

        if next_state is not None:
            u_next = unpack_state(next_state)
            x_tip_next = u_next.x_tip
        else:
            x_tip_next = u.x_tip

        key_feat = self.build_key_features(u.p_key, u.v_key, u.x_tip, x_tip_next)
        self.key_net.input_norm.update(key_feat)

    def step(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Predict next flat state `[B, 322]` from `(state [B, 322], action [B, 56])`."""
        u = unpack_state(state)
        q_next, dq_next, x_tip_next = self.robot_net(u.q_robot, u.dq_robot, u.x_tip, action)
        key_feat = self.build_key_features(u.p_key, u.v_key, u.x_tip, x_tip_next)
        p_next, v_next = self.key_net(key_feat, u.p_key, u.v_key)
        return pack_state(q_next, dq_next, x_tip_next, p_next, v_next)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.step(state, action)

    def compute_wm_loss(
        self,
        windows: Any,
        K: int | None = None,
        active_key_boost: float = 0.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute exact Virtuoso 5-component weighted K-step autoregressive MSE loss.

        Accepts either a `WindowBatch` (with `.states`, `.actions`), a dict
        `{"states": ..., "actions": ...}`, or a tuple `(states, actions)`.
        `states`: `[B, K+1, 322]`, `actions`: `[B, K, 56]`.
        """
        if isinstance(windows, dict):
            states = windows["states"]
            actions = windows["actions"]
        elif hasattr(windows, "states") and hasattr(windows, "actions"):
            states = windows.states
            actions = windows.actions
        else:
            states, actions = windows

        horizon = int(K) if K is not None else actions.shape[1]
        assert states.shape[1] >= horizon + 1, (
            f"Expected at least K+1={horizon + 1} states, got {states.shape[1]}"
        )
        assert actions.shape[1] >= horizon, (
            f"Expected at least K={horizon} actions, got {actions.shape[1]}"
        )

        cfg = self.cfg
        inv_s_p = 1.0 / cfg.wm_sigma_p_key
        inv_s_tip = 1.0 / cfg.wm_sigma_x_tip
        inv_s_q = 1.0 / cfg.wm_sigma_q_robot
        inv_s_v = 1.0 / cfg.wm_sigma_v_key
        inv_s_dq = 1.0 / cfg.wm_sigma_dq_robot

        s_pred = states[:, 0]
        acc_p = states.new_zeros(())
        acc_p_raw = states.new_zeros(())
        acc_tip = states.new_zeros(())
        acc_q = states.new_zeros(())
        acc_v = states.new_zeros(())
        acc_dq = states.new_zeros(())

        for k in range(horizon):
            s_pred = self.step(s_pred, actions[:, k])
            u_pred = unpack_state(s_pred)
            u_true = unpack_state(states[:, k + 1])

            err_p_sq = ((u_pred.p_key - u_true.p_key) * inv_s_p).square()
            err_v_sq = ((u_pred.v_key - u_true.v_key) * inv_s_v).square()
            acc_p_raw = acc_p_raw + err_p_sq.mean()

            if active_key_boost > 0.0:
                u_prev_true = unpack_state(states[:, k])
                active = (
                    (u_true.p_key > 0.02)
                    | (u_prev_true.p_key > 0.02)
                    | (u_true.v_key.abs() > 0.05)
                ).to(dtype=err_p_sq.dtype)
                key_w = 1.0 + float(active_key_boost) * active
                acc_p = acc_p + (err_p_sq * key_w).mean()
                acc_v = acc_v + (err_v_sq * key_w).mean()
            else:
                acc_p = acc_p + err_p_sq.mean()
                acc_v = acc_v + err_v_sq.mean()

            acc_tip = acc_tip + ((u_pred.x_tip - u_true.x_tip) * inv_s_tip).square().mean()
            acc_q = acc_q + ((u_pred.q_robot - u_true.q_robot) * inv_s_q).square().mean()
            acc_dq = acc_dq + ((u_pred.dq_robot - u_true.dq_robot) * inv_s_dq).square().mean()

        inv_k = 1.0 / float(horizon)
        loss_p = acc_p * inv_k
        loss_p_raw = acc_p_raw * inv_k
        loss_tip = acc_tip * inv_k
        loss_q = acc_q * inv_k
        loss_v = acc_v * inv_k
        loss_dq = acc_dq * inv_k

        total_loss = (
            cfg.wm_w_p_key * loss_p
            + cfg.wm_w_x_tip * loss_tip
            + cfg.wm_w_q_robot * loss_q
            + cfg.wm_w_v_key * loss_v
            + cfg.wm_w_dq_robot * loss_dq
        )

        metrics = {
            "wm_loss": float(total_loss.detach().item()),
            "wm_mse_p_key": float(loss_p_raw.detach().item()),
            "wm_mse_x_tip": float(loss_tip.detach().item()),
            "wm_mse_q_robot": float(loss_q.detach().item()),
            "wm_mse_v_key": float(loss_v.detach().item()),
            "wm_mse_dq_robot": float(loss_dq.detach().item()),
        }
        return total_loss, metrics

    def param_counts(self) -> dict[str, int]:
        robot_params = sum(p.numel() for p in self.robot_net.parameters())
        key_params = sum(p.numel() for p in self.key_net.parameters())
        return {
            "robot_net": robot_params,
            "key_net": key_params,
            "total": robot_params + key_params,
        }
