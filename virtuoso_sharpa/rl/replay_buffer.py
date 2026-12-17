"""Pure-GPU circular ring replay buffer for Virtuoso world-model & BPTT RL.

Stores transitions in a `(buffer_steps, num_envs, ...)` circular buffer on GPU
and provides fast vectorized sampling of:
  1. Contiguous `K+1`-step windows guaranteed not to cross `done` boundaries
     or write-head wraparound (`sample_windows`).
  2. Valid starting states for `H`-step imagined policy rollouts (`sample_starts`).
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from virtuoso_sharpa.spec import ACTION_DIM, NUM_KEYS, STATE_DIM


class WindowBatch(NamedTuple):
    """Contiguous `K+1`-step trajectory windows for world-model training."""

    states: torch.Tensor       # [B, K+1, STATE_DIM] float32
    actions: torch.Tensor      # [B, K, ACTION_DIM] float32 (applied actions)
    prev_actions: torch.Tensor  # [B, K+1, ACTION_DIM] float32
    song_steps: torch.Tensor   # [B, K+1] int64


class StartBatch(NamedTuple):
    """Starting states for imagined BPTT policy rollouts."""

    state: torch.Tensor        # [B, STATE_DIM] float32
    prev_action: torch.Tensor  # [B, ACTION_DIM] float32
    song_step: torch.Tensor    # [B] int64
    was_pressed: torch.Tensor  # [B, NUM_KEYS] bool


class GPUReplayBuffer:
    """Circular ring buffer on GPU with shape `(buffer_steps, num_envs, ...)`."""

    def __init__(
        self,
        buffer_steps: int = 1000,
        num_envs: int = 2048,
        state_dim: int = STATE_DIM,
        action_dim: int = ACTION_DIM,
        num_keys: int = NUM_KEYS,
        device: str | torch.device = "cuda:0",
    ) -> None:
        self.buffer_steps = int(buffer_steps)
        self.num_envs = int(num_envs)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.num_keys = int(num_keys)
        self.device = torch.device(device)

        T, N = self.buffer_steps, self.num_envs
        self.state = torch.zeros((T, N, self.state_dim), dtype=torch.float32, device=self.device)
        self.action = torch.zeros((T, N, self.action_dim), dtype=torch.float32, device=self.device)
        self.prev_action = torch.zeros((T, N, self.action_dim), dtype=torch.float32, device=self.device)
        self.song_step = torch.zeros((T, N), dtype=torch.int32, device=self.device)
        self.done = torch.zeros((T, N), dtype=torch.bool, device=self.device)
        self.was_pressed = torch.zeros((T, N, self.num_keys), dtype=torch.bool, device=self.device)

        self.ptr: int = 0
        self.size: int = 0  # number of populated time steps in [0, buffer_steps]
        self.total_steps_added: int = 0

    @property
    def total_transitions(self) -> int:
        return self.size * self.num_envs

    def clear(self) -> None:
        self.ptr = 0
        self.size = 0
        self.total_steps_added = 0
        self.done.zero_()

    @torch.no_grad()
    def add(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        song_step: torch.Tensor,
        done: torch.Tensor,
        was_pressed: torch.Tensor | None = None,
    ) -> None:
        """Append one synchronized step across all `num_envs` worlds.

        Semantics of slot `t`:
          - `state[t]` is the pre-step state $s_t$.
          - `action[t]` is the applied action $a_t$ transitioning $s_t -> s_{t+1}$.
          - `prev_action[t]` is $a_{t-1}$ (part of $o_t$).
          - `song_step[t]` is the song time index at $s_t$.
          - `done[t]` is True iff the episode ended at step `t` (meaning `state[t+1]`
            belongs to a newly reset episode rather than the successor of `state[t]`).
          - `was_pressed[t]` is the boolean mask of keys already pressed in the current
            note event prior to step `t`.
        """
        idx = self.ptr
        self.state[idx].copy_(state)
        self.action[idx].copy_(action)
        self.prev_action[idx].copy_(prev_action)
        self.song_step[idx].copy_(song_step.to(dtype=torch.int32))
        self.done[idx].copy_(done.to(dtype=torch.bool))
        if was_pressed is not None:
            self.was_pressed[idx].copy_(was_pressed.to(dtype=torch.bool))
        else:
            self.was_pressed[idx].zero_()

        self.ptr = (self.ptr + 1) % self.buffer_steps
        if self.size < self.buffer_steps:
            self.size += 1
        self.total_steps_added += 1

    def _oldest_slot(self) -> int:
        return self.ptr if self.size == self.buffer_steps else 0

    @torch.no_grad()
    def _compute_valid_window_mask(self, horizon: int) -> torch.Tensor:
        """Return boolean mask `[num_valid_t, num_envs]` in logical time order.

        Logical time `0` corresponds to `_oldest_slot()`, and logical time
        `self.size - 1` corresponds to the most recently written slot.
        A window starting at logical time `tau` covers `[tau, tau + horizon]`
        (length `horizon + 1`) and is valid iff `tau <= self.size - 1 - horizon`
        and `done[tau + k] == False` for all `k in 0..horizon-1`.
        """
        if self.size <= horizon:
            return torch.zeros((0, self.num_envs), dtype=torch.bool, device=self.device)

        max_starts = self.size - horizon  # number of candidate logical start times
        oldest = self._oldest_slot()
        logical_t = torch.arange(self.size, device=self.device, dtype=torch.long)
        phys_t = (oldest + logical_t) % self.buffer_steps
        done_ordered = self.done[phys_t]  # [size, N]

        # A window [tau, tau + horizon] crosses a done boundary iff any
        # done_ordered[tau + k] is True for k in 0..horizon-1.
        # Compute sliding sum via prefix sums in O(size * N).
        prefix = torch.zeros((self.size + 1, self.num_envs), dtype=torch.int32, device=self.device)
        prefix[1:] = done_ordered.to(torch.int32).cumsum(dim=0)
        done_in_window = prefix[horizon : horizon + max_starts] - prefix[:max_starts]
        return done_in_window == 0  # [max_starts, N]

    @torch.no_grad()
    def sample_windows(
        self,
        batch_size: int = 1536,
        horizon: int = 10,
    ) -> WindowBatch:
        """Sample `batch_size` valid contiguous `horizon+1`-step windows.

        Guaranteed NEVER to cross a `done` boundary or buffer wraparound head.
        Uses fast GPU rejection sampling with exact fallback when valid density is low.
        """
        if self.size <= horizon:
            raise RuntimeError(
                f"ReplayBuffer has only {self.size} steps; need > horizon={horizon} to sample windows."
            )

        max_starts = self.size - horizon
        oldest = self._oldest_slot()
        k_offsets = torch.arange(horizon, device=self.device, dtype=torch.long)  # [K]

        # Fast path: rejection sampling on GPU (typical valid rate > 95%)
        chosen_tau: list[torch.Tensor] = []
        chosen_env: list[torch.Tensor] = []
        collected = 0

        oversample = max(batch_size * 2, batch_size + 512)
        for _ in range(4):
            cand_tau = torch.randint(0, max_starts, (oversample,), device=self.device)
            cand_env = torch.randint(0, self.num_envs, (oversample,), device=self.device)
            # Check done at steps tau + 0 .. tau + K - 1
            check_t = (oldest + cand_tau.unsqueeze(1) + k_offsets.unsqueeze(0)) % self.buffer_steps
            has_done = self.done[check_t, cand_env.unsqueeze(1)].any(dim=1)
            valid_idx = torch.nonzero(~has_done, as_tuple=False).squeeze(-1)
            if valid_idx.numel() > 0:
                take = min(valid_idx.numel(), batch_size - collected)
                sel = valid_idx[:take]
                chosen_tau.append(cand_tau[sel])
                chosen_env.append(cand_env[sel])
                collected += take
                if collected >= batch_size:
                    break

        if collected < batch_size:
            # Exact fallback over all valid (tau, env) pairs
            valid_mask = self._compute_valid_window_mask(horizon)  # [max_starts, N]
            valid_pairs = torch.nonzero(valid_mask, as_tuple=False)  # [M, 2]
            if valid_pairs.shape[0] == 0:
                raise RuntimeError(
                    f"No valid contiguous windows of length {horizon + 1} exist in ReplayBuffer "
                    f"(size={self.size}, num_envs={self.num_envs})."
                )
            need = batch_size - collected
            pick = torch.randint(0, valid_pairs.shape[0], (need,), device=self.device)
            chosen_tau.append(valid_pairs[pick, 0])
            chosen_env.append(valid_pairs[pick, 1])

        tau = torch.cat(chosen_tau, dim=0)[:batch_size]   # [B]
        env_idx = torch.cat(chosen_env, dim=0)[:batch_size]  # [B]

        kp1_offsets = torch.arange(horizon + 1, device=self.device, dtype=torch.long)  # [K+1]
        phys_t = (oldest + tau.unsqueeze(1) + kp1_offsets.unsqueeze(0)) % self.buffer_steps  # [B, K+1]
        env_2d = env_idx.unsqueeze(1)  # [B, 1]

        states = self.state[phys_t, env_2d]                  # [B, K+1, STATE_DIM]
        actions = self.action[phys_t[:, :horizon], env_2d]   # [B, K, ACTION_DIM]
        prev_actions = self.prev_action[phys_t, env_2d]      # [B, K+1, ACTION_DIM]
        song_steps = self.song_step[phys_t, env_2d].to(torch.long)  # [B, K+1]

        return WindowBatch(
            states=states,
            actions=actions,
            prev_actions=prev_actions,
            song_steps=song_steps,
        )

    @torch.no_grad()
    def sample_starts(
        self,
        batch_size: int = 2048,
        max_song_step: int | None = None,
        exclude_done: bool = True,
        min_song_step: int | None = None,
    ) -> StartBatch:
        """Sample `batch_size` valid starting states for imagined policy rollouts.

        Args:
            batch_size: Number of starting states to sample.
            max_song_step: Optional upper bound on `song_step` (e.g. `song_len - H - 1`)
                so imagined `H`-step rollouts stay well inside the song. If no stored
                states satisfy the bound, `song_step` is clamped cleanly to `max_song_step`.
            exclude_done: If True, prefer states where `done == False`.
            min_song_step: Optional lower bound on `song_step`.
        """
        if self.size == 0:
            raise RuntimeError("ReplayBuffer is empty; cannot sample starts.")

        oldest = self._oldest_slot()
        oversample = max(batch_size * 4, batch_size + 1024)

        chosen_t: list[torch.Tensor] = []
        chosen_env: list[torch.Tensor] = []
        collected = 0

        for _ in range(6):
            cand_tau = torch.randint(0, self.size, (oversample,), device=self.device)
            cand_t = (oldest + cand_tau) % self.buffer_steps
            cand_env = torch.randint(0, self.num_envs, (oversample,), device=self.device)

            valid = torch.ones((oversample,), dtype=torch.bool, device=self.device)
            if exclude_done:
                valid &= ~self.done[cand_t, cand_env]
            if max_song_step is not None:
                valid &= self.song_step[cand_t, cand_env] <= max_song_step
            if min_song_step is not None:
                valid &= self.song_step[cand_t, cand_env] >= min_song_step

            valid_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
            if valid_idx.numel() > 0:
                take = min(valid_idx.numel(), batch_size - collected)
                sel = valid_idx[:take]
                chosen_t.append(cand_t[sel])
                chosen_env.append(cand_env[sel])
                collected += take
                if collected >= batch_size:
                    break

        if collected < batch_size:
            # Fallback: sample uniformly from all populated slots and clamp song_step
            need = batch_size - collected
            cand_tau = torch.randint(0, self.size, (need,), device=self.device)
            chosen_t.append((oldest + cand_tau) % self.buffer_steps)
            chosen_env.append(torch.randint(0, self.num_envs, (need,), device=self.device))

        t_idx = torch.cat(chosen_t, dim=0)[:batch_size]
        env_idx = torch.cat(chosen_env, dim=0)[:batch_size]

        state = self.state[t_idx, env_idx]
        prev_action = self.prev_action[t_idx, env_idx]
        song_step = self.song_step[t_idx, env_idx].to(torch.long)
        if max_song_step is not None:
            song_step = song_step.clamp(min=0, max=max(0, int(max_song_step)))
        was_pressed = self.was_pressed[t_idx, env_idx]

        return StartBatch(
            state=state,
            prev_action=prev_action,
            song_step=song_step,
            was_pressed=was_pressed,
        )
