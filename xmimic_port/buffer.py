"""XMimic-style device-resident ring replay buffer `(T, N, ...)` with zero host sync.

Stores `(s, s1, a, prev_a, song_step, was_pressed, done)` in GPU memory and supports
XLA-compiled K-step contiguous window sampling (for the split world model) and
endpoint-aware imagination start sampling (for BPTT policy training).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .config import ACTION_DIM, NUM_KEYS, STATE_DIM

FIELDS = ("s", "s1", "a", "prev_a", "song_step", "was_pressed", "done")


def init(T: int, N: int) -> dict[str, jnp.ndarray]:
    """Allocate an empty replay buffer of `T` control steps across `N` worlds."""
    return {
        "s": jnp.zeros((T, N, STATE_DIM), dtype=jnp.float32),
        "s1": jnp.zeros((T, N, STATE_DIM), dtype=jnp.float32),
        "a": jnp.zeros((T, N, ACTION_DIM), dtype=jnp.float32),
        "prev_a": jnp.zeros((T, N, ACTION_DIM), dtype=jnp.float32),
        "song_step": jnp.zeros((T, N), dtype=jnp.int32),
        "was_pressed": jnp.zeros((T, N, NUM_KEYS), dtype=jnp.bool_),
        "done": jnp.zeros((T, N), dtype=jnp.bool_),
        "ptr": jnp.zeros((), dtype=jnp.int32),
        "size": jnp.zeros((), dtype=jnp.int32),
    }


def add(buf: dict[str, jnp.ndarray], tr: dict[str, jnp.ndarray]) -> dict[str, jnp.ndarray]:
    """Append one step of transitions (all N worlds) in-place at `ptr`."""
    T = buf["s"].shape[0]
    ptr = buf["ptr"]
    out = {
        k: jax.lax.dynamic_update_index_in_dim(buf[k], tr[k].astype(buf[k].dtype), ptr, 0)
        for k in FIELDS
    }
    return {
        **out,
        "ptr": (ptr + 1) % T,
        "size": jnp.minimum(buf["size"] + 1, T),
    }


def _row(buf: dict[str, jnp.ndarray], age: jnp.ndarray) -> jnp.ndarray:
    T = buf["s"].shape[0]
    return (buf["ptr"] - buf["size"] + age) % T


def _uniform_int(key: jax.Array, n: jnp.ndarray, B: int) -> jnp.ndarray:
    """Draw `B` uniform ints in `[0, max(n, 1))` for a traced `n`."""
    n_safe = jnp.maximum(n, 1)
    return jnp.minimum((jax.random.uniform(key, (B,)) * n_safe).astype(jnp.int32), n_safe - 1)


def sample_windows(
    buf: dict[str, jnp.ndarray],
    key: jax.Array,
    B: int,
    K: int,
) -> dict[str, jnp.ndarray]:
    """Sample `B` contiguous K-step windows `(B, K, ...)` + valid step mask `(B, K)`.

    `mask[:, j]` is 1.0 iff no episode boundary (`done`) occurred in steps `0..j-1`.
    """
    kt, ke = jax.random.split(key)
    N = buf["s"].shape[1]
    t0 = _uniform_int(kt, buf["size"] - K + 1, B)
    env = jax.random.randint(ke, (B,), 0, N)
    rows = _row(buf, t0[:, None] + jnp.arange(K, dtype=jnp.int32)[None, :])  # (B, K)
    e = env[:, None]
    s = buf["s"][rows, e]  # (B, K, 322)
    s1 = buf["s1"][rows, e]  # (B, K, 322)
    a = buf["a"][rows, e]  # (B, K, 56)
    d = buf["done"][rows, e].astype(jnp.float32)  # (B, K)
    mask = jnp.cumprod(jnp.concatenate([jnp.ones((B, 1), dtype=jnp.float32), 1.0 - d[:, :-1]], axis=-1), axis=-1)
    return {"s": s, "s1": s1, "a": a, "mask": mask}


def sample_starts(
    buf: dict[str, jnp.ndarray],
    key: jax.Array,
    B: int,
    song_len: int,
    H: int,
    endpoint_frac: float = 0.0,
) -> dict[str, jnp.ndarray]:
    """Sample `B` valid imagination starts `(s, prev_a, song_step, was_pressed)`.

    Ensures `song_step <= max_start = max(0, song_len - H - 1)` by oversampling
    candidates (XMimic `sample_valid_starts` pattern). When `endpoint_frac > 0`,
    dedicates half of `endpoint_frac` to early steps (`<= 24`) and half to late
    steps (`>= song_len - H - 40`) so song endpoints (Key 27) get strong coverage.
    """
    max_start = max(0, song_len - H - 1)
    N = buf["s"].shape[1]

    def _draw_filtered(k: jax.Array, n_out: int, mult: int, pred_fn) -> tuple[jnp.ndarray, jnp.ndarray]:
        ka, ke = jax.random.split(k)
        n_cand = n_out * mult
        age = _uniform_int(ka, buf["size"], n_cand)
        env = jax.random.randint(ke, (n_cand,), 0, N)
        row = _row(buf, age)
        st = buf["song_step"][row, env]
        ok = pred_fn(st)
        idx = jnp.argsort((~ok).astype(jnp.int32), stable=True)[:n_out]
        return row[idx], env[idx]

    if endpoint_frac > 0.0 and song_len > H + 40:
        n_early = max(1, int(B * endpoint_frac * 0.5))
        n_late = max(1, int(B * endpoint_frac * 0.5))
        n_unif = B - n_early - n_late
        k1, k2, k3 = jax.random.split(key, 3)
        r_u, e_u = _draw_filtered(k1, n_unif, 2, lambda st: st <= max_start)
        r_e, e_e = _draw_filtered(k2, n_early, 16, lambda st: st <= 24)
        late_lo = max(0, song_len - H - 40)
        r_l, e_l = _draw_filtered(k3, n_late, 16, lambda st: (st >= late_lo) & (st <= max_start))
        rows = jnp.concatenate([r_u, r_e, r_l], axis=0)
        envs = jnp.concatenate([e_u, e_e, e_l], axis=0)
    else:
        rows, envs = _draw_filtered(key, B, 2, lambda st: st <= max_start)

    return {
        "s": buf["s"][rows, envs],
        "prev_a": buf["prev_a"][rows, envs],
        "song_step": jnp.minimum(buf["song_step"][rows, envs], max_start),
        "was_pressed": buf["was_pressed"][rows, envs],
    }
