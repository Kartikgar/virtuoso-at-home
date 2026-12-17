"""XMimic MuonAdam & AdamW optimizers, batched Newton-Schulz, grad clipping & EMA.

Direct adaptation of `third_party/xmimic/xmimic/optim.py` and `fast_nets.py`:
- Batched bf16 Newton-Schulz orthogonalization for hidden 2D weight matrices (Muon)
- Adam / decoupled AdamW for input/output weights, biases, and norm scales
- Non-finite update skip gate (`ok`) and Policy EMA (`ema`)
"""

from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp

BF16 = jnp.bfloat16
F32 = jnp.float32
NS_COEFFS = (3.4445, -4.775, 2.0315)


def newton_schulz_batched(G: jnp.ndarray, steps: int = 5, eps: float = 1e-7) -> jnp.ndarray:
    """Quintic Newton-Schulz orthogonalization on a batch `(n, rows, cols)` of same-shape matrices."""
    a, b, c = NS_COEFFS
    X = G.astype(BF16)
    tall = X.shape[-2] > X.shape[-1]
    if tall:
        X = jnp.swapaxes(X, -1, -2)
    nrm = jnp.sqrt(jnp.sum(jnp.square(X.astype(F32)), axis=(-2, -1), keepdims=True))
    X = X / jnp.maximum(nrm, eps).astype(BF16)
    bmm = partial(jnp.einsum, preferred_element_type=F32)
    for _ in range(steps):
        A = bmm("nij,nkj->nik", X, X).astype(BF16)
        B = (b * A.astype(F32) + c * bmm("nij,njk->nik", A, A)).astype(BF16)
        X = (a * X.astype(F32) + bmm("nij,njk->nik", B, X)).astype(BF16)
    return jnp.swapaxes(X, -1, -2) if tall else X


def init(params: Any, mask: Any) -> dict[str, Any]:
    """Initialize MuonAdam optimizer state (`buf` for Muon leaves, `m`/`v` for Adam leaves)."""
    def leaf(p, m):
        return {"buf": jnp.zeros_like(p)} if m else {"m": jnp.zeros_like(p), "v": jnp.zeros_like(p)}

    return {"leaves": jax.tree.map(leaf, params, mask), "t": jnp.zeros((), jnp.int32)}


def clip_by_global_norm(grads: Any, max_norm: float) -> tuple[Any, jnp.ndarray]:
    norm = jnp.sqrt(sum(jnp.sum(jnp.square(g.astype(F32))) for g in jax.tree.leaves(grads)))
    coef = jnp.minimum(max_norm / (norm + 1e-6), 1.0)
    return jax.tree.map(lambda g: g * coef, grads), norm


def clip_by_value(grads: Any, max_val: float) -> Any:
    if max_val <= 0.0:
        return grads
    return jax.tree.map(lambda g: jnp.clip(g, -max_val, max_val), grads)


def step(
    params: Any,
    grads: Any,
    state: dict[str, Any],
    mask: Any,
    lr: float | jnp.ndarray,
    *,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    momentum: float = 0.95,
    weight_decay: float = 0.0,
    ok: jnp.ndarray | None = None,
) -> tuple[Any, dict[str, Any]]:
    """One MuonAdam/AdamW step with batched Newton-Schulz across equal-shape Muon matrices."""
    b1, b2 = betas
    t = state["t"] + 1
    bc1 = 1.0 - b1 ** t.astype(F32)
    bc2 = 1.0 - b2 ** t.astype(F32)

    flat_p, tdef = jax.tree.flatten(params)
    flat_g = tdef.flatten_up_to(grads)
    flat_s = tdef.flatten_up_to(state["leaves"])
    flat_m = tdef.flatten_up_to(mask)

    new_p = [None] * len(flat_p)
    new_s = [None] * len(flat_p)
    groups: dict[tuple[int, ...], list[int]] = {}

    for i, (p, g, s, m) in enumerate(zip(flat_p, flat_g, flat_s, flat_m)):
        if m:
            groups.setdefault(p.shape, []).append(i)
            continue
        mm_ = b1 * s["m"] + (1.0 - b1) * g
        vv = b2 * s["v"] + (1.0 - b2) * g * g
        p_decayed = p * (1.0 - lr * weight_decay) if (weight_decay > 0.0 and p.ndim >= 2) else p
        new_p[i] = p_decayed - (lr / bc1) * mm_ / (jnp.sqrt(vv) / jnp.sqrt(bc2) + eps)
        new_s[i] = {"m": mm_, "v": vv}

    for shape, idx in groups.items():
        bufs = [momentum * flat_s[i]["buf"] + (1.0 - momentum) * flat_g[i] for i in idx]
        nest = jnp.stack([flat_g[i] + momentum * (bf - flat_g[i]) for i, bf in zip(idx, bufs)])
        upd = newton_schulz_batched(nest).astype(F32)
        ratio = 0.2 * max(shape[0], shape[1]) ** 0.5
        for k, i in enumerate(idx):
            p_decayed = flat_p[i] * (1.0 - lr * weight_decay) if weight_decay > 0.0 else flat_p[i]
            new_p[i] = p_decayed - lr * ratio * upd[k]
            new_s[i] = {"buf": bufs[k]}

    new_p_tree = tdef.unflatten(new_p)
    new_s_tree = {"leaves": tdef.unflatten(new_s), "t": t}
    if ok is None:
        return new_p_tree, new_s_tree
    keep = lambda new, old: jax.tree.map(lambda a, b: jnp.where(ok, a, b), new, old)
    return keep(new_p_tree, params), keep(new_s_tree, state)


def ema(avg: Any, live: Any, decay: float, first: jnp.ndarray) -> Any:
    """XMimic EMA weight + normalizer averaging (first update copies live verbatim)."""
    return jax.tree.map(lambda a, l: jnp.where(first, l, a + (1.0 - decay) * (l - a)), avg, live)
