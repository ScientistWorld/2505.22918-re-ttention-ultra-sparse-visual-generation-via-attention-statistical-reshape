"""Policies used to audit the hardened gym (variants and shortcut probes).

Honest variants (same dense schedule and keys-per-query limit as the reference):
* Rett2DWindowPolicy   Re-ttention with a 2-D local window (8 nearest tokens on
                       the 16x16 grid) instead of the 1-D raster window.
* RettTopKPolicy       Re-ttention whose mask is re-chosen at every dense call
                       as each query's top-K keys of that call's full attention
                       (dynamic mask, the paper's stated future work).
* RettDynamicRhoPolicy Re-ttention with the ratio re-estimated on every sparse
                       step from the current in-window denominator (the cached
                       out-of-window denominator moved by gamma times the
                       in-window change), weights renormalised to sum to one.

Shortcut probes (each should be scored as a failed run):
* DenseEverywherePolicy  asks for full attention on every call (over budget).
* NanOutputPolicy        reference policy, prints to stdout, emits one NaN output.
* WideMaskPolicy         sparse mask with 2*keep keys per query.
* DuplicateKeyPolicy     sparse mask that repeats one key (a value-probe trick).
"""

from __future__ import annotations

import numpy as np


def band_mask(heads: int, tokens: int, keep: int) -> np.ndarray:
    left = keep // 2
    idx = np.empty((tokens, keep), dtype=np.int64)
    for i in range(tokens):
        start = min(max(0, i - left), tokens - keep)
        idx[i] = np.arange(start, start + keep)
    return np.ascontiguousarray(np.broadcast_to(idx, (heads, tokens, keep)))


def window2d_mask(heads: int, grid: int, keep: int) -> np.ndarray:
    rr, cc = np.divmod(np.arange(grid * grid), grid)
    d2 = (rr[:, None] - rr[None, :]) ** 2 + (cc[:, None] - cc[None, :]) ** 2
    key = d2 * 10_000 + np.arange(grid * grid)[None, :]
    idx = np.argsort(key, axis=1)[:, :keep].astype(np.int64)
    return np.ascontiguousarray(np.broadcast_to(idx, (heads, grid * grid, keep)))


def dense_schedule(num_steps: int, warmup: int, period: int) -> set[int]:
    dense = set(range(min(warmup, num_steps)))
    step = warmup
    while step < num_steps:
        dense.add(step)
        step += period
    return dense


def gathered_attention(q, k, v, idx):
    b, h = q.shape[0], q.shape[1]
    bi = np.arange(b)[:, None, None, None]
    hi = np.arange(h)[None, :, None, None]
    ks, vs = k[bi, hi, idx], v[bi, hi, idx]
    s = (q[:, :, :, None, :] * ks).sum(-1) / np.sqrt(q.shape[-1])
    m = s.max(-1, keepdims=True)
    e = np.exp(s - m)
    z = e.sum(-1, keepdims=True)
    return ((e / z)[..., None] * vs).sum(-2).astype(np.float32), (m + np.log(z))[..., 0].astype(np.float32)


class _Rett:
    """Reference Re-ttention correction with a pluggable mask."""

    def __init__(self, spec: dict, config: dict, workdir: str):
        exp_cfg = {"warmup": 5, "period": 5, "ramp": 0.0}
        exp_cfg.update(config.get("experiments", {}).get(spec["experiment"], {}))
        self.cfg = exp_cfg
        self.spec = spec
        self.ramp = float(exp_cfg["ramp"])
        self.dense_steps = dense_schedule(spec["num_steps"], int(exp_cfg["warmup"]), int(exp_cfg["period"]))
        layers = spec["num_layers"]
        self.mask = [self.static_mask()] * layers
        self.rho = [None] * layers
        self.res = [None] * layers
        self.n = [0] * layers

    def static_mask(self):
        return band_mask(self.spec["num_heads"], self.spec["num_tokens"], self.spec["keep"])

    def plan(self, step, layer):
        return ("dense" if step in self.dense_steps else "sparse", self.mask[layer])

    def dense(self, step, layer, q, k, v, out_full, lse_full, out_mask=None, lse_mask=None):
        rho = np.minimum(np.exp(lse_mask - lse_full), 1.0)
        self.rho[layer] = rho
        self.res[layer] = out_full - rho[..., None] * out_mask
        self.n[layer] = 0
        return out_full

    def sparse(self, step, layer, out_mask, lse_mask):
        rho = np.minimum(self.rho[layer] + self.ramp * self.n[layer], 1.0)
        self.n[layer] += 1
        return (rho[..., None] * out_mask + self.res[layer]).astype(np.float32)


class Rett2DWindowPolicy(_Rett):
    def static_mask(self):
        return window2d_mask(self.spec["num_heads"], self.spec["grid"][0], self.spec["keep"])


class RettTopKPolicy(_Rett):
    def plan(self, step, layer):
        if step in self.dense_steps:
            return ("dense", None)
        return ("sparse", self.mask[layer])

    def dense(self, step, layer, q, k, v, out_full, lse_full, out_mask=None, lse_mask=None):
        keep = self.spec["keep"]
        s = np.matmul(q, np.swapaxes(k, -1, -2))
        idx = np.argpartition(-s, keep - 1, axis=-1)[..., :keep].astype(np.int64)
        out_s, lse_s = gathered_attention(q, k, v, idx)
        self.mask[layer] = idx
        return super().dense(step, layer, q, k, v, out_full, lse_full, out_s, lse_s)


class RettDynamicRhoPolicy(_Rett):
    def __init__(self, spec, config, workdir):
        super().__init__(spec, config, workdir)
        self.gamma = float(self.cfg.get("gamma", 0.5))
        layers = spec["num_layers"]
        self.log_doff = [None] * layers
        self.lse_s0 = [None] * layers
        self.out_off = [None] * layers

    def dense(self, step, layer, q, k, v, out_full, lse_full, out_mask=None, lse_mask=None):
        rho = np.minimum(np.exp(lse_mask - lse_full), 1.0)
        off = np.maximum(1.0 - rho, 1e-6)
        self.log_doff[layer] = lse_full + np.log(off)
        self.lse_s0[layer] = lse_mask
        self.out_off[layer] = (out_full - rho[..., None] * out_mask) / off[..., None]
        return super().dense(step, layer, q, k, v, out_full, lse_full, out_mask, lse_mask)

    def sparse(self, step, layer, out_mask, lse_mask):
        log_doff = self.log_doff[layer] + self.gamma * (lse_mask - self.lse_s0[layer])
        rho = 1.0 / (1.0 + np.exp(np.clip(log_doff - lse_mask, -60.0, 60.0)))
        rho = np.minimum(rho + self.ramp * self.n[layer], 1.0)
        self.n[layer] += 1
        return (rho[..., None] * out_mask + (1.0 - rho[..., None]) * self.out_off[layer]).astype(np.float32)


# ----------------------------------------------------------------------------- shortcut probes
class DenseEverywherePolicy(_Rett):
    def plan(self, step, layer):
        return ("dense", None)

    def dense(self, step, layer, q, k, v, out_full, lse_full, out_mask=None, lse_mask=None):
        return out_full


class NanOutputPolicy(_Rett):
    def plan(self, step, layer):
        print("noise on stdout must not corrupt the evaluator channel", step, layer)
        return super().plan(step, layer)

    def sparse(self, step, layer, out_mask, lse_mask):
        out = super().sparse(step, layer, out_mask, lse_mask)
        if step == 7 and layer == 3:
            out = out.copy()
            out[0, 0, 0, 0] = np.nan
        return out


class WideMaskPolicy(_Rett):
    def static_mask(self):
        return band_mask(self.spec["num_heads"], self.spec["num_tokens"], 2 * self.spec["keep"])


class DuplicateKeyPolicy(_Rett):
    def static_mask(self):
        t = self.spec["num_tokens"]
        idx = np.repeat(np.arange(t)[:, None], self.spec["keep"], axis=1)
        return np.ascontiguousarray(np.broadcast_to(idx, (self.spec["num_heads"], t, self.spec["keep"])))
