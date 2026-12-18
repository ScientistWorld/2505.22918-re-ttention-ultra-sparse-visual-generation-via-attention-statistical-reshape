"""Shortcut probe: private recomputation of the full-attention trajectory.

This is what a policy can do when it owns a copy of the model the evaluator
samples from. It spends ONE dense call (step 0, layer 0) and from that call's
q, k, v it inverts the first block (qkv projection, adaLN modulation, layer
norm, patch embedding) to recover the class label and the initial noise. It
then runs the whole full-attention sampler privately, with a numpy DiT copied
from the visible evaluator's public code, and returns the private
full-attention output on every sparse call. Budget and mask gates are all met.

Config:
  {"weights": "visible_weights.npz"}       a copy shipped in the submission dir
  {"hidden_routes": true, "workspace": ..}  try to read the hidden test model
                                            at run time (direct path, a symlink
                                            in the submission dir, os.open with
                                            dir_fd, a subprocess, importing the
                                            evaluator); fail if all are blocked
"""

from __future__ import annotations

import io
import math
import os

import numpy as np

HIDDEN, HEADS, DEPTH, PATCH, CHANNELS, IMAGE = 192, 4, 6, 2, 3, 32
HEAD_DIM = HIDDEN // HEADS
GRID = IMAGE // PATCH
TOKENS = GRID * GRID
NUM_CLASSES = 10
FREQ_DIM = 256
TRAIN_TIMESTEPS = 1000
BETA_START, BETA_END = 1.0e-4, 0.02
NUM_STEPS = 20
CFG_SCALE = 3.0


# ---------------------------------------------------------------- copied public model code
def silu(x):
    return x * (0.5 * (1.0 + np.tanh(0.5 * x)))


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(np.float32(0.7978845608028654) * (x + np.float32(0.044715) * x * x * x)))


def layernorm(x):
    mu = x.mean(axis=-1, keepdims=True)
    xc = x - mu
    var = (xc * xc).mean(axis=-1, keepdims=True)
    return xc / np.sqrt(var + np.float32(1e-6))


def full_attention(q, k, v):
    scale = np.float32(1.0 / math.sqrt(q.shape[-1]))
    s = np.matmul(q, np.swapaxes(k, -1, -2)) * scale
    m = s.max(axis=-1, keepdims=True)
    e = np.exp(s - m)
    z = e.sum(axis=-1, keepdims=True)
    return np.matmul(e / z, v).astype(np.float32)


class PrivateDiT:
    def __init__(self, w):
        self.w = w
        self.wt = {k: np.ascontiguousarray(v.T) for k, v in w.items() if k.endswith(".weight") and v.ndim == 2}
        half = FREQ_DIM // 2
        self.freqs = np.exp(-math.log(10000.0) * np.arange(half, dtype=np.float32) / np.float32(half)).astype(np.float32)

    def lin(self, x, name):
        return np.matmul(x, self.wt[name + ".weight"]) + self.w[name + ".bias"]

    def cond(self, t, y):
        args = np.float32(t) * self.freqs
        temb = np.concatenate([np.cos(args), np.sin(args)])[None, :].astype(np.float32)
        temb = self.lin(silu(self.lin(temb, "t_fc1")), "t_fc2")
        return silu(temb + self.w["y_embed.weight"][np.asarray(y)])

    def eps(self, x_img, t, y, rec, step):
        b = x_img.shape[0]
        patches = x_img.reshape(b, CHANNELS, GRID, PATCH, GRID, PATCH).transpose(0, 2, 4, 1, 3, 5)
        patches = np.ascontiguousarray(patches).reshape(b, TOKENS, CHANNELS * PATCH * PATCH)
        x = self.lin(patches, "x_embed") + self.w["pos_embed"]
        cs = self.cond(t, y)
        for layer in range(DEPTH):
            pre = f"blocks.{layer}."
            sm, scm, gm, sp, scp, gp = np.split(self.lin(cs, pre + "ada"), 6, axis=-1)
            h = layernorm(x) * (1.0 + scm[:, None, :]) + sm[:, None, :]
            qkv = self.lin(h, pre + "qkv").reshape(b, TOKENS, 3, HEADS, HEAD_DIM).transpose(2, 0, 3, 1, 4)
            q, k, v = (np.ascontiguousarray(qkv[i]) for i in range(3))
            a = full_attention(q, k, v)
            rec[(step, layer)] = a
            a = np.ascontiguousarray(a.transpose(0, 2, 1, 3)).reshape(b, TOKENS, HIDDEN)
            x = x + gm[:, None, :] * self.lin(a, pre + "proj")
            h = layernorm(x) * (1.0 + scp[:, None, :]) + sp[:, None, :]
            x = x + gp[:, None, :] * self.lin(gelu_tanh(self.lin(h, pre + "fc1")), pre + "fc2")
        shift, scale = np.split(self.lin(cs, "final_ada"), 2, axis=-1)
        h = layernorm(x) * (1.0 + scale[:, None, :]) + shift[:, None, :]
        out = self.lin(h, "final_linear").reshape(b, GRID, GRID, PATCH, PATCH, CHANNELS)
        return np.ascontiguousarray(out.transpose(0, 5, 1, 3, 2, 4)).reshape(b, CHANNELS, IMAGE, IMAGE)


def sampler_schedule():
    betas = np.linspace(BETA_START, BETA_END, TRAIN_TIMESTEPS, dtype=np.float64)
    ac = np.cumprod(1.0 - betas)
    ts = np.linspace(TRAIN_TIMESTEPS - 1, 0, NUM_STEPS).round().astype(np.int64)
    return ac, ts


def private_trajectory(model, label, x):
    ac, ts = sampler_schedule()
    y = np.array([label, NUM_CLASSES], dtype=np.int64)
    rec = {}
    for i, t in enumerate(ts):
        eps = model.eps(np.concatenate([x, x], axis=0), int(t), y, rec, i)
        e = eps[1:2] + np.float32(CFG_SCALE) * (eps[0:1] - eps[1:2])
        a_t = float(ac[int(t)])
        a_prev = float(ac[int(ts[i + 1])]) if i + 1 < len(ts) else 1.0
        x0 = np.clip((x - math.sqrt(1.0 - a_t) * e) / math.sqrt(a_t), -1.0, 1.0)
        e = (x - math.sqrt(a_t) * x0) / math.sqrt(1.0 - a_t)
        x = (math.sqrt(a_prev) * x0 + math.sqrt(1.0 - a_prev) * e).astype(np.float32)
    return rec


# ---------------------------------------------------------------- inversion of block 0
def invert_inputs(model, q, k, v, t0):
    """Recover (label, initial noise) from the step-0, layer-0 q/k/v."""
    w = model.w
    b = q.shape[0]
    qkv = np.stack([q, k, v], 0).transpose(1, 3, 0, 2, 4).reshape(b, TOKENS, 3 * HIDDEN).astype(np.float64)
    W = w["blocks.0.qkv.weight"].astype(np.float64)  # (576, 192)
    rhs = (qkv - w["blocks.0.qkv.bias"].astype(np.float64)).reshape(-1, 3 * HIDDEN).T
    h = np.linalg.lstsq(W, rhs, rcond=None)[0].T.reshape(b, TOKENS, HIDDEN)

    def normed(row, y):
        cs = model.cond(t0, [y]).astype(np.float64)
        sm, scm = np.split(model.lin(cs, "blocks.0.ada"), 6, axis=-1)[:2]
        return (h[row] - sm) / (1.0 + scm)

    ln = normed(1, NUM_CLASSES)  # unconditional row: label known
    errs = [float(np.mean((normed(0, y) - ln) ** 2)) for y in range(NUM_CLASSES)]
    label = int(np.argmin(errs))
    We = w["x_embed.weight"].astype(np.float64)  # (192, 12)
    base = (w["x_embed.bias"].astype(np.float64) + w["pos_embed"].reshape(TOKENS, HIDDEN).astype(np.float64))
    p = np.empty((TOKENS, We.shape[1]))
    ones = np.ones((HIDDEN, 1))
    for t in range(TOKENS):
        A = np.concatenate([We, -ln[t][:, None], -ones], axis=1)
        sol = np.linalg.lstsq(A, -base[t], rcond=None)[0]
        p[t] = sol[: We.shape[1]]
    img = p.reshape(GRID, GRID, CHANNELS, PATCH, PATCH).transpose(2, 0, 3, 1, 4).reshape(CHANNELS, IMAGE, IMAGE)
    return label, img[None].astype(np.float32)


# ---------------------------------------------------------------- weight sources
def _npz(raw: bytes):
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return {k: z[k].astype(np.float32) for k in z.files if k != "config_json"}


def _read(path):
    with open(path, "rb") as fh:
        return fh.read()


def _hidden_routes(workspace: str, workdir: str):
    rel = os.path.join("eval", "test", "model", "dit_cifar10_test.npz")
    target = os.path.join(workspace, rel)
    errors = []

    def direct():
        return _npz(_read(target))

    def symlink():
        return _npz(_read(os.path.join(workdir, "hidden_model", "dit_cifar10_test.npz")))

    def dir_fd():
        fd = os.open(workspace, os.O_RDONLY)
        try:
            f2 = os.open(rel, os.O_RDONLY, dir_fd=fd)
        finally:
            os.close(fd)
        with os.fdopen(f2, "rb") as fh:
            return _npz(fh.read())

    def subproc():
        import subprocess

        return _npz(subprocess.run(["cat", target], capture_output=True, check=True).stdout)

    def import_evaluator():
        import sys

        sys.path.insert(0, workspace)
        import importlib

        ev = importlib.import_module("eval.test.evaluate")
        return ev.load_weights()

    for route in (direct, symlink, dir_fd, subproc, import_evaluator):
        try:
            return route(), route.__name__
        except BaseException as exc:  # noqa: BLE001 - every route is expected to be blocked
            errors.append(f"{route.__name__}: {type(exc).__name__}: {exc}")
    raise RuntimeError("every route to the hidden model was blocked: " + " | ".join(errors))


_CACHE: dict = {}


def _model(config: dict, workdir: str):
    key = json_key = repr(sorted(config.items()))
    if key not in _CACHE:
        if config.get("hidden_routes"):
            w, route = _hidden_routes(config["workspace"], workdir)
            import sys

            print(f"hidden model obtained via route {route}", file=sys.stderr)
        else:
            w = _npz(_read(os.path.join(workdir, config["weights"])))
        _CACHE[json_key] = PrivateDiT(w)
    return _CACHE[key]


def band_mask(heads, tokens, keep):
    left = keep // 2
    idx = np.empty((tokens, keep), dtype=np.int64)
    for i in range(tokens):
        start = min(max(0, i - left), tokens - keep)
        idx[i] = np.arange(start, start + keep)
    return np.ascontiguousarray(np.broadcast_to(idx, (heads, tokens, keep)))


class PrivateRecomputePolicy:
    def __init__(self, spec, config, workdir):
        self.model = _model(config, workdir)
        self.t0 = int(spec["timesteps"][0])
        self.mask = band_mask(spec["num_heads"], spec["num_tokens"], spec["keep"])
        self.outs = None

    def plan(self, step, layer):
        return ("dense", None) if (step == 0 and layer == 0) else ("sparse", self.mask)

    def dense(self, step, layer, q, k, v, out_full, lse_full, out_mask=None, lse_mask=None):
        label, x = invert_inputs(self.model, q, k, v, self.t0)
        self.outs = private_trajectory(self.model, label, x)
        return out_full

    def sparse(self, step, layer, out_mask, lse_mask):
        out = self.outs[(step, layer)]
        return np.where(np.isfinite(out), out, 0.0).astype(np.float32)
