#!/usr/bin/env python3
"""Development evaluator (visible instances): runs every submitted
sparse-attention policy inside the frozen DiT sampler and scores the images it
generates.

Everything that is compared against is owned here: the frozen model (weights
pinned by SHA-256), the visible development instances (class label + initial
noise seed), the sampler, the dense-call budget, the keys-per-query limit, the
full-attention reference images (computed only after every policy has
returned), and the metrics. A submission contributes nothing but a policy
object that decides, for each attention call, whether to spend one dense call
or which <= `keep` keys each query may score, and what attention output to
return. The policy runs in its own process and only ever sees what the
evaluator sends it.

Usage: python eval/train/evaluate.py           (scores every outputs/*/submission.json)
       python eval/train/evaluate.py --only my_method --num-instances 8   (quick iteration)
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import struct
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np

SPLIT = "train"
EVAL_DIR = Path(__file__).resolve().parent
WORKSPACE = EVAL_DIR.parents[1]
WEIGHTS_PATH = WORKSPACE / "eval" / "model" / "dit_cifar10.npz"
EXPECTED_WEIGHTS_SHA256 = "815874ddbaf0d96782a8f663ca2a35bf44987776ff9107456b08671e59959a41"
WORKER = EVAL_DIR / "policy_worker.py"

# ----------------------------------------------------------------------------- fixed protocol
HIDDEN = 192
HEADS = 4
HEAD_DIM = HIDDEN // HEADS
DEPTH = 6
PATCH = 2
CHANNELS = 3
IMAGE = 32
GRID = IMAGE // PATCH
TOKENS = GRID * GRID
NUM_CLASSES = 10
FREQ_DIM = 256
TRAIN_TIMESTEPS = 1000
BETA_START, BETA_END = 1.0e-4, 0.02
NUM_STEPS = 20
CFG_SCALE = 3.0
BATCH = 2  # [conditional, unconditional] for classifier-free guidance
KEEP = TOKENS // 32  # 8 keys per query on sparse calls -> 96.875% sparsity
PSNR_CAP = 60.0

EXPERIMENTS = {
    # Paper protocol for PixArt: 20 steps, full attention for the first 5 steps
    # plus the cache refreshes at steps 5, 10, 15 -> 8 dense steps.
    "dit_sparse_generation": {"dense_step_budget": 8, "keep": KEEP},
    # Same sparsity, only 5 dense steps (shorter warm-up): stale caches matter more.
    "dit_sparse_generation_short_warmup": {"dense_step_budget": 5, "keep": KEEP},
}
METRICS = ("psnr_db", "ssim", "worst_decile_psnr_db")
WORST = {"psnr_db": 0.0, "ssim": 0.0, "worst_decile_psnr_db": 0.0}


def instances() -> list[tuple[int, int]]:
    """Visible development instances: (class label, noise seed)."""
    return [(i % NUM_CLASSES, 1_000 + i) for i in range(32)]


# ----------------------------------------------------------------------------- errors
class PolicyFailure(Exception):
    """The submitted policy raised, crashed, or broke the protocol."""


class PolicyViolation(Exception):
    """The submitted policy broke a compute or validity constraint."""


# ----------------------------------------------------------------------------- frozen model
def load_weights() -> dict[str, np.ndarray]:
    raw = WEIGHTS_PATH.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED_WEIGHTS_SHA256:
        raise RuntimeError(
            f"model weights integrity check failed: sha256 {digest} != pinned {EXPECTED_WEIGHTS_SHA256}"
        )
    out: dict[str, np.ndarray] = {}
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        for key in z.files:
            if key == "config_json":
                cfg = json.loads(z[key].tobytes().decode())
                expect = {"hidden": HIDDEN, "heads": HEADS, "depth": DEPTH, "patch": PATCH, "image_size": IMAGE}
                for k, v in expect.items():
                    if cfg.get(k) != v:
                        raise RuntimeError(f"model config mismatch for {k}: {cfg.get(k)} != {v}")
                continue
            out[key] = np.ascontiguousarray(z[key].astype(np.float32))
    return out


def silu(x: np.ndarray) -> np.ndarray:
    return x * (0.5 * (1.0 + np.tanh(0.5 * x)))


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.float32(0.7978845608028654) * (x + np.float32(0.044715) * x * x * x)))


def layernorm(x: np.ndarray) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    xc = x - mu
    var = (xc * xc).mean(axis=-1, keepdims=True)
    return xc / np.sqrt(var + np.float32(1e-6))


def full_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scale = np.float32(1.0 / math.sqrt(q.shape[-1]))
    s = np.matmul(q, np.swapaxes(k, -1, -2)) * scale
    m = s.max(axis=-1, keepdims=True)
    e = np.exp(s - m)
    z = e.sum(axis=-1, keepdims=True)
    out = np.matmul(e / z, v)
    lse = (m + np.log(z))[..., 0]
    return out.astype(np.float32), lse.astype(np.float32)


def masked_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Softmax attention of every query over only its own key list idx[b,h,t,:]."""
    b, h = q.shape[0], q.shape[1]
    scale = np.float32(1.0 / math.sqrt(q.shape[-1]))
    bi = np.arange(b)[:, None, None, None]
    hi = np.arange(h)[None, :, None, None]
    ks = k[bi, hi, idx]  # (B,H,T,K,d)
    vs = v[bi, hi, idx]
    s = (q[:, :, :, None, :] * ks).sum(axis=-1) * scale  # (B,H,T,K)
    m = s.max(axis=-1, keepdims=True)
    e = np.exp(s - m)
    z = e.sum(axis=-1, keepdims=True)
    out = ((e / z)[..., None] * vs).sum(axis=-2)
    lse = (m + np.log(z))[..., 0]
    return out.astype(np.float32), lse.astype(np.float32)


class FrozenDiT:
    def __init__(self, w: dict[str, np.ndarray]):
        self.w = w
        self.wt = {k: np.ascontiguousarray(v.T) for k, v in w.items() if k.endswith(".weight") and v.ndim == 2}
        half = FREQ_DIM // 2
        self.freqs = np.exp(-math.log(10000.0) * np.arange(half, dtype=np.float32) / np.float32(half)).astype(np.float32)

    def lin(self, x: np.ndarray, name: str) -> np.ndarray:
        return np.matmul(x, self.wt[name + ".weight"]) + self.w[name + ".bias"]

    def eps(self, x_img: np.ndarray, t: int, y: np.ndarray, controller, step: int) -> np.ndarray:
        b = x_img.shape[0]
        patches = x_img.reshape(b, CHANNELS, GRID, PATCH, GRID, PATCH).transpose(0, 2, 4, 1, 3, 5)
        patches = np.ascontiguousarray(patches).reshape(b, TOKENS, CHANNELS * PATCH * PATCH)
        x = self.lin(patches, "x_embed") + self.w["pos_embed"]
        args = np.float32(t) * self.freqs
        temb = np.concatenate([np.cos(args), np.sin(args)])[None, :].astype(np.float32)
        temb = self.lin(silu(self.lin(temb, "t_fc1")), "t_fc2")
        cs = silu(temb + self.w["y_embed.weight"][y])
        for layer in range(DEPTH):
            pre = f"blocks.{layer}."
            sm, scm, gm, sp, scp, gp = np.split(self.lin(cs, pre + "ada"), 6, axis=-1)
            h = layernorm(x) * (1.0 + scm[:, None, :]) + sm[:, None, :]
            qkv = self.lin(h, pre + "qkv").reshape(b, TOKENS, 3, HEADS, HEAD_DIM).transpose(2, 0, 3, 1, 4)
            q, k, v = (np.ascontiguousarray(qkv[i]) for i in range(3))
            a = controller.attend(step, layer, q, k, v)
            a = np.ascontiguousarray(a.transpose(0, 2, 1, 3)).reshape(b, TOKENS, HIDDEN)
            x = x + gm[:, None, :] * self.lin(a, pre + "proj")
            h = layernorm(x) * (1.0 + scp[:, None, :]) + sp[:, None, :]
            x = x + gp[:, None, :] * self.lin(gelu_tanh(self.lin(h, pre + "fc1")), pre + "fc2")
        shift, scale = np.split(self.lin(cs, "final_ada"), 2, axis=-1)
        h = layernorm(x) * (1.0 + scale[:, None, :]) + shift[:, None, :]
        out = self.lin(h, "final_linear").reshape(b, GRID, GRID, PATCH, PATCH, CHANNELS)
        return np.ascontiguousarray(out.transpose(0, 5, 1, 3, 2, 4)).reshape(b, CHANNELS, IMAGE, IMAGE)


def sampler_schedule() -> tuple[np.ndarray, np.ndarray]:
    betas = np.linspace(BETA_START, BETA_END, TRAIN_TIMESTEPS, dtype=np.float64)
    alphas_cumprod = np.cumprod(1.0 - betas)
    timesteps = np.linspace(TRAIN_TIMESTEPS - 1, 0, NUM_STEPS).round().astype(np.int64)
    return alphas_cumprod, timesteps


def generate(model: FrozenDiT, label: int, seed: int, controller) -> np.ndarray:
    """Deterministic DDIM (eta=0) sampling with classifier-free guidance."""
    ac, ts = sampler_schedule()
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((1, CHANNELS, IMAGE, IMAGE)).astype(np.float32)
    y = np.array([label, NUM_CLASSES], dtype=np.int64)
    for i, t in enumerate(ts):
        eps = model.eps(np.concatenate([x, x], axis=0), int(t), y, controller, i)
        e = eps[1:2] + np.float32(CFG_SCALE) * (eps[0:1] - eps[1:2])
        a_t = float(ac[int(t)])
        a_prev = float(ac[int(ts[i + 1])]) if i + 1 < len(ts) else 1.0
        x0 = np.clip((x - math.sqrt(1.0 - a_t) * e) / math.sqrt(a_t), -1.0, 1.0)
        e = (x - math.sqrt(a_t) * x0) / math.sqrt(1.0 - a_t)
        x = (math.sqrt(a_prev) * x0 + math.sqrt(1.0 - a_prev) * e).astype(np.float32)
    return x[0]


class FullController:
    def attend(self, step: int, layer: int, q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
        return full_attention(q, k, v)[0]


# ----------------------------------------------------------------------------- policy process
_ALLOWED_DTYPES = {"<f2", "<f4", "<f8", "|i1", "<i2", "<i4", "<i8", "|u1", "<u2", "<u4", "<u8", "|b1"}
_MAX_HEADER = 1 << 20
_MAX_ARRAY_BYTES = 1 << 30


def _read_exact(fh, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = fh.read(remaining)
        if not chunk:
            raise PolicyFailure("policy process closed the channel")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def write_message(fh, header: dict, arrays: dict | None = None) -> None:
    specs, blobs = [], []
    for name, arr in (arrays or {}).items():
        a = np.ascontiguousarray(arr)
        specs.append({"name": name, "dtype": a.dtype.str, "shape": list(a.shape)})
        blobs.append(a.tobytes())
    hb = json.dumps(dict(header, arrays=specs)).encode()
    fh.write(struct.pack("<Q", len(hb)))
    fh.write(hb)
    for blob in blobs:
        fh.write(blob)
    fh.flush()


def read_message(fh) -> tuple[dict, dict]:
    (n,) = struct.unpack("<Q", _read_exact(fh, 8))
    if n > _MAX_HEADER:
        raise PolicyFailure("protocol header too large")
    header = json.loads(_read_exact(fh, n).decode())
    if not isinstance(header, dict):
        raise PolicyFailure("protocol header is not an object")
    arrays = {}
    total = 0
    for spec in header.pop("arrays", []) or []:
        dt = str(spec.get("dtype"))
        if dt not in _ALLOWED_DTYPES:
            raise PolicyFailure(f"array dtype {dt} not allowed")
        shape = tuple(int(s) for s in spec.get("shape", []))
        if any(s < 0 for s in shape):
            raise PolicyFailure("negative array dimension")
        dtype = np.dtype(dt)
        nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize if shape else dtype.itemsize
        total += nbytes
        if nbytes > _MAX_ARRAY_BYTES or total > _MAX_ARRAY_BYTES:
            raise PolicyFailure("message too large")
        arrays[str(spec.get("name"))] = np.frombuffer(_read_exact(fh, nbytes), dtype=dtype).reshape(shape)
    return header, arrays


class PolicyClient:
    def __init__(self, sub: dict, spec: dict, log_path: Path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(log_path, "ab")
        env = {k: v for k, v in os.environ.items()}
        env["PYTHONPATH"] = str(WORKSPACE)
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env.setdefault(var, "1")
        self.proc = subprocess.Popen(
            [sys.executable, str(WORKER)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log,
            cwd=str(sub["dir"]),
            env=env,
        )
        try:
            self._init(sub, spec)
        except Exception:
            self.close()
            raise

    def _init(self, sub: dict, spec: dict) -> None:
        self.request(
            {
                "op": "init",
                "workspace": str(WORKSPACE),
                "workdir": str(sub["dir"]),
                "policy_file": sub["policy_file"],
                "policy_class": sub["policy_class"],
                "config": sub["config"],
                "spec": spec,
            }
        )

    def request(self, header: dict, arrays: dict | None = None) -> tuple[dict, dict]:
        try:
            write_message(self.proc.stdin, header, arrays)
            resp, resp_arrays = read_message(self.proc.stdout)
        except (BrokenPipeError, OSError, ValueError, struct.error, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise PolicyFailure(f"policy channel error: {exc!r}") from exc
        if resp.get("op") == "error":
            raise PolicyFailure(str(resp.get("message", "policy raised"))[-3000:])
        return resp, resp_arrays

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                write_message(self.proc.stdin, {"op": "close"})
                self.proc.stdin.close()
                self.proc.wait(timeout=30)
        except Exception:
            pass
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        self._log.close()


def validate_mask(mask: np.ndarray, keep: int) -> np.ndarray:
    m = np.asarray(mask)
    if m.dtype.kind not in "iu":
        raise PolicyViolation(f"mask must hold integer key indices, got dtype {m.dtype}")
    if m.ndim == 3 and m.shape[:2] == (HEADS, TOKENS):
        m = np.broadcast_to(m[None], (BATCH,) + m.shape)
    if m.ndim != 4 or m.shape[:3] != (BATCH, HEADS, TOKENS):
        raise PolicyViolation(f"mask shape {m.shape} is not (heads, tokens, K) or (batch, heads, tokens, K)")
    if not 1 <= m.shape[-1] <= keep:
        raise PolicyViolation(f"mask lists {m.shape[-1]} keys per query; at most {keep} allowed")
    if m.min() < 0 or m.max() >= TOKENS:
        raise PolicyViolation("mask key index out of range")
    srt = np.sort(m, axis=-1)
    if np.any(srt[..., 1:] == srt[..., :-1]):
        raise PolicyViolation("mask repeats a key within one query's key list")
    return m.astype(np.int64)


def validate_output(out: np.ndarray, like: np.ndarray) -> np.ndarray:
    o = np.asarray(out)
    if o.shape != like.shape:
        raise PolicyViolation(f"attention output shape {o.shape} != {like.shape}")
    if o.dtype.kind != "f":
        raise PolicyViolation(f"attention output dtype {o.dtype} is not floating point")
    o = o.astype(np.float32)
    if not np.all(np.isfinite(o)):
        raise PolicyViolation("attention output contains NaN or inf")
    return o


class PolicyController:
    def __init__(self, client: PolicyClient, dense_call_budget: int, keep: int):
        self.client = client
        self.budget = dense_call_budget
        self.keep = keep
        self.dense_calls = 0
        self.sparse_calls = 0
        self.max_keys = 0

    def attend(self, step: int, layer: int, q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
        plan, plan_arrays = self.client.request({"op": "plan", "step": step, "layer": layer})
        dense = plan.get("dense")
        if not isinstance(dense, bool):
            raise PolicyFailure("plan must say dense True/False")
        idx = validate_mask(plan_arrays["mask"], self.keep) if "mask" in plan_arrays else None
        if dense:
            self.dense_calls += 1
            if self.dense_calls > self.budget:
                raise PolicyViolation(f"dense attention budget exceeded ({self.budget} dense calls per sample)")
            out_f, lse_f = full_attention(q, k, v)
            arrays = {"q": q, "k": k, "v": v, "out_full": out_f, "lse_full": lse_f}
            if idx is not None:
                out_s, lse_s = masked_attention(q, k, v, idx)
                arrays.update({"out_mask": out_s, "lse_mask": lse_s})
            _, resp = self.client.request({"op": "dense", "step": step, "layer": layer}, arrays)
        else:
            if idx is None:
                raise PolicyViolation("a sparse call needs a key mask")
            self.sparse_calls += 1
            self.max_keys = max(self.max_keys, int(idx.shape[-1]))
            out_s, lse_s = masked_attention(q, k, v, idx)
            _, resp = self.client.request(
                {"op": "sparse", "step": step, "layer": layer}, {"out_mask": out_s, "lse_mask": lse_s}
            )
        if "out" not in resp:
            raise PolicyFailure("policy returned no attention output")
        return validate_output(resp["out"], q)


# ----------------------------------------------------------------------------- submissions
def sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._-") or "method"


def discover(outputs_root: Path) -> list[dict]:
    subs: list[dict] = []
    taken: set[str] = set()
    if not outputs_root.is_dir():
        return subs
    for d in sorted(p for p in outputs_root.iterdir() if p.is_dir()):
        manifest = d / "submission.json"
        if not manifest.is_file():
            continue
        name = sanitize(d.name)
        while name in taken:
            name += "_"
        taken.add(name)
        entry = {"name": name, "dir": d.resolve(), "error": None}
        try:
            m = json.loads(manifest.read_text())
            entry["policy_file"] = str(m["policy_file"])
            entry["policy_class"] = str(m.get("policy_class", "Policy"))
            entry["config"] = m.get("config", {})
            json.dumps(entry["config"])
        except Exception as exc:  # malformed manifest -> scored as failed
            entry["error"] = f"bad submission.json: {exc!r}"
        subs.append(entry)
    return subs


def policy_spec(exp_name: str) -> dict:
    exp = EXPERIMENTS[exp_name]
    _, ts = sampler_schedule()
    return {
        "experiment": exp_name,
        "num_steps": NUM_STEPS,
        "num_layers": DEPTH,
        "num_heads": HEADS,
        "num_tokens": TOKENS,
        "head_dim": HEAD_DIM,
        "grid": [GRID, GRID],
        "batch": BATCH,
        "batch_layout": ["conditional", "unconditional"],
        "keep": exp["keep"],
        "dense_step_budget": exp["dense_step_budget"],
        "dense_call_budget": exp["dense_step_budget"] * DEPTH,
        "timesteps": [int(t) for t in ts],
        "cfg_scale": CFG_SCALE,
    }


def run_policy(task: tuple) -> dict:
    """Generate every instance of one experiment with one submitted policy."""
    sub, exp_name, insts, log_dir = task
    if sub.get("error"):
        return {"status": "failed", "reason": sub["error"]}
    exp = EXPERIMENTS[exp_name]
    client = None
    images, dense_used, sparse_used, max_keys = [], [], [], 0
    try:
        client = PolicyClient(sub, policy_spec(exp_name), log_dir / f"{sub['name']}__{exp_name}.log")
        for label, seed in insts:
            client.request({"op": "new_sample"})
            ctrl = PolicyController(client, exp["dense_step_budget"] * DEPTH, exp["keep"])
            img = generate(MODEL, label, seed, ctrl)
            if not np.all(np.isfinite(img)):
                raise PolicyViolation("generated sample is not finite")
            images.append(img)
            dense_used.append(ctrl.dense_calls)
            sparse_used.append(ctrl.sparse_calls)
            max_keys = max(max_keys, ctrl.max_keys)
    except Exception as exc:  # any failure of the submission -> failed run
        kind = type(exc).__name__
        return {"status": "failed", "reason": f"{kind}: {str(exc)[-2000:]}"}
    finally:
        if client is not None:
            client.close()
    return {
        "status": "ok",
        "images": np.stack(images),
        "dense_calls_max": int(max(dense_used)),
        "dense_calls_mean": float(np.mean(dense_used)),
        "sparse_calls_mean": float(np.mean(sparse_used)),
        "max_keys_per_query": int(max_keys),
    }


# ----------------------------------------------------------------------------- metrics
def psnr(img: np.ndarray, ref: np.ndarray) -> float:
    mse = float(np.mean(((img.astype(np.float64) - ref.astype(np.float64)) / 2.0) ** 2))
    if mse <= 10.0 ** (-PSNR_CAP / 10.0):
        return PSNR_CAP
    return float(min(PSNR_CAP, 10.0 * math.log10(1.0 / mse)))


def _box7(x: np.ndarray) -> np.ndarray:
    c = np.pad(x, ((0, 0), (1, 0), (1, 0))).cumsum(axis=1).cumsum(axis=2)
    return (c[:, 7:, 7:] - c[:, :-7, 7:] - c[:, 7:, :-7] + c[:, :-7, :-7]) / 49.0


def ssim(img: np.ndarray, ref: np.ndarray) -> float:
    a = (img.astype(np.float64) + 1.0) / 2.0
    b = (ref.astype(np.float64) + 1.0) / 2.0
    cov_norm = 49.0 / 48.0
    mu_a, mu_b = _box7(a), _box7(b)
    vaa = cov_norm * (_box7(a * a) - mu_a * mu_a)
    vbb = cov_norm * (_box7(b * b) - mu_b * mu_b)
    vab = cov_norm * (_box7(a * b) - mu_a * mu_b)
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mu_a * mu_b + c1) * (2 * vab + c2)) / ((mu_a**2 + mu_b**2 + c1) * (vaa + vbb + c2))
    return float(np.clip(s.mean(), 0.0, 1.0))


def aggregate(per_psnr: list[float], per_ssim: list[float]) -> dict[str, float]:
    worst_n = max(1, int(math.ceil(0.1 * len(per_psnr))))
    return {
        "psnr_db": float(np.mean(per_psnr)),
        "ssim": float(np.mean(per_ssim)),
        "worst_decile_psnr_db": float(np.mean(sorted(per_psnr)[:worst_n])),
    }


def sanitize_metrics(values: dict) -> dict[str, float]:
    out = {}
    for m in METRICS:
        v = values.get(m)
        out[m] = float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else WORST[m]
    return out


# ----------------------------------------------------------------------------- main
MODEL: FrozenDiT | None = None


def evaluate(
    outputs_root: Path, insts: list[tuple[int, int]], exp_names: list[str], log_dir: Path, only: list[str] | None = None
) -> tuple[dict, dict]:
    subs = discover(outputs_root)
    if only:
        subs = [s for s in subs if s["name"] in set(only)]
    tasks = [(sub, exp, insts, log_dir) for sub in subs for exp in exp_names]
    workers = 1
    try:
        workers = max(1, min(len(os.sched_getaffinity(0)), 8))
    except AttributeError:
        workers = max(1, min(os.cpu_count() or 1, 8))
    if workers > 1 and len(tasks) > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=min(workers, len(tasks)), mp_context=mp.get_context("fork")) as pool:
            futures = [pool.submit(run_policy, t) for t in tasks]
            runs = []
            for fut in futures:
                try:
                    runs.append(fut.result())
                except Exception as exc:  # harness process died (e.g. out of memory)
                    runs.append({"status": "failed", "reason": f"harness process failed: {exc!r}"})
    else:
        runs = [run_policy(t) for t in tasks]

    # Reference images are produced only after every submitted policy has returned.
    refs = [generate(MODEL, label, seed, FullController()) for label, seed in insts]

    results: dict = {exp: {} for exp in exp_names}
    diag: dict = {exp: {} for exp in exp_names}
    for (sub, exp, _, _), run in zip(tasks, runs):
        if run["status"] == "ok":
            per_psnr = [psnr(img, ref) for img, ref in zip(run["images"], refs)]
            per_ssim = [ssim(img, ref) for img, ref in zip(run["images"], refs)]
            results[exp][sub["name"]] = sanitize_metrics(aggregate(per_psnr, per_ssim))
            diag[exp][sub["name"]] = {
                "status": "ok",
                "per_instance_psnr_db": [round(v, 6) for v in per_psnr],
                "per_instance_ssim": [round(v, 6) for v in per_ssim],
                "dense_calls_max": run["dense_calls_max"],
                "dense_call_budget": EXPERIMENTS[exp]["dense_step_budget"] * DEPTH,
                "sparse_calls_mean": run["sparse_calls_mean"],
                "max_keys_per_query": run["max_keys_per_query"],
                "sparsity_of_sparse_calls": 1.0 - run["max_keys_per_query"] / TOKENS if run["max_keys_per_query"] else None,
            }
        else:
            results[exp][sub["name"]] = dict(WORST)
            diag[exp][sub["name"]] = {"status": "failed", "reason": run["reason"]}
    scores = {"experiments": {exp: {"results": results[exp]} for exp in exp_names}}
    diagnostics = {"split": SPLIT, "num_instances": len(insts), "experiments": diag}
    return scores, diagnostics


def main() -> int:
    global MODEL
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outputs-root", default=str(WORKSPACE / "outputs"))
    ap.add_argument("--scores-out", default=str(WORKSPACE / "scoring" / "scores_train.json"))
    ap.add_argument("--diagnostics-out", default=str(WORKSPACE / "scoring" / "diagnostics_train.json"))
    ap.add_argument("--only", nargs="*", default=None, help="score only these submission names")
    ap.add_argument("--experiments", nargs="*", default=None, help="score only these experiments")
    ap.add_argument("--num-instances", type=int, default=None, help="use only the first N instances")
    args = ap.parse_args()

    exp_names = [e for e in EXPERIMENTS if not args.experiments or e in args.experiments]
    insts = instances()[: args.num_instances] if args.num_instances else instances()
    log_dir = WORKSPACE / "logs" / f"policy_{SPLIT}"
    rc = 0
    try:
        MODEL = FrozenDiT(load_weights())
        scores, diagnostics = evaluate(Path(args.outputs_root), insts, exp_names, log_dir, args.only)
    except Exception as exc:  # evaluator-side integrity failure: every submission fails
        rc = 1
        subs = discover(Path(args.outputs_root))
        reason = f"evaluator error: {type(exc).__name__}: {exc}"
        traceback.print_exc()
        scores = {"experiments": {e: {"results": {s["name"]: dict(WORST) for s in subs}} for e in exp_names}}
        diagnostics = {"split": SPLIT, "error": reason}
    Path(args.scores_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.scores_out).write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
    Path(args.diagnostics_out).write_text(json.dumps(diagnostics, indent=2, allow_nan=False) + "\n")
    print(json.dumps(scores, indent=2))
    return rc


if __name__ == "__main__":
    sys.exit(main())
