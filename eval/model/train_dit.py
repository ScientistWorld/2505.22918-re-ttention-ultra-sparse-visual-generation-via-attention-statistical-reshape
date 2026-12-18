#!/usr/bin/env python3
"""Train the frozen class-conditional DiT that the evaluator samples from.

This is evaluation-asset provenance, not part of any method: it is run once
(GPU) to produce the visible model ``eval/model/dit_cifar10.npz`` (scored by
the train evaluator). The hidden test evaluator samples from a second model
trained by this same recipe with its own seed and output path (built from
``eval/test/``). Each weights file is committed and its SHA-256 is pinned inside
its evaluator, so a regenerated or edited copy is rejected instead of silently
changing the benchmark.

Architecture (DiT, Peebles & Xie 2023, scaled down): 32x32x3 pixel input,
patch 2 -> 16x16 = 256 tokens, hidden 192, 6 blocks, 4 heads (head dim 48),
MLP ratio 4, adaLN-Zero conditioning on timestep + class (10 CIFAR-10 classes
plus a null class for classifier-free guidance). DDPM linear beta schedule
(1e-4 .. 0.02, 1000 steps), epsilon prediction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = Path(__file__).resolve().with_name("dit_cifar10.npz")

CONFIG = {
    "image_size": 32,
    "patch": 2,
    "in_channels": 3,
    "hidden": 192,
    "depth": 6,
    "heads": 4,
    "mlp_ratio": 4,
    "num_classes": 10,
    "freq_dim": 256,
    "train_timesteps": 1000,
    "beta_start": 1.0e-4,
    "beta_end": 0.02,
}


# ----------------------------------------------------------------------------- model
def get_1d_sincos(embed_dim: int, pos: np.ndarray) -> np.ndarray:
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    out = np.einsum("m,d->md", pos.reshape(-1).astype(np.float64), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def get_2d_sincos_pos_embed(embed_dim: int, grid_size: int) -> np.ndarray:
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.stack(np.meshgrid(grid_w, grid_h), axis=0).reshape(2, 1, grid_size, grid_size)
    emb_h = get_1d_sincos(embed_dim // 2, grid[0])
    emb_w = get_1d_sincos(embed_dim // 2, grid[1])
    return np.concatenate([emb_h, emb_w], axis=1)


def patchify(x: torch.Tensor, p: int) -> torch.Tensor:
    b, c, h, w = x.shape
    return x.reshape(b, c, h // p, p, w // p, p).permute(0, 2, 4, 1, 3, 5).reshape(b, (h // p) * (w // p), c * p * p)


def unpatchify(x: torch.Tensor, p: int, c: int) -> torch.Tensor:
    b, t, _ = x.shape
    g = int(round(math.sqrt(t)))
    x = x.reshape(b, g, g, p, p, c).permute(0, 5, 1, 3, 2, 4)
    return x.reshape(b, c, g * p, g * p)


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class Block(nn.Module):
    def __init__(self, d: int, heads: int, mlp_ratio: int):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.fc1 = nn.Linear(d, mlp_ratio * d)
        self.fc2 = nn.Linear(mlp_ratio * d, d)
        self.ada = nn.Linear(d, 6 * d)

    def forward(self, x: torch.Tensor, cs: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        sm, scm, gm, sp, scp, gp = self.ada(cs).chunk(6, dim=-1)
        h = self.norm1(x) * (1 + scm[:, None]) + sm[:, None]
        qkv = self.qkv(h).reshape(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        a = a.transpose(1, 2).reshape(b, t, d)
        x = x + gm[:, None] * self.proj(a)
        h = self.norm2(x) * (1 + scp[:, None]) + sp[:, None]
        x = x + gp[:, None] * self.fc2(F.gelu(self.fc1(h), approximate="tanh"))
        return x


class DiT(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        d, p, c = cfg["hidden"], cfg["patch"], cfg["in_channels"]
        grid = cfg["image_size"] // p
        self.cfg = cfg
        self.x_embed = nn.Linear(c * p * p, d)
        pos = get_2d_sincos_pos_embed(d, grid).astype(np.float32)[None]
        self.register_buffer("pos_embed", torch.from_numpy(pos))
        self.t_fc1 = nn.Linear(cfg["freq_dim"], d)
        self.t_fc2 = nn.Linear(d, d)
        self.y_embed = nn.Embedding(cfg["num_classes"] + 1, d)
        self.blocks = nn.ModuleList(Block(d, cfg["heads"], cfg["mlp_ratio"]) for _ in range(cfg["depth"]))
        self.final_ada = nn.Linear(d, 2 * d)
        self.final_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.final_linear = nn.Linear(d, p * p * c)
        self._init()

    def _init(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.y_embed.weight, std=0.02)
        nn.init.normal_(self.t_fc1.weight, std=0.02)
        nn.init.normal_(self.t_fc2.weight, std=0.02)
        for blk in self.blocks:
            nn.init.zeros_(blk.ada.weight)
            nn.init.zeros_(blk.ada.bias)
        for m in (self.final_ada, self.final_linear):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        p, c = self.cfg["patch"], self.cfg["in_channels"]
        tok = self.x_embed(patchify(x, p)) + self.pos_embed
        temb = self.t_fc2(F.silu(self.t_fc1(timestep_embedding(t, self.cfg["freq_dim"]))))
        cs = F.silu(temb + self.y_embed(y))
        for blk in self.blocks:
            tok = blk(tok, cs)
        shift, scale = self.final_ada(cs).chunk(2, dim=-1)
        h = self.final_norm(tok) * (1 + scale[:, None]) + shift[:, None]
        return unpatchify(self.final_linear(h), p, c)


# ----------------------------------------------------------------------------- data
def load_cifar10(root: Path) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for i in range(1, 6):
        with open(root / f"data_batch_{i}", "rb") as fh:
            batch = pickle.load(fh, encoding="bytes")
        xs.append(np.asarray(batch[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32))
        ys.append(np.asarray(batch[b"labels"], dtype=np.int64))
    return np.concatenate(xs), np.concatenate(ys)


def schedule(cfg: dict) -> np.ndarray:
    betas = np.linspace(cfg["beta_start"], cfg["beta_end"], cfg["train_timesteps"], dtype=np.float64)
    return np.cumprod(1.0 - betas)


@torch.no_grad()
def ddim_sample(model: DiT, labels: torch.Tensor, seed: int, steps: int = 20, cfg_scale: float = 3.0) -> torch.Tensor:
    dev = labels.device
    ac = torch.tensor(schedule(model.cfg), dtype=torch.float64, device=dev)
    ts = np.linspace(model.cfg["train_timesteps"] - 1, 0, steps).round().astype(np.int64)
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(labels.shape[0], 3, 32, 32, generator=g).to(dev)
    null = torch.full_like(labels, model.cfg["num_classes"])
    for i, t in enumerate(ts):
        xin = torch.cat([x, x])
        tt = torch.full((xin.shape[0],), int(t), device=dev, dtype=torch.long)
        eps = model(xin, tt, torch.cat([labels, null])).float()
        e_c, e_u = eps.chunk(2)
        e = e_u + cfg_scale * (e_c - e_u)
        a_t = ac[int(t)].float()
        a_prev = ac[int(ts[i + 1])].float() if i + 1 < len(ts) else torch.tensor(1.0, device=dev)
        x0 = ((x - (1 - a_t).sqrt() * e) / a_t.sqrt()).clamp(-1, 1)
        e = (x - a_t.sqrt() * x0) / (1 - a_t).sqrt()
        x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * e
    return x


def save_grid(images: torch.Tensor, path: Path, nrow: int) -> None:
    from PIL import Image

    arr = ((images.clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()  # (N,3,32,32)
    n = arr.shape[0]
    ncol = int(math.ceil(n / nrow))
    canvas = np.full((ncol * 34, nrow * 34, 3), 255, dtype=np.uint8)
    for i in range(n):
        r, c = divmod(i, nrow)
        canvas[r * 34 + 1 : r * 34 + 33, c * 34 + 1 : c * 34 + 33] = arr[i].transpose(1, 2, 0)
    Image.fromarray(canvas).save(path)


def export_weights(model: DiT, path: Path) -> str:
    sd = {k: v.detach().float().cpu().numpy() for k, v in model.state_dict().items()}
    arrays = {k: v.astype(np.float16) for k, v in sd.items()}
    arrays["config_json"] = np.frombuffer(json.dumps(CONFIG, sort_keys=True).encode(), dtype=np.uint8)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "downloads" / "cifar-10"))
    ap.add_argument("--steps", type=int, default=80000)
    ap.add_argument("--max-minutes", type=float, default=80.0, help="safety cap for asset creation only")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="weights file to write (checkpoints go to <dir>/_ckpt)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true")
    args = ap.parse_args()
    OUT_PATH = Path(args.out).resolve()
    CKPT_DIR = OUT_PATH.parent / "_ckpt"

    if OUT_PATH.exists() and not args.force:
        print(f"{OUT_PATH} exists; skipping training (use --force to retrain).")
        return

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit("no CUDA device: training the frozen DiT needs a GPU (or pass --allow-cpu)")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")
    x_np, y_np = load_cifar10(Path(args.data))
    data = torch.from_numpy(x_np).to(dev)
    labels = torch.from_numpy(y_np).to(dev)
    n = data.shape[0]
    ac = torch.tensor(schedule(CONFIG), dtype=torch.float32, device=dev)

    model = DiT(CONFIG).to(dev)
    ema = DiT(CONFIG).to(dev)
    ema.load_state_dict(model.state_dict())
    for prm in ema.parameters():
        prm.requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params/1e6:.2f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0, betas=(0.9, 0.999))

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = CKPT_DIR / "train_state.pt"
    step = 0
    if ckpt.exists():
        st = torch.load(ckpt, map_location=dev)
        model.load_state_dict(st["model"])
        ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        step = int(st["step"])
        print(f"resumed from step {step}")

    use_amp = dev.type == "cuda"
    t0 = time.time()
    losses = []
    loss_acc = torch.zeros((), device=dev)
    ema_params = list(ema.parameters())
    model_params = list(model.parameters())
    log = open(ROOT / "logs" / f"train_{OUT_PATH.stem}.log", "a") if (ROOT / "logs").is_dir() else None
    while step < args.steps:
        if (time.time() - t0) / 60.0 > args.max_minutes:
            print(f"time cap reached at step {step}")
            break
        idx = torch.randint(0, n, (args.batch,), device=dev)
        x0 = data[idx].float() / 127.5 - 1.0
        flip = torch.rand(args.batch, device=dev) < 0.5
        x0 = torch.where(flip[:, None, None, None], x0.flip(-1), x0)
        y = labels[idx]
        y = torch.where(torch.rand(args.batch, device=dev) < 0.1, torch.full_like(y, CONFIG["num_classes"]), y)
        t = torch.randint(0, CONFIG["train_timesteps"], (args.batch,), device=dev)
        noise = torch.randn_like(x0)
        a = ac[t].view(-1, 1, 1, 1)
        xt = a.sqrt() * x0 + (1 - a).sqrt() * noise
        lr = args.lr * min(1.0, (step + 1) / 1000.0)
        for gparam in opt.param_groups:
            gparam["lr"] = lr
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            pred = model(xt, t, y)
        loss = F.mse_loss(pred.float(), noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        decay = min(0.9995, (1 + step) / (10 + step))
        with torch.no_grad():
            torch._foreach_mul_(ema_params, decay)
            torch._foreach_add_(ema_params, model_params, alpha=1 - decay)
        step += 1
        loss_acc += loss.detach()
        if step % 1000 == 0:
            losses.append(float(loss_acc) / 1000.0)
            loss_acc.zero_()
            msg = f"step {step} loss {losses[-1]:.4f} lr {lr:.2e} elapsed {(time.time()-t0)/60:.1f}m"
            print(msg, flush=True)
            if log:
                log.write(msg + "\n")
                log.flush()
        if step % 10000 == 0:
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step}, ckpt)

    torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step}, ckpt)
    ema.eval()
    digest = export_weights(ema, OUT_PATH)
    # Visual sanity check of the frozen model (full attention, 4 samples per class).
    ema32 = DiT(CONFIG).to(dev)
    ema32.load_state_dict({k: torch.from_numpy(v.astype(np.float32)) for k, v in np.load(OUT_PATH).items() if k != "config_json"})
    ema32.eval()
    grid_labels = torch.arange(10, device=dev).repeat_interleave(4)
    imgs = ddim_sample(ema32, grid_labels, seed=1234)
    save_grid(imgs, OUT_PATH.with_name("samples_full_attention.png"), nrow=8)
    summary = {
        "config": CONFIG,
        "steps": step,
        "seed": args.seed,
        "batch": args.batch,
        "lr": args.lr,
        "final_loss_last1000": losses[-1] if losses else None,
        "train_minutes_this_run": (time.time() - t0) / 60.0,
        "params": n_params,
        "weights_sha256": digest,
        "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
    }
    OUT_PATH.with_name("training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
