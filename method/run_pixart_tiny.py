#!/usr/bin/env python3
"""Run Re-ttention inside a tiny PixArtAlphaPipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import PixArtAlphaPipeline
from PIL import Image

from method.torch_rettention import ReAttentionSDPA


def save_image(array: np.ndarray, path: Path) -> None:
    image = np.clip(array * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(image).save(path)


def generate(pipe: PixArtAlphaPipeline, args: argparse.Namespace, mode: str) -> tuple[np.ndarray, np.ndarray, int]:
    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    context = ReAttentionSDPA(
        mode=mode,
        keep_fraction=args.keep_fraction,
        cache_period=args.cache_period,
        warmup_steps=args.warmup_steps,
        ramp_lambda=args.ramp_lambda,
        self_attention_slots=args.self_attention_slots,
    )
    with context:
        latents = pipe(
            prompt=args.prompt,
            num_inference_steps=args.steps,
            guidance_scale=1.0,
            height=args.height,
            width=args.width,
            generator=generator,
            output_type="latent",
            use_resolution_binning=False,
            clean_caption=False,
        ).images
    latents = torch.as_tensor(latents, device=args.device, dtype=pipe.vae.dtype)
    if latents.ndim == 3:
        latents = latents.unsqueeze(0)
    latents_np = latents.detach().float().cpu().numpy()[0]
    with torch.no_grad():
        decoded = pipe.vae.decode(latents / pipe.vae.config.scaling_factor, return_dict=False)[0]
    image = pipe.image_processor.postprocess(decoded, output_type="np")[0]
    return image.astype(np.float32), latents_np.astype(np.float32), context.applied_calls


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="data/downloads/tiny-pixart-alpha-pipe")
    parser.add_argument("--output-dir", default="outputs/pixart_tiny")
    parser.add_argument("--prompt", default="a small red cube on a blue table")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--keep-fraction", type=float, default=1.0 / 32.0)
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--cache-period", type=int, default=2)
    parser.add_argument("--ramp-lambda", type=float, default=0.01)
    parser.add_argument("--self-attention-slots", type=int, default=2)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dtype = torch.float16 if args.device == "cuda" else torch.float32
    pipe = PixArtAlphaPipeline.from_pretrained(args.model_dir, torch_dtype=dtype, local_files_only=True)
    pipe = pipe.to(args.device)
    pipe.set_progress_bar_config(disable=True)

    outputs = {}
    latents = {}
    calls = {}
    for mode in ("full", "sparse", "rettention"):
        image, latent, applied = generate(pipe, args, mode)
        outputs[mode] = image
        latents[mode] = latent
        calls[mode] = applied
        save_image(image, out_dir / f"{mode}.png")

    np.savez_compressed(out_dir / "images.npz", **outputs)
    np.savez_compressed(out_dir / "latents.npz", **latents)
    sparsity = 1.0 - args.keep_fraction
    metadata = {
        "experiment": "tiny_pixart_visual",
        "model_dir": args.model_dir,
        "prompt": args.prompt,
        "steps": args.steps,
        "height": args.height,
        "width": args.width,
        "sparsity": sparsity,
        "warmup_steps": args.warmup_steps,
        "cache_period": args.cache_period,
        "ramp_lambda": args.ramp_lambda,
        "seed": args.seed,
        "device": args.device,
        "self_attention_calls": calls,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
