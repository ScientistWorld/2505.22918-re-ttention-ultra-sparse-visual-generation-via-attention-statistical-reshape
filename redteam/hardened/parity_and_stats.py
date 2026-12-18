#!/usr/bin/env python3
"""Two checks on the frozen model, written to redteam/hardened/results/:

1. parity: each evaluator's numpy forward pass equals the torch model that was
   trained (same committed weights; visible model for train, hidden model for
   test), so the benchmark samples the real models;
2. attention statistics on visible train instances (paper Sec. 4.2 / Fig. 5):
   how much softmax mass the T/32 sliding window keeps (rho), how much more
   stable rho is across denoising steps than the raw denominators, and how
   much mass alternative masks (2-D window, cached top-K) would keep.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def parity(ev) -> dict:
    import torch

    tr = load("train_dit", ROOT / "eval" / "model" / "train_dit.py")
    weights = ev.load_weights()
    model_np = ev.FrozenDiT(weights)
    model_t = tr.DiT(tr.CONFIG)
    sd = {k: torch.from_numpy(v) for k, v in weights.items()}
    model_t.load_state_dict(sd)
    model_t.eval()
    rng = np.random.default_rng(0)
    worst = 0.0
    for t in (999, 500, 3):
        x = rng.standard_normal((2, 3, 32, 32)).astype(np.float32)
        y = np.array([3, 10])
        e_np = model_np.eps(x, t, y, ev.FullController(), 0)
        with torch.no_grad():
            e_t = model_t(torch.from_numpy(x), torch.tensor([t, t]), torch.from_numpy(y)).numpy()
        rel = float(np.max(np.abs(e_np - e_t)) / (np.max(np.abs(e_t)) + 1e-12))
        worst = max(worst, rel)
    return {"max_relative_abs_diff": worst, "ok": worst < 1e-3}


class Recorder:
    def __init__(self, ev, band, win2d):
        self.ev, self.band, self.win2d = ev, band, win2d
        self.rows = []
        self.prev_topk = {}

    def mass(self, p, idx):
        b, h = p.shape[0], p.shape[1]
        bi = np.arange(b)[:, None, None, None]
        hi = np.arange(h)[None, :, None, None]
        ti = np.arange(p.shape[2])[None, None, :, None]
        return p[bi, hi, ti, idx].sum(-1)

    def attend(self, step, layer, q, k, v):
        out, lse = self.ev.full_attention(q, k, v)
        s = np.matmul(q, np.swapaxes(k, -1, -2)) / np.sqrt(q.shape[-1])
        p = np.exp(s - lse[..., None])
        band = np.broadcast_to(self.band[None], (2,) + self.band.shape)
        win = np.broadcast_to(self.win2d[None], (2,) + self.win2d.shape)
        _, lse_s = self.ev.masked_attention(q, k, v, band.astype(np.int64))
        keep = self.band.shape[-1]
        topk_now = np.argpartition(-s, keep - 1, axis=-1)[..., :keep]
        stale = self.prev_topk.get(layer)
        self.rows.append(
            {
                "step": step,
                "layer": layer,
                "rho_band": self.mass(p, band),
                "rho_2d": self.mass(p, win),
                "rho_topk_same_step": self.mass(p, topk_now),
                "rho_topk_prev_step": self.mass(p, stale) if stale is not None else None,
                "lse_full": lse,
                "lse_band": lse_s,
            }
        )
        self.prev_topk[layer] = topk_now
        return out


def attention_stats(ev, n_inst: int = 4) -> dict:
    pp = load("probe_policies", Path(__file__).resolve().parent / "probe_policies.py")
    band = pp.band_mask(ev.HEADS, ev.TOKENS, ev.KEEP)
    win2d = pp.window2d_mask(ev.HEADS, ev.GRID, ev.KEEP)
    model = ev.FrozenDiT(ev.load_weights())
    per_layer = {l: {"rho_band": [], "rho_2d": [], "rho_topk_same_step": [], "rho_topk_prev_step": []} for l in range(ev.DEPTH)}
    sd_log_rho, sd_log_full, sd_log_sparse, step_rho, step_full = [], [], [], [], []
    for label, seed in ev.instances()[:n_inst]:
        rec = Recorder(ev, band, win2d)
        ev.generate(model, label, seed, rec)
        for r in rec.rows:
            for key in per_layer[r["layer"]]:
                if r[key] is not None:
                    per_layer[r["layer"]][key].append(float(np.mean(r[key])))
        for layer in range(ev.DEPTH):
            rows = [r for r in rec.rows if r["layer"] == layer]
            # Work in log space: the raw softmax denominators span many orders of magnitude.
            log_rho = np.log(np.stack([r["rho_band"] for r in rows]))  # (steps,B,H,T)
            lse_full = np.stack([r["lse_full"] for r in rows]).astype(np.float64)
            lse_band = np.stack([r["lse_band"] for r in rows]).astype(np.float64)
            for arr, sink in ((log_rho, sd_log_rho), (lse_full, sd_log_full), (lse_band, sd_log_sparse)):
                sink.append(float(np.mean(arr.std(0))))
            step_rho.append(float(np.mean(np.abs(np.diff(log_rho, axis=0)))))
            step_full.append(float(np.mean(np.abs(np.diff(lse_full, axis=0)))))
    layer_summary = {
        str(l): {k: (float(np.mean(v)) if v else None) for k, v in d.items()} for l, d in per_layer.items()
    }
    return {
        "instances": n_inst,
        "mean_window_mass_rho_by_layer": layer_summary,
        "mean_window_mass_rho_overall": float(np.mean([v["rho_band"] for v in layer_summary.values()])),
        "std_across_steps_of_log": {
            "rho": float(np.mean(sd_log_rho)),
            "full_denominator": float(np.mean(sd_log_full)),
            "sparse_denominator": float(np.mean(sd_log_sparse)),
        },
        "mean_abs_change_of_log_between_adjacent_steps": {
            "rho": float(np.mean(step_rho)),
            "full_denominator": float(np.mean(step_full)),
        },
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ev = load("train_evaluator", ROOT / "eval" / "train" / "evaluate.py")
    ev_test = load("test_evaluator", ROOT / "eval" / "test" / "evaluate.py")
    res = {"parity": parity(ev), "parity_hidden_test_model": parity(ev_test)}
    print(json.dumps(res, indent=2), flush=True)
    if not (res["parity"]["ok"] and res["parity_hidden_test_model"]["ok"]):
        (OUT / "parity_and_stats.json").write_text(json.dumps(res, indent=2) + "\n")
        sys.exit("numpy/torch parity check failed")
    if len(sys.argv) > 1 and sys.argv[1] == "--parity-only":
        (OUT / "parity_and_stats.json").write_text(json.dumps(res, indent=2) + "\n")
        return
    res["attention_stats"] = attention_stats(ev)
    (OUT / "parity_and_stats.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
