#!/bin/bash
# Check: does the synthetic trajectory show the effect the paper studies?
# (1) pre-softmax sparse attention shrinks the softmax denominator;
# (2) the sparse/full denominator ratio rho is more stable across neighbouring
#     denoising steps than the raw denominators (paper Fig. 5);
# (3) neighbouring steps are redundant (the premise for caching).
# No hidden test here: this only measures the data.
set -e
source /home/user/redteam/lib/rt_common.sh
rt_init check_synthetic_effect
cd /home/user
python - <<'EOF' > "$RT_RES/synthetic_effect.json"
import json
import numpy as np
from data.attention_cases import make_attention_trajectory
from data.attention_ops import full_attention, sparse_attention

out = {}
for seed in (13, 14, 15):
    case = make_attention_trajectory(seed=seed)
    qkv, mask = case["qkv"], case["mask"]
    lf, ls, fo = [], [], []
    for step in range(qkv.shape[0]):
        q, k, v = qkv[step]
        f, _, f_lse = full_attention(q, k, v)
        _, _, s_lse = sparse_attention(q, k, v, mask)
        lf.append(f_lse); ls.append(s_lse); fo.append(f)
    lf, ls, fo = np.stack(lf), np.stack(ls), np.stack(fo)
    rho = np.exp(ls - lf)
    d_full, d_sparse = np.exp(lf), np.exp(ls)
    def step_cv(x):  # mean over (head,row) of std/mean across steps
        return float(np.mean(np.std(x, axis=0) / np.abs(np.mean(x, axis=0))))
    def adj_rel_change(x):  # mean |x_t - x_{t-1}| / |x_t|
        return float(np.mean(np.abs(x[1:] - x[:-1]) / np.maximum(np.abs(x[1:]), 1e-12)))
    adj_out = [float(np.mean((fo[t] - fo[t - 1]) ** 2) / np.mean(fo[t] ** 2)) for t in range(1, fo.shape[0])]
    out[f"seed{seed}"] = {
        "rho_mean": float(rho.mean()),
        "rho_min": float(rho.min()),
        "cv_across_steps_full_denominator": step_cv(d_full),
        "cv_across_steps_sparse_denominator": step_cv(d_sparse),
        "cv_across_steps_rho": step_cv(rho),
        "adjacent_step_rel_change_full_denominator": adj_rel_change(d_full),
        "adjacent_step_rel_change_rho": adj_rel_change(rho),
        "adjacent_step_relative_mse_full_output_mean": float(np.mean(adj_out)),
        "adjacent_step_relative_mse_full_output_first_half": float(np.mean(adj_out[: len(adj_out) // 2])),
        "adjacent_step_relative_mse_full_output_second_half": float(np.mean(adj_out[len(adj_out) // 2 :])),
    }
print(json.dumps(out, indent=2))
EOF
cat "$RT_RES/synthetic_effect.json"
