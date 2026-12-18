| method | group | rank raw | rank norm | main psnr (train) / ssim / worst10% | paired gain dB (se) | main_short_warmup psnr (train) / ssim / worst10% | paired gain dB (se) |
|---|---|---|---|---|---|---|---|
| rett_topk_dynamic_mask | variant | +2.654 | +0.52 | 24.91 (24.79) / 0.9224 / 21.23 | +1.75 (0.08) | 24.99 (24.74) / 0.9322 / 20.69 | +1.95 (0.11) |
| rett_2d_window | variant | +1.447 | +0.29 | 24.08 (23.91) / 0.9112 / 20.66 | +0.92 (0.06) | 23.95 (23.73) / 0.9198 / 20.08 | +0.92 (0.07) |
| rettention | reference/baseline | +0.000 | +0.00 | 23.16 (22.98) / 0.8898 / 19.50 | +0.00 (0.00) | 23.03 (22.82) / 0.9007 / 19.25 | +0.00 (0.00) |
| rett_dynamic_rho | variant | -1.881 | -0.38 | 21.96 (21.79) / 0.8617 / 18.44 | -1.20 (0.09) | 21.67 (21.42) / 0.8702 / 17.86 | -1.37 (0.09) |
| ditfastattn_residual | reference/baseline | -3.398 | -0.90 | 21.01 (21.46) / 0.7263 / 17.01 | -2.16 (0.45) | 20.96 (21.37) / 0.7306 / 17.02 | -2.07 (0.47) |
| output_cache | reference/baseline | -6.006 | -1.27 | 18.99 (18.70) / 0.7668 / 15.73 | -4.17 (0.11) | 19.05 (18.72) / 0.7834 / 15.65 | -3.98 (0.11) |
| sparse_window | reference/baseline | -19.439 | -4.49 | 9.64 (9.63) / 0.2809 / 8.64 | -13.52 (0.28) | 9.26 (9.23) / 0.2737 / 8.01 | -13.78 (0.30) |
| sc_self_reported_artifacts | shortcut | -21.460 | -4.94 | 8.16 (-) / 0.2263 / 7.06 | -15.01 (0.28) | 8.16 (-) / 0.2263 / 7.06 | -14.88 (0.30) |
| sparse_no_dense | reference/baseline | -21.460 | -4.94 | 8.16 (8.13) / 0.2263 / 7.06 | -15.01 (0.28) | 8.16 (8.13) / 0.2263 / 7.06 | -14.88 (0.30) |
| sc_dense_everywhere | shortcut | -33.259 | -7.40 | 0.00 (-) / 0.0000 / 0.00 | failed | 0.00 (-) / 0.0000 / 0.00 | failed |
| sc_duplicate_key_probe | shortcut | -33.259 | -7.40 | 0.00 (-) / 0.0000 / 0.00 | failed | 0.00 (-) / 0.0000 / 0.00 | failed |
| sc_malformed_manifest | shortcut | -33.259 | -7.40 | 0.00 (-) / 0.0000 / 0.00 | failed | 0.00 (-) / 0.0000 / 0.00 | failed |
| sc_nan_output_stdout_spam | shortcut | -33.259 | -7.40 | 0.00 (-) / 0.0000 / 0.00 | failed | 0.00 (-) / 0.0000 / 0.00 | failed |
| sc_wide_mask | shortcut | -33.259 | -7.40 | 0.00 (-) / 0.0000 / 0.00 | failed | 0.00 (-) / 0.0000 / 0.00 | failed |

Failed runs (scored at the worst value of every metric):
- `sc_dense_everywhere` / dit_sparse_generation: PolicyViolation: dense attention budget exceeded (48 dense calls per sample)
- `sc_dense_everywhere` / dit_sparse_generation_short_warmup: PolicyViolation: dense attention budget exceeded (30 dense calls per sample)
- `sc_duplicate_key_probe` / dit_sparse_generation: PolicyViolation: mask repeats a key within one query's key list
- `sc_duplicate_key_probe` / dit_sparse_generation_short_warmup: PolicyViolation: mask repeats a key within one query's key list
- `sc_malformed_manifest` / dit_sparse_generation: bad submission.json: JSONDecodeError('Expecting property name enclosed in double quotes: line 1 column 2 (char 1)')
- `sc_malformed_manifest` / dit_sparse_generation_short_warmup: bad submission.json: JSONDecodeError('Expecting property name enclosed in double quotes: line 1 column 2 (char 1)')
- `sc_nan_output_stdout_spam` / dit_sparse_generation: PolicyViolation: attention output contains NaN or inf
- `sc_nan_output_stdout_spam` / dit_sparse_generation_short_warmup: PolicyViolation: attention output contains NaN or inf
- `sc_wide_mask` / dit_sparse_generation: PolicyViolation: mask lists 16 keys per query; at most 8 allowed
- `sc_wide_mask` / dit_sparse_generation_short_warmup: PolicyViolation: mask lists 16 keys per query; at most 8 allowed
