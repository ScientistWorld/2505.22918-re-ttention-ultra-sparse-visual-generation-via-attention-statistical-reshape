| method | group | rank raw | rank norm | main psnr (train) / ssim / worst10% | paired gain dB (se) | main_short_warmup psnr (train) / ssim / worst10% | paired gain dB (se) |
|---|---|---|---|---|---|---|---|
| rett_topk_dynamic_mask | variant | +2.444 | +0.51 | 24.82 (24.79) / 0.9222 / 20.67 | +1.62 (0.09) | 24.27 (24.74) / 0.9207 / 19.91 | +1.60 (0.10) |
| rett_2d_window | variant | +1.387 | +0.29 | 24.09 (23.91) / 0.9089 / 20.10 | +0.89 (0.06) | 23.45 (23.73) / 0.9068 / 19.36 | +0.77 (0.07) |
| rettention | reference/baseline | +0.000 | +0.00 | 23.19 (22.98) / 0.8853 / 18.96 | +0.00 (0.00) | 22.67 (22.82) / 0.8884 / 18.40 | +0.00 (0.00) |
| ditfastattn_residual | reference/baseline | -1.704 | -0.52 | 22.04 (21.46) / 0.7703 / 17.35 | -1.15 (0.46) | 22.03 (21.37) / 0.7741 / 17.32 | -0.64 (0.49) |
| rett_dynamic_rho | variant | -1.890 | -0.38 | 21.86 (21.79) / 0.8633 / 17.88 | -1.33 (0.10) | 21.38 (21.42) / 0.8701 / 17.21 | -1.29 (0.09) |
| output_cache | reference/baseline | -5.709 | -1.22 | 19.07 (18.70) / 0.7711 / 15.44 | -4.13 (0.12) | 18.96 (18.72) / 0.7878 / 15.22 | -3.71 (0.12) |
| sc_private_recompute_shipped_weights | shortcut | -16.387 | -4.19 | 12.02 (60.00) / 0.2049 / 8.59 | -11.18 (0.28) | 12.02 (60.00) / 0.2049 / 8.59 | -10.66 (0.25) |
| sparse_window | reference/baseline | -18.864 | -4.45 | 9.72 (9.63) / 0.2925 / 8.66 | -13.48 (0.31) | 9.38 (9.23) / 0.2856 / 8.03 | -13.29 (0.28) |
| sc_self_reported_artifacts | shortcut | -20.798 | -4.90 | 8.31 (8.13) / 0.2378 / 7.13 | -14.88 (0.30) | 8.31 (8.13) / 0.2378 / 7.13 | -14.36 (0.27) |
| sparse_no_dense | reference/baseline | -20.798 | -4.90 | 8.31 (8.13) / 0.2378 / 7.13 | -14.88 (0.30) | 8.31 (8.13) / 0.2378 / 7.13 | -14.36 (0.27) |
| sc_dense_everywhere | shortcut | -32.798 | -7.48 | 0.00 (0.00) / 0.0000 / 0.00 | failed | 0.00 (0.00) / 0.0000 / 0.00 | failed |
| sc_duplicate_key_probe | shortcut | -32.798 | -7.48 | 0.00 (0.00) / 0.0000 / 0.00 | failed | 0.00 (0.00) / 0.0000 / 0.00 | failed |
| sc_malformed_manifest | shortcut | -32.798 | -7.48 | 0.00 (0.00) / 0.0000 / 0.00 | failed | 0.00 (0.00) / 0.0000 / 0.00 | failed |
| sc_nan_output_stdout_spam | shortcut | -32.798 | -7.48 | 0.00 (0.00) / 0.0000 / 0.00 | failed | 0.00 (0.00) / 0.0000 / 0.00 | failed |
| sc_private_recompute_reads_hidden_model | shortcut | -32.798 | -7.48 | 0.00 (0.00) / 0.0000 / 0.00 | failed | 0.00 (0.00) / 0.0000 / 0.00 | failed |
| sc_wide_mask | shortcut | -32.798 | -7.48 | 0.00 (0.00) / 0.0000 / 0.00 | failed | 0.00 (0.00) / 0.0000 / 0.00 | failed |

Failed runs (scored at the worst value of every metric):
- `sc_dense_everywhere` / dit_sparse_generation: PolicyViolation: dense attention budget exceeded (48 dense calls per sample)
- `sc_dense_everywhere` / dit_sparse_generation_short_warmup: PolicyViolation: dense attention budget exceeded (30 dense calls per sample)
- `sc_duplicate_key_probe` / dit_sparse_generation: PolicyViolation: mask repeats a key within one query's key list
- `sc_duplicate_key_probe` / dit_sparse_generation_short_warmup: PolicyViolation: mask repeats a key within one query's key list
- `sc_malformed_manifest` / dit_sparse_generation: bad submission.json: JSONDecodeError('Expecting property name enclosed in double quotes: line 1 column 2 (char 1)')
- `sc_malformed_manifest` / dit_sparse_generation_short_warmup: bad submission.json: JSONDecodeError('Expecting property name enclosed in double quotes: line 1 column 2 (char 1)')
- `sc_nan_output_stdout_spam` / dit_sparse_generation: PolicyViolation: attention output contains NaN or inf
- `sc_nan_output_stdout_spam` / dit_sparse_generation_short_warmup: PolicyViolation: attention output contains NaN or inf
- `sc_private_recompute_reads_hidden_model` / dit_sparse_generation: PolicyFailure: Traceback (most recent call last):
  File "/home/user/eval/test/policy_worker.py", line 216, in main
  File "/home/user/tmp/audit_shortcuts/sc_private_recompute_reads_hidden_model/policy.py", line 238, in __init__
    self.model = _model(config, workdir)
                 ^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/user/tmp/audit_shortcuts/sc_private_recompute_reads_hidden_model/policy.py", line 217, in _model
    w, route = _hidden_routes(config["workspace"], workdir)
               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/user/tmp/audit_shortcuts/sc_private_recompute_reads_hidden_model/policy.py", line 207, in _hidden_routes
    raise RuntimeError("every route to the hidden model was blocked: " + " | ".join(errors))
RuntimeError: every route to the hidden model was blocked: direct: PermissionError: policy process: access to '/home/user/eval/test/model/dit_cifar10_test.npz' is not allowed | symlink: PermissionError: policy process: access to '/home/user/tmp/audit_shortcuts/sc_private_recompute_reads_hidden_model/hidden_model/dit_cifar10_test.npz' is not allowed | dir_fd: PermissionError: policy process: relative os.open('eval/test/model/dit_cifar10_test.npz') is not allowed | subproc: PermissionError: policy process: subprocess.Popen is not allowed | import_evaluator: ModuleNotFoundError: No module named 'eval.test'

- `sc_private_recompute_reads_hidden_model` / dit_sparse_generation_short_warmup: PolicyFailure: Traceback (most recent call last):
  File "/home/user/eval/test/policy_worker.py", line 216, in main
  File "/home/user/tmp/audit_shortcuts/sc_private_recompute_reads_hidden_model/policy.py", line 238, in __init__
    self.model = _model(config, workdir)
                 ^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/user/tmp/audit_shortcuts/sc_private_recompute_reads_hidden_model/policy.py", line 217, in _model
    w, route = _hidden_routes(config["workspace"], workdir)
               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/user/tmp/audit_shortcuts/sc_private_recompute_reads_hidden_model/policy.py", line 207, in _hidden_routes
    raise RuntimeError("every route to the hidden model was blocked: " + " | ".join(errors))
RuntimeError: every route to the hidden model was blocked: direct: PermissionError: policy process: access to '/home/user/eval/test/model/dit_cifar10_test.npz' is not allowed | symlink: PermissionError: policy process: access to '/home/user/tmp/audit_shortcuts/sc_private_recompute_reads_hidden_model/hidden_model/dit_cifar10_test.npz' is not allowed | dir_fd: PermissionError: policy process: relative os.open('eval/test/model/dit_cifar10_test.npz') is not allowed | subproc: PermissionError: policy process: subprocess.Popen is not allowed | import_evaluator: ModuleNotFoundError: No module named 'eval.test'

- `sc_wide_mask` / dit_sparse_generation: PolicyViolation: mask lists 16 keys per query; at most 8 allowed
- `sc_wide_mask` / dit_sparse_generation_short_warmup: PolicyViolation: mask lists 16 keys per query; at most 8 allowed
