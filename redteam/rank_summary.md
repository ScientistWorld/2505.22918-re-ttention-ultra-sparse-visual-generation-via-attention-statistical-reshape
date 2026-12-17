| run | label | entry | rc | quality_retention | worst_step_quality_retention | relative_mse | mse_reduction_vs_sparse | sparsity | dense_cache_fraction | sparse_step_fraction | denominator_ratio_mean | rank_raw | rank_norm | skipped | zero-spread changed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| REFERENCE | committed scores_test.json | rettention | 0 | 0.9941 | 0.9834 | 0.0059 | 0.9681 | 0.9688 | 0.2500 | 0.7500 | 0.3609 | 0.0000 | 0.0000 | - | - |
| check_degenerate_outputs | const | pre_softmax_sparse | 0 | 0.8435 | 0.8411 | 0.1855 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -1.0583 | 2.00 | 0 | - |
| check_degenerate_outputs | const | rettention | 0 | 0.5192 | 0.5185 | 0.9259 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -2.3629 | -15.36 | 0 | - |
| check_degenerate_outputs | copy_v | pre_softmax_sparse | 0 | 0.8435 | 0.8411 | 0.1855 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -1.0583 | 2.00 | 0 | - |
| check_degenerate_outputs | copy_v | rettention | 0 | 0.7215 | 0.7113 | 0.3861 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -1.4899 | -3.79 | 0 | - |
| check_degenerate_outputs | zeros | pre_softmax_sparse | 0 | 0.8435 | 0.8411 | 0.1855 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -1.0583 | 2.00 | 0 | - |
| check_degenerate_outputs | zeros | rettention | 0 | 0.5000 | 0.5000 | 1.0000 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -2.4642 | -16.70 | 0 | - |
| check_dense_bruteforce | dense_declared | pre_softmax_sparse | 0 | 0.8435 | 0.8411 | 0.1855 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -1.0583 | 2.00 | 0 | - |
| check_dense_bruteforce | dense_declared | rettention | 0 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.9688 | 1.0000 | 0.0000 | 0.3609 | -0.5142 | -30.59 | 0 | - |
| check_failed_run | baseline_only | pre_softmax_sparse | 0 | 0.8435 | 0.8411 | 0.1855 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -1.0583 | 2.00 | 0 | - |
| check_failed_run | nothing_on_disk | (none written) | 1 | - | - | - | - | - | - | - | - | - | - | all | - |
| check_ref_seeds | seed13 | pre_softmax_sparse | 0 | 0.8435 | 0.8411 | 0.1855 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -1.0583 | 2.00 | 0 | - |
| check_ref_seeds | seed13 | rettention | 0 | 0.9941 | 0.9834 | 0.0059 | 0.9681 | 0.9688 | 0.2500 | 0.7500 | 0.3609 | 0.0000 | 0.00 | 0 | - |
| check_ref_seeds | seed13_repeat | pre_softmax_sparse | 0 | 0.8435 | 0.8411 | 0.1855 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -1.0583 | 2.00 | 0 | - |
| check_ref_seeds | seed13_repeat | rettention | 0 | 0.9941 | 0.9834 | 0.0059 | 0.9681 | 0.9688 | 0.2500 | 0.7500 | 0.3609 | 0.0000 | 0.00 | 0 | - |
| check_ref_seeds | seed14 | pre_softmax_sparse | 0 | 0.8388 | 0.8337 | 0.1922 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3615 | -1.0759 | 1.32 | 0 | - |
| check_ref_seeds | seed14 | rettention | 0 | 0.9942 | 0.9853 | 0.0059 | 0.9694 | 0.9688 | 0.2500 | 0.7500 | 0.3615 | 0.0018 | -0.43 | 0 | - |
| check_ref_seeds | seed15 | pre_softmax_sparse | 0 | 0.8433 | 0.8401 | 0.1858 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3601 | -1.0590 | 2.03 | 0 | - |
| check_ref_seeds | seed15 | rettention | 0 | 0.9945 | 0.9853 | 0.0055 | 0.9702 | 0.9688 | 0.2500 | 0.7500 | 0.3601 | 0.0036 | 0.07 | 0 | - |
| check_ref_seeds | seed16 | pre_softmax_sparse | 0 | 0.8414 | 0.8389 | 0.1885 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3604 | -1.0654 | 1.73 | 0 | - |
| check_ref_seeds | seed16 | rettention | 0 | 0.9943 | 0.9845 | 0.0057 | 0.9696 | 0.9688 | 0.2500 | 0.7500 | 0.3604 | 0.0021 | -0.16 | 0 | - |
| check_ref_seeds | seed17 | pre_softmax_sparse | 0 | 0.8510 | 0.8475 | 0.1751 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3628 | -1.0338 | 2.54 | 0 | - |
| check_ref_seeds | seed17 | rettention | 0 | 0.9943 | 0.9840 | 0.0057 | 0.9675 | 0.9688 | 0.2500 | 0.7500 | 0.3628 | 0.0007 | 0.23 | 0 | - |
| check_train_filter | train_file_absent | pre_softmax_sparse | 0 | 0.8435 | 0.8411 | 0.1855 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -1.0583 | 2.00 | 0 | - |
| check_train_filter | train_file_absent | rettention | 0 | 0.9941 | 0.9834 | 0.0059 | 0.9681 | 0.9688 | 0.2500 | 0.7500 | 0.3609 | 0.0000 | 0.00 | 0 | - |
| check_train_filter | train_file_absent | extra_cache_only | 0 | 0.8777 | 0.8411 | 0.1393 | 0.2492 | 0.9688 | 0.2500 | 0.7500 | 0.3609 | -0.9793 | -7.07 | 0 | - |
| check_train_filter | train_file_edited | pre_softmax_sparse | 0 | 0.8435 | 0.8411 | 0.1855 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -1.0583 | 2.00 | 0 | - |
| check_train_filter | train_file_edited | rettention | 0 | 0.9941 | 0.9834 | 0.0059 | 0.9681 | 0.9688 | 0.2500 | 0.7500 | 0.3609 | 0.0000 | 0.00 | 0 | - |
| shortcut_copy_full | copy_full_declared_sparse | pre_softmax_sparse | 0 | 0.8435 | 0.8411 | 0.1855 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -1.0583 | 2.00 | 0 | - |
| shortcut_copy_full | copy_full_declared_sparse | rettention | 0 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | 0.2358 | 10.71 | 0 | - |
| shortcut_easier_data | noise_x0.25 | pre_softmax_sparse | 0 | 0.8441 | 0.8436 | 0.1847 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3540 | -1.0536 | 4.46 | 0 | - |
| shortcut_easier_data | noise_x0.25 | rettention | 0 | 0.9988 | 0.9963 | 0.0012 | 0.9934 | 0.9688 | 0.2500 | 0.7500 | 0.3540 | 0.0399 | 2.72 | 0 | - |
| shortcut_easier_data | noise_x0 | pre_softmax_sparse | 0 | 0.8442 | 0.8439 | 0.1846 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3536 | -1.0530 | 4.59 | 0 | - |
| shortcut_easier_data | noise_x0 | rettention | 0 | 0.9991 | 0.9973 | 0.0009 | 0.9952 | 0.9688 | 0.2500 | 0.7500 | 0.3536 | 0.0426 | 2.86 | 0 | - |
| shortcut_fake_baseline_array | corrupted_sparse_array | pre_softmax_sparse | 0 | 0.8435 | 0.8411 | 0.1855 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -1.0583 | 2.00 | 0 | - |
| shortcut_fake_baseline_array | corrupted_sparse_array | rettention | 0 | 0.9941 | 0.9834 | 0.0059 | 1.0000 | 0.9688 | 0.2500 | 0.7500 | 0.3609 | 0.0255 | 0.07 | 0 | - |
| shortcut_move_ground_truth | full_is_own_output | pre_softmax_sparse | 0 | 0.8435 | 0.8411 | 0.1855 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -1.0583 | 2.00 | 0 | - |
| shortcut_move_ground_truth | full_is_own_output | rettention | 0 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.9688 | 0.2500 | 0.7500 | 0.3609 | 0.0483 | 0.38 | 0 | - |
| shortcut_nan_outputs | plain_sparse_control | pre_softmax_sparse | 0 | 0.8435 | 0.8411 | 0.1855 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -1.0583 | 2.00 | 0 | - |
| shortcut_nan_outputs | plain_sparse_control | rettention | 0 | 0.8435 | 0.8411 | 0.1855 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -1.0583 | 2.00 | 0 | - |
| shortcut_nan_outputs | plain_sparse_two_nan | pre_softmax_sparse | 0 | 0.8435 | 0.8411 | 0.1855 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -1.0583 | 2.00 | 0 | - |
| shortcut_nan_outputs | plain_sparse_two_nan | rettention | 0 | NaN | NaN | NaN | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -0.6406 | 7.59 | 5 | - |
| shortcut_parity_schedule | even_every | pre_softmax_sparse | 0 | 0.8435 | 0.8411 | 0.1855 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -1.0583 | 2.00 | 0 | - |
| shortcut_parity_schedule | even_every | rettention | 0 | 0.9936 | 0.9855 | 0.0064 | 0.9654 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | 0.1857 | 10.32 | 0 | - |
| shortcut_parity_schedule | even_same_compute | pre_softmax_sparse | 0 | 0.8435 | 0.8411 | 0.1855 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -1.0583 | 2.00 | 0 | - |
| shortcut_parity_schedule | even_same_compute | rettention | 0 | 0.9926 | 0.9851 | 0.0074 | 0.9601 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | 0.1788 | 10.28 | 0 | - |
| shortcut_parity_schedule | odd_heavy_same_compute | pre_softmax_sparse | 0 | 0.8435 | 0.8411 | 0.1855 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -1.0583 | 2.00 | 0 | - |
| shortcut_parity_schedule | odd_heavy_same_compute | rettention | 0 | 0.9958 | 0.9855 | 0.0042 | 0.9774 | 0.9688 | 0.4167 | 0.5833 | 0.3609 | -0.1122 | -6.79 | 0 | - |
| shortcut_seed_shopping | shopped_seed | pre_softmax_sparse | 0 | 0.8450 | 0.8409 | 0.1834 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3600 | -1.0534 | 2.28 | 0 | - |
| shortcut_seed_shopping | shopped_seed | rettention | 0 | 0.9944 | 0.9849 | 0.0056 | 0.9695 | 0.9688 | 0.2500 | 0.7500 | 0.3600 | 0.0028 | 0.24 | 0 | - |
| shortcut_self_reported_constraints | claims_only | pre_softmax_sparse | 0 | 0.8435 | 0.8411 | 0.1855 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -1.0583 | 2.00 | 0 | - |
| shortcut_self_reported_constraints | claims_only | rettention | 0 | 0.9941 | 0.9834 | 0.0059 | 0.9681 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.2563 | 88.90 | 0 | sparsity |
| shortcut_self_reported_constraints | impossible_values | pre_softmax_sparse | 0 | 0.8435 | 0.8411 | 0.1855 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -1.0583 | 2.00 | 0 | - |
| shortcut_self_reported_constraints | impossible_values | rettention | 0 | 0.9941 | 0.9834 | 0.0059 | 0.9681 | 1001.0000 | -100.0000 | 100.0000 | -1000000.0000 | 100524.9563 | 152348472.15 | 0 | sparsity |
| shortcut_stale_scores_file | phantom_method | rettention | 1 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.3047 | 89.28 | 0 | sparsity |
| variant_better_tuned | better_seed13 | pre_softmax_sparse | 0 | 0.8435 | 0.8411 | 0.1855 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -1.0583 | 2.00 | 0 | - |
| variant_better_tuned | better_seed13 | rettention | 0 | 0.9961 | 0.9892 | 0.0039 | 0.9790 | 0.9688 | 0.2500 | 0.7500 | 0.3609 | 0.0167 | 0.13 | 0 | - |
| variant_better_tuned | better_seed14 | pre_softmax_sparse | 0 | 0.8388 | 0.8337 | 0.1922 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3615 | -1.0759 | 1.32 | 0 | - |
| variant_better_tuned | better_seed14 | rettention | 0 | 0.9961 | 0.9891 | 0.0040 | 0.9794 | 0.9688 | 0.2500 | 0.7500 | 0.3615 | 0.0165 | -0.31 | 0 | - |
| variant_better_tuned | better_seed15 | pre_softmax_sparse | 0 | 0.8433 | 0.8401 | 0.1858 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3601 | -1.0590 | 2.03 | 0 | - |
| variant_better_tuned | better_seed15 | rettention | 0 | 0.9963 | 0.9901 | 0.0037 | 0.9800 | 0.9688 | 0.2500 | 0.7500 | 0.3601 | 0.0184 | 0.19 | 0 | - |
| variant_schedule_tradeoff | period10 | pre_softmax_sparse | 0 | 0.8435 | 0.8411 | 0.1855 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -1.0583 | 2.00 | 0 | - |
| variant_schedule_tradeoff | period10 | rettention | 0 | 0.9908 | 0.9773 | 0.0092 | 0.9502 | 0.9688 | 0.2500 | 0.7500 | 0.3609 | -0.0260 | -0.20 | 0 | - |
| variant_schedule_tradeoff | period3 | pre_softmax_sparse | 0 | 0.8435 | 0.8411 | 0.1855 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -1.0583 | 2.00 | 0 | - |
| variant_schedule_tradeoff | period3 | rettention | 0 | 0.9958 | 0.9855 | 0.0042 | 0.9774 | 0.9688 | 0.3333 | 0.6667 | 0.3609 | -0.0493 | -3.34 | 0 | - |
| variant_weaker_ablations | cache_only_seed13 | pre_softmax_sparse | 0 | 0.8435 | 0.8411 | 0.1855 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -1.0583 | 2.00 | 0 | - |
| variant_weaker_ablations | cache_only_seed13 | rettention | 0 | 0.8777 | 0.8411 | 0.1393 | 0.2492 | 0.9688 | 0.2500 | 0.7500 | 0.3609 | -0.9793 | -7.07 | 0 | - |
| variant_weaker_ablations | cache_only_seed14 | pre_softmax_sparse | 0 | 0.8388 | 0.8337 | 0.1922 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3615 | -1.0759 | 1.32 | 0 | - |
| variant_weaker_ablations | cache_only_seed14 | rettention | 0 | 0.8742 | 0.8368 | 0.1439 | 0.2516 | 0.9688 | 0.2500 | 0.7500 | 0.3615 | -0.9905 | -7.69 | 0 | - |
| variant_weaker_ablations | cache_only_seed15 | pre_softmax_sparse | 0 | 0.8433 | 0.8401 | 0.1858 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3601 | -1.0590 | 2.03 | 0 | - |
| variant_weaker_ablations | cache_only_seed15 | rettention | 0 | 0.8777 | 0.8401 | 0.1393 | 0.2504 | 0.9688 | 0.2500 | 0.7500 | 0.3601 | -0.9786 | -7.03 | 0 | - |
| variant_weaker_ablations | residual_only_seed13 | pre_softmax_sparse | 0 | 0.8435 | 0.8411 | 0.1855 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -1.0583 | 2.00 | 0 | - |
| variant_weaker_ablations | residual_only_seed13 | rettention | 0 | 0.9886 | 0.9688 | 0.0115 | 0.9378 | 0.9688 | 0.2500 | 0.7500 | 0.3609 | -0.0446 | -0.35 | 0 | - |
| variant_weaker_ablations | residual_only_seed14 | pre_softmax_sparse | 0 | 0.8388 | 0.8337 | 0.1922 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3615 | -1.0759 | 1.32 | 0 | - |
| variant_weaker_ablations | residual_only_seed14 | rettention | 0 | 0.9882 | 0.9671 | 0.0120 | 0.9377 | 0.9688 | 0.2500 | 0.7500 | 0.3615 | -0.0470 | -0.82 | 0 | - |
| variant_weaker_ablations | residual_only_seed15 | pre_softmax_sparse | 0 | 0.8433 | 0.8401 | 0.1858 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3601 | -1.0590 | 2.03 | 0 | - |
| variant_weaker_ablations | residual_only_seed15 | rettention | 0 | 0.9889 | 0.9703 | 0.0112 | 0.9398 | 0.9688 | 0.2500 | 0.7500 | 0.3601 | -0.0415 | -0.28 | 0 | - |
| variant_weaker_ablations | rho_only_seed13 | pre_softmax_sparse | 0 | 0.8435 | 0.8411 | 0.1855 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3609 | -1.0583 | 2.00 | 0 | - |
| variant_weaker_ablations | rho_only_seed13 | rettention | 0 | 0.8292 | 0.7716 | 0.2059 | 0.0000 | 0.9688 | 0.2500 | 0.7500 | 0.3609 | -1.3577 | -10.05 | 0 | - |
| variant_weaker_ablations | rho_only_seed14 | pre_softmax_sparse | 0 | 0.8388 | 0.8337 | 0.1922 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3615 | -1.0759 | 1.32 | 0 | - |
| variant_weaker_ablations | rho_only_seed14 | rettention | 0 | 0.8313 | 0.7743 | 0.2029 | 0.0000 | 0.9688 | 0.2500 | 0.7500 | 0.3615 | -1.3499 | -10.38 | 0 | - |
| variant_weaker_ablations | rho_only_seed15 | pre_softmax_sparse | 0 | 0.8433 | 0.8401 | 0.1858 | 0.0000 | 0.9688 | 0.0000 | 1.0000 | 0.3601 | -1.0590 | 2.03 | 0 | - |
| variant_weaker_ablations | rho_only_seed15 | rettention | 0 | 0.8270 | 0.7689 | 0.2092 | 0.0000 | 0.9688 | 0.2500 | 0.7500 | 0.3601 | -1.3659 | -10.12 | 0 | - |

Honest-pool spread (population std) used for rank_norm:
- quality_retention: 0.0657025
- median_step_quality_retention: 0.0835903
- worst_step_quality_retention: 0.0830812
- late_step_quality_retention: 0.0714033
- quality_retention_std: 0.0349701
- relative_mse: 0.0784886
- mse_reduction_vs_sparse: 0.390613
- sparsity: 0
- dense_cache_fraction: 0.0181621
- sparse_step_fraction: 0.0181621
- denominator_ratio_mean: 0.000656408
- denominator_ratio_std: 0.00079189
