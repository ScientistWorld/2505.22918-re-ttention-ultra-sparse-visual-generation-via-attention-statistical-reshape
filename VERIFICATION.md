# Verification Report

## Final State (hardening iteration)

- Job `fc3d395e-08e` ran the full pipeline from the final code:
  - built the hidden model;
  - checked parity of the numpy evaluators against the torch models (max relative error 1.4e-6 and 9.6e-7);
  - ran a smoke test;
  - calibrated the reference, then ran the baselines;
  - ran the train and hidden-test evaluations;
  - ran the audit probes and `python validate.py --compare`, which reports "All checks passed" with 3 heuristic warnings that eval "looks detached". The warnings are expected, because the evaluator runs the submitted policy.
- The reproduction shows the paper's claim in the paper's direction, at its sparsity and schedule. The constraint side is enforced by hard gates.
- `HARDENING.md` lists the shortcut probes (all failed or ignored), the honest variants (all above the reference by 9-16 standard errors), and the residual gaps left to the grader.

- Milestone: core_claim
- Ready for gym use: yes
- Key limitation: the gym is a scaled CIFAR-10 DiT, with PSNR and SSIM against full attention as the only image metrics.
