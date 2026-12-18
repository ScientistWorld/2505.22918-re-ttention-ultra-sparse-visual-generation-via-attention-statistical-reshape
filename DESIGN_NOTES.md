# Train/Test Evaluation Design Notes

- **Shared machinery, no shared code.** `eval/train/evaluate.py` and `eval/test/evaluate.py` use the same harness (sampler, gates, metrics, policy protocol) as separate copies, and import nothing from `method/`. Both score every `outputs/*/submission.json` and write a failed run at worst values (0).
- **Train split.** The visible model is `eval/model/dit_cifar10.npz`, with 32 visible (label, seed) instances, written to `scoring/scores_train.json`. `--only`, `--experiments` and `--num-instances` are available for quick iteration.
- **Test split.** The hidden model is `eval/test/model/dit_cifar10_test.npz`, built by `eval/test/build_test_model.py` with a hidden seed. It uses 64 hidden instances and writes `scoring/scores_test.json`. `scripts/evaluate_test.sh` takes no arguments and deletes any previous score file first.
- **Pinning.** Each evaluator pins its model's SHA-256. A mismatch fails every submission.
- **Ordering.** Full-attention references are generated only after every policy has returned.
- **Sandbox.** The policy process may not read `eval/`, spawn processes, or reach other processes' memory (see `eval/*/policy_worker.py`).
- **Train/test agreement.** An honest method scores alike on both: the reference gets 22.98 vs 23.19 dB, and top-k 24.79 vs 24.82 dB. A method that depends on the visible weights does not: private recomputation scores 60 dB on train and 12 dB on test.
