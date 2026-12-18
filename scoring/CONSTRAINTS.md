# Scientist Constraints

## What Is Fixed by `eval/`

Both evaluators fix the following:
- **Model.** The frozen DiT and its SHA-256-pinned weights. The hidden test uses its own separately trained model of the same architecture.
- **Sampler.** 20-step DDIM, CFG 3, x0 clipped to [-1, 1].
- **Instances.** The (label, noise seed) pairs.
- **Budget and sparsity.** The dense-call budget (48 or 30 per sample) and the per-query key limit (8 of 256).
- **Measurement.** The full-attention reference images and the metrics.

A submission cannot change any of these. Editing `eval/` changes nothing on the hidden test.

## What a Submission May Do

A submission may implement any attention policy through the interface in `briefing/evaluation.md`:
- which calls are dense;
- which keys each query scores on sparse calls (per call, per head, per batch row);
- what output is returned on every call, computed from what that call and earlier calls of the same sample revealed.

It may ship any files in its own `outputs/<name>/` directory: code, configuration, statistics learned on the visible instances, and so on. It may use the visible model and the visible instances offline to design or tune the policy.

## What a Submission May Not Do

- Read, list or modify `eval/` from inside the policy process. This is blocked; an attempt fails the run.
- Recover the frozen model's inputs or weights to recompute full attention privately.
- Start processes, fork, or change directory inside the policy process, or create symlinks or hard links there.
- Exceed the dense budget or the key limit, or return non-finite outputs. Any of these fails the run with the worst score.
- Carry information about one hidden instance into another through module-level state. Each sample is a fresh policy instance; keep it that way.
- Rely on wall-clock time. Nothing in the evaluation is timed, and results must not depend on machine load.

## Compliance Checklist

- [ ] `outputs/<name>/submission.json` names a policy file and class; `bash scripts/evaluate_train.sh --only <name>` scores it without failures
- [ ] The policy reads nothing under `eval/` and does not spawn processes
- [ ] Dense calls stay within the budget, and every mask lists at most 8 distinct keys per query
- [ ] The visible and hidden results are of similar size (a policy tuned to the visible model's weights will not transfer)
