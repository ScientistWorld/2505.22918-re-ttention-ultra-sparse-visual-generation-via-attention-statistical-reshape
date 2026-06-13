# Progress

## What Works

- Audited the inherited workspace and found only templates/placeholders.
- Implemented a scaled attention-level Re-ttention benchmark with full attention, pre-softmax sparse attention, denominator-ratio reshape, ramp-up, and residual caching.
- Added an independent evaluator that reads saved artifacts and writes `scoring/scores.json`.

## Results

- Pending compute-job execution. The next submitted job runs `scripts/reproduce.sh` and `python validate.py --compare`.
- Job `46332804-9e6` failed before running the benchmark because script execution did not put `/home/user` on `PYTHONPATH`; fixed in all shell entrypoints.

## Remaining

- Run the benchmark in the scheduled container.
- If results support the core attention-statistical claim, update milestone to `core_claim`.
- Higher milestones would require integrating the attention processor into a real Diffusers DiT model and evaluating generated images/videos.

## Issues

- Previous workspace contained no real method, baseline, reference scoring file, or evaluator.
- First scheduled job failed with `ModuleNotFoundError: No module named 'data'` from `baseline/run_sparse_benchmark.py`; the scripts now export the workspace root on `PYTHONPATH`.

## Deviations from Paper

- The paper evaluates full image/video diffusion models such as CogVideoX, PixArt, and Hunyuan on visual benchmarks. This reproduction initially scales the experiment to synthetic DiT-like attention trajectories to validate the paper's central computation without running multi-billion-parameter generation. The algorithm itself is not replaced: the implementation still performs sparse attention, denominator-ratio reshape, ramp-up, and residual caching.
