# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-13 00:00] - method_runs
- Corrected the denominator-ratio implementation to match the paper's Eq. 8 using log-denominator differences.
- Submitted a container test job to regenerate benchmark artifacts and scores after the correction.

### [2026-06-13 00:00] - method_runs
- Audit found the inherited synthetic attention benchmark was insufficient for the paper's visual-generation core claim.
- Added a tiny PixArt visual-generation experiment and prepared a GPU test submission to validate it in the container.

### [2026-06-13 00:00] - method_runs
- Job `a286b818-d60` validated the corrected attention benchmark but failed in tiny PixArt setup with `Invalid sample size`.
- Disabled PixArt resolution binning for the tiny checkpoint and resubmitted the visual validation job.

### [2026-06-13 00:00] - method_runs
- Job `77935a93-1eb` failed during the intermediate evaluator call due to a stale visual-output directory without image artifacts.
- Made evaluation robust to absent PixArt artifacts before resubmitting.

### [2026-06-13 00:00] - method_runs
- Job `eb22eec8-2c5` reached tiny PixArt generation and wrote full/sparse images.
- Restricted the Re-ttention patch to denoising by decoding latent outputs after leaving the patched attention context.

### [2026-06-13 00:00] - method_runs
- Job `095be8b7-0e7` completed the packaged reproduction and validation scripts.
- The attention-level experiment supports the method, but the tiny PixArt image metric was non-discriminative, so latent-space visual metrics were added before restoring `core_claim`.

### [2026-06-13 00:00] - method_runs
- Job `b7caf443-1e8` completed and showed the 12-step tiny PixArt latent metric is discriminative.
- Re-ttention underperformed plain sparse attention on that visual smoke test, so the tiny-model cache period was reduced from 5 to 2 before the next run.

## Stop Justification
- Not stopping yet; continuing audit and validation from the reset `method_runs` milestone.
