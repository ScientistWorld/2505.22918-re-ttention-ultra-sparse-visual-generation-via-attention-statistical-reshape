# Evaluation

## Metrics

The paper reports visual-generation quality and similarity to full attention. For video, it uses PSNR, SSIM, LPIPS, VBench Image Quality, and VBench Subject Consistency. For images, it uses GenEval, HPSv2, LPIPS, ImageReward, and CLIP score.

This scaled reproduction evaluates the same core requirement at the attention-output level. The primary metric is `quality_retention = 1 / (1 + relative_mse)`, where relative MSE compares an accelerated attention output to the full-attention output. It also reports the achieved attention sparsity and the improvement over ordinary sparse attention.

## Baselines and Targets

The main baseline is ordinary pre-softmax sparse attention under the same static mask and sparsity. A good result should substantially reduce relative MSE versus this baseline while keeping sparsity near the high-sparsity regime emphasized by the paper.

## Evaluation Protocol

Run the method and baseline with the same generated attention trajectories, mask density, seed list, sequence length, and number of denoising steps. The default automated benchmark uses the validated single-seed setting recorded in `scoring/scores.json`; the runners also accept a comma-separated seed list for future multi-trajectory extensions. The evaluator must read saved artifacts and must not import a method implementation.
