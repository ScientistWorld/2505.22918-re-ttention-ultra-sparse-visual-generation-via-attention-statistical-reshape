# Audit round 1 (job 1978f21d-9ab): hidden test on the visible model

Results of the first hardened design, where the hidden test sampled from the
same frozen DiT that is visible in `eval/model/`. Kept as the "before" record
for `HARDENING.md`: the reference, baselines and variants were scored on that
shared model. The final gym scores the hidden test on a separately trained
model (`eval/test/model/`); see `../results/` for the final audit.
