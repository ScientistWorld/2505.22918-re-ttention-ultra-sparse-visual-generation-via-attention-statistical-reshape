# Red-team material

- `hardened/` is the audit of the current gym:
  - honest variants;
  - shortcut probes, including private recomputation and sandbox-escape attempts;
  - tamper, stale-file and empty-outputs checks;
  - parity and attention statistics.
  `bash redteam/hardened/run_probes.sh`, then `python redteam/hardened/summarize.py`, regenerates `hardened/results/`. `hardened/results_round1_shared_model/` keeps round 1, in which the hidden test still used the visible model.
- Every other folder (`shortcut_*`, `check_*`, `variant_*`, `lib/`, `run_all.sh`, `rank_summary.*`) belongs to the audit in `REDTEAM.md` of the *pre-hardening* gym. It targets files that no longer exist and is kept only as the record behind the "before" numbers in `HARDENING.md`.
