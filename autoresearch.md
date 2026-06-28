# No3LM Autoresearch Log

Objective: tune the NoThreeLM pipeline so it uses proper train/validation/test splits and generalizes beyond n=10, with n=11 as the first held-out target.

Metric priority:
1. n=11 held-out generation valid rate, higher is better.
2. n=11 max valid-prefix points under strict collinearity masking, higher is better.
3. Held-out validation/test next-token loss, lower is better.

Environment: local macOS with MPS when available.

Current approach:
- PatternBoost full-solution pretraining on configurable training sizes.
- Known-solution supervised fine-tuning with held-out validation/test splits.
- Strict verifier-backed decoding with `permutation_collinearity` masks.

Runs:
- `outputs/generalization_smoke`: tiny correctness run. Not a result claim.
- `outputs/generalization_run_001`: 200 PB pretrain + 500 known finetune. Plain decoding failed; beam 32 solved n=10/n=12 but not n=11.
- `outputs/generalization_run_002_strict_n11_holdout`: 500 PB pretrain + 2000 known finetune, n=11 excluded from training. Beam 128 solved n=10 and n=12, but n=11 only reached 20/22; validation/test loss worsened. Rejected as "more steps alone" direction.
- `outputs/generalization_run_003_n11_train_split`: n=11 included in train split with n=11 test held out. Beam 256 solved n=11 but only produced training signatures; beam 1024 produced 14 valid n=11 solutions, including one held-out test signature at rank 11.
- `outputs/generalization_run_004_n11_augmented`: D4 + A/B augmentation lowered held-out loss, but beam 256 still stopped at 21/22 for n=11 and 23/24 for n=12. Rejected as insufficient by itself.
- `outputs/generalization_rl_smoke`: tiny full-pipeline plumbing check. PatternBoost, SFT, RL, and split-aware generation metrics all ran end to end.
- `outputs/generalization_run_005_full_pipeline_light_rl`: full pipeline with conservative REINFORCE. RL rollouts never reached valid samples, but beam1024 n=11 returned 10 valid candidates with 2 held-out test signatures. Mixed result; keep the plumbing, tune RL objective before longer runs.
- `outputs/generalization_pipeline_v2_smoke`: prefix-pretraining + known-solution CE + KL-anchored RL smoke. Initial KL implementation produced NaNs; fixed with finite masked KL and rollback guards. Current smoke has finite val/test and applied RL updates.
- `outputs/generalization_run_006_prefix_no_rl_baseline`: PatternBoost prefix/full warm-up plus known perfect-solution CE, no RL. Lowered val/test loss, but n=11 beam1024 returned only 3 valid candidates and all were train signatures. Rejected as a generalization improvement over run 003.
