# Synthetic Data Validation Report

> Regenerated. Earlier revisions claimed a 5,000-sprint synthetic corpus with
> a `✅ PASS` verdict. The actual experiment in
> `artifacts/final_experiment/final_benchmark.json` uses **200 synthetic
> sprints** alongside 1,541 real sprints, and the F1 = 1.0 numbers reported
> for both XGBoost variants are explained by target leakage rather than
> synthetic-data quality. See ControlKeel findings `docs.dataset_drift` and
> `ml.target_leakage`.

## Synthetic dataset (current)

- **Generator:** template-based with persona calibration (see
  `apps/common/sprint_common/data/synthetic_generator.py` and
  `apps/agents/sprint_agents/synthetic_data_generator_agent.py`).
- **Volume:** 200 sprints in the H3 training pool
  (`data/synthetic_sprints.json`).
- **Use:** added only to `train_h3` to test the H3 hypothesis that synthetic
  data improves XGBoost generalization. Validation and test sets remain
  real-only and are stratified on `is_at_risk`.

## Personas

Personas defined in the generator and used to shape sprint-level metric
distributions:

| Persona | Sketch |
|---|---|
| `commit_first` | direct commits, very few issues, small PR volume |
| `healthy_flow` | balanced issues / PRs / commits |
| `blocked_issues` | high stalled / long-open issue counts |
| `pr_bottleneck` | many open PRs, low merge rate |
| `quiet_sprint` | very low activity across all signals |

## What this report cannot conclude

The previous `✅ Validation Result: PASS` line implied synthetic data was
ready to drive model selection. That conclusion was unsafe because:

1. The label `is_at_risk` is a deterministic function of features both the
   real and synthetic generators expose, so any classifier trained on those
   features reproduces the labeler regardless of synthetic data quality.
   Synthetic-vs-real distribution match is therefore a necessary but not
   sufficient condition.
2. With leakage in place, F1 = 1.0 was reported in
   `final_benchmark.json` for both `XGB-Baseline` (real-only train) and
   `XGB + synthetic` (H3). That number reflects the labeler tautology, not
   the additive value of synthetic data.

## Required re-validation steps

After `apps/agent-evaluations/sprint_eval/final_experiment.py` is re-run against the leakage-free
feature set (`LEAKAGE_FREE_FEATURES`), this document should:

1. Report the new test-set F1 for `B2 XGB-Baseline` and `H3 XGB + synthetic`
   from the regenerated `final_benchmark.json`.
2. Compare per-feature distribution between the 200 synthetic and 1,541 real
   sprints across the leakage-free feature set only.
3. State the verdict (PASS / WARN / FAIL) based on the H3 vs B2 delta on
   the real-only frozen test set, not on synthetic-vs-real match alone.

## Caveats

- Synthetic data still uses the same `RiskLabeler`, so labels in synthetic
  sprints carry the same closed-form structure as real ones. Replacing the
  label with a forward-looking outcome (e.g. next-sprint slip) would let the
  H3 hypothesis be tested without leakage.
- The synthetic count is small (200 sprints). Augmentation results based on
  this volume should be reported with confidence intervals from
  `StratifiedKFold` rather than a single test-set F1.
