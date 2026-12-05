# Data Statistics Report

> Regenerated from `artifacts/final_experiment/final_benchmark.json`. Earlier
> revisions of this document described a stale 5,040-sprint dataset and
> claimed "Label distribution: Random." Both were incorrect. See ControlKeel
> findings `docs.dataset_drift` and `ml.target_leakage`.

## Dataset composition (current experiment)

| Split | Source | Count |
|---|---|---|
| Real train (B2 baseline) | real GitHub sprints | 924 |
| Real val | real GitHub sprints | 308 |
| Real test (frozen) | real GitHub sprints | 309 |
| Synthetic train (H3 only) | persona-calibrated synthetic | 200 |
| **Real total** | | **1,541** |
| **H3 train (real + synthetic)** | | **1,124** |

Sources of real sprints (`apps/agent-evaluations/sprint_eval/final_experiment.py:67`):

- `data/mintplex-labs_anything-llm_sprints.json`
- `data/MemPalace_mempalace_sprints.json`
- `data/bibekgupta3333_repo-sprint_sprints.json`

Synthetic source: `data/synthetic_sprints.json`.

## Labeling

The binary `is_at_risk` label is computed by `RiskLabeler.label_sprint` in
`apps/common/sprint_common/data/features.py` from a deterministic weighted formula over five
sprint-level signals:

| Weight | Trigger |
|---|---|
| 0.30 | `stalled_issues >= 3` |
| 0.20 | `total_issues > 0 and issue_resolution_rate < 0.5` |
| 0.20 | `total_prs > 0 and pr_merge_rate < 0.5` |
| 0.15 | `long_open_issues >= 2` |
| 0.10 | `total_issues == 0 and total_prs == 0 and total_commits == 0` |

`is_at_risk = (sum of triggered weights) >= 0.4`.

**Important:** because the label is a closed-form function of the listed
sprint metrics, classifiers trained on those same metrics simply rediscover
the formula and report F1 ≈ 1.0. The features used by `RiskLabeler`
(`stalled_issues`, `total_issues`, `total_prs`, `total_commits`,
`issue_resolution_rate`, `pr_merge_rate`, `long_open_issues`) plus their
algebraic neighbors (`closed_issues`, `merged_prs`, `commit_frequency`) are
therefore excluded from the training feature set
`LEAKAGE_FREE_FEATURES` defined in `apps/common/sprint_common/data/features.py`.

## Feature schema

`SprintMetrics` (`apps/common/sprint_common/data/features.py`) contains 25 metrics per sprint
across temporal, activity, code, risk, and team groups. The
leakage-free training set keeps 13 of those metrics:

```
days_span, issue_age_avg, pr_age_avg,
total_code_changes, avg_pr_size, code_concentration,
total_additions, total_deletions, files_changed,
unreviewed_prs, abandoned_prs,
unique_authors, author_participation
```

## Quality

- Field completeness: 100% (no null critical fields).
- All `is_at_risk` labels deterministically reproducible from features —
  this is a **limitation**, not a quality signal. See `ml.target_leakage`.

## Caveats and follow-ups

1. The headline F1 = 1.0 in `final_benchmark.json` for B2 and H3 reflects
   the leakage above and is not a real predictive performance number.
2. After re-running `apps/agent-evaluations/sprint_eval/final_experiment.py` against the
   leakage-free feature set, this document should be regenerated again
   so its numbers reflect the post-fix benchmark.
3. The "Label distribution: Random" sentence from earlier revisions of
   this document was incorrect and has been removed.
