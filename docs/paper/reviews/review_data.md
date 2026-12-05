# Data & Methodology Audit — repo-sprint (sprint risk prediction)

Audit date: 2026-12-05. Read-only on the project. All verification scripts and outputs live in the scratchpad
(`inspect_data.py`, `chroma_extract.py`, `analysis.py`, `analysis_out*.txt`, `fe_copy.py`, `fe_head.py`).
Chroma was read via `sqlite3 ... ?mode=ro&immutable=1`; `final_experiment.py` was run from a copy with `ROOT`/`OUT` redirected so no project artifact was touched.

---

## 0. TL;DR

1. **The "5,040 sprints / 99.2% synthetic / golang+k8s+linux / random labels" dataset no longer exists.** No golang/kubernetes/linux data is anywhere in `data/` or `chroma_db/`. The working-tree `docs/data_statistics.md` has already been rewritten (uncommitted) to say 1,541 real + 200 synthetic, but the slides, mid-report and poster still quote the 5,040 / 5,000 / 46-sprint figures.
2. **The "random labels" claim is wrong in the opposite direction.** Labels are **not random**. On every dataset version, `RiskLabeler.label_sprint(metrics)` reproduces `is_at_risk` exactly (100%: 81/81 JSON real, 200/200 synthetic, 1,541/1,541 Chroma). The label is a closed-form function of the model inputs, so XGBoost scoring F1 = 1.000 is circular. It shows nothing about prediction.
3. **There are at least five mutually inconsistent dataset versions** behind the reported numbers (see §1.3). The headline artifact `final_benchmark.json` (1,541 real, 17 repos, ChromaDB) was produced by **`final_experiment.ipynb`, not `final_experiment.py`**. The `.py` loads 81 real sprints from 3 JSON files, and the uncommitted version **crashes** (`KeyError: 'stalled_issues'`).
4. **The headline "Agentic F1 = 0.857" comes from n = 8 sprints** (95% CI for accuracy 7/8 is [0.47, 1.00]). It uses a hand-set `AG_HEALTH_CUTOFF=55`; with the system's own `health_status`, all 8 are "at_risk" (F1 0.667, acc 0.50). Its `health_score` is a fixed formula in which 22% weight comes directly from the label-deriving rates. The RAG prompt also **contains the `is_at_risk` labels of neighbouring sprints from the same repo, future sprints included**.
5. **The per-run "F1" in `artifacts/runs/*.json` is not a classification F1 at all.** Since 22 Apr it is the harmonic mean of the input sprint's `pr_merge_rate` and `issue_resolution_rate`. Before that it was the LLM's `confidence_score` or a *simulated* LoRA "+0.07". The poster's "multi-agent + RAG achieved F1 = 0.85 (Apr 2)" is `run_metrics_20260402_145652.json` → `f1_score: 85.0`, which is this proxy.
6. **The labels also leak time.** Issue/PR `state` is the state *at scrape time*, not at sprint end. So the at-risk rate rises steadily with recency (oldest within-repo quintile 8% → newest 53%), and "at-risk" partly means "recent".

---

## 1. Actual dataset numbers vs docs

### 1.1 What is actually on disk

| Source | File | Sprints | Positive (at-risk) | Date range | Notes |
|---|---|---|---|---|---|
| Real | `data/mintplex-labs_anything-llm_sprints.json` (274 MB) | 76 | 43 (56.6%) | 2023-06-08 → 2026-04-18 | |
| Real | `data/MemPalace_mempalace_sprints.json` | 1 | 1 | 2026-04-07 | |
| Real | `data/bibekgupta3333_repo-sprint_sprints.json` | 4 | 0 | 2026-02 → 2026-04 | the author's own repo |
| **Real JSON total** | | **81** | **44 (54.3%)** | | what `final_experiment.py` uses |
| Synthetic | `data/synthetic_sprints.json` | **200** | 135 (67.5%) | n/a | personas: active 85, refactor 32, blocked 30, release 30, quiet 23 |
| Real (Chroma) | `chroma_db/chroma.sqlite3`, collection `sprint_documents`, `type=sprint_summary` | **1,541** | **540 (35.0%)** | 2013 → 2026 | 17 repos; what `final_experiment.ipynb` / `final_benchmark.json` use |

Chroma per-repo breakdown (count, positive rate):
badges/shields 342 (0.11) · Genymobile/scrcpy 217 (0.82) · coder/code-server 189 (0.12) · arp242/goatcounter 172 (0.00) · zed-industries/zed 134 (0.51) · langgenius/dify 76 (0.20) · mintplex-labs/anything-llm 76 (0.57) · astral-sh/uv 66 (0.89) · open-webui 66 (0.36) · infiniflow/ragflow 61 (0.80) · firecrawl 52 (0.15) · modelcontextprotocol/servers 36 (0.86) · punkpeye/awesome-mcp-servers 36 (0.06) · browser-use 9 (0.00) · piotrski/agent-react-devtools 4 · bibekgupta3333/repo-sprint 4 · MemPalace 1.
The per-repo positive rate runs from 0% to 89%, so the repo ID alone is a strong label predictor.

Chroma also holds 278,877 entity docs (112,748 commits, 86,211 PRs, 79,918 issues), which matches the slide's "278 877". The Chroma sprint_summary metadata carries only 12 metrics. `long_open_issues` and 11 of the 13 "leakage-free" features are **not stored**.

Split actually used by the notebook: `train_test_split(test_size=0.40)` then 50/50, giving **60/20/20** (924/308/309). The slides say "70/15/15"; the 2024-era docs say "80/10/10".

### 1.2 Mismatches with docs

| Claim | Where | Reality |
|---|---|---|
| 5,040 sprints, 5,000 synthetic (99.2%), 40 real | committed `docs/data_statistics.md`, `mid-report/main.tex:117,159`, `docs/proposal/poster.md:19,27` | No such data on disk. Max synthetic file is 200 sprints. |
| Real data = golang/go (22), kubernetes (16), linux (8) = 46 sprints | committed `data_statistics.md`, poster:26 | None of these repos exist in `data/` or Chroma. |
| "Label distribution: Random" | committed `data_statistics.md` | False. The label is deterministic (100% reproducible by `RiskLabeler`). |
| 79.8% / 20.2% class balance | committed doc, mid-report:159 | 65% / 35% (Chroma), 46% / 54% (JSON real), 32.5% / 67.5% (synthetic). |
| 1,541 real + **5,000** synthetic, 6,541 pool | `PRESENTATION_SLIDES.md:22,154-156` | Benchmark used **200** synthetic (n_h3_train 1,124 = 924 + 200). |
| "18 features" | slides, mid-report | Schema has 25 metrics. The notebook model used 12 (with `long_open_issues` silently 0, since it is absent from Chroma). |
| Golang/go "anchor, 475 sprints" for synthetic calibration | slides:240, 643 | `auto_calibrate_personas()` reads `data/*_sprints.json`, i.e. the 81 sprints (the notebook prints "Auto-calibrated from 81 real sprints (3 file(s))"). |
| KS realism "8/15 metrics pass" | slides:248, 253, 423 | No artifact. Re-run: **1/24 metrics pass** (only the constant `days_span`). A real-vs-synthetic classifier on the 13 leakage-free features separates them with AUC **0.995**. |
| Threshold 0.40 "produces near-50/50 split" | slides:636 | 35% positive on Chroma. |
| Personas commit_first / healthy_flow / blocked_issues / pr_bottleneck / quiet_sprint | `docs/synthetic_data_validation.md` (working tree) | The file has active / refactor / blocked / release / quiet. |
| Slide 7 label formula (irr < 0.4 → 0.15, commit_frequency < 1.0 → 0.20) | slides:201-223 | This is the **B1 heuristic in the notebook**, not `RiskLabeler`. The real labeler uses irr < 0.5 → 0.20, pmr < 0.5 → 0.20, no-activity → 0.10 and has no commit-frequency term. |
| `chromadb_summary.json` n_sprints = 344 | artifacts | Counts unique `sprint_id` strings, which collide across repos. There are 1,541 sprint summaries. |

### 1.3 Dataset versions behind reported numbers (none reproducible end-to-end from today's tree)

| Version | Real | Synthetic | Test n | Used by | Reproducible now? |
|---|---|---|---|---|---|
| V1 | 40–46 (golang/k8s/linux) | 5,000 | 504 | committed data_statistics.md, poster | No, data gone |
| V2 | 76 | 177 | 19 | mid-report (XGB F1 0.933, LLM F1 0.182) | No |
| V3 | ~1,978 ("21 repos") | 1,000 | 298 | `baseline.ipynb`, `data/models/m5_benchmark.json`, slide B4 row | No: `data/training/` does not exist |
| V4 | 1,541 (Chroma, 17 repos) | 200 | 309 | `final_experiment.ipynb` → `final_benchmark.json` (headline) | Yes if Ollama is present (LLM part) |
| V5 | 81 (3 JSON files) | 200 | 17 | `notebooks/final_experiment.py` | Committed: yes. Working tree: **crashes** |

---

## 2. Synthetic generation and label circularity

**Generator** (`src/data/synthetic_generator.py`, `_generate_metrics`, lines 691–936):
- Each metric is drawn **independently** from the empirical marginal of the real sprints (`random.choice(empirical[key])`), with persona ranges for commits/PRs. The **joint** structure of real data is not preserved. For example, real data always has `stalled_issues == open issues`; synthetic matches this in only 12.5% of rows.
- `issue_age_avg ~ U(2,10)`, `pr_age_avg ~ U(1,7)`, `author_participation ~ U(0.5,1)`, `days_span = 13`. On real data, `issue_age_avg` and `pr_age_avg` are **always 0** (the raw items have no `age` field, a FeatureExtractor bug), so these features identify synthetic rows perfectly.
- `long_open = stalled` by construction, and `abandoned = randint(...)` is unrelated to the real definition.
- Labels: `risk_label = RiskLabeler.label_sprint(metrics)`, the same deterministic rule.
- Calibration reads **all** real `*_sprints.json`, including the sprints later used as test. This is mild test-set contamination for H3 in V5. It is irrelevant to V4 (Chroma), which is a different population, and that makes "calibrated against real data" unrepresentative of the test repos.

**Labels are a deterministic function of the features (verified):**
- `RiskLabeler` (`src/data/features.py:268`): 0.30·[stalled ≥ 3] + 0.20·[issues > 0 ∧ irr < 0.5] + 0.20·[prs > 0 ∧ pmr < 0.5] + 0.15·[long_open ≥ 2] + 0.10·[no activity] ≥ 0.4.
- In `FeatureExtractor`, `stalled_issues` and `long_open_issues` are **the same quantity** (count of issues currently open). Every "stalled ≥ 3" sprint is therefore automatically at risk (0.30 + 0.15 = 0.45). The label effectively reduces to "≥ 3 open issues, or two of {low resolution, low merge, ≥ 2 open issues}".
- Reproduction rate: **100%** on real-JSON (81), synthetic (200) and Chroma (1,541).
- A depth-3 decision tree on the notebook features gets **test acc = 1.000** on the frozen 309. The split is `stalled_issues > 2.5 → at-risk`, plus one `unreviewed_prs` branch.
- XGBoost with **leave-repo-out** CV on the same features still gets AUC 0.999 / F1 0.999. Cross-repo generalisation is therefore also meaningless under this label.

**Residual leakage in the new `LEAKAGE_FREE_FEATURES` (uncommitted):**
- `abandoned_prs` is computed as "closed and `not p.get('merged')`", but raw PRs have no `merged` key. So **abandoned = all closed PRs, including merged ones**. On all 81 real sprints `abandoned + unreviewed == total_prs` exactly, so the label input `total_prs` is fully recoverable from two "leakage-free" features.
- Three of the 13 "leakage-free" features are constant or dead on real data (`days_span`, `issue_age_avg`, `pr_age_avg`).
- Even so, on real-JSON (n = 81) a 5-fold XGB with leakage-free features gets AUC 0.89, driven by `unique_authors` (single-feature AUC 0.86). This is most likely a **recency confound** (see below), not sprint-health signal.

**Temporal leakage in the label itself:** `SprintPreprocessor` assigns items to sprints by `created_at`, and `FeatureExtractor` reads `state` as of scrape time. A sprint from 2023 has had 3 years for its issues to close, while last month's sprint has not. Evidence:
- Chroma positive rate by within-repo recency quintile: **0.08 → 0.27 → 0.40 → 0.45 → 0.53**.
- anything-llm: first half 29% at-risk, second half 84%. Spearman(time, label) = 0.56 (p = 1e-7). Spearman(time, issue_resolution_rate) = −0.78.

The raw data has `closed_at` and `merged_at`, so point-in-time labels are a cheap fix (§5).

---

## 3. Experiments actually run, and every reported number

### 3.1 Experiments

| ID | What | Data | Test n | Code |
|---|---|---|---|---|
| B1 | Hand-written rule. **Not** the labeler: different weights, and it reads `long_open_issues` = 0 from Chroma | V4 | 309 | ipynb cell 7 |
| B2 | XGBoost, GridSearchCV 5-fold, real-only train | V4 | 309 | ipynb cell 9 |
| H3/B3 | XGBoost, real + 200 synthetic | V4 | 309 | ipynb cell 9 |
| B4 | Zero-shot llama3 (T = 0) via Ollama | **V3** (skipped in V4: "Ollama available: False") | 298 | baseline.ipynb cell 14 |
| AG | LangGraph MasterOrchestrator, qwen3:0.6b (default T = 0.7), 4 + 4 balanced sample | V4 | **8** | ipynb cell 15 |
| AG-trial | Lightweight multi-agent chain | V3 | 30 | baseline.ipynb cell 34 |
| Ops | 63 `run_metrics_*.json` (latency, parse, fallback, citation "quality") | live UI runs, unknown repos/sprints, no ground truth | n/a | `metrics_logger.py` |
| Research harness | 5 "objectives", strict mode | dataset_size 1–10 each | n/a | `artifacts/research/*.json` |

There is **no** RAG vs no-RAG ablation, no logistic-regression baseline, no temporal split, no repeated seeds, and no CI or significance test on any headline number. The only bootstrap is in `m5_benchmark.json`, on a 0-vs-0 difference.

### 3.2 Table of every reported number and its backing

| # | Number | Claimed in | Backing artifact | Status |
|---|---|---|---|---|
| 1 | B1 F1 0.543 / macro 0.671 / acc 0.722 (P 0.638, R 0.472) | slides:287, results_table.csv | `artifacts/final_experiment/final_benchmark.json` (ipynb, V4) | Backed. Reproduced (0.543). Mislabelled as "oracle"/"floor": it is a **different** rule from the labeler. The true labeler scores 1.000. |
| 2 | B2 XGB F1/acc/AUC 1.000; CV F1 0.998 ± 0.003 | slides:288, final_benchmark.json | same | Backed but **circular** (label = f(features)). |
| 3 | H3 XGB 1.000; CV 0.994 ± 0.009; "Δ ≈ 0, RQ3 confirmed" | slides:289 | same | Backed but circular. Δ = 0 is forced by the ceiling, so it **cannot** confirm RQ3. |
| 4 | B4 LLM zero-shot F1 0.60 / macro 0.73 / acc 0.79 | slides:290 ("on n = 309") | `notebooks/baseline.ipynb` cell 14 output (V3, **n = 298**, different repos and labels) | **Mis-sourced.** It is not on the n = 309 set, so it cannot sit in the same table. No JSON artifact. |
| 5 | AG F1 0.857 / macro 0.873 / acc 0.875, P 1.0, R 0.75 | slides:23, 25, 291; headline | `final_benchmark.json`, `agentic_predictions.csv` (8 rows) | Backed, but n = 8, cutoff 55 set by hand, and labels of neighbours in the prompt. 95% CI acc [0.47, 1.00], F1 bootstrap [0.40, 1.00]. |
| 6 | "AG baseline 0.667 → 0.857, 31-point lift" | slides:126, 305, 310 | No artifact for the 0.667 run | Unbacked. 0.667 is exactly the F1 of "predict all positive" on a 4/4 slice. "31 points" is 0.857 − 0.543 (vs B1), not vs 0.667. |
| 7 | AG median latency ≈ 40 s; LLM-source rate 1.0 | slides:423 | `final_benchmark.json` (40.02 s) | Backed (n = 8). |
| 8 | Demo: health 62/100, p(at-risk) 0.75, latency 12.5 s, 5 risks, 6 recs (4 cited), "cites PR #2184" | slides:390-408 | Searched `artifacts/inference_history/*.json` and `artifacts/runs/*.json` | **No matching run.** No health_score 62, no 12.5 s latency (12.5385 found only as a synthetic sprint's `commit_frequency`). |
| 9 | Synthetic KS 8/15 pass | slides:248, 423 | none | **Unbacked.** Re-run gives 1/24. |
| 10 | 5,000 synthetic = "budget where more stopped changing validation F1" | slides:647 | none | **Unbacked.** Validation F1 is pinned at 1.0 anyway. |
| 11 | top-k = 8 "empirical sweet spot" | slides:668 | none | Unbacked. |
| 12 | "Without retrieval the LLM invents URLs; with retrieval every citation matches" | slides:459, 672 | none (no ablation). `citation_quality.score` = fraction of non-empty strings | Unbacked. The metric does not measure grounding. |
| 13 | 17 repos / 1,541 sprints / 278,877 entity docs | slides:22, 154 | Chroma sqlite (verified) | Backed. |
| 14 | 5,040 / 5,000 / 40 real / 79.8–20.2 / 46 sprints / 1,578 docs | committed data_statistics.md, poster, mid-report | none | **Unbacked / stale.** |
| 15 | XGB F1 0.933 (P 1.0, R 0.875, AUC 1.0/0.972), LLM F1 0.182, n = 19 | mid-report:326-341 | none (m5_benchmark.json was overwritten with V3 1.0s) | **Unbacked / stale.** |
| 16 | m5: XGB 1.0 on n = 298; CV 0.9975 ± 0.003 / 0.9926 ± 0.007; bootstrap CI of Δ [0, 0] | `data/models/m5_benchmark.json` | baseline.ipynb outputs | Backed but circular. The notebook also prints a stale "misclassified 1/19" cell (exec-order artifact). |
| 17 | AG-trial n = 30: acc 0.767, P 0.80, R 0.40, F1 0.533 | baseline.ipynb cell 34 | notebook output only | Backed (V3), never reported. Worth noting: it is **worse** than zero-shot llama3. |
| 18 | "Multi-agent + RAG achieved F1 = 0.85 (Apr 2, 2026)" | poster.md:384 | `run_metrics_20260402_145652.json` → `f1_score: 85.0` | **Not a classification F1**: it is the LoRA tracker / LLM-confidence proxy. |
| 19 | Per-run agentic "F1" median 0.75 (all) / 0.90 (last 10); citation 1.00 | `final_experiment.py` output | `artifacts/runs/*.json` (63 files) | Not a prediction metric (harmonic mean of the input's merge and resolution rates, or a confidence proxy). Values like 2.0 and 85.0 are silently divided by 100. |
| 20 | Research harness 5/5 objectives pass, Wilson CI [0.566, 1.0], realism_score 1.0, synthetic_count 1000, LoRA F1 0.80 → 0.87 | `artifacts/research/*.json` | yes | Backed, but dataset_size 1–10 per objective. LoRA is **`_simulate_lora_training`** (hard-coded +0.07, loss 0.25/0.28). Cite none of it as evidence. |
| 21 | "34% of failures are cross-repository" | slides Q&A | literature | Cited, not measured (the slides say so). Fine. |
| 22 | README "11-agent" vs working-tree "10 classes / 12 nodes" | README, slides | code | Inconsistent count across docs. |
| 23 | Feature-importance plots / "Top 5 features" | ipynb cell 22, baseline cell 11 | png | **Bug:** all gains print 0.000 because the model was fit on numpy arrays (keys f0..fN), then reindexed by name. The plots are empty. |

---

## 4. Methodological flaws (ranked by severity)

1. **Circular target.** The label is a deterministic rule over the inputs, so every supervised number (B2, H3, CV, m5, mid-report) measures rule recovery. Leave-repo-out does not help (AUC 0.999). The working-tree fix drops the label inputs, but residual leakage remains (abandoned + unreviewed = total_prs), the `.py` now crashes, and Chroma lacks the leakage-free features, so V4 cannot be re-run with them.
2. **Label measured at scrape time (look-ahead).** Item `state` is current state, not end-of-sprint state. Recent sprints are systematically "at risk" (8% → 53% across recency quintiles). Any model that can sense recency (`unique_authors`, churn, repo growth) looks predictive.
3. **Random row-level split over time-series and repo-clustered data.** Neighbouring sprints of the same repo land in train and test. Label persistence is high: P(next at-risk | at-risk) = 0.83 vs 0.10, and the persistence baseline gets F1 0.825. Repo base rates range 0–89%.
4. **AG evaluation.**
   - n = 8.
   - Decision cutoff (55) chosen by hand after seeing the default bins label everything "at_risk".
   - `health_score` = 0.22·mean(irr, pmr) + 0.15·commit_freq/3 + 0.28·LLM completion + … The deterministic part is built from the very label-deriving inputs seeded in `_features_from_row`.
   - Retrieval is repo-scoped and injects neighbours' `risk_score` / `is_at_risk` (`agents.py:356`, `tools.py:927`). The `sprint_summary` text itself ends with "Risk score: …, at-risk: True/False". Neighbours include **future and test** sprints. This is kNN label leakage.
   - Issue/PR/commit fetch was skipped for all 8 ("non-local repo"), so the "RAG + citation" path was not exercised on the reported slice.
   - With n = 8, `health_score` alone separates the classes perfectly (AUC 1.0), so cutoffs anywhere in (55.4, 59.0) would give F1 = 1.0. The reported number depends on the cutoff.
5. **Apples-to-oranges results table.** B4 (n = 298, V3), AG (n = 8, V4) and B1/B2/H3 (n = 309, V4) appear in one table as if they shared a test set. The slide claim "AG (0.6B) beats B4 (Llama-3-8B)" is unsupported.
6. **No uncertainty quantification.** No CIs, no repeated seeds, no McNemar or paired bootstrap. The only "statistical" artifacts are a bootstrap on 0-vs-0 and a Wilson CI over 5 self-graded objectives.
7. **LLM nondeterminism.** qwen3:0.6b runs at default `temperature=0.7` (`llm_config.py:17,159`), with a single run per sprint and no seed. The 63 run files have no model name, repo, sprint ID or ground truth recorded.
8. **Small model.** qwen3:0.6b. The AG-trial on n = 30 (F1 0.533) underperformed llama3 zero-shot (0.604). Report it.
9. **LLM output quality is not evaluated.** "Citation quality" = share of non-empty strings, and parse success is 100% by construction (fallback). There is no faithfulness check (does PR #N support the claim?), no human rating, and no RAG/no-RAG ablation, yet RQ1 and RQ4 rest on exactly this.
10. **Synthetic data is unrealistic and its effect is untestable.** 1/24 KS pass, discriminator AUC 0.995. There are only 200 rows, the H3 delta is ceiling-pinned, and the "cold-start coverage" benefit has no measurement.
11. **Feature-engineering bugs.** `stalled_issues ≡ long_open_issues`, `abandoned_prs` counts merged PRs, `issue_age_avg` / `pr_age_avg` always 0 on real data, `days_span` constant 13 (windows are 14 days), and empty feature-importance plots.
12. **Reproducibility.** `ROOT = Path("..")` means the script only works from `notebooks/`. The headline artifact comes from the `.ipynb` (Chroma source), not the `.py` the docs cite. `data/training/` (needed by baseline.ipynb) is missing. The simulated LoRA agent sits inside the evaluated pipeline.

---

## 5. Concrete fixes before submission (ordered by impact per effort)

| # | Fix | Effort | Impact |
|---|---|---|---|
| 1 | **Unify numbers and drop unbacked claims.** One dataset (V4 Chroma 1,541 + raw JSON), one test set. Remove or relabel: 5,000 synthetic, golang anchor, KS 8/15, demo slide, "31-point lift", B4-in-same-table, poster "F1 = 0.85", per-run "F1". Rename B1 to "heuristic" (not oracle). Fix the Slide 7 formula to the real `RiskLabeler`. Report AG as "8-sprint pilot, 95% CI [0.47, 1.0]". | 0.5 day | High (reviewer trust) |
| 2 | **Fix `final_experiment.py`.** Keep the label inputs in the DataFrame for the B1 rule and the LLM prompt (load all metrics, select `NUMERIC_FEATURES` only for X). Make `ROOT` = `Path(__file__).resolve().parents[1]`. Load from the same source as the ipynb, or make the ipynb a thin wrapper around the `.py`. | 1–2 h | High |
| 3 | **Point-in-time, forward-looking labels from data already scraped** (`closed_at`, `merged_at` exist). (a) State at sprint end: issue open at `end_date` iff `closed_at` is null or later than `end_date`. (b) Better, a *forward* target: features from sprint t, label = "sprint t+1 resolution < X" or "share of issues opened in sprint t still open 30 days after its end", or median time-to-close above the repo's historical median. This removes both the circularity and the recency bias, and needs only re-running the preprocessor over `data/raw/` (and re-indexing Chroma metadata for the other repos). | 1–2 days | Very high: turns this into a real prediction task |
| 4 | **Honest splits.** Temporal (last 20% of each repo as test, train strictly earlier) plus leave-repo-out (GroupKFold by repo). Restrict RAG retrieval to *training-period* sprints (`start_date < query.start_date`) and strip `is_at_risk` / `risk_score` from the prompt and from the `sprint_summary` text, or make them explicitly "historical outcomes" with time filtering. | 0.5–1 day | Very high |
| 5 | **Stronger baselines.** Majority class, label persistence (previous-sprint label: F1 0.825 already), repo base rate, logistic regression, XGBoost on the corrected leakage-free features. Fix `abandoned_prs` (use `merged_at is None`) and drop dead features. Already computed on current labels, leave-repo-out non-label features: LogReg AUC 0.49, XGB AUC 0.66. Temporal: XGB AUC 0.86. | 0.5 day | High |
| 6 | **Uncertainty.** Bootstrap 95% CIs (1,000–10,000 resamples) for every metric. Paired bootstrap or McNemar for model differences. 5 seeds for XGB. Use `StratifiedGroupKFold` CV mean ± std. | 2–4 h | High |
| 7 | **Scale AG evaluation.** Run AG on ≥ 100–309 test sprints overnight (~40 s each ≈ 3.5 h for 309). Fix the cutoff on the **validation** set (or report AUC of `health_score`). `temperature=0` plus 3 repeats to report variance. Log model, repo, sprint_id, y_true and y_pred per run. | 1 night compute + 2 h | High |
| 8 | **Ablations (RQ1/RQ4).** (i) RAG vs no-RAG, (ii) LLM vs deterministic health_score only (drop the 0.28 + 0.10 LLM terms), (iii) single prompt vs multi-agent, (iv) qwen3:0.6b vs llama3-8b. Same sprints, same cutoff policy. Ablation (ii) is key: if the deterministic part alone matches AG, the LLM adds nothing to classification. | 1–2 days compute | High for the paper's claims |
| 9 | **Explanation quality.** Sample 50 outputs and check automatically that cited URLs exist in Chroma for that repo and sprint window. Have 2 annotators rate whether the citation supports the claim (κ). Replace "citation_quality" with grounded-citation precision. | 1–2 days | Medium–high (RQ1 is the stated main question) |
| 10 | **Synthetic data.** Either drop H3 or test it properly: sample from joint distributions (resample whole real rows plus noise, or a Gaussian copula), fix the age and participation fields, report per-feature KS and discriminator AUC, and measure the cold-start benefit on held-out repos with k ≤ 3 sprints of history. | 1–2 days | Medium |
| 11 | **Remove the simulated LoRA and research-harness claims** from the paper, or label them clearly as simulated. | 1 h | Medium (integrity) |

---

## 6. Is `notebooks/final_experiment.py` runnable?

- There is no argparse and no `__main__` guard. `--help` is ignored and the whole script runs.
- `ROOT = Path("..").resolve()`, so it **must be run from `notebooks/`**. Running `python notebooks/final_experiment.py` from the repo root resolves ROOT to `~/Downloads/projects`: the `mkdir` creates `~/Downloads/projects/artifacts/final_experiment` (I did not run this), then the data load fails.
- **Working tree (uncommitted):** loads 81 real + 200 synthetic, splits 48/16/17, then **crashes** at `rule_predict(real_test)` with `KeyError: 'stalled_issues'`. `sprint_row` now keeps only `LEAKAGE_FREE_FEATURES`, so the rule columns are gone. The B4 prompt (`PROMPT.format(...)` needs `total_commits` and others) would also KeyError outside its try-block if Ollama were up.
- **Committed HEAD version** (run sandboxed, ~1 min) completes on **n_test = 17**: B1 F1 0.947, B2 1.000, H3 1.000, CV 1.000 ± 0 / 0.987 ± 0.012, AG "median per-run F1" 0.75 (the proxy), latency median 25.3 s. It does **not** reproduce `final_benchmark.json` (which came from the `.ipynb` with Chroma, n_test = 309).
- Running unmodified would overwrite `artifacts/final_experiment/*` with the n = 17 results, destroying the headline artifact. Snapshot it first.

---

## 7. Suggested honest framing for the paper (if time is short)

"We present a local multi-agent system and a weak-supervision label (rule-based proxy). With current labels, supervised baselines recover the labeling rule (F1 = 1.0). This is a consistency check, not predictive validity. An 8-sprint pilot of the agentic pipeline reached 7/8 correct (95% CI 0.47–1.00). We report operational metrics (latency p50 40 s, parse rate) and leave outcome-based evaluation to future work."

Better: do fixes 2–6 (about 2–3 days). That gives a real temporal / leave-repo-out prediction result with CIs, which is publishable even if the numbers are modest.
