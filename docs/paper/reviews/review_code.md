# Code Audit: repo-sprint ("Intelligent Sprint Analysis Using Agentic System for Startup Projects")

Audit date: 2026-12-05. Branch `develop`, including the uncommitted diff (`git diff src/`: `agents.py` +61, `state.py` +2/-2, `features.py` +40). This was a read-only review. No project files were changed.

I checked the claims below by running code and data probes as well as reading the source. The probe script is in the scratchpad (`probe.py`). It confirmed the reducer duplication, the lost RAG context, the abandoned-PR bug and the feature-vector bug. I also ran data checks on `data/*_sprints.json`.

---

## 0. Summary of the most important findings

| # | Severity | Finding | Where |
|---|---|---|---|
| C1 | CRITICAL | The risk label is a deterministic rule over the same features. It is not an observed outcome, so "predicting risk" means re-deriving a formula. | `src/data/features.py:276-332` |
| C2 | CRITICAL | The label has look-ahead bias. Issue/PR state is the state at scrape time, not at sprint end. In anything-llm, the positive rate is 0.29 for the older half of sprints and 0.84 for the newer half. | `preprocessor.py:29-42,147`; `features.py:210-226` |
| C3 | CRITICAL | The "F1" that the agentic pipeline logs is the harmonic mean of `pr_merge_rate` and `issue_resolution_rate`. It is not a classification F1, yet the notebook puts it in the same F1 column as the XGBoost numbers. | `src/agents/metrics_logger.py:94-110`; `notebooks/final_experiment.py:268-319` |
| C4 | CRITICAL | The agent pipeline's final `health_status` comes from a hand-weighted formula with fixed thresholds (70/45). The LLM's own health_status is overwritten. It also runs when the LLM abstained, so the new abstention feature has no effect on the output. | `src/agents/orchestrator.py:219-297` |
| C5 | CRITICAL | The LoRA agent never trains anything. Its "F1" is the LLM's self-reported confidence, and the improvement is hard-coded at +0.07. In production it cannot trigger at all. | `src/agents/lora_training_orchestrator_agent.py:232-248,416-449` |
| C6 | CRITICAL | The DataCollector agent is dead code. It calls `LocalScraper.scrape_issues/scrape_pull_requests/scrape_commits`, and none of those methods exist. | `src/agents/tools.py:401-509` vs `scripts/_core/local_scraper.py` |
| C7 | CRITICAL | RAG passes labels and future data into the prompt. Retrieval is limited to the same repo and skips only the query sprint itself, so later sprints from that repo come back too. Each retrieved summary contains `Risk score: X, at-risk: True/False`. | `src/chromadb.py:114,570-606` |
| C8 | CRITICAL | The research harness reports `claim_ready: true` from toy inputs. Cross-repo detection passes on one hand-written issue. "Realism 1.0" comes from KS tests of 1000 synthetic samples against n=1 real sample. | `src/research/harness.py:118-265`; `artifacts/research/research_claim_report.json` |
| M1 | MAJOR | LangGraph reducer misuse. Nodes mutate the state and return all of it, so `operator.add` re-adds each list. Logs grow as 2^n−1, and risks/recommendations are duplicated within a run. | `state.py:131-147` + every node |
| M2 | MAJOR | `_rag_context_text` is stored with `object.__setattr__` and is lost at the next node, so the LLM never sees the formatted RAG context text. | `agents.py:219`, read at `agents.py:362` |
| M3 | MAJOR | `abandoned_prs` counts merged PRs (it checks a `merged` key that no scraper writes). In anything-llm that is 1852 "abandoned" PRs, 1384 of which were merged. The feature is in `LEAKAGE_FREE_FEATURES`. | `features.py:218-222` |
| M4 | MAJOR | `stalled_issues` and `long_open_issues` are the same quantity (count of open issues), with no time threshold. `issue_age_avg`/`pr_age_avg` are always 0 and `days_span` is always 13. | `features.py:111-113,210-226,267-273` |
| M5 | MAJOR | The dependency-graph agent invents an edge between any two repos when no code is available. Its import parsing reads `state.code`, which does not exist. Issue refs are not attributed to their source repo. `dependency_chains` is never stored. | `dependency_graph_agent.py:129,161-167,180-236,308` |
| M6 | MAJOR | The synthetic agent generates 1000 sprints on every request and nothing downstream uses them. Its KS validation uses metric names that do not exist in the schema. | `synthetic_data_generator_agent.py`; `state.processed_data` is never filled at runtime |
| M7 | MAJOR | The GitHub scraper in `src/` drops `merged_at`, caps at 5 pages, never gets PR additions/deletions (the list endpoint does not return them), and stores no authors for issues/PRs. | `src/scrapper/github.py:117,151-166` |
| M8 | MAJOR | The local-git scraper treats issues referenced with `Closes`/`Resolves` as OPEN, hard-codes golang/go issue URLs, and marks every PR as "merged". | `src/scrapper/local_git.py:554,607-646` |
| M9 | MAJOR | The risk-assessor prompt ignores the RAG context it is given, and only 1 of the 6 system prompts is ever used. | `tools.py:962-989`; `agents.py:302` |
| M10 | MAJOR | Health thresholds are inconsistent: 55/35 in `tools.py:88-97`, whose comment says they were "calibrated on the real-sprint test set", versus 70/45 in the orchestrator. The 55/35 values are effectively unused. If they were tuned on the test set, that is test-set leakage. | `tools.py:88-97`; `orchestrator.py:281-286` |

---

## 1. Claimed vs. actual implementation

### 1.1 Agent pipeline: claims

- README: "10 agent classes (12 orchestrator nodes)", "11-Agent Pipeline", "analyze different aspects **in parallel**", and a "Sprint Planner" agent in the mermaid diagram.
- `docs/PRESENTATION_SLIDES.md`: "11 agents, 4 with LLM", and "every LLM agent has a rule fallback".
- Module docstrings: "LangChain DeepAgents harness".
- `docs/architecture/system_architecture.md`: Streamlit, PostgreSQL, Redis Streams, GitHub webhooks, Llama-3-8B-Q4, `sentiment_features.py`, a cache manager.

### 1.2 Reality

The compiled graph (`orchestrator.py:114-156`) is a strictly linear chain of 12 nodes:

`router → data_collector → dependency_graph → feature_engineer → synthetic_data_generator → embedding_agent → llm_reasoner → sprint_analyzer → lora_training_orchestrator → risk_assessor → recommender → explainer → END`

Nothing runs in parallel. There are no conditional edges, and the "router" always goes to `data_collector` (`orchestrator.py:141`). `sprint_analyzer` is an inline method, not an agent class. No `deepagents` package is imported or listed in `requirements.txt`, so this is plain `langgraph.StateGraph`.

| Component | Status | Evidence |
|---|---|---|
| Router | Implemented. It only validates the input. | `orchestrator.py:162-177` |
| DataCollectorAgent | **Wired but non-functional.** The tool calls methods that do not exist. For slug input, `LocalGitScraper` raises "Not a git repository", which is caught and returned as an empty success (`tools.py:426-434`). Otherwise it raises `AttributeError`. It never adds data. | `agents.py:47-103`; `tools.py:401,453,487` |
| DependencyGraphAgent | **Wired, mostly fake.** No LLM, and regex only. Import parsing is unreachable (`state.code` is not a field). It invents an edge for any 2-repo input (`:161-167`). Issue refs are counted for every repo regardless of source. `self.dependency_chains` is never assigned (`:65` stores to a local), so `chain_length` is always 1. Instance-level defaultdicts persist across requests on the shared orchestrator, which contaminates later runs. | `dependency_graph_agent.py` |
| FeatureEngineerAgent | Implemented and wired. It wraps `FeatureExtractor`. It overwrites any features seeded by `app.py`. `_flatten_features` sorts by **value** rather than by key (`agents.py:157`), so feature-vector positions carry no meaning (confirmed by probe). | `agents.py:106-160`; `tools.py:564-629` |
| SyntheticDataGeneratorAgent | **Wired, output unused.** It is rule/random-based with no LLM ("LLM personas" in the comment at `:231` is wrong). It generates 1000 sprints on each request. `processed_data` is never filled by the runtime pipeline, so the KS validation is skipped and realism is 0. Its outputs are never embedded or read (`synthetic_embedded_count` stays 0). | `synthetic_data_generator_agent.py:60-152,201-209` |
| EmbeddingAgent | Implemented and wired. It queries ChromaDB (`all-MiniLM-L6-v2` default embedder, cosine) with a templated text query, `k=8`, filtered to the same repo. `ToolRegistry.vector_tool` (collection `sprints`) is constructed but unused, because the agent uses `SprintChromaDB` (collection `sprint_documents`). | `agents.py:163-245`; `chromadb.py:544-627` |
| LLMReasonerAgent | Implemented, makes an LLM call, wired. It abstains (uncommitted diff) when the top similarity is below 0.35. Its output is overwritten downstream (C4). There is no rule fallback, only a parse default of 50% / `at_risk` / conf 0.3. | `agents.py:248-366` |
| Sprint analyzer node | Implemented as a deterministic formula. **It decides the final health_status.** | `orchestrator.py:219-297` |
| LoRATrainingOrchestratorAgent | **Simulated stub.** There is no training code: no peft, transformers or torch in requirements. | see C5 |
| RiskAssessorAgent | Implemented, makes an LLM call, has a rule fallback. The prompt contains only the features; the RAG context is accepted but ignored. | `agents.py:369-491`; `tools.py:962-989` |
| RecommenderAgent | Implemented, makes an LLM call, has a template fallback and top-up to at least 3 items. | `agents.py:494-744` |
| ExplainerAgent | **Template only, no LLM.** Its system prompt is never used. | `agents.py:747-972` |
| "Sprint Planner" (README diagram) | **Missing.** | — |
| Streamlit, PostgreSQL, Redis, webhooks, sentiment/CI-CD features, Llama-3-8B | **Missing.** The real stack is FastAPI with static HTML/JS, ChromaDB, and Ollama `qwen3:0.6b`. `FeatureExtractionTool.compute_team_sentiment` / `compute_code_complexity_features` / `compute_temporal_features` return hard-coded zeros (`tools.py:519-562`, with a TODO). | `system_architecture.md:41-48,92-129,339` |
| Eval modes "Resilient, Synthetic, Real" (README) | Only `strict` and `resilient` exist (`state.py:92`, `static/index.html:234-235`). Sending "synthetic" causes a pydantic error. | — |

**Correct count.** There are 10 agent classes plus 2 inline nodes, giving 12 nodes. Only **3** agents call the LLM (LLMReasoner, RiskAssessor, Recommender), not 4. With the abstention patch, RiskAssessor also skips its LLM call whenever retrieval is insufficient.

### 1.3 Other claimed components

- **LoRA fine-tuning / continual learning: not implemented.** Specifically:
  - `_simulate_lora_training` returns `f1_after = min(0.95, f1_before + 0.07)`, `training_loss=0.25`, and `training_time_seconds=120.0`, all constants (`lora_training_orchestrator_agent.py:416-449`).
  - The "F1" it tracks is `sprint_analysis.confidence_score`, the LLM's self-reported confidence (`:232-248`).
  - The tracker is rebuilt from the incoming state on every request, so `num_observations` is always 1. That is below `MIN_OBSERVATIONS=3` (`:88`), so drift can never trigger in production.
  - `get_active_adapters` and `rollback_adapter` are TODOs (`:488-504`).
  - It only "fires" in the harness, which injects a tracker by hand (`harness.py:267-308`).
- **Dependency graph agent:** see the table above. Its harness objective passes on one hand-written issue body, "Blocked by X#42" (`harness.py:131`).
- **Synthetic generator agent:** see the table above. The offline `src/data/synthetic_generator.py` is real: it samples persona ranges and empirical marginals, then labels with `RiskLabeler` (`synthetic_generator.py:654-690`).

---

## 2. Correctness bugs

### 2.1 Labels and leakage (critical for paper validity)

1. **The label is a function of the features (C1).** `RiskLabeler.label_sprint` (`features.py:280-332`) computes:
   `score = 0.30·[stalled≥3] + 0.20·[issues>0 ∧ res<0.5] + 0.20·[prs>0 ∧ merge<0.5] + 0.15·[long_open≥2] + 0.10·[no activity]`, and `is_at_risk = score ≥ 0.4`.
   Since `stalled_issues == long_open_issues == #open issues` (bug M4), this simplifies exactly to:
   **`is_at_risk ⇔ open_issues ≥ 3 ∨ (issues>0 ∧ resolution<0.5 ∧ prs>0 ∧ merge<0.5)`**.
   "No activity" (0.1) can never trigger a label on its own. So the "B1 rule-based oracle" scores F1 = 1.0 by construction, and any learner given these inputs reproduces the rule.
2. **Residual leakage in `LEAKAGE_FREE_FEATURES`** (uncommitted, `features.py:358-372`):
   - `unreviewed_prs + abandoned_prs == total_prs` in the real data, because every PR is open or closed. This recovers `total_prs`, which the label reads.
   - `abandoned_prs` (bugged, M3) counts every closed PR. That is a strong proxy for merged PRs, and therefore for `pr_merge_rate`.
   - `author_participation = unique_authors/(issues+prs+commits)` combined with `unique_authors` recovers the total item count.
   - `days_span`, `issue_age_avg` and `pr_age_avg` are constant (13, 0, 0) and add nothing.
   - In practice the "leakage-free" set has **10 informative features**.
3. **Look-ahead / censoring (C2).** Items are put into sprints by `created_at` (`preprocessor.py:29-42`). `state` is the state at scrape time (`features.py:121,212`), so an issue opened in sprint k and closed two years later counts as "closed" for sprint k. Old sprints look healthy and recent ones look at-risk. Measured on `data/mintplex-labs_anything-llm_sprints.json` (n=76): positive rate is **0.29 for the older half and 0.84 for the newer half**. Any classifier can exploit recency proxies, and a random train/test split mixes eras.
4. **Silent label corruption.** If feature extraction throws, the sprint gets `is_at_risk=False` (`preprocessor.py:184-190`).
5. **RAG label leakage into the LLM (C7).** Summary documents include `Risk score … at-risk: …` (`chromadb.py:114,295`). Metadata includes `is_at_risk`, and that goes into the prompt (`tools.py:924-929`). Retrieval is limited to the same repo (`chromadb.py:570-579`) and skips only the exact query sprint (`:604-606`), so the **next and previous sprints of the same repo, with their labels, end up in the prompt**. Labels of neighbouring sprints are correlated through recency (item 3). This inflates any agentic accuracy.
6. **Agentic evaluation path** (`scripts/_repair_notebook.py:15-118`, which writes notebook cell 15):
   - The pipeline gets only the test sprint's issues, with their state, pulled from Chroma. Issue state is exactly the input of the label.
   - PRs are not passed, so `pr_merge_rate=0`, which pushes `delivery_score` down.
   - `at_risk` and `critical` both map to 1, and the `at_risk` band is wide (health score 45-70).
   - n = 8 sprints.
7. **The "F1" in run metrics is not classification F1 (C3).** It is `2·merge·res/(merge+res)` for a single sprint (`metrics_logger.py:94-110`). `final_experiment.py:268-319` reports its median as "AG · F1 (at-risk)" beside classifier F1s.
8. **Thresholds possibly tuned on the test set (M10).** `tools.py:88-92`: "Calibrated on the real-sprint test set (n=309)… AG F1 0.667 -> 0.857". If true, this is test-set tuning. It also does not match the code path: `sprint_analyzer_node` always sets `health_status` with 70/45 (`orchestrator.py:281-286`), and `normalize_sprint_analysis` only falls back to 55/35 when `health_status` is missing (`tools.py:137-144`). The claimed improvement cannot be reproduced from the current orchestrator.

### 2.2 Feature computation (`src/data/features.py`)

- `:210-226`: `stalled_issues` and `long_open_issues` are both "state == open", identical with no age threshold. The `min(...)` clamps do nothing.
- `:218-222`: `abandoned_prs` uses `not p.get("merged")`. No scraper writes `merged`, so merged PRs count as abandoned. Verified: 1852 "abandoned" vs 1384 merged in anything-llm.
- `:111`, `:145`: `days_span` is hard-coded to 13. `commit_frequency = commits/13` assumes 13 days while the window is 14 days (`timedelta(days=13)` is inclusive).
- `:267-273`: `_avg_age` reads an `age` key that no scraper produces, so issue and PR ages are always 0 (verified: mean 0 in all real files).
- `:128-131` vs `:152-155`: `code_changes` and `total_code_changes` are the same computation, so it is a duplicate feature.
- `:245-260`: authors are combined across item types with different identity spaces: GitHub login for PRs vs git author *name* in `github.py:175` commits. The same person can be counted twice.
- `:12-19,82`: the docstrings say "25 metrics". The real count is 24 numeric plus the `language_breakdown` dict.
- The comment in `preprocessor.py:173` says "Extract 18 metrics", which is also wrong.

### 2.3 Sprint windowing (`src/data/preprocessor.py`)

- `:59-82`: windows start at the earliest item date for each repo, so they do not match real sprints or milestones. Windows with no items are dropped silently (no empty sprints).
- `:77-79`: only dates present in `issues ∪ prs ∪ commits` are mapped. `commit_diffs` whose date matches none of those are dropped (`:44-52`).
- `:122-130`: `start_date` is set to the first item *in list order*. API lists are newest-first, so the period is often wrong. Verified: **32/76** anything-llm sprints have a `start_date` that differs from their earliest item. This false period then goes into the Chroma text.
- `:75`: `sprint_id` is `sprint_NNN` for each repo. `formatter.py:55,70,114` ids (`{sprint_id}_issue_N`) do not include the repo and collide across repos. `chromadb.py:143` does include owner/repo, but the two schemes disagree.
- `:32`: an item with no `created_at` raises `ValueError` and aborts the whole repo.
- The 5-page cap in `src/scrapper/github.py` truncates issues, PRs and commits at different time depths, so the edge windows contain only some item types.

### 2.4 Scrapers and issue-PR linking

- `src/scrapper/github.py:11-14`: the regex `(?:close|closes|closed|fix|…|resolved)\s+#(\d+)` has several gaps:
  - It misses `Closes: #N`, `fixes owner/repo#N`, full issue URLs, and lists like `fixes #1, #2` (it gets only the first).
  - It matches inside words (`prefix #N` as in "suffix #3"), because there is no `\b`.
  - It runs over issues × PRs in O(n·m) (`:19-28`). The `scripts/_core/scraper.py:131-155` copy is O(n+m).
  - `related_prs` is never used by features or labels, so the link has no effect on the analysis.
- `github.py:117`: a hard cap of 5 pages × 50 = 250 items per type.
- `github.py:151-166`:
  - `_parse_pr` drops `merged_at` and `author`.
  - The list endpoint returns no `additions`/`deletions`, so they are 0, and so are code-size features.
  - `state` is only open/closed, so `merged_prs=0` and `pr_merge_rate=0` for every sprint ingested by top-level `ingest.py`.
  - The experiment data has `merged_at`, so it came from the `scripts/_core` path. That means **the two ingestion paths produce different feature semantics.**
- `github.py:269`: `"pullRequest": False` is not a GitHub API parameter (harmless, but PRs are filtered after paging, which reduces how many issues are fetched).
- `src/scrapper/local_git.py`:
  - `:607` "Fixes" is treated as closed, but `:626-632` treats "Updates|**Closes|Resolves**" as **open**, which is semantically wrong.
  - The regexes are case-sensitive.
  - `:618,637` issue URLs are hard-coded to `github.com/golang/go`.
  - Issue `created_at` is the referencing commit's date.
  - `:554` sets every PR to "merged", so `pr_merge_rate ≡ 1`.
  - PRs exist only for Gerrit-style `Change-Id` commits (`:507-509`), so non-golang repos get 0 PRs.

### 2.5 Agent graph state handling

- **Reducer duplication (M1).** Fields annotated with `operator.add` (`state.py:131,136,146,147`) receive the full list from every node, which mutates and returns the whole state. The probe with 4 nodes produced 15 log entries. Within a run, `identified_risks` doubles at each later node (risk_assessor, then recommender, then explainer). The Explainer and the recommender's precedent data see duplicates. The issue is patched after the fact by `deduplicate_state_collections` (`metrics_logger.py:21-47`, called at `orchestrator.py:353`) and partly by `guardrail_state_results` in the explainer node.
- **Lost private attribute (M2).** `object.__setattr__(state, "_rag_context_text", …)` (`agents.py:219`) does not survive LangGraph's re-validation between nodes. The probe confirmed `None` in later nodes. `context_text` therefore never reaches any LLM prompt (`agents.py:362-364`).
- **Abstention overridden (C4).** After `llm_reasoner` abstains (`sprint_analysis=None`), `sprint_analyzer_node` calls `normalize_sprint_analysis(None)`. That yields completion 50 and confidence 0.5, then computes a health score and sets `health_status`, and the Explainer reports "Completion Probability: 50%". `build_run_metrics` counts "abstained" as a parse failure (`metrics_logger.py:59`).
- **Abstention threshold semantics.** Retrieval is limited to the same repo, and the query begins "Sprint analysis for owner/repo", which matches every summary of that repo. In practice, similarity exceeds 0.35 for any ingested repo, and is 0 (abstain) for any repo that is not ingested. The gate is effectively an "is this repo ingested?" switch, which matters for the paper's cold-start/startup framing.
- **Fallback-risk bug.** `_build_fallback_risks` reads `velocity_gap` and `pr_merge_rate` from `features["temporal"]` (`agents.py:451-456`), but they live in `features["activity"]` (`tools.py:593-603`). So `pr_merge_rate=0`, and a "review_bottleneck" risk at 0.6 is always added, even for PR-free sprints.
- **Seeded features overwritten.** `app.py:_seed_features_from_sprint` (`app.py:98-161`, which counts *closed* PRs as merged, `:121-123`) is replaced wholesale by FeatureEngineer at `agents.py:135`. Its docstring rationale no longer applies.
- **Shared mutable singletons.** The orchestrator is global, and the per-request model switch mutates the shared `ollama_client.config` (`app.py:706-710,757`), which races under concurrent requests. `DependencyGraphAgent` accumulates state across requests.
- **`execution_timestamp` and `LLMReasonerState`/`DataCollectorState`/`FeatureEngineerState`** (`state.py:166-189`) are unused. `LLMReasonerState.model_name` says `ollama:qwen3:0.6b` and `temperature 0.7`.

### 2.6 LLM call error handling

- `llm_config.py:66-114`:
  - There are no retries.
  - The timeout is 120 s.
  - `max_tokens` is configured but never sent (`num_predict` is absent).
  - Temperature is 0.7 with no `seed`, so outputs are **non-deterministic and results are not reproducible run to run.**
  - JSON mode (`"format": "json"`) is not used.
  - `num_gpu: 0` forces CPU.
- Parsing (`tools.py:1050-1155`) uses first `{`/`[` to last `}`/`]` slicing. qwen3 emits `<think>…</think>` blocks that may contain braces, and nothing strips them.
- If the completion parse fails, the output silently becomes 50% / at_risk / 0.3 with `analysis_source="fallback"`. This is then counted as a parse *success* in `parse_success_rate` (`metrics_logger.py:59`), which inflates that metric.
- An Ollama exception in RiskAssessor leaves `risk_source="error"`, and the fallback is skipped (it only runs on an empty parse).
- `OllamaClient.embed` posts `prompt` to `/api/embed`, which expects `input` and returns `embeddings`, so the result is always `[]`. It is unused.
- `VectorStoreTool.find_similar_sprints*`: `similarity = 1 - distance if distance else 0` maps an exact match (distance 0) to similarity 0 (`tools.py:757,811`). It is unused at runtime.

---

## 3. Dead code, duplication, hygiene

- **Committed `__pycache__`.** `git ls-files` shows 4 files: `src/data/__pycache__/{__init__,github_collector,models,storage}.cpython-312.pyc`. Three of these belong to modules that no longer exist. `.gitignore` ignores `__pycache__/` but they were committed earlier.
- `artifacts/` is ignored in `.gitignore` but `artifacts/research/*.json` and `artifacts/runs/*.json` are tracked. `docs/.DS_Store` is tracked (and modified).
- **Empty modules:** `src/ingestion.py` (0 lines), `src/models/__init__.py`, `src/notebook/__init__.py`.
- **Duplicate pipelines:**
  - Scrapers: `src/scrapper/github.py` vs `scripts/_core/scraper.py`. They have different PR schemas (`merged_at`), pagination limits and link-regex implementations.
  - Ingest entry points: `ingest.py` vs `scripts/ingest.py` vs `scripts/ingest_local.py` vs `scripts/run_org_pipeline.py`.
  - Document builders: `src/data/formatter.py` vs `src/chromadb.py` (`_build_*_doc`), with different ID schemes and content.
  - "Merged" logic: `features.py:123-127` vs `app.py:118-124`, where closed counts as merged.
  - Health thresholds: `tools.py:88-97` vs `orchestrator.py:281-286`.
  - UI: `static/index.html` + `static/js/app.js` (4.2k lines) vs an inline legacy UI inside `src/app.py` (`/legacy`, ~560 lines of HTML/JS from `:1317`).
- **Unused code:**
  - `VectorStoreTool` (collection `sprints`) and `retrieve_intervention_history`, which queries metadata keys (`risk_type`, `resolved`) that are never written.
  - `FeatureExtractionTool.compute_*` stubs.
  - `SYSTEM_PROMPTS` for 5 of 6 agents.
  - `OrchestratorConfig.STAGES`/`AGENT_SEQUENCE` (documentation only).
  - `chromadb.query_by_risk`.
  - `state.sprint_metrics`, `feature_vector` (only used by the LoRA heuristic).
- A nested copy of the repo exists at `repos/bibekgupta3333/repo-sprint` (ignored). It shows up in greps and can confuse tooling.
- `sys.path.insert` hacks in `scripts/_core/local_scraper.py:13` and `synthetic_generator.py:28`.

---

## 4. Test coverage reality

- `test_agent_guardrails.py` has 3 unit tests. They cover only **output clamping/normalisation**: `_parse_completion_response` normalisation, `sprint_analyzer_node` clamping with empty features, and `sanitize_result_payload`.
  - Run: pytest is not installed in `.venv`, so I ran `.venv/bin/python -m unittest test_agent_guardrails`, which gave **Ran 3 tests … OK** with no Ollama needed (Python 3.14, which warns about pydantic v1).
  - The tests check nothing about features, windowing, labels, scrapers, retrieval, the graph or the agents' reasoning.
- `test_end_to_end.py` is a script with no assertions on correctness. It invokes the full orchestrator and needs Ollama and ChromaDB.
- `test_ollama_api.py` is a connectivity smoke script with module-level side effects and no test functions.
- **None of the bugs in section 2 would be caught.** The stalled==long_open identity, abandoned-PR miscount, reducer duplication, lost RAG text, scraper schema loss and recency label bias are all untested.
- `src/research/harness.py` is presented as evaluation, but it runs unit-style checks on toy inputs (see C8).
  - Objective 2 uses a stub LLM.
  - Objective 4 injects a drift tracker.
  - Objective 5 uses `evidence_citations=["issue#1","pr#5",""]`.
  - `claim_report` marks objectives 1 and 3 as "claim eligible" and `claim_ready: true` on that basis.

---

## 5. System design (what the code actually does), suitable for a paper

**Runtime.** FastAPI (`src/app.py`) serves a static SPA. One global `MasterOrchestrator` is built at startup. Endpoints are:
- `/api/analyze`: repository list only.
- `/api/analyze/sprint`: a user-supplied sprint JSON with issues/PRs/commits.
- `/api/analyze/query`.

Each request builds an `OrchestratorState` (pydantic v2) and calls `graph.invoke` on a LangGraph `StateGraph` compiled as a **linear 12-node chain** with `recursion_limit=50`.

**LLM.** Local Ollama `/api/chat`, default model `qwen3:0.6b` (env `OLLAMA_MODEL`, which the UI can switch per request), with `temperature=0.7`, `top_p=0.9`, `top_k=40`, `num_ctx=4096`, CPU only. Prompting is single-turn zero-shot: an instruction plus a JSON schema in the user prompt, with no few-shot examples and no tool calling. A system prompt is used only for the reasoner. Output is parsed by brace/bracket slicing and then normalised and clamped.

**Retrieval.** ChromaDB persistent collection `sprint_documents` (cosine HNSW, default `all-MiniLM-L6-v2` ONNX embedder). It holds one summary document per sprint plus issue/PR/commit documents.
- The query is a templated text string: repo name, sprint id, and counts and rates.
- The filter is `type=sprint_summary ∧ repo_full=<owner/repo>`.
- It over-fetches 32 results, then keeps the top 8 unique sprints, excluding the query sprint.
- Citations are GitHub URLs from the matched sprints' artifacts.

**Nodes, in order (input → output):**

1. **router.** Validates that `repositories` is non-empty and appends to the log.
2. **data_collector** (no LLM). Intended to fetch issues/PRs/commits, but it is non-functional, so the data comes only from the request payload.
3. **dependency_graph** (no LLM). Regex scan of issue bodies for `org/repo#N` and `repo#N`, plus a fallback edge for exactly 2 repos. Output: `dependency_graph{nodes, edges, risk_propagation=(deg_in+deg_out)/|repos|·(1+chain/|repos|)}`.
4. **feature_engineer** (no LLM). `FeatureExtractor` over all issues/PRs/commits in the state, giving `features{temporal, activity, code, risk, team, language}` and `feature_vector`.
5. **synthetic_data_generator** (no LLM). Produces 1000 persona-sampled sprints with KS validation against `processed_data`, which is empty at runtime. The output is not used.
6. **embedding_agent** (no LLM; MiniLM). Output: `rag_context{similar_sprints[≤8]: sprint_id, similarity, content, risk_score, is_at_risk}`, plus `evidence_citations`.
7. **llm_reasoner** (LLM call #1, system prompt `llm_reasoner`).
   - It abstains if the top similarity is below 0.35 (env `CK_RAG_MIN_SIMILARITY`).
   - Prompt: the features JSON, up to 8 retrieved sprint summaries (≤1200 chars each, *including their risk labels*), and up to 10 URLs.
   - Requested output: `{completion_probability 0-100, health_status, confidence_score 0-1, reasoning}`.
8. **sprint_analyzer** (no LLM).
   - `health = 100·(0.28·completion + 0.22·(res+merge)/2 + 0.15·min(1, commit_freq/3) + 0.10·(1−code_concentration) + 0.10·min(1, 3·author_participation) + 0.10·confidence + 0.05·(1−dep_risk))`.
   - `health_status`: on_track ≥70, at_risk ≥45, critical otherwise. This **overrides** the LLM's label.
   - It adds `key_signals` from fixed rules.
9. **lora_training_orchestrator** (no LLM, simulated). It tracks "F1" (= confidence) and drift, and never trains.
10. **risk_assessor** (LLM call #2, no system prompt).
    - It abstains under the same similarity gate.
    - The prompt has only the features JSON and requests a JSON array of `{risk_type, severity, description, affected_issues}`.
    - Resilient mode falls back to rule risks: completion<50, velocity_gap>0, merge<0.5 (bugged), or a default "execution_uncertainty". Strict mode records an error instead.
11. **recommender** (LLM call #3, no system prompt).
    - Prompt: risks JSON, up to 8 precedents (≤260 chars), up to 12 URLs, and the current analysis.
    - It requests 4-7 recommendations with an `evidence_source`.
    - Each is normalised: descriptions under 90 chars are padded with boilerplate (`agents.py:643-647`), and a missing `evidence_source` is filled with the first retrieved URL (`:649-650`). Note that this makes "citation" metrics partly synthetic.
    - Template top-up to at least 3 items, deduplicated, at most 7.
12. **explainer** (no LLM).
    - Fetches evidence URLs from Chroma for the current and up to 5 similar sprints, keeping at most 30.
    - Renders a fixed Markdown template: Executive Summary, RAG matches, Risks, Recommendations, 48-hour plan, Citations.

After the graph, the code deduplicates the reducer lists, runs the guardrail normalisation, computes run metrics (latency, parse_success_rate, fallback_rate, citation_quality = share of non-empty strings, and "f1" = delivery harmonic mean), and writes `artifacts/runs/run_metrics_*.json`.

**Honest framing for the paper.** The system is mostly a deterministic pipeline. The LLM appears at 3 points and its health label is replaced by a hand-weighted score. "Agentic" here means a fixed linear workflow: there is no planning, tool choice or iteration.

---

## 6. The features and the risk label

There is **no 18-feature set** in code. `SprintMetrics` defines 24 numeric metrics plus a `language_breakdown` dict (the docstring says 25). After removing duplicates and constants, 19 carry distinct, non-constant information. The final classifier uses the 13 `LEAKAGE_FREE_FEATURES`, of which about 10 are informative. Definitions (`src/data/features.py`), per 14-day window:

| Group | Feature | Definition (as coded) | Notes |
|---|---|---|---|
| Temporal | `days_span` | constant 13 | zero variance |
| | `issue_age_avg` | mean of `item["age"]` | always 0 (no scraper sets `age`) |
| | `pr_age_avg` | same, for PRs | always 0 |
| Activity | `total_issues` | # issues created in window | label input |
| | `total_prs` | # PRs created in window | label input |
| | `total_commits` | # commits authored in window | label input |
| | `closed_issues` | # with state=="closed" **at scrape time** | look-ahead |
| | `merged_prs` | state=="merged" or `merged_at` not null | 0 for `src/scrapper/github.py` data |
| | `issue_resolution_rate` | closed/total | label input |
| | `pr_merge_rate` | merged/total | label input |
| | `commit_frequency` | commits/13 | |
| | `code_changes` | Σ PR additions+deletions | duplicate of `total_code_changes` |
| Code | `total_code_changes` | Σ PR additions+deletions | |
| | `avg_pr_size` | int(total/#PRs) | |
| | `code_concentration` | share of churn in top-2 PRs | |
| | `total_additions` / `total_deletions` / `files_changed` | Σ over commit diffs in window | only if diffs were fetched |
| Risk | `stalled_issues` | # open issues | identical to `long_open_issues` |
| | `unreviewed_prs` | # open PRs (no review data used) | |
| | `abandoned_prs` | # closed PRs without a `merged` key | counts merged PRs (bug) |
| | `long_open_issues` | # open issues | identical to `stalled_issues` |
| Team | `unique_authors` | distinct author ids across issues, PRs and commits | mixes logins and names |
| | `author_participation` | unique_authors / (issues+PRs+commits), capped at 1 | |
| Other | `language_breakdown` | {language: churn} from file extensions | not used by models |

**The risk label (`RiskLabeler.label_sprint`, `features.py:280-332`).** The weighted rule is given in 2.1. Its exact closed form is `is_at_risk ⇔ (#open issues ≥ 3) ∨ (total_issues>0 ∧ res<0.5 ∧ total_prs>0 ∧ merge<0.5)`. The same rule labels real and synthetic sprints (`synthetic_generator.py:675`). It is a **heuristic proxy computed at scrape time**, not a ground-truth delivery outcome. The paper should present it that way, or replace it with an outcome measured at sprint end (state as of `end_date`, using `closed_at`/`merged_at` timestamps).

---

## 7. Suggested fixes, in priority order

1. Compute every state-dependent feature and label **as of sprint end**: `closed_at ≤ end_date`, `merged_at ≤ end_date`. Add real age thresholds for stalled/long-open, and fix `abandoned_prs` to `closed ∧ merged_at is None`.
2. Use **time-ordered splits** (train on earlier sprints, test on later ones). In RAG, retrieve only sprints that ended before the query sprint, and remove label text from the retrieved content.
3. Evaluate the agent pipeline on the same frozen test set, with the same predicted label, using classification F1. Rename the run-metric "f1" (for example to `delivery_harmonic_rate`).
4. Decide where the label comes from (the LLM or the rule), and report that honestly. Make abstention propagate through `sprint_analyzer`.
5. Return partial updates from nodes (or drop the `operator.add` reducers). Make `rag_context_text` a declared field.
6. Remove or relabel the LoRA, dependency and synthetic agents as stubs or future work. Make the README and architecture doc match the system as built.
7. Set temperature 0 and a fixed seed, use Ollama `format: "json"`, strip `<think>` blocks, and add retries.
8. Add unit tests for features, windowing, labels and the scraper schema. Delete the committed `.pyc` files and the stale or duplicate modules.
