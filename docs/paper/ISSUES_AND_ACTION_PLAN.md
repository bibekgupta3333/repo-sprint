# Paper Readiness: Issues & Action Plan

Combined from four parallel audits run on 2026-12-05. Each audit has a full report in `docs/paper/reviews/`:
`review_code.md`, `review_data.md`, `review_docs.md` and `review_repro.md`.

## Verdict

The **system** is real and works end-to-end: ingestion, 14-day windows, features, a ChromaDB corpus of 1,541 sprints and 278,877 documents, a 12-node LangGraph pipeline, a local LLM and a report UI. That part can be written up.

The **evaluation** does not currently support any predictive claim:
- The risk label is a deterministic rule computed from the model's own input features.
- The label is measured at scrape time, so it uses information from after the sprint.
- The headline agentic F1 is from 8 sprints.
- The numbers in the docs, slides, mid-report and poster come from five different dataset versions, and four of them can no longer be rebuilt.

There are two ways forward:

| Path | Effort | Paper you get |
|---|---|---|
| **A. Honest system + cautionary-evaluation paper** | ~2–3 days of writing | A system paper plus a methodological finding: rule-derived labels make supervised baselines look perfect (F1 = 1.0), and here is why. The agentic result is reported as an 8-sprint pilot with a CI. |
| **B. Fix the labels, then evaluate (recommended)** | ~1 week | A real prediction task using sprint-end and next-sprint labels, temporal and leave-repo-out splits, bootstrap CIs, and RAG and LLM ablations. Publishable even if the numbers are modest. |

`paper/main.tex` is written so either path works. Sections 1–4 and 7–8 are drafted, and the Results tables are marked `TODO` with what to fill in.

---

## 1. Critical: invalidates current results

| # | Issue | Evidence | Fix |
|---|---|---|---|
| C1 | **Circular label.** `is_at_risk ⇔ (#open issues ≥ 3) ∨ (res<0.5 ∧ merge<0.5)`, computed from the same features the models get. XGBoost F1 = 1.0, a depth-3 tree gets 1.0, and leave-one-repo-out AUC is 0.999. | `apps/common/sprint_common/data/features.py:276-332`, `review_data.md §2` | Use an outcome label: the state at sprint end (`closed_at`/`merged_at ≤ end_date`), or better a **next-sprint** target. Remove label inputs from X. |
| C2 | **Look-ahead.** Issue and PR state is taken at scrape time. The at-risk rate rises from 8% for each repo's oldest sprints to 53% for its newest. | `review_code.md §2.1`, `review_data.md §4.2` | Compute everything as of `end_date`. |
| C3 | **"Leakage-free" features still leak.** `abandoned_prs` counts merged PRs, so `abandoned + unreviewed == total_prs`. | `features.py` (abandoned_prs) | `abandoned = closed ∧ merged_at is None`. |
| C4 | **Agentic F1 0.857 comes from n = 8**, with a cutoff of 55 set by hand after looking at the data (95% CI for accuracy 0.47–1.00). Any cutoff in (55.4, 59.0) gives F1 = 1.0. | `final_benchmark.json`, `agentic_predictions.csv` | Run on all 309 test sprints at temperature 0. Pick the cutoff on the validation set, or report AUC. |
| C5 | **The final label comes from a fixed formula, not the LLM.** `sprint_analyzer` overwrites the LLM's health status with a hand-weighted score, even when the LLM abstains. | `apps/agents/sprint_agents/orchestrator.py:219-297` | Decide where the label comes from and report it. Run an ablation without the LLM terms. |
| C6 | **Label leakage through retrieval.** Retrieved sprint summaries contain "at-risk: True/False" and include future and test sprints from the same repo. | `apps/common/sprint_common/vectorstore.py:114, 570-606`, `agents.py:356` | Retrieve only sprints that ended before the query sprint, and strip label text from retrieved content. |
| C7 | **The run-log "F1" is not a classification F1.** It is the harmonic mean of merge and resolution rates, or LLM confidence. The poster's "F1 = 0.85" comes from it. | `apps/agents/sprint_agents/metrics_logger.py:94-110` | Rename it to `delivery_harmonic_rate` and never compare it with classifier F1. |
| C8 | **The headline numbers can't be reproduced from the repo.** They come from the `.ipynb` reading the gitignored 1.8 GB `chroma_db/`. The `.py` reads only 81 sprints, and the uncommitted `.py` crashes (`KeyError: 'stalled_issues'`, line 143). Running the `.py` unmodified would overwrite the headline results. | `review_repro.md`, `review_data.md §6` | **First, export the 1,541-sprint table to `data/snapshot/`, with a manifest and hash.** Then make one script the single source and fix `ROOT`. |

## 2. Major: wrong or unsupported claims

| # | Issue | Fix |
|---|---|---|
| M1 | Five dataset versions are quoted (5,040/5,000 synthetic/golang; 46; ~1,978; 1,541; 81). The "random labels" description is false. `data/README.md` describes 38k sprints and 500 orgs that don't exist. | Use V4 (1,541 real + 200 synthetic) everywhere. Rewrite `data/README.md`. |
| M2 | Claimed components that aren't real: LoRA training is simulated (hard-coded +0.07); the data collector calls scraper methods that don't exist; the synthetic generator output is never used; the dependency agent invents an edge whenever it gets two repos; the research harness reports `claim_ready: true` from toy inputs. | Describe these as stubs or future work, or remove them. |
| M3 | Agent count: README says 11, slides say 11, code has 10 classes and 12 nodes in a straight-line chain, and only **3** nodes call the LLM. Streamlit, Postgres, Redis and Llama-3 appear in the architecture doc but not in the code. | Describe the system as it is built (see `main.tex §3`). |
| M4 | The results table mixes test sets: B4 has n = 298 (V3), AG has n = 8, and B1–H3 have n = 309. "B1 oracle" is a different rule from the labeller (the real labeller scores 1.0). | Use one test set. Rename B1 "heuristic". |
| M5 | Unbacked numbers: the demo slide (health 62, 12.5 s), the "31-point lift", KS "8/15 pass" (a re-run gives **1/24**), "5,000 synthetic", top-k = 8 "sweet spot", "every citation matches", and the poster's targets presented as results (blocker F1 0.88, 14 GB RAM, Docker-ready). | Delete them, or produce the artifacts. |
| M6 | Synthetic data is unrealistic: a classifier separates it from real data with AUC 0.995. | Drop H3, or use a copula or row resampling and report discriminator AUC. |
| M7 | Feature bugs: `stalled_issues ≡ long_open_issues`; `issue_age_avg`/`pr_age_avg` are always 0; `days_span` is constant at 13; feature-importance plots are empty because they were indexed by name after fitting on numpy arrays. | Fix them or drop the dead features. Refit with a DataFrame. |
| M8 | LangGraph state bugs: list reducers grow as 2^n − 1, and `rag_context_text` is lost between nodes, so **no LLM prompt actually sees the retrieved text**. | Return partial updates and declare the field. |
| M9 | The scrapers disagree: `apps/common/sprint_common/ingest/github.py` drops `merged_at` and PR sizes, and the local-git scraper marks "Closes"/"Resolves" issues as open. | Use one schema, plus a test. |
| M10 | The LLM is not pinned or logged: `qwen3:0.6b` at temperature 0.7 with no seed; B4 uses `llama3`; `.env.example` says `llama3:8b-q4`. Run logs have no model, sprint ID, ground truth or git SHA. | Use temperature 0, a seed, `format:"json"`, and log everything. |

## 3. Docs, citations and figures

- Use only the **April 2026** material. The Feb proposal and the March mid-report describe a different system: 6 agents, LoRA on Llama, 120 features. Move the Feb planning docs to `docs/archive/`.
- **Check these citations** in `references.bib`:
  - `choetkiertikul2018predicting`: the title matches the ASE 2015 paper, but the year and DOI don't.
  - `wang2024survey` and `li2022automating`: the author, title and venue couldn't be confirmed.
  - `ribeiro2016should`: entry type is `@article` but the entry has a `booktitle`.
- Two statistics aren't in the papers cited for them: "34% of delays are cross-repo" and "82% of startups lack PMs". Remove them.
- Don't cite anything from `gap_similar_research.md`. Its 50 references are unverifiable.
- Missing related-work areas (verify each reference before citing): sprint/iteration delay prediction, effort estimation (GPT2SP, Tawosi et al.), JIT defect prediction, MSR repository-selection threats, LLM4SE surveys, multi-agent SE (MetaGPT, ChatDev, SWE-agent), RAG evaluation (RAGAS, ALCE), and leakage (Kapoor & Narayanan 2023).
- **Figures:**
  - Usable now: poster D2, D4, D11 and D12.
  - Needs work: D10 needs its colour palette fixed; D7 shows real contributor names, so anonymise it; D9 and D13 should become tables.
  - Don't use: all 11 proposal PNGs are 640 px AI illustrations and some contain made-up numbers.
  - Still to draw: a vector architecture diagram and results plots with n and CIs.
- `mid-report/main.tex` doesn't compile cleanly: its cite keys don't match and a figure path is missing.

## 4. Repository and reproducibility

- `requirements.txt` is a freeze from the Python 3.14 venv. It is missing pandas, scikit-learn, xgboost, matplotlib, seaborn, umap-learn, pytest and jupyter, and it pins unused packages such as langchain and kubernetes.
- Running `pytest` from the repo root fails to collect because it descends into `repos/`, which holds a nested clone. Add `testpaths` to the config.
- `apps/tests/integration/test_end_to_end.py` passes even when every LLM call returns 404.
- Committed junk: `apps/common/sprint_common/data/__pycache__/*.pyc` and `docs/.DS_Store`.
- `src/ingestion.py`, `src/models/` and `src/notebook/` are empty. The root `ingest.py` is legacy. There are two scraper stacks, and `apps/agents/sprint_agents/tools.py` imports from `scripts._core`.
- There is no LICENSE, which is needed for artifact availability.
- No secrets were found in tracked files or git history. Your `.env` holds a real token, but it is correctly ignored.
- Proposed layout and full move list: `reviews/review_repro.md §5`. **Nothing has been moved yet; approve this first.**

## 5. Ordered to-do list (Path B)

1. Snapshot `chroma_db` sprint summaries and `artifacts/final_experiment/` (prevents data loss). *(30 min)*
2. Fix `final_experiment.py`: keep label columns for B1, select X separately, and set `ROOT = Path(__file__).resolve().parents[1]`. *(1–2 h)*
3. Sprint-end labels plus a next-sprint target; fix `abandoned_prs` and the age features. *(1–2 days)*
4. Temporal split plus GroupKFold by repo. Make retrieval time-filtered and label-free. *(0.5–1 day)*
5. Baselines: majority class, previous-sprint label (already F1 0.825 on current labels), repo base rate, LogReg, XGBoost. Bootstrap CIs and paired tests. *(0.5 day)*
6. AG on the full test set (~3.5 h overnight) at temperature 0 with 3 repeats. Ablations: no-RAG, no-LLM (deterministic score only), qwen3:0.6b vs a larger model. *(1–2 days of compute)*
7. Grounded-citation check: do cited URLs exist in that repo and sprint window? Plus 50 outputs rated by 2 annotators (κ). *(1–2 days)*
8. Fill in the `main.tex` Results section, fix the bib, regenerate the figures, and commit with a tagged release.
