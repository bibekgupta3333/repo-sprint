# Reproducibility & Repository Organization Review: repo-sprint

Reviewed on branch `develop` (HEAD `e4d8d14`) with uncommitted changes present. I did not change any tracked files, install anything, or commit.

**Side effects to know about:**
- `ollama list` started the Ollama daemon.
- `test_end_to_end.py` wrote `artifacts/runs/run_metrics_20261205_115135.json`. I deleted it, because `final_experiment.py` averages every file in `artifacts/runs/` and the extra file would have skewed its AG numbers.
- Importing the app and running the tests touched `chroma_db/chroma.sqlite3`, which changed its mtime. Importing `src.app` opens the 1.3 GB database.
- `.pyc` files appeared under `src/**/__pycache__`. They are gitignored.
- All experiment re-runs ran in a sandbox copy in the scratchpad (`.../scratchpad/run/`), with `src/` and `data/` symlinked in.

---

## 0. Headline findings (read first)

| # | Severity | Finding |
|---|---|---|
| 1 | **BLOCKER** | **The paper's numbers can't be reproduced from what's in the repo.** `artifacts/final_experiment/final_benchmark.json` reports real n_train/val/test = 924/308/309 and AG = 8 LangGraph runs. It was produced by **`notebooks/final_experiment.ipynb`**. That notebook reads sprint features from the **gitignored 1.8 GB `chroma_db/`** (collection `sprint_documents`: 1,541 `sprint_summary` docs from **17 repos**, 1,001 healthy / 540 at-risk). The same-named **`notebooks/final_experiment.py` is a different experiment**. It reads `data/*_sprints.json`, which holds only **81 real sprints from 3 repos**. 14 of the 17 repos (badges/shields, scrcpy, code-server, goatcounter, zed, dify, open-webui, uv, ragflow, firecrawl, ...) have **no source JSON on disk**. They exist only inside the local Chroma DB. |
| 2 | **BLOCKER** | **The uncommitted `notebooks/final_experiment.py` crashes.** It fails with `KeyError: 'stalled_issues'` at line 143 (`rule_predict(real_test)`). `sprint_row()` now fills only `LEAKAGE_FREE_FEATURES`, but `rule_predict` reads the label-deriving columns that were removed. The committed HEAD version runs (exit 0), but on n_test = 17 it gives B1 F1 = 0.947 / B2 = 1.0 / H3 = 1.0 / AG median = 0.75. None of those match the stored results (B1 0.543 / AG 0.857). |
| 3 | **HIGH** | **The stored results predate the leakage fix.** The diff in `docs/data_statistics.md` says the doc was "Regenerated from final_benchmark.json". That JSON (Apr 22) still contains B2/H3 F1 = 1.0, which comes from the target leakage that the uncommitted `features.py` change fixes. Nobody has re-run anything since the fix. |
| 4 | **HIGH** | **The LLM isn't pinned, and the logs don't record which one was used.** The app defaults to `qwen3:0.6b` at temperature **0.7**, with no seed. `final_experiment.py` B4 uses `llama3`. `.env.example` uses `llama3:8b-q4`. The only model installed locally is `gemma3:1b`, so `qwen3:0.6b` gives a 404. The `run_metrics_*.json` files (the source of AG) store **no model name, temperature, commit SHA or data snapshot**. |
| 5 | **HIGH** | **`data/README.md` describes a dataset that doesn't exist.** It claims 38,000 sprints, 500 orgs, 15,000 repos, ~500 GB and "GitHub Archive + GHTorrent", and links to a nonexistent `scripts/README.md`. A reviewer reading it would be misled. |
| 6 | MED | **`requirements.txt` is a `pip freeze` from a Python 3.14 venv.** It is missing every experiment dependency (pandas, scikit-learn, xgboost, matplotlib, seaborn, umap-learn, pytest, jupyter). It includes many unused transitive pins (kubernetes, bcrypt, opentelemetry, langchain, ...). |
| 7 | MED | **`pytest` from the repo root fails to collect** (4 errors). It recurses into `repos/`, which holds a nested clone of this repo plus MemPalace. Run on its own, `test_agent_guardrails.py` passes 3/3. `test_end_to_end.py` reports "PASSED" even when every LLM call returns 404, because it asserts nothing. |
| 8 | LOW | **No real secrets found** in the working tree or in git history (51 commits). The local `.env` and `.env.local` (each holding a 40-character `GITHUB_TOKEN`) are correctly ignored and were never committed. |

---

## 1. Environment

### 1.1 Interpreters
| Interpreter | Version | Notes |
|---|---|---|
| `python` / `python3` (pyenv shim) | **3.12.12** | Has every runtime and experiment dependency except `umap`. `import src.app` works. |
| `.venv/bin/python` | **3.14.0/3.14.5** (Homebrew) | Has only the frozen `requirements.txt`. **Missing pandas, sklearn, xgboost, matplotlib, seaborn, umap, pytest.** `langchain_core` warns: "Core Pydantic V1 functionality isn't compatible with Python 3.14 or greater." |

The README says "Python 3.11+". In practice the venv the author froze from is 3.14, and the experiments were run in 3.12. **Recommendation:** pin to **Python 3.12** in the README, a `.python-version` file and `pyproject.toml` (`requires-python = ">=3.11,<3.14"`).

### 1.2 Imports vs `requirements.txt`
Third-party imports actually used (src/, scripts/, notebooks/final_experiment.py, notebooks/*.ipynb, tests):

| Import | In requirements.txt? | Where used |
|---|---|---|
| fastapi, uvicorn, pydantic, httpx, requests, chromadb, langgraph, numpy, scipy, python-dotenv | yes (pinned `==`) | src/, scripts/ |
| **pandas** | **NO** | final_experiment.py/.ipynb, other notebooks |
| **scikit-learn** (`sklearn`) | **NO** | final_experiment, baseline.ipynb |
| **xgboost** | **NO** | final_experiment, baseline.ipynb |
| **matplotlib** | **NO** | notebooks |
| **seaborn** | **NO** | notebooks |
| **umap-learn** (`umap`) | **NO** (not installed anywhere) | embedding_rag_explorer.ipynb |
| **pytest** | **NO** | tests |
| jupyter / nbformat / ipykernel | **NO** | needed to run the .ipynb |

Listed but **not imported directly** (transitive deps of chromadb/uvicorn, or unused): `langchain`, `langsmith`, `kubernetes`, `bcrypt`, `build`, `opentelemetry-*`, `rich`, `typer`, `PyYAML`, `tenacity`, `tqdm`, `onnxruntime`, `tokenizers`, `huggingface_hub`, `sympy`, `mpmath`, `grpcio`, `setuptools`, `wheel`, `pyproject_hooks`, and others. `langchain` / `langchain-core` are the only top-level frameworks listed that are never imported (only `langgraph` is used).

Every pin is exact (`==`), so there are no unpinned versions. The problem is the reverse: the file is a 3.14 freeze, so some wheels may not resolve on 3.11. The ChromaDB default embedding (all-MiniLM-L6-v2 ONNX) is **downloaded at runtime** to `~/.cache/chroma` and is not pinned.

**Recommended split:**
- `requirements.txt`: direct runtime deps only, with `==` pins (fastapi, uvicorn[standard], pydantic, httpx, requests, chromadb, langgraph, numpy, scipy, python-dotenv).
- `requirements-experiments.txt`: `-r requirements.txt` plus pandas, scikit-learn, xgboost, matplotlib, seaborn, umap-learn, jupyter, pytest, pinned to the versions in the 3.12 environment that produced the results (capture them with `python -m pip freeze > requirements-lock.txt` from that env).

### 1.3 `package.json`
It is a **task runner only**: npm `scripts` aliases for `python scripts/ingest*.py`, `uvicorn`, `python -m src.chromadb`, and so on. There is no JS build; `static/` is plain JS. The `"dependencies": {"requests": "^2.32.0"}` entry is wrong. It names the unrelated npm package `requests`, not the Python one, so `npm install` would pull a random JS library. Several scripts point at data that doesn't exist (`data/golang_go_sprints.json`, `torvalds/linux`). **Recommendation:** replace it with a `Makefile`, or delete the `dependencies` block and document that it is optional.

---

## 2. Can things start?

| Check | Result |
|---|---|
| `python --version` | `Python 3.12.12` |
| `python -c "import fastapi, chromadb, langgraph"` (3.12) | OK (fastapi 0.135.2, chromadb 1.5.5) |
| `.venv/bin/python -c "import pandas"` | `ModuleNotFoundError: No module named 'pandas'` (the same for sklearn, xgboost, matplotlib, seaborn, umap, pytest) |
| `curl -s localhost:11434/api/tags` | Initially **connection refused** (exit 7). After `ollama list` started the daemon it returned `{"models":[{"name":"gemma3:1b",...}]}`. **`qwen3:0.6b` is not installed.** |
| `python -c "import src.app"` (3.12) | `ok` |
| `.venv/bin/python -c "import src.app"` (3.14) | `ok`, with the `UserWarning: Core Pydantic V1 functionality isn't compatible with Python 3.14 or greater.` |
| `python -m pytest -q test_agent_guardrails.py` | **3 passed, 2 warnings** (PydanticDeprecatedSince20, class-based `config`) |
| `python -m pytest --collect-only` (repo root) | **4 errors**: `ERROR repos/MemPalace/mempalace/tests - ModuleNotFoundError: No module named 'mempalace'`, and `import file mismatch: imported module 'test_agent_guardrails' has this __file__ attribute: .../repos/bibekgupta3333/repo-sprint/test_agent_guardrails.py` |
| `python test_ollama_api.py` | Prints `✓ /api/chat: 404` / `Error: {"error":"model 'qwen3:0.6b' not found"}`. The check mark appears even on failure. |
| `python test_end_to_end.py` | Logs `Recommendation generation failed: Ollama API error: Client error '404 Not Found'`, `Analysis source: abstained`, `Health status: critical`, then **`✓ END-TO-END TEST PASSED`** (exit 0). It is a false pass, and it shows that **abstention currently surfaces as `health_status: critical` with 50% completion**. That is probably not intended, given the ethics doc's goal. |
| `final_experiment.py` (HEAD), sandboxed | exit 0. Real = 81, synthetic = 200, test n = 17. B1 0.947, B2 1.0, H3 1.0, AG median 0.75 (over 63 run files). |
| `final_experiment.py` (working tree), sandboxed | **exit 1**: `KeyError: 'stalled_issues'` at `y_pred_rule = rule_predict(real_test)` (line 143) |
| `final_experiment.ipynb` | Not executed. It needs `chroma_db/` plus Ollama with a working model, and it writes into the gitignored `artifacts/final_experiment/`. |

**Fix for the crash:** in `sprint_row`, also copy the label-deriving fields (for example, iterate over `LEAKAGE_FREE_FEATURES + LABEL_DERIVING_FEATURES + TIGHTLY_COUPLED_FEATURES`) while still training XGB only on `NUMERIC_FEATURES`.

---

## 3. Repo hygiene

### 3.1 Committed junk (tracked in git)
| Path | Problem |
|---|---|
| `src/data/__pycache__/{__init__,github_collector,models,storage}.cpython-312.pyc` | Stale bytecode for modules that **no longer exist**. Fix with `git rm -r --cached src/data/__pycache__`. |
| `docs/.DS_Store` | Tracked despite the `.gitignore`, and modified in the working tree. Fix with `git rm --cached docs/.DS_Store`. |
| `src/ingestion.py` (0 bytes), `src/models/__init__.py` (0 bytes), `src/notebook/__init__.py` (0 bytes) | Empty modules and packages. Nothing imports them. |
| `notebooks/baseline.html` (636 KB) | Rendered output of `baseline.ipynb`. |
| `docs/image/sprint_analysis_report.pdf` (8.4 MB) | The largest tracked file. Move it to the paper supplement or a release asset. |
| `notebooks/chromadb_stats_distribution.ipynb` (3.0 MB) | Embedded outputs. Strip them (`nbstripout`) or keep them on purpose. |

Total tracked files: 129. Nothing tracked is over 10 MB.

### 3.2 Large untracked state on disk (correctly ignored, but **needed for results**)
| Path | Size | Status |
|---|---|---|
| `chroma_db/` | **1.8 GB** (sqlite 1.3 GB) | ignored. **Holds the only copy of the 1,541-sprint evaluation corpus.** |
| `data/` | 657 MB (`mintplex-labs_anything-llm_sprints.json` alone is 274 MB) | ignored via `data/.gitignore` (`*`) |
| `repos/` | 744 MB | ignored. Clones, including a **nested clone of this repo** that breaks pytest. |
| `artifacts/` | 130 MB | ignored, except 4 files. `artifacts/final_experiment/` (the paper results) and 61 of the 63 `runs/*.json` are **not tracked**. |
| `.venv/` | 537 MB | ignored |
| `notebooks/chroma_db/` | 184 KB | ignored (matched by `chroma_db/`). A stray DB. |
| `controlkeel/`, `__pycache__/`, `.pytest_cache/`, `.cache/`, `.DS_Store` files | small | ignored |

### 3.3 `.gitignore` gaps
- Add `*.ipynb_checkpoints/`, `.pytest_cache/`, `.cache/`, `notebooks/.cache/`, `.claude/`, `*.log`.
- `.DS_Store` is already listed, but the tracked copy needs `git rm --cached`.
- Consider un-ignoring a curated `artifacts/paper/` (or `results/`) so the numbers cited in the paper are versioned.
- Add `repos/` to pytest's `norecursedirs` (via `pytest.ini`), or move it outside the repo.

### 3.4 Secrets
Values are redacted below; every hit is a placeholder.
- `.env.example:4` `GITHUB_TOKEN=<placeholder "your_github_personal_access_token_here">`, `:7` `GITHUB_WEBHOOK_SECRET=<placeholder>`, `:28` `API_SECRET_KEY=<placeholder>`, `:13` `POSTGRES_PASSWORD=<weak default "postgres1..">`. PostgreSQL isn't used anywhere in the code, so that section is stale.
- `.cursorrules:343`: `ghp_` followed by x's (placeholder).
- `docs/deployment/deployment_guide.md:109,121,240,243,249,289`: placeholders (`ghp_xxxx…`, `secure_…`, `your_…`).
- `README.md:127`: placeholder.
- **Git history** (all 51 commits): no `ghp_` / `github_pat_` / `hf_` / `sk-` token that isn't a placeholder.
- The local `.env` and `.env.local` each contain a real-looking 40-character `GITHUB_TOKEN`. Both are gitignored and were never committed. **Make sure they never end up in an archive you upload** (for example a Zenodo zip of the working directory).
- `.env.example` sets `OLLAMA_MODEL=llama3:8b-q4`, which conflicts with the README default `qwen3:0.6b`. `src/` doesn't call `load_dotenv`; only `scripts/ingest_local.py` does.

### 3.5 Duplicated or overlapping code
| Files | Relationship |
|---|---|
| `ingest.py` (root, 99 lines) | Legacy simple ingester that uses `src.scrapper.github.GitHubScraper`. Nothing references it (package.json uses `scripts/ingest.py`). **Archive or delete it.** |
| `scripts/ingest.py` (501 lines) | GitHub API ingester. Uses `scripts._core.Scraper`. |
| `scripts/ingest_local.py` (496 lines) | Local-clone + API hybrid ingester. Uses `scripts._core.local_scraper`, which in turn imports `src.scrapper`. Called by `run_org_pipeline.py:267` and `ingest_batch_repos.py:62`. |
| `scripts/_core/scraper.py` (662) vs `src/scrapper/github.py` (391); `scripts/_core/local_scraper.py` vs `src/scrapper/local_git.py` (857) | Two parallel scraper stacks. |
| **Layering inversion** | `src/agents/tools.py` imports `scripts._core`, so library code depends on CLI scripts. |
| `notebooks/final_experiment.py` vs `notebooks/final_experiment.ipynb` | **Different experiments with the same name** (see blocker 1). `scripts/_repair_notebook.py` patches the .ipynb. |
| `src/main.py`, `src/research/harness.py` | CLI and research harness. `src.research` is used only by `src/main.py`. Confirm whether they're part of the paper. |
| `src/chromadb.py` | Shares its name with the `chromadb` package. It works via `python -m src.chromadb`, but invites shadowing bugs. |

Typo: the package is named `scrapper`, not `scraper`.

---

## 4. Uncommitted work on `develop`

`git diff --stat`: 9 files changed, +261 / −193, plus untracked `docs/ethics_reflection.md`.

| File | Change | Risk |
|---|---|---|
| `src/data/features.py` | Adds `LABEL_DERIVING_FEATURES`, `TIGHTLY_COUPLED_FEATURES`, `LEAKAGE_FREE_FEATURES` (the target-leakage fix) | Good change. **Must be committed together with** `final_experiment.py`, which imports it. |
| `notebooks/final_experiment.py` | Switches to `LEAKAGE_FREE_FEATURES`, adds a `sys.path` insert, rewrites `rule_predict` to take a DataFrame | **Broken** (KeyError, see §2). The .ipynb (the real source of the numbers) was **not** updated with the same fix. |
| `src/agents/agents.py` | Adds `RAG_MIN_SIMILARITY` (env var `CK_RAG_MIN_SIMILARITY`, default 0.35) and abstention in LLMReasoner and RiskAssessor | Changes AG behaviour, so **all logged `runs/*.json` predate it**. On abstention, the downstream report shows `health_status: critical` and 50% completion (seen in the e2e run). That is a confident label, which contradicts the abstention intent. |
| `src/agents/state.py` | Adds `abstained` to the source-enum comments | Harmless |
| `docs/data_statistics.md`, `docs/synthetic_data_validation.md` | Rewritten as "regenerated from final_benchmark.json" | The cited JSON is **pre-fix** and its F1 = 1.0 values are leaky. The doc should not present those numbers as current. |
| `README.md` | "11-agent" becomes "10 agent classes / 12 nodes", plus an abstention note | Fine |
| `.gitignore` | Adds `/controlkeel` | Fine |
| `docs/.DS_Store` | Binary change | Should not be tracked at all |
| `docs/ethics_reflection.md` (untracked) | New ethics doc. Cites XGB F1 = 1.0 as leakage. | Fine. Keep its numbers consistent after the re-run. |

**Biggest risk:** committing as-is gives a paper repo whose headline script crashes, whose stored numbers come from a different script, and whose docs describe pre-fix results.

---

## 5. Proposed target layout for the paper artifact

```
repo-sprint/
├── README.md                  # + "Reproduce the results" section (§6)
├── LICENSE                    # MISSING today (package.json says MIT)
├── CITATION.cff               # new
├── pyproject.toml             # new: name, requires-python, pytest config
├── requirements.txt           # runtime, direct deps only
├── requirements-experiments.txt
├── requirements-lock.txt      # full freeze from the 3.12 env that produced results
├── Makefile                   # replaces package.json scripts
├── .env.example               # trimmed: GITHUB_TOKEN, OLLAMA_*, CK_RAG_MIN_SIMILARITY
├── src/sprint_intel/ (or keep src/)
│   ├── app.py
│   ├── agents/
│   ├── data/                  # features.py, preprocessor.py, formatter.py, synthetic_generator.py
│   ├── ingest/                # merged scrapper/ + scripts/_core/
│   │   ├── github.py  local_git.py  core/{scraper,analyzer,processor,local_scraper}.py
│   └── vectorstore.py         # was src/chromadb.py
├── scripts/                   # thin CLIs only
│   ├── ingest.py  ingest_local.py  ingest_batch_repos.py  run_org_pipeline.py
│   ├── prepare_training_data.py  analyze_data.py  process_data.py
│   ├── export_snapshot.py     # NEW: chroma sprint_summary metadata -> data/snapshot/*.parquet
│   └── check_ollama.py        # was test_ollama_api.py
├── experiments/
│   ├── final_experiment.py    # single source of truth for paper tables
│   ├── final_experiment.ipynb # thin viewer, or removed
│   ├── exploratory/           # baseline.ipynb, chromadb_stats_distribution.ipynb, embedding_rag_explorer.ipynb
│   └── configs/final.yaml     # model, temperature, seed, threshold, data snapshot hash
├── results/                   # TRACKED: final_benchmark.json, results_table.csv, figures, run logs used in paper
├── data/
│   ├── README.md              # rewritten with provenance (see below)
│   ├── repos_for_ingestion_100.csv  startup_repos.csv  ...   # tracked inputs
│   └── snapshot/              # released separately (Zenodo/HF) + SHA256SUMS
├── tests/
│   ├── test_agent_guardrails.py
│   └── smoke_end_to_end.py
├── paper/
│   ├── proposal/ (from docs/proposal)  mid-report/  poster/
└── docs/
    ├── architecture/  deployment/  ethics_reflection.md  data_statistics.md  synthetic_data_validation.md
    └── archive/               # presentation prep, figma prompts, planning, early research notes
```

### 5.1 Move list (old → new) and what breaks

| Old | New | What breaks or needs updating |
|---|---|---|
| `ingest.py` | `docs/archive/legacy/ingest.py` (or delete) | Nothing references it |
| `test_agent_guardrails.py` | `tests/test_agent_guardrails.py` | Needs `pythonpath = .` and `testpaths = tests` in pytest config so `from src...` resolves |
| `test_end_to_end.py` | `tests/smoke_end_to_end.py` | Same. Add real asserts (fail on 404 / `source=error`). |
| `test_ollama_api.py` | `scripts/check_ollama.py` | none |
| `notebooks/final_experiment.py` | `experiments/final_experiment.py` | **`ROOT = Path("..").resolve()` (line 36) is cwd-relative.** Change it to `Path(__file__).resolve().parents[1]`. Output dir `artifacts/final_experiment` → `results/`. |
| `notebooks/final_experiment.ipynb` | `experiments/final_experiment.ipynb` | Same `ROOT` logic. `scripts/_repair_notebook.py` hardcodes the notebook path. |
| `notebooks/{baseline,chromadb_stats_distribution,embedding_rag_explorer}.ipynb` | `experiments/exploratory/` | `ROOT`/relative paths inside cells; `notebooks/chroma_db` stray DB |
| `notebooks/baseline.html` | delete (regenerable) | none |
| `scripts/_core/*` | `src/ingest/core/*` | `src/agents/tools.py`, `scripts/ingest.py`, `scripts/ingest_local.py`, `scripts/analyze_data.py`, `scripts/process_data.py` (`from scripts._core import ...`); `sys.path.insert(... parent.parent)` hacks |
| `src/scrapper/{github,local_git}.py` | `src/ingest/{github,local_git}.py` | `scripts/_core/local_scraper.py`, root `ingest.py` |
| `src/chromadb.py` | `src/vectorstore.py` | `src/agents/agents.py:178,782` (`from src.chromadb import SprintChromaDB`); `scripts/run_org_pipeline.py:330` (`-m src.chromadb`); package.json `chroma:*` scripts |
| `src/ingestion.py`, `src/models/`, `src/notebook/` | delete | none (no importers) |
| `src/data/__pycache__/` | `git rm --cached` | none |
| `docs/.DS_Store` | `git rm --cached` | none |
| `mid-report/` | `paper/mid-report/` | none (LaTeX relative figure paths, if any) |
| `poster/` | `paper/poster/` | `\includegraphics` paths in poster/report, if they point at `poster/figures` |
| `docs/proposal/` | `paper/proposal/` | `proposal.tex` → `figures/` stays relative, OK |
| `docs/PRESENTATION_*.md`, `docs/design/`, `docs/planning/`, `docs/experiments/LLM Agentic .../`, `docs/research/` | `docs/archive/...` | Cross-links in `docs/README.md`, `docs/COMPLETE_PIPELINE_GUIDE.md` |
| `docs/image/sprint_analysis_report.pdf` | `paper/supplementary/` or a release asset | README image links (`docs/image/*.jpeg` are referenced) |
| `DATA_PIPELINE.md` | `docs/data_pipeline.md` | README link, if any |
| `package.json` | `Makefile` | Anything that documents `npm run ...` (README, docs/COMPLETE_PIPELINE_GUIDE.md) |
| `artifacts/final_experiment/*` | `results/` (tracked) | `final_experiment.py` OUT path; `docs/data_statistics.md` references |
| `artifacts/runs/` | `results/runs/` (only the runs used in the paper) | `src/agents/metrics_logger.py:159` default `output_dir="artifacts/runs"`; final_experiment glob |

If you rename `src/` to `src/sprint_intel/`, **every** `from src.` import breaks (around 60 sites), and so does `uvicorn src.app:app`. Do that only together with a `pyproject.toml` editable install; otherwise keep `src/` as-is.

### 5.2 `data/README.md`: what it must say (provenance)
- The actual sources: the 17 GitHub repos listed in §0 (with per-repo sprint counts), the scrape dates, the commit SHAs of the `repos/` clones, and API vs local-git mode.
- The sprint windowing rule, and how `is_at_risk` is computed (`RiskLabeler` in `src/data/features.py`). Make clear the label is **rule-derived, not human-annotated**.
- The synthetic data: `data/synthetic_sprints.json` (200 rows used by H3), the generator command and seed (`--seed 42`), the persona config, and which real files it was calibrated from.
- Licences of the source repos, and a note on contributor handles (PII). Use `docs/ethics_reflection.md`.
- Where the frozen snapshot lives (DOI), with SHA256.
- Delete the GH Archive / GHTorrent / 38k / 500 GB text.

---

## 6. Draft: "Reproduce the results" (README section)

> This draft is written to work **after** the author does the pre-release steps below. Steps that can't work today are marked.

### Pre-release (author, one-time)
1. Fix `final_experiment.py` (the KeyError) and make it the **single** source of the paper tables. It should read the frozen snapshot, not live Chroma.
2. Add `scripts/export_snapshot.py`. It should dump all 1,541 `type=sprint_summary` metadata rows (features + `is_at_risk` + `repo_full` + `sprint_id`) from `chroma_db/` to `data/snapshot/real_sprints.parquet`. Copy `data/synthetic_sprints.json` to `data/snapshot/`, then write `SHA256SUMS`. Publish to Zenodo or Hugging Face (small: about 1.5k rows). Optionally publish a `chroma_db.tar.zst` as well, for the RAG/agent runs.
3. Log `model`, `temperature`, `seed`, `git_sha`, `CK_RAG_MIN_SIMILARITY` and the snapshot hash in every `run_metrics_*.json` (`src/agents/metrics_logger.py`).
4. Re-run B1/B2/H3/B4/AG after the leakage fix and the abstention change, commit `results/`, and update `docs/data_statistics.md`, `docs/ethics_reflection.md` and the paper.

### Reproduce (reader)

```bash
# 0. Requirements: macOS/Linux, Python 3.12, git, Ollama >= 0.4, ~4 GB disk (~6 GB with the Chroma DB)
git clone https://github.com/bibekgupta3333/repo-sprint.git
cd repo-sprint
git checkout <paper-tag>          # e.g. v1.0-paper

# 1. Python environment
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-experiments.txt   # runtime + pandas/sklearn/xgboost/matplotlib/seaborn/pytest

# 2. Sanity tests (no LLM needed)
python -m pytest -q tests/test_agent_guardrails.py      # expect: 3 passed

# 3. Data snapshot (no GitHub token needed)
#    Download from <DOI> into data/snapshot/ then verify:
(cd data/snapshot && shasum -a 256 -c SHA256SUMS)

# 4. Classical baselines B1 (rule), B2 (XGB real-only), H3 (XGB + synthetic)
python experiments/final_experiment.py --skip-llm --skip-agentic
#    -> results/results_table.csv, results/final_benchmark.json, figures
#    Deterministic: np.random.seed(42), XGB random_state, fixed real-only test split.

# 5. LLM components (B4 zero-shot and AG agentic+RAG)
ollama serve &                     # separate terminal
ollama pull qwen3:0.6b             # exact model used in the paper; record digest:
curl -s localhost:11434/api/tags   # compare digest with results/final_benchmark.json["llm"]["digest"]
# AG needs the vector store:
#   download chroma_db.tar.zst from <DOI> and extract to ./chroma_db
#   (or rebuild: python -m src.chromadb --org <org> --repo <repo> for each repo in data/README.md; slow, and GitHub content drifts)
export OLLAMA_MODEL=qwen3:0.6b OLLAMA_TEMPERATURE=0 CK_RAG_MIN_SIMILARITY=0.35
python experiments/final_experiment.py           # full run incl. B4 + AG
#    Expect B1/B2/H3 to match exactly; B4/AG within the variance reported in the paper
#    (small LLM, CPU/GPU nondeterminism even at temperature 0).

# 6. (Optional) Interactive app
uvicorn src.app:app --host 127.0.0.1 --port 8000
# open http://127.0.0.1:8000

# 7. (Optional) Re-collect data from GitHub (NOT bit-reproducible; repos change over time)
cp .env.example .env               # set GITHUB_TOKEN
python scripts/run_org_pipeline.py https://github.com/<org> --repos <r1> <r2> <r3>
python src/data/synthetic_generator.py --count 200 --personas auto --seed 42
```

**What works today, without the pre-release fixes:**
- Step 2 works if you run `python -m pytest -q test_agent_guardrails.py` from the root. A bare `pytest` fails because of `repos/`.
- Step 4 works only with the **HEAD** version of `notebooks/final_experiment.py`, run as `cd notebooks && python final_experiment.py`. It reproduces nothing in the paper (n_test = 17, not 309).
- The paper's n = 309 numbers can be regenerated only via `notebooks/final_experiment.ipynb` against the author's local `chroma_db/`, which isn't distributed.
- Step 5 fails until `ollama pull qwen3:0.6b` is run. The `llama3` B4 baseline needs `ollama pull llama3`.

---

## 7. Prioritized to-do
1. Fix the KeyError and pick one experiment file. Export the 1,541-row snapshot from `chroma_db` before anything touches that DB.
2. Re-run all baselines after the leakage and abstention changes, and track `results/`.
3. Pin the LLM (name + digest), temperature 0 and a seed, and log them per run.
4. Rewrite `data/README.md` with real provenance.
5. Split the requirements (add the experiment deps), pin Python 3.12, and add `pytest.ini` (`testpaths = tests`, `norecursedirs = repos .venv chroma_db data`).
6. `git rm --cached` the `.pyc` files and `docs/.DS_Store`. Delete the empty modules and the root `ingest.py`. Add a LICENSE and CITATION.cff.
7. Make `test_end_to_end.py` actually assert. Reconsider abstention mapping to `critical`.
8. Then do the structural moves in §5.1, as a separate commit.
