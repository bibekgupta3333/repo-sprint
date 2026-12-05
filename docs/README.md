# Documentation

| Document | Purpose |
|---|---|
| [data_pipeline.md](data_pipeline.md) | Ingestion → windowing → features → ChromaDB pipeline |
| [data_statistics.md](data_statistics.md) | What the dataset actually contains |
| [synthetic_data_validation.md](synthetic_data_validation.md) | Synthetic sprint generator and its validation |
| [ethics_reflection.md](ethics_reflection.md) | Who is affected, data gaps, failure modes |
| [paper/](paper/) | Paper draft (`main.tex`), action plan, and the four audit reports in `paper/reviews/` |
| [poster/](poster/) | Data-driven poster figures |
| [archive/](archive/) | Presentation slides and prep notes (historical; paths refer to the pre-monorepo layout) |

## Old → new paths (December 2026 monorepo reorganisation)

The audit reports in `paper/reviews/` and the files in `archive/` were written before the move and use the old paths.

| Old | New |
|---|---|
| `src/data/*` | `apps/common/sprint_common/data/*` |
| `src/scrapper/*` | `apps/common/sprint_common/ingest/*` |
| `scripts/_core/*` | `apps/common/sprint_common/ingest/core/*` |
| `src/chromadb.py` | `apps/common/sprint_common/vectorstore.py` |
| `src/agents/*` | `apps/agents/sprint_agents/*` |
| `src/app.py`, `static/` | `apps/frontend/sprint_frontend/app.py`, `…/static/` |
| `src/main.py` | `apps/cli/sprint_cli/agent_cli.py` |
| `scripts/*.py` | `apps/cli/sprint_cli/*.py` (run as `python -m sprint_cli.<name>`) |
| `test_ollama_api.py` | `apps/cli/sprint_cli/check_ollama.py` |
| `src/research/harness.py` | `apps/agent-evaluations/sprint_eval/harness.py` |
| `notebooks/final_experiment.py` | `apps/agent-evaluations/sprint_eval/final_experiment.py` |
| `notebooks/*.ipynb` | `apps/agent-evaluations/notebooks/*.ipynb` |
| `test_*.py` | `apps/tests/{unit,integration}/` |
| `package.json` scripts | `Makefile` targets (`make help`) |
| `DATA_PIPELINE.md`, `paper/`, `poster/` | `docs/data_pipeline.md`, `docs/paper/`, `docs/poster/` |
