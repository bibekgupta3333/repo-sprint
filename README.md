# Intelligent Sprint Analysis Using Agentic System for Startup Projects

## About

This project is a local-first sprint intelligence system for GitHub-based software teams. It combines feature extraction, retrieval-augmented generation, and multi-agent LLM reasoning to analyze sprint activity, identify risks, and generate evidence-backed recommendations.

The application runs against local Ollama models and can use GitHub data for ingestion and analysis workflows.

## Key Features

- **Data Ingestion**: Automatically collect and process GitHub repositories (issues, pull requests, commits, discussions)
- **Multi-Agent Analysis**: LangGraph orchestration over 10 agent classes (12 orchestrator nodes) for feature extraction, risk assessment, sprint forecasting, and recommendations. Agents abstain when RAG retrieval similarity is below `CK_RAG_MIN_SIMILARITY` (default 0.35).
- **Retrieval-Augmented Generation**: Context-aware analysis powered by ChromaDB vector store and local Ollama LLMs
- **Interactive UI**: Configure analysis parameters, select local Ollama models, view sprint insights and recommendations
- **Local-First**: All processing happens locally—no cloud dependencies, no external API calls to LLM providers

## Quick Start Workflow

1. **Install & Setup** (5 mins)
   - Install dependencies and configure environment variables
   - Start Ollama server locally

2. **Ingest Data** (5–10 mins)
   - Navigate to the **Ingestion** tab
   - Provide GitHub organization URL and repository names
   - Configure ingestion parameters (synthetic data, data generation settings)
   - Click "Run Pipeline"

3. **Analyze Sprints** (5–15 mins)
   - Go to the **Sprint Analysis** tab
   - Select repository and upload sprint JSON data, or use demo data
   - Choose evaluation mode (Resilient, Synthetic, Real)
   - Select desired local Ollama model
   - Click "Run Inference" to trigger the agent pipeline
   - View results and recommendations

## Repository Layout

The code is organised as a small Python monorepo. Each app under `apps/` ships one importable package:

| Path | Package | What it contains |
|---|---|---|
| `apps/common/` | `sprint_common` | Shared code: GitHub/local-git scrapers (`ingest/`), sprint windowing, features and labels (`data/`), ChromaDB store (`vectorstore.py`), project paths |
| `apps/agents/` | `sprint_agents` | LangGraph multi-agent pipeline, Ollama client, tools and guardrails |
| `apps/frontend/` | `sprint_frontend` | FastAPI server (`app.py`) and the static web UI (`static/`) |
| `apps/cli/` | `sprint_cli` | Command-line tools: ingestion, org pipeline, training-data preparation, analysis |
| `apps/agent-evaluations/` | `sprint_eval` | Final experiment runner, research harness, notebooks |
| `apps/tests/` | — | Unit tests (`unit/`) and Ollama-dependent integration tests (`integration/`) |
| `docs/` | — | Data statistics, ethics reflection, paper draft (`docs/paper/`), poster figures |

Runtime data stays at the repository root and is git-ignored: `data/`, `chroma_db/`, `artifacts/`, `repos/`.

Dependency direction: `sprint_common` ← `sprint_agents` ← `sprint_frontend` / `sprint_cli` / `sprint_eval`.

## Methodology

The sprint intelligence system follows a multi-stage pipeline:

```mermaid
graph TD
    A["GitHub Repository<br/>(Issues, PRs, Commits)"] -->|Data Ingestion| B["Data Collection & Processing<br/>(ChromaDB Vector Store)"]
    
    B -->|Feature Extraction| C["Data Pipeline<br/>(Metrics, Activity, Dependencies)"]
    
    C -->|Context Preparation| D["Retrieval-Augmented Generation<br/>(RAG)"]
    
    D -->|Input to 11-Agent Pipeline| E["Multi-Agent Analysis"]
    
    E -->|Router Agent| F["Data Collector"]
    E -->|Feature Extraction Agent| G["Feature Engineer"]
    E -->|Risk Detection Agent| H["Risk Assessor"]
    E -->|Planning Agent| I["Sprint Planner"]
    E -->|Recommendation Agent| J["Recommender"]
    
    F --> K["Consolidated Analysis"]
    G --> K
    H --> K
    I --> K
    J --> K
    
    K -->|Sprint Health Score| L["Sprint Intelligence Report"]
    K -->|Risk Metrics| L
    K -->|Recommendations| L
    
    L --> M["Interactive UI<br/>(Sprint Analysis Tab)"]
    
    style A fill:#e1f5ff
    style B fill:#fff3e0
    style C fill:#fff3e0
    style D fill:#f3e5f5
    style E fill:#f3e5f5
    style K fill:#e8f5e9
    style L fill:#fff9c4
    style M fill:#c8e6c9
```

**Key Stages:**
1. **Data Ingestion**: Collect GitHub repository data (issues, PRs, commits, discussions)
2. **Feature Extraction**: Process raw data into actionable sprint metrics
3. **Retrieval-Augmented Generation (RAG)**: Use ChromaDB vector store to provide context-aware prompts
4. **Multi-Agent Analysis**: 10 specialized agent classes orchestrated as 12 LangGraph nodes analyze different aspects in parallel
5. **Report Generation**: Consolidate findings into sprint health scores, risk assessments, and actionable recommendations

## Setup

### Prerequisites

- **Python 3.11+**
- **Git**
- **Ollama** (install from [ollama.ai](https://ollama.ai))
  - Local Ollama server must be running at `http://localhost:11434`
  - Default model: `qwen3:0.6b` (auto-installed during setup)
- **GitHub Token** (required for GitHub API ingestion)
  - Create a personal access token at [github.com/settings/tokens](https://github.com/settings/tokens)

### Step 1: Clone & Environment

```bash
git clone https://github.com/bibekgupta3333/repo-sprint.git
cd repo-sprint
```

### Step 2: Python Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
make install          # pip install -e ".[eval]"
# contributors: make install-dev  (adds ruff, pytest, pre-commit hooks)
```

`requirements.txt` is kept as a pinned snapshot of the original environment; `pyproject.toml` is the source of truth.

### Step 3: Configure Environment Variables

Create a `.env` file or export these variables:

```bash
# GitHub API access (required for ingestion)
export GITHUB_TOKEN=your_github_personal_access_token

# Ollama LLM configuration (optional—defaults shown)
export OLLAMA_BASE_URL=http://localhost:11434
export OLLAMA_MODEL=qwen3:0.6b
export OLLAMA_TEMPERATURE=0.7      # 0 for reproducible runs
export OLLAMA_SEED=                # e.g. 42

# Where run metrics and inference history are written (default: ./artifacts)
export REPO_SPRINT_ARTIFACTS_DIR=
```

See `.env.example` for the full list. `GITHUB_TOKEN` is only needed for GitHub API ingestion; local/offline ingestion and analysis of existing sprint files work without it.

**Note:** The app reads either `GITHUB_TOKEN` or `GH_TOKEN` for GitHub authentication.

### Step 4: Start Ollama

In a separate terminal:

```bash
ollama serve          # skip if the Ollama app is already running
make ollama-pull      # ollama pull qwen3:0.6b
make ollama-check     # verifies the server and that the model is installed
```

This starts the Ollama server at `http://localhost:11434` and downloads the default model.

### Step 5: Run the Application

```bash
make run
# equivalent: uvicorn sprint_frontend.app:app --host 0.0.0.0 --port 8000 --reload
```

Open your browser to `http://localhost:8000`

## Run the Pipelines End-to-End

With Ollama running and `qwen3:0.6b` pulled:

| Pipeline | Command | What you get |
|---|---|---|
| Agent analysis (CLI) | `make analyze` (defaults: `SPRINT_FILE=data/mintplex-labs_anything-llm_sprints.json SPRINT_ID=sprint_009`) | Health, risks, recommendations; the summary shows `analysis=llm, risk=llm, recommendation=llm` when the LLM stages succeed (~30–60 s on CPU) |
| Web UI | `make run`, open http://localhost:8000 → Sprint Analysis | Same pipeline from the browser; repo-only mode uses the local `data/<owner>_<repo>_sprints.json` |
| Offline data pipeline | `make demo-offline DEMO_OUT=/tmp/repo-sprint-demo` | Ingests this repo from git (no token), windows it into 14-day sprints, indexes it in a fresh ChromaDB and runs a retrieval query |
| Final experiment | `make experiment ARGS="--out /tmp/final_experiment --limit 5"` | Baselines + zero-shot LLM + agentic run on a small subset; CSV/JSON/PNGs in `--out` |

If Ollama is down, the agent pipeline still completes in resilient mode using rule-based fallbacks (sources show `fallback`). Run `make test-integration` to check the real-Ollama path.

## Navigation Guide

### Ingestion Tab
- Provide GitHub organization URL (e.g., `https://github.com/mintplex-labs/`)
- List repositories to ingest (comma-separated)
- Adjust ingestion parameters as needed
- Click **Run Pipeline** to start data collection and processing

### Sprint Analysis Tab
- Select repository owner and name
- Upload sprint JSON file, or use **Demo (Mock Data)** for testing
- Choose evaluation mode:
  - **Resilient (Graceful fallbacks)**: Recommended for most use cases
- Select a local Ollama model from the dropdown
- Click **Run Inference**
- View analysis results and sprint recommendations

### About System Tab
- View system status and configuration details

## Customizing the Ollama Model

You can change the Ollama model at runtime:

1. In the **Sprint Analysis** tab, select a different model from the **Model Selector** dropdown
2. Or update the `OLLAMA_MODEL` environment variable before starting the app
3. Ensure the selected model is installed locally: `ollama pull <model-name>`

Popular lightweight models:
- `qwen3:0.6b` (default, ~400MB)
- `llama2:7b` (~4GB)
- `mistral:7b` (~4GB)

## Command-Line Tools

All former `npm run ...` scripts are now `make` targets (run `make help`). Extra flags go in `ARGS`:

```bash
make ingest ARGS="golang go --diffs --days 14"
make ingest-local ARGS="repos/Mintplex-Labs/anything-llm --owner Mintplex-Labs --repo anything-llm --diffs"
make org-pipeline ARGS="https://github.com/mintplex-labs --repo-count 5"
make synthetic ARGS="--count 100 --personas auto"
make chroma-ingest ARGS="--org Mintplex-Labs --repo anything-llm --query-test"
make experiment ARGS="--out /tmp/final_experiment --skip-llm"
```

Each tool also runs directly as a module, e.g. `python -m sprint_cli.ingest --help`.

## Development

```bash
make lint            # ruff check
make format          # ruff format + safe autofixes
make test            # unit tests, no Ollama or network needed
make test-integration  # needs a running Ollama
make check           # what CI runs
```

Code style: classes for stateful components (scrapers, stores, agents, services, CLI commands) and pure functions for stateless transforms (metric maths, parsing, formatting). Ruff enforces formatting and linting; pre-commit runs it on every commit.

## Notes

- **GitHub token required**: The app needs a GitHub personal access token for API-based data ingestion. You can ingest local repositories without a token, but GitHub API workflows require authentication.
- **Ollama must be running**: Always start `ollama serve` in a separate terminal before starting the application.
- **Model selection UI**: The Sprint Analysis tab includes a dropdown to select from installed Ollama models at runtime. Your selection applies only to that analysis run.
- **Troubleshooting**: If models don't appear in the dropdown, check that Ollama is running at `http://localhost:11434` and that models are installed locally.

