# Documentation & Research-Writing Audit — repo-sprint

**Project:** "Intelligent Sprint Analysis Using Agentic System for Startup Projects"
**Audit date:** 2026-12-05 · **Branch:** `develop` (working tree includes uncommitted edits to `docs/data_statistics.md`, `docs/synthetic_data_validation.md`, `README.md`, `notebooks/final_experiment.py`, `src/data/features.py`; `docs/ethics_reflection.md` is untracked)
**Mode:** read-only. No project files were modified.

---

## 0. Executive summary (read this first)

The repository contains three generations of writing that were never reconciled:

| Generation | Dates | Documents | What it describes |
|---|---|---|---|
| **G1 — Plan / aspiration** | Feb 13–15 2026 | `proposal.tex`, `docs/research/*`, `docs/architecture/*`, `docs/experiments/*`, `docs/deployment/*`, `docs/design/*`, `PROJECT_OVERVIEW_DIAGRAMS.md`, `docs/README.md`, proposal figures | 6 agents, Llama-2/3-8B + LoRA, 120 multimodal features, 9,000 GH-Archive sprints from 500 orgs + 5,000 GPT-4 synthetic, 3-class outcome labels, human trust study, Streamlit + PostgreSQL + Docker |
| **G2 — Mid-project** | Mar 20 – Apr 10 | `mid-report/main.tex`, `data_statistics.md` (committed version), `synthetic_data_validation.md` (committed), `planning/*`, `COMPLETE_PIPELINE_GUIDE.md`, `proposal/poster.md` | 3 repos (go/kubernetes/linux), 46 real sprints, 5,000 template synthetic, 5,040 labelled rows, 18 features, n=19 test set, XGB F1 0.933 |
| **G3 — Final / presentation** | Apr 22–23 (+ uncommitted fixes) | `PRESENTATION_SLIDES.md`, `PRESENTATION_PREP.md`, `README.md`, `artifacts/final_experiment/*`, `ethics_reflection.md`, uncommitted `data_statistics.md` / `synthetic_data_validation.md` | 10 agent classes / 12 LangGraph nodes ("11 agents"), qwen3:0.6b via Ollama, 17 repos / 280K Chroma docs, 1,541 real sprints, 200 (or 5,000) synthetic, rule-derived binary label, XGB F1 = 1.0 (leakage), agentic F1 0.857 on **8** sprints |

**The paper must be written from G3, using G1 only for motivation and G2 only as a "lessons learned / iteration" note.** Almost every quantitative claim differs between generations.

**Five issues that would sink a paper review if not fixed:**

1. **Label is a deterministic function of the input features (target leakage).** XGBoost F1 = 1.0 is tautological. The uncommitted `data_statistics.md` already says so; slides call it a "consistency check". The paper cannot present any F1 on this label as predictive performance. A leakage-free re-run (13 `LEAKAGE_FREE_FEATURES`) has not yet produced a committed benchmark.
2. **Headline agentic result (F1 = 0.857) is on n = 8 sprints**, after a pipeline bug-fix chosen while looking at the same slice; the barplot (`artifacts/final_experiment/results_barplot.png`) is titled "real-only test set (n=309)" and places it next to n=309 results — misleading.
3. **Dataset provenance is not reproducible from current files.** `final_benchmark.json` reports 924/308/309 real sprints (=1,541), but `notebooks/final_experiment.py` (both committed and working-tree versions) loads only three files containing **76 + 1 + 4 = 81** real sprints on disk today. The regenerated `data_statistics.md` repeats the 1,541 figure and attributes it to those three files. Resolve before writing.
4. **Literature base is partly unverifiable.** `docs/research/gap_similar_research.md` lists 50 "papers" with generic titles, no DOIs, several placeholder-style author lists, and ends with "References are representative of the state-of-the-art" — it must not be used as a citation source. Several `references.bib` entries have mismatched year/venue/DOI/author data (Section 4).
5. **Many G1/G2 documents state planned results as achieved** — most seriously `docs/proposal/poster.md` (a baseline table with F1 for "Multi-agent without RAG", "Blocker detection 0.88+", RAM 14 GB, "Docker-ready", none of which were measured) and proposal figure `6_evaluation_framework.png` (bar chart of invented results).

---

## 1. Inventory

Status key: **Current** = consistent with code/artifacts as of Apr 23 + working tree · **Outdated** = superseded numbers/design · **Duplicate** = substantially repeats another doc · **Planning-only** = design/aspiration, never implemented as described.
Paper usefulness: ★★★ reuse directly · ★★ reuse with heavy edits · ★ background only · ✗ do not use.

### 1.1 Top level

| File | Purpose | Status | Paper |
|---|---|---|---|
| `README.md` | Setup + feature list; mermaid of pipeline | Mostly current (FastAPI, Ollama qwen3:0.6b, abstention threshold `CK_RAG_MIN_SIMILARITY`=0.35). Internally inconsistent: "10 agent classes (12 orchestrator nodes)" vs mermaid "11-Agent Pipeline" | ★★ (system description, abstention mechanism) |
| `DATA_PIPELINE.md` | 3-step ingest → preprocess → Chroma format | Partly outdated (examples go/kubernetes/linux; "no token needed" vs README "token required") | ★★ (Data collection subsection) |
| `PRESENTATION_PREP.md` | **Not at root** — lives at `docs/PRESENTATION_PREP.md` (see below) | — | — |

### 1.2 `docs/`

| File | Purpose | Status | Paper |
|---|---|---|---|
| `docs/README.md` | Doc index | Outdated (Feb 15). 5 broken links: `thesis_proposal.md`, `quick_reference.md`, `../data/DOWNLOAD_SUMMARY.md`, `../data/PURIFICATION_GUIDE.md`, `../scripts/README.md` | ✗ |
| `docs/PRESENTATION_SLIDES.md` | 16-slide final deck + extensive Q&A appendices | **Most current narrative** (Apr 23) but has internal contradictions (see §2) | ★★★ (RQs, limitations, RAG design, results framing) |
| `docs/PRESENTATION_PREP.md` | Audit/defense prep: defensible claims vs gaps, fix list | Current (Apr 22); best honest gap list | ★★★ (Threats to validity, Limitations) |
| `docs/data_statistics.md` (working tree) | Real/synthetic split, labeling formula, leakage-free feature set | Current & honest about leakage, **but** sprint-source attribution (1,541 from 3 files) does not match files on disk (81) | ★★★ after reconciliation |
| `docs/synthetic_data_validation.md` (working tree) | Synthetic corpus (200), personas, what can't be concluded | Current; committed version (5,000 + "PASS") is outdated | ★★★ |
| `docs/ethics_reflection.md` (untracked) | Stakeholders, representation gaps, worst-case failure, consent, deployment conditions | Current; good | ★★★ (Ethics / Broader impact section) — commit it |
| `docs/COMPLETE_PIPELINE_GUIDE.md` (1,780 lines) | End-to-end data pipeline walkthrough, ER diagram, KS results, troubleshooting | Mostly current for data layer (Apr 10); contains the **real KS failures list** | ★★ (Data + synthetic method; KS table) |
| `docs/PROJECT_OVERVIEW_DIAGRAMS.md` | Mermaid diagrams of G1 design (multi-modal, 2–3 repos, 16 GB) | Planning-only / outdated | ✗ (or ★ for motivation figure) |

### 1.3 `docs/proposal/`

| File | Purpose | Status | Paper |
|---|---|---|---|
| `proposal.tex` | IEEE proposal: motivation, related work, 4 innovations, method, eval plan, timeline | Planning-only; nearly all method/data claims superseded | ★★ for Intro/Motivation/Related Work skeleton only (after fixing unsupported statistics) |
| `references.bib` | 13 entries | Several metadata errors (§4) | ★★ after fixing |
| `poster.md` (603 lines) | Poster content, "status snapshot April 2026" | **Mixed and misleading**: data section describes 3 repos/46 sprints *and* 21 repos/1,978 examples *and* 2,000 synthetic; results tables present targets as measurements | ✗ for numbers; ★ for layout ideas |
| `figures/*.png` (11 files) | Proposal illustrations | All are 640×640 **JPEG files with .png extension**, AI-illustration style, describe G1 design | Mostly ✗ (§5) |

### 1.4 `docs/research/`

| File | Purpose | Status | Paper |
|---|---|---|---|
| `research_objectives.md` | 5 objectives, RQ1–RQ5 (+sub-RQs), H1–H5, success metrics | Planning-only (Feb 15); targets (F1>0.90, BLEU>0.70, "within 3% of GPT-4", "NeurIPS/ICML/ICSE/FSE by Aug 2026") | ★ (to derive honest RQs; mark what was not tested) |
| `similar_papers_bibliography.md` | "50+ papers" annotated bib + comparison matrix | Partly unverifiable; several title/venue mismatches; comparison matrix claims unsubstantiated ("+35% accuracy", "4× trust") | ★ (only entries with BibTeX that verify) |
| `gap_similar_research.md` (970 lines) | 50 "paper" summaries + gap analysis | **Unverifiable**; no titles that resolve, no DOIs, self-declared "representative" references; contains GPT-4/Claude API design contradicting local-first | ✗ — do not cite; do not reuse its statistics |
| `evaluation_research_comprehensive.md` (2,542 lines) | Full eval protocol (temporal split, LOOO, cold-start, human study) | Planning-only | ★ (Future work; reuse protocol language for the human-study plan) |
| `evaluation_research_intelligent_sprint_analysis_startups.md` (509 lines) | Same title/version/date as above; condensed | **Duplicate** of the comprehensive version | ✗ (delete or merge) |

### 1.5 `docs/architecture/`, `docs/experiments/`, `docs/planning/`, others

| File | Purpose | Status | Paper |
|---|---|---|---|
| `architecture/system_architecture.md` | C4-style design: Streamlit, PostgreSQL, Redis, Llama-3-8B Q4, multimodal feature modules | Planning-only (app is FastAPI + static JS, ChromaDB only, qwen3:0.6b) | ✗ |
| `architecture/database_design.md` | PostgreSQL schema + Chroma collections | Planning-only (no PostgreSQL in implementation) | ✗ (Chroma collection part ★) |
| `architecture/ml_validation_architecture.md` | Test pyramid, A/B, human eval, monitoring | Planning-only | ★ (Future work) |
| `experiments/LLM Agentic Architecture for Organization-Level Sprint Intelligence/README.md` | Index | Planning-only; folder name says "Organization-Level", content says 2–3 repos | ✗ |
| `…/llm_agentic_architecture.md` | "60+ page" spec: M4 Pro memory budget, 13 tables, use cases | Planning-only | ✗ |
| `…/deep_llm_agent_architecture.md` | Per-agent deep dive (Llama-3-8B-Q4 + LoRA, 10 agents incl. Embedding/LLM Reasoner/Sprint Analyzer) | Closest G1 doc to final agent set (updated Mar 26) | ★★ (agent role descriptions, after aligning with `src/agents/`) |
| `…/visual_diagrams.md` | Mermaid I/O diagrams (GraphQL, CI/CD, milestones) | Planning-only | ✗ |
| `planning/WBS.md` | 14-week WBS, phase status | Outdated (Mar 24/Apr 11: "Phase 3–6 not started") | ✗ |
| `planning/local_ingestion_strategy.md` | Local-git ingestion to bypass API limits | Current & implemented (65K commits in ~40 s) | ★★ (Data collection, engineering contribution) |
| `planning/synthetic_augmentation_strategy.md` | H3 plan: 5,475-sprint augmented set, splits, KS plan | Outdated plan (H3 run used 200 synthetic) | ★ (method rationale) |
| `deployment/deployment_guide.md` | Docker / M4 Pro deployment | Outdated (compose file removed in 3e7b6ac) | ✗ |
| `design/figma_design_prompts.md` | Prompts for AI-generated UI mockups (Streamlit) | Planning-only | ✗ |
| `docs/image/ingestion_page.jpeg`, `sprint_analysis_page.jpeg`, `sprint_analysis_report.pdf` | Real UI screenshots + sample report | Current | ★★ (system demo figure / appendix) |

### 1.6 `mid-report/`

| File | Purpose | Status | Paper |
|---|---|---|---|
| `mid-report/main.tex` | Mid-progress report (Mar 28) | Outdated. **Will not compile cleanly**: all `\cite{kalliamvakou2014promises,…}` keys do not match the `\bibitem{Kalliamvakou2014,…}` keys → every citation renders "[?]"; figure path `figure/5_dataset_composition.png` does not exist (`mid-report/` contains only `main.tex`) | ★ (iteration history; local-git engineering story; persona table) |

### 1.7 Figures directories

`poster/figures/` contains only data-profiling PNGs D2–D13 (no poster source file in `poster/`). Also relevant (outside requested scope but load-bearing): `artifacts/final_experiment/{results_barplot,confusion_matrices,feature_importance}.png` and `artifacts/*_slide.png` (six slide renders, not reviewed in detail). See §5.

---

## 2. Research questions, objectives, hypotheses, contributions — and contradictions

### 2.1 What each document states

**Proposal (`proposal.tex`, Feb 15)**
- Problem: lightweight, instantly deployable, explainable sprint insight for 2–3-repo startups without history/cloud.
- 4 innovations: (1) multi-modal (6 modalities) multi-agent architecture; (2) cross-repo dependency intelligence with **GNN embeddings**; (3) RAG explainability (top-5, ≥0.70 cosine); (4) synthetic bootstrapping + **LoRA** (cold start "6–12 months → <1 week").
- Targets: outcome F1 ≥ 0.85 (3-class), blocker F1 ≥ 0.88, trust ≥ 4.2/5 vs 2.8 without RAG, p95 < 60 s on 16 GB.
- Baselines: rule, XGBoost (120 feats), single-prompt LLM, multi-agent w/o RAG.
- Academic contributions: "first empirical evaluation of multi-agent LLM systems for cross-repository sprint analysis", synthetic method, eval framework, PEFT insights; publicly released dataset.

**Research objectives (`research_objectives.md`)**
- O1 cross-repo dependency (F1 > 85%, coverage > 90%); O2 real-time explainable blocker detection (F1 > 0.88, BLEU > 0.70, trust > 80%); O3 synthetic cold-start (5,000+, <5% F1 gap, KS p > 0.05); O4 LoRA adaptation (+10–15% F1); O5 local deployment (Llama-3-8B-Q4, within 3% of GPT-4).
- RQ-Main + RQ1–RQ5 (data/features, LLM integration, real-time, explainability, generalization).
- H1 multimodal +15% F1; H2 RAG +50% trust, same accuracy; H3 70% synthetic within 5% F1; H4 local ≥95% of GPT-4; H5 cross-repo detects 30%+ more blockers.
- Comparison baselines include LSTM, Random Forest, GPT-4 upper bound.

**Mid-report (Mar 28)**: same 6 agents; Llama-3-8B; 18 features; H3 split; XGB F1 0.933 (n = 19); Single-LLM F1 0.182; "agentic pipeline implementation completed" (4 reasoning agents).

**Final slides (Apr 23)**
- Main RQ: *Can a local, multi-agent LLM system with RAG produce trustworthy, explainable sprint-health predictions on small-team repositories, including cold-start projects?*
- RQ1 RAG vs vanilla (citation parse-rate + manual audit); RQ2 ≤1B local LLM + fallback vs big LLM; RQ3 synthetic for cold start without polluting real F1; RQ4 multi-agent vs single prompt (parse rate, latency variance); RQ5 laptop-runnable (≤16 GB, p50 ≤ 60 s).
- Explicit scope guardrail: no claim to predict real missed milestones (label is rule-based).
- Contributions: end-to-end local multi-agent RAG pipeline; persona-calibrated synthetic generator (KS 8/15); 280K-doc Chroma corpus; five baselines on frozen real-only test set; honest limitations.

**Presentation prep / research harness**: Objectives 1 and 3 "claim-eligible" (`artifacts/research/research_claim_report.json`); 2, 4, 5 excluded as "simulated_or_stubbed_or_non_local".

### 2.2 Contradiction matrix

| Dimension | Proposal (Feb) | Research docs (Feb) | Mid-report (Mar) | Poster.md (Apr) | Slides / Prep (Apr 22–23) | README / code / artifacts (now) |
|---|---|---|---|---|---|---|
| **# agents** | 6 | "7 agents" (timeline), 10 in deep-dive doc | 6 (+ "4 reasoning agents" in pipeline) | "Six core" + dependency/synthetic/LoRA; also a 7-item list | **11 agents, 4 call LLM** | **10 agent classes, 12 LangGraph nodes** (`router`, `sprint_analyzer` are nodes without classes); README itself says both "10/12" and "11-Agent" |
| **LLM** | Llama-2-7B-Instruct (text says "Llama-3"); figures say "Llama 3.1 8B" | Llama-3-8B-Q4; bibliography says base model "Llama-3-70B" | Llama-3-8B | "6 Local LLM LoRA" | qwen3:0.6b (agentic) vs Llama-3-8B (B4 baseline) | qwen3:0.6b default; Appendix C prompt uses `llama3` |
| **LoRA** | Core method; r=16, 0.3% params, multitask loss, hyperparameters given | Objective 4 | "Targets" LoRA | "LoRA fine-tuning on real+synthetic keeps training feasible" (present tense) | "LoRA adapter is a stub" | `lora_training_orchestrator_agent.py` placeholder; harness excludes O4 |
| **Scope** | Cross-repo, 2–3 repos/org | "Org-wide multi-repo" (bibliography), "Organization-Level" (experiments folder), "2–3 repos" elsewhere | 3 huge OSS repos (go, k8s, linux) | 21 "startup-shaped" repos | 17 repos; "single-repo UI today" | UI analyses one repo per run; cross-repo only in orchestrator; dependency detection is regex |
| **Real data** | 9,000 sprints, 500 orgs, 1,500 repos, GH Archive | same | 3 repos, 1,578 docs, 46 sprints (text also says ~40 real in 5,040) | 3 repos/46 sprints **and** 21 repos/1,978 examples | 17 repos, 1,541 sprints, 280,418 docs; Prep also says "344 sprints" | `chromadb_summary.json`: 1,541 sprint_summary docs but `n_sprints` = 344; `final_benchmark.json`: 924/308/309; experiment script's source files contain **81** sprints |
| **Synthetic data** | 5,000 GPT-4-generated | 5,000+ LLM-based | 5,000 template-based, personas commit_first/healthy_flow/blocked_issues/pr_bottleneck/quiet_sprint | 2,000 (two files) and 5,000 | 5,000 "train-only"; personas active/release/quiet/blocked/refactor (3:1:1:1:1); "1,000 per run" | `data/synthetic_sprints.json` = **200**; harness `synthetic_count` = 1,000; regenerated validation doc says 200 |
| **Synthetic validation** | KL < 0.15, expert realism ≥ 3.8, discriminator 58% | KS p > 0.05 | "20.2% vs 17.4% at-risk" match; "100% completeness" | — | KS 8/15 pass; "the passing 8 are the label-rule features" | `COMPLETE_PIPELINE_GUIDE.md` lists **failing** KS metrics incl. `pr_merge_rate` (KS = 1.0), `issue_resolution_rate`, `stalled_issues` — i.e., label features **fail**. Harness reports `realism_score = 1.0` computed on 8 validated metrics only |
| **Features** | 120 (6 modalities) | 6 modalities | 18 | 18 → 120; also "25-dim" | 18 (Slide 6 lists different 18 than mid-report; Appendix A lists 19) | `SprintMetrics` 25; leakage-free set 13 |
| **Label** | 3-class SUCCESS/DELAYED/FAILED + blocker multi-label | same | binary `is_at_risk` rule | "3-class macro F1" in results table | binary rule; weights 0.30/0.20/0.15/0.15/0.20 incl. `commit_frequency<1.0`, `issue_resolution_rate<0.4` | `RiskLabeler`: 0.30/0.20/0.20/0.15/0.10 with `issue_resolution_rate<0.5` and "no activity" term — **slide formula ≠ code** |
| **Class balance** | ~60% SUCCESS | — | 20.2% at-risk | ~20% | "near 50/50 in test" (Slide 10, Q&A) | test confusion matrix: 108/309 = **35%** at-risk |
| **Split** | Temporal (Mar 2023–Feb 2026) + LOOO + cold start | Temporal 80/20 + 5-fold + LOOO | 80/10/10 stratified; H3 split 253/15/19 | 80/10/10 | 70/15/15 stratified, synthetic train-only | 924/308/309 (60/20/20) |
| **Metrics** | Macro F1, AUROC, Brier/ECE, NDCG@5, MRR, Likert trust, BLEU/BERTScore, p95 latency, RAM | + recommendation acceptance, time saved, GitHub stars | Acc/P/R/F1/AUC | Macro F1 (3-class), blocker F1, RAM, parse rate | F1 (at-risk), macro F1, accuracy, parse rate, citation coverage, latency | `final_benchmark.json`: same + latency median 40 s |
| **Claimed results** | targets only | targets only | XGB 0.933 (n=19), LLM 0.182 | Multi-agent+RAG F1 0.85, 18.7 s, 14 GB, 0% fallback; full baseline table | B1 0.543, B2/B3 ~1.00, **B4 0.60** (not in benchmark JSON), AG 0.857 (n=8); latency 12.5 s demo, p50 ≈ 40 s | JSON has no B4 entry; AG from 8 runs; working-tree script now reports *median per-run F1 from logged runs* — a different estimator |
| **"Rule-based oracle"** | Baseline target F1 0.62–0.68 | — | Oracle = label generator, F1 = 1.0 by construction | 0.65 | Oracle F1 = 0.543 described as "honest floor" | If B1 were the labeler it must score 1.0; 0.543 means B1 ≠ labeler (different rule/threshold), so "oracle" is a misnomer |
| **Frontend / infra** | Streamlit, Docker Compose, PostgreSQL | same + Redis, Kafka (bibliography), RLHF | "FastAPI (planned)", Streamlit (planned), PostgreSQL | "Docker-ready", "Setup complete" | Docker ≤ 16 GB in RQ5 | FastAPI + static JS; no compose file; no PostgreSQL |
| **Temperature / determinism** | — | — | T = 0 | — | "Agent execution deterministic" | Prep Q12: `temperature=0.7` |
| **Bug-fix story** | — | — | — | — | Slide 4 says "0.67 → 0.857"; Slide 10 says "31-point jump" (0.543 → 0.857 is +31 vs rule; 0.667 → 0.857 is +19) | Mixed baselines in one sentence |

### 2.3 Recommended single framing for the paper (derived from what is actually supported)

- **Problem:** decision-support for sprint health on small GitHub projects, local-only, with grounded explanations.
- **RQs that the artifacts can actually address:**
  - RQ-A (system): Can a local ≤1B-parameter multi-agent pipeline produce schema-valid, evidence-cited sprint reports within laptop latency budgets? *(parse rate, fallback rate, citation coverage, latency — from `artifacts/runs/`, `inference_history/`)*
  - RQ-B (grounding): Does retrieval change citation validity vs a no-RAG configuration? *(needs a no-RAG ablation run — not yet done)*
  - RQ-C (labels & leakage): How much of reported "sprint-risk prediction" performance is explained by label construction? *(B1/B2/B3 with full vs leakage-free features — a genuine, publishable negative/methodological finding)*
  - RQ-D (synthetic): Does persona-calibrated synthetic data change real-only test performance under the leakage-free feature set? *(rerun needed)*
- **Drop or move to Future Work:** LoRA, 120 features, GNN dependency embeddings, 3-class outcomes, blocker F1, human trust study, GPT-4 comparison, cross-org generalization, "organization-level".

---

## 3. Aspirational / planned claims written as if done

Ordered by severity. "Where" = file:approx-line.

| # | Claim | Where | Reality |
|---|---|---|---|
| 1 | Results table: Rule 0.65, XGB 0.75, Single LLM 0.775, **Multi-agent w/o RAG 0.81**, Multi-agent+RAG **0.85**, Blocker F1 **0.88+**, RAM **14 GB**, "Target Met" | `docs/proposal/poster.md` ~395–455 | No no-RAG ablation, no blocker-detection task, no 3-class label, no RAM measurement in artifacts; XGB actually 1.0 (leakage). Numbers coincide with proposal target ranges |
| 2 | "Setup <10 min — Docker-ready — Complete"; "Container orchestration present" | `poster.md` ~383, ~397 | `docker-compose.yml` removed in commit 3e7b6ac; the poster itself notes `apps/` never existed |
| 3 | "Full baseline benchmarks … **Finalized**" | `poster.md` ~384 | Points to a planning document as evidence |
| 4 | Evaluation bar chart with F1 85%, NDCG 0.83, trust 4.2, latency 52 s | `docs/proposal/figures/6_evaluation_framework.png` (proposal Fig. "Evaluation Framework Comparison") | Fabricated illustrative values; bars do not even match labels (trust 4.2 bar drawn above 5) |
| 5 | "Our Local LLM + RAG system **achieves** near-GPT-4 accuracy (93%) … zero operational cost" | `proposal.tex` l.152 + `3_approach_comparison.png` | Never measured; no GPT-4 run exists |
| 6 | "LoRA fine-tuning on a mix of real and synthetic sprints keeps training feasible on 16 GB machines" | `poster.md` l.141 | LoRA agent is a stub (Slides 14, Prep §4.2, harness) |
| 7 | "This is a major milestone because the system now performs explainable multi-agent reasoning" + "completed the implementation of the agentic pipeline" | `mid-report/main.tex` l.203–223 | Same report lists M6–M9 at 0%; pipeline later found to receive empty feature vectors (Slide 10) |
| 8 | "Synthetic augmentation … **validates the quality** of our synthetic data … confirming its utility for cold-start" | `mid-report/main.tex` l.337 | n = 19 test set; label leakage; corrected in uncommitted `synthetic_data_validation.md` |
| 9 | "Cold-start synthetic generation (Objective 3) — realism_score = 1.0 (8/8 validated metrics)" listed under "Claims we can defend" | `docs/PRESENTATION_PREP.md` §4.1; `research_claim_report.json` | Score computed only on the 8 passing metrics; 7 of 15 fail, including label-driving metrics per `COMPLETE_PIPELINE_GUIDE.md` |
| 10 | "Cross-repo dependency detection (Objective 1) — passed" | Prep §4.1; harness | `edge_count = 1`, `dataset_size = 2`; Wilson CI lower bound 0.57 on pass-rate; regex-based (Slide 14 #7) |
| 11 | "Q: Why 5,000 synthetic? A: training budget where adding more stopped changing validation F1" | Slides App. E (Slide 8) | No sweep artifact; experiment used 200 |
| 12 | "Top-k = 8 … Empirically, fewer than five lose context; more than ten bloats … sweet spot we observed" | Slides App. E (Slide 11) | No k-sweep artifact |
| 13 | "With retrieval, every citation matches a real GitHub artifact in the store" / "All those recommendations came from real examples, not made up" | Slides 11/13, App. E | Prep §4.2 #3: several runs have `citation_quality.score = 0.0`; no URL-validation audit artifact |
| 14 | "AG with the local model still beats B4 (Llama-3-8B)"; B4 = 0.60 F1 on n = 309 | Slides 10, 15 | B4 not present in `final_benchmark.json`; AG evaluated on n = 8 — not comparable |
| 15 | "The agentic system has no training … nothing to overfit" | Slides App. E (Slide 10) | The bug-fix and prompt choices were tuned on the same 8-sprint slice (selection/overfitting to the evaluation set) |
| 16 | "The passing eight [KS] are the features the labeling rule actually uses" | Slides App. E (Slide 8), App. F.3; Prep Q2 | Contradicted by `COMPLETE_PIPELINE_GUIDE.md` l.441–448 |
| 17 | "We use rates instead of counts" to mitigate repo bias | Slides App. E (Slide 5) | Feature lists include raw counts (`total_commits`, `total_additions`, …) |
| 18 | "14-day window matches the median sprint cadence observed in the 17 repos" | Prep Q4 | OSS repos have no sprint metadata (Slides App. E admits "proxy"); no cadence analysis artifact |
| 19 | "Reviewed 50+ peer-reviewed papers" | proposal l.393, mid-report l.278, research docs | The 50-paper document is unverifiable (§4.3) |
| 20 | "Research objectives document completed (Jan 15 2026)" | proposal l.402 | File header says Feb 15; repo initialised Feb |
| 21 | Industry contributions "Reduce PM overhead by 50%", "Detect blockers 15–30× faster", "4× trust ↑", "+35% accuracy", "26–52× faster adaptation" | `research_objectives.md`, `similar_papers_bibliography.md` | No measurement; remove |
| 22 | Unsupported motivating statistics presented as facts: "82% of early-stage startups lack formal PMs" [cited to Kalliamvakou 2014]; "34% of startup sprint delays stem from untracked cross-repository dependencies" [cited to Bird 2009]; "30–40% of technical leads' time"; "$500–2000 monthly"; "6–12 months of history"; "23% stakeholder trust" | proposal l.64, 83, 97, 99; mid-report l.278; slides 2 & Q&A; research docs | The cited papers do not study startups or report these figures (Kalliamvakou is about GitHub mining perils; Bird et al. study failure prediction from socio-technical networks in large closed/OSS systems). Either find a real source or drop |

---

## 4. Related work audit

### 4.1 `references.bib` (13 entries, 12 cited in proposal; `githubarchive2024` defined but only used in poster)

| Key | Assessment | Action |
|---|---|---|
| `kalliamvakou2014promises` | Metadata looks correct (MSR 2014, pp. 92–101, DOI 10.1145/2597073.2597074). Misused as source for the "82% of startups lack PMs" claim | Keep; fix the claim it supports |
| `bird2009putting` | Metadata looks correct (ISSRE 2009, DOI 10.1109/ISSRE.2009.17). Misused as source for "34% of startup sprint delays are cross-repo" and "74–78% accuracy" | Keep for socio-technical framing only; verify any number you attribute to it |
| `touvron2023llama` | Llama 2 paper; correct metadata. Proposal text says "Touvron et al. introduced **Llama-3**" — wrong | Use for Llama 2 only; add Llama 3 / Qwen3 refs for models actually used |
| `openai2023gpt4` | Fine (arXiv 2303.08774) | Drop unless a GPT-4 comparison is run |
| `choetkiertikul2018predicting` | **Verify — likely mismatched.** The title "Predicting delays in software projects using networked classification" by Choetkiertikul, Dam, Tran, Ghose is, to my knowledge, an ASE **2015** paper; the entry says 33rd ASE (2018), pp. 353–364, ACM DOI 10.1145/3238147.3238170. Check that the DOI resolves to this title. The in-text description ("75–87% accuracy predicting sprint success using LSTM networks and gradient boosting") does not describe a networked-classification paper; the authors' most relevant sprint paper is likely "Predicting delivery capability in iterative software development" (IEEE TSE, 2018) | High-priority verify; probably split into two correct entries |
| `lewis2020retrieval` | Correct (NeurIPS 33, pp. 9459–9474); no DOI/URL | Add URL |
| `hu2021lora` | arXiv entry; published version is ICLR 2022 | Update venue; drop entirely if LoRA is out of scope |
| `githubarchive2024` | `@misc`, fine; not cited in proposal | Cite only if GH Archive is used (it is not) |
| `usman2014effort` | Metadata looks correct (PROMISE 2014) | Keep — core agile-estimation reference |
| `wang2024survey` | **Verify.** Author list (Wang, Le, Gotmare, Bui, Li, Hoi) is the CodeT5/CodeT5+ team; I could not match this author list to a CSUR 56(5) survey titled "A survey on large language models for code generation" (a well-known survey with that title is by Jiang et al., 2024, arXiv). DOI 10.1145/3638112 must be checked | High-priority verify |
| `feng2020codebert` | Correct (Findings of EMNLP 2020, DOI 10.18653/v1/2020.findings-emnlp.139) | Keep only if relevant (not used in system) |
| `ribeiro2016should` | Content correct (KDD 2016) but typed `@article` with `booktitle` → BibTeX will warn / format wrongly | Change to `@inproceedings` |
| `li2022automating` | **Verify.** "Automating developer chat mining" — I am aware of an ASE 2021 paper of similar title by different authors (Pan et al.); the author list "Li, Shen, Ni, Chen, Zhou" + ICSE-SEIP 2022 + DOI 10.1145/3510457.3513041 could not be confirmed from memory. Also cited only to justify sentiment features that were never implemented | High-priority verify, likely drop |

Other bibliography mechanics:
- `mid-report/main.tex` uses a manual `thebibliography` with keys `Kalliamvakou2014`, `Bird2009`, … but cites `kalliamvakou2014promises`, … → all citations unresolved. Its entries are also truncated (no venues).
- `PRESENTATION_SLIDES.md` Slide 16 and `poster.md` copy the same errors (e.g., Choetkiertikul "ASE 2018"); App. E even calls it "the ICSE 2018 networked-classification paper" — a third venue.

### 4.2 `similar_papers_bibliography.md` — entries to verify before any use

Entries with BibTeX that appear correct: GHTorrent (Gousios & Spinellis, MSR 2012), CodeBERT, LoRA (but venue year should be 2022), RAG (Lewis 2020), InstructGPT (Ouyang 2022).

Entries whose title/venue/year/claim I could not match and that need checking (do **not** assert fake; list for author):

| # | Entry as written | Concern |
|---|---|---|
| 2 | Dabbish et al., "The GitHub Open Source Development Process", CSCW 2012 | Real paper by these authors is "Social coding in GitHub: transparency and collaboration…" (CSCW 2012) — title differs |
| 3 | Rahman & Roy, "Predicting Code Review Completion Time", SANER 2017, RF 72% | Could not match |
| 4 | Gousios et al., "DevOps Metrics: Mining GitHub Repository for Insights", ICSE 2014 | Could not match (Gousios et al. ICSE 2014 is on pull-based development) |
| 6 | Xu et al., "Large Language Models for Code: A Survey", arXiv 2022 | Xu, Alon, Neubig, Hellendoorn 2022 is "A systematic evaluation of large language models of code" — title differs |
| 7 | GPT-4 "1.76T parameters" | Not stated in the GPT-4 report; remove |
| 8 | LLaMA "Our base model (Llama-3-70B)" | Contradicts every other doc |
| 10 | Zhang et al., "Predicting Sprint Outcomes with Social Network Analysis", CSCW 2015, "<68% accuracy" | Could not match |
| 11 | Choetkiertikul et al., "Agile Metrics for Sprint Velocity Prediction", TSE 2018, LSTM story points MAE 8.2 | Description matches "A deep learning model for estimating story points" (TSE) but title is different |
| 12 | Guo et al., "Deep Learning for Issue Resolution Time Prediction", EMSE 2020 | Could not match |
| 13 | Badampudi et al., "Mining GitHub for Agile Team Dynamics", JSS 2019 | Could not match |
| 14 | Widder et al., "AI-Powered DevOps: A Systematic Mapping Study", TSE 2022 | Could not match |
| 15 | Mani et al., "Automated Bug Triaging with Deep Learning", ICSE 2019, BERT 78% | Mani et al. DeepTriage is (to my knowledge) CoDS-COMAD 2019 using attention bi-LSTM, not BERT/ICSE |
| 16 | Porru et al., "Recommendation Systems for Agile Teams", SAC 2016 | Porru et al. 2016 known work is story-point estimation from issue reports (PROMISE) |
| 18 | Allamanis et al., "Graph Neural Networks for Software Dependency Analysis", ICLR 2018 | Real ICLR 2018 paper is "Learning to represent programs with graphs" — title differs |
| 19 | Lin et al., "Sentiment Analysis in SE", TSE 2018, "SentiStrength-SE" | Lin et al. 2018 is ICSE ("…how far can we go?"); SentiStrength-SE is Islam & Zibran |
| 21–52 | One-line items (AutoGPT, MetaGPT, ReAct, COCOMO II, "PREDICTS", Chaos Report, …) | No citations at all; "PREDICTS" unclear |
| — | Comparison matrix / "Gap Severity Analysis" ("0/50 papers address explainability", "+35% accuracy", "4× trust") | Unsupported quantities |
| — | Links to `../thesis_proposal.md` | File does not exist |

### 4.3 `gap_similar_research.md`

50 summaries ("Paper 3: Automatic Sprint Planning Using NLP — Kumar, Zhang & Chen 2022", "Paper 50 — Brown, Johnson & Miller 2023", etc.) with precise accuracy figures but no venues, no DOIs, and a closing note that references are "representative". Several attach real SE researchers to titles I cannot match (e.g., "Bacchelli & Bird 2020, Code Review Metrics and Sprint Quality"; "Mockus, Fielding & Herbsleb 2019"; the latter's well-known Apache study is 2002). It also proposes GPT-4/Claude APIs and webhooks, contradicting the local-first design. **Treat the entire document as unverifiable; do not cite it or reuse any of its statistics.** Any "we reviewed 50+ papers" sentence should be removed or replaced by an actual, citable literature set.

### 4.4 Key related-work areas missing (suggested anchors — verify bibliographic details before citing)

| Area | Why it matters for this paper | Suggested starting references |
|---|---|---|
| **Iteration/sprint delivery & delay prediction** | Closest prior work; the paper's core task | Choetkiertikul et al., "Predicting delivery capability in iterative software development" (IEEE TSE 2018); Choetkiertikul et al., "Predicting the delay of issues with due dates in software projects" (EMSE 2017); the ASE 2015 networked-classification paper (correctly cited) |
| **Agile effort / story-point estimation** | Standard SE analytics baseline family | Usman et al. 2014 (have); Porru et al. 2016 (PROMISE); Choetkiertikul et al. "A deep learning model for estimating story points" (TSE); Fu & Tantithamthavorn "GPT2SP" (TSE 2022); Tawosi, Moussa & Sarro "Deep learning for agile effort estimation: have we solved the problem yet?" (TSE 2023) |
| **Software risk / defect prediction & JIT** | Provides the "risk from repository metrics" lineage and evaluation norms | Hall et al. systematic review of defect prediction (TSE 2012); Kamei et al. just-in-time defect prediction (TSE 2013) |
| **MSR methodology & repo selection threats** | Justifies OSS sample and its threats (bots, "unknown" authors, non-engineered repos) | Kalliamvakou 2014 (have); Gousios GHTorrent (2012); Munaiah et al. "Curating GitHub for engineered software projects" (EMSE 2017); bot-detection work (e.g., Golzadeh et al. on GitHub bots) |
| **Developer-productivity metrics & their misuse** | Supports ethics section (contributor-level inference) | Forsgren et al. "The SPACE of developer productivity" (ACM Queue 2021); DORA / *Accelerate* |
| **LLMs for SE (surveys)** | Positions work vs LLM4SE | Hou et al. "LLMs for SE: a systematic literature review" (TOSEM 2024); Fan et al. "LLMs for SE: survey and open problems" (ICSE-FoSE 2023) |
| **LLM agents / multi-agent for SE** | Directly relevant to the "agentic" claim | ReAct (Yao et al., ICLR 2023); MetaGPT (Hong et al., ICLR 2024); ChatDev (Qian et al., ACL 2024); SWE-bench (Jimenez et al., ICLR 2024); SWE-agent (Yang et al., NeurIPS 2024); AutoGen (Wu et al., 2023); a survey of LLM-based multi-agent systems for SE (He et al.) |
| **RAG evaluation & attribution** | Needed to evaluate "grounded citations" rigorously | RAGAS (Es et al., EACL 2024 demo); ARES (Saad-Falcon et al., NAACL 2024); ALCE citation evaluation (Gao et al., EMNLP 2023); RAG survey (Gao et al., 2023); LLM-as-a-judge (Zheng et al., NeurIPS 2023) |
| **Dense retrieval / embeddings** | MiniLM/Sentence-BERT is used | Reimers & Gurevych, Sentence-BERT (EMNLP 2019); MiniLM (Wang et al., NeurIPS 2020) |
| **Small local LLMs** | Model actually used | Qwen3 technical report (2025); Llama 3 "herd of models" (2024) |
| **Synthetic tabular data & evaluation** | Persona generator + KS validation; TSTR protocol | CTGAN / SDV (Xu et al., NeurIPS 2019); train-on-synthetic-test-on-real (Esteban et al., 2017) |
| **Leakage & shortcut learning** | Central methodological finding | Kaufman et al. "Leakage in data mining" (TKDD 2012); Kapoor & Narayanan "Leakage and the reproducibility crisis in ML-based science" (Patterns 2023) |
| **Calibration / selective prediction / abstention** | `CK_RAG_MIN_SIMILARITY` abstention path | Guo et al. "On calibration of modern neural networks" (ICML 2017); selective classification (Geifman & El-Yaniv, NeurIPS 2017) |
| **Sentiment in SE** (only if kept as future work) | Proposal's sentiment modality | Lin et al. ICSE 2018; Novielli et al. benchmark studies |

---

## 5. Figures — paper-readiness

### 5.1 `docs/proposal/figures/` (all 640×640 JPEG data in `.png` files; illustration style; low resolution for print)

| File | Shows | Ready? | Notes / section |
|---|---|---|---|
| `1_system_architecture.png` | 6 agents in a row, LangGraph orchestrator, ChromaDB, dashboard | ✗ | Wrong agent count; redraw from `src/agents/orchestrator.py` (12 nodes) as vector figure → §3 System |
| `2_data_pipeline.png` | Raw events → 120 multimodal features | ✗ | 120 features never built |
| `2_rag_pipeline.png` | Embed → Chroma top-5 → context injection → "Llama 3.1" → explanation | ✗ (concept OK) | Top-k=8, qwen3:0.6b, self-exclusion filter in reality; invented example text |
| `3_approach_comparison.png` | Cloud vs local vs local+RAG with "93%" accuracy | ✗ | Fabricated numbers — remove |
| `4_cross_repo_dependencies.png` | Backend/Frontend/Shared-lib dependency sketch | ✗ | Feature not evaluated |
| `4_evaluation_methodology.png` | 7-step eval flowchart | ✗ | Steps (LoRA training, human study) not done |
| `5_dataset_composition.png` | 9,000 real + 5,000 synthetic = 14,000; split 10k/3k/1k | ✗ | Wrong data; also internally inconsistent with proposal text (6k/2k/1k) |
| `5_end_to_end_workflow.png` | 7-stage workflow incl. "Llama 3.1 8B LoRA fine-tuned" | ✗ | Wrong model, LoRA |
| `6_evaluation_framework.png` | Bar charts of F1/NDCG/trust/latency for 4 systems | ✗✗ | Invented results; must never appear in a paper |
| `7_lora_architecture.png` | LoRA diagram | ✗ | Out of scope |
| `8_system_deployment.png` | Docker Compose stack | ✗ | Compose removed |

### 5.2 `poster/figures/` (data-driven, matplotlib/seaborn, high-res RGBA)

| File | Shows | Ready? | Fit |
|---|---|---|---|
| `D2_docs_per_repo_by_type.png` | Stacked docs per repo (17 repos) by type | ✓ (minor: rotate labels, drop chart-ID prefix "D2 ·" from title) | §4 Dataset — corpus composition |
| `D3_doctype_donut.png` | Commit/PR/issue/summary share | ~ (donut redundant with D2; a table is better) | §4 or drop |
| `D4_timeline_by_repo.png` | Activity span per repo, 2013–2026 | ✓ | §4 Dataset (heterogeneity of repo ages) |
| `D5_doc_length_hist.png` | Doc length chars/tokens (bimodal) | ✓ (secondary) | §4 / appendix (embedding input lengths) |
| `D6_length_by_type.png` | Length by doc type | ~ | Appendix |
| `D7_authors.png` | Top-15 named authors + Pareto | ✗ as-is | Names real individuals (conflicts with ethics doc); "unknown" ≈ 60% of docs and split identities ("Timothy Jaeryang Baek" vs "Timothy J. Baek") — keep only anonymised Pareto (D7b) and report the 60% unknown-author rate as a data-quality threat |
| `D8_state_distribution.png` | closed 150K / n/a 114K / open 16K | ~ | Threats/data-quality (state skew) or table |
| `D9_repo_sprint_heatmap.png` | Repo × sprint heatmap, 21285×1437 px | ✗ | Unprintable aspect ratio; re-render aggregated (e.g., by month) |
| `D10_embedding_projection.png` | PCA of MiniLM embeddings coloured by repo | ~ | Strong visual for §5 RAG (repo clustering). Fix: palette repeats colours for 16 repos (zed/anything-llm both orange; dify/mempalace both blue) |
| `D11_cosine_intra_inter.png` | Intra-repo μ=0.478 vs inter-repo μ=0.280 cosine | ✓ | §5 Retrieval analysis — justifies repo-scoped retrieval and the 0.35 abstention threshold |
| `D12_retrieval_distances.png` | Top-10 distances for 5 canonical queries | ✓ (add y-label "cosine distance") | §5/§6 retrieval quality; also shows retrieval concentrated in one repo per query |
| `D13_metadata_completeness.png` | Field completeness heatmap | ✗ | Illegible (overlapping annotations, truncated colourbar); replace with a table |

### 5.3 `artifacts/final_experiment/` (outside requested folders, but these are the only results figures)

| File | Ready? | Notes |
|---|---|---|
| `results_barplot.png` | ✗ | Title claims "n=309" for all bars but AG is n=8; XGB bars at 1.00 reflect leakage. Regenerate after leakage-free run with CIs and per-model n |
| `confusion_matrices.png` | ~ | Good form; use the leakage-free rerun. Current one shows the tautology (0 errors) |
| `feature_importance.png` | ✗ | Empty (all gains zero) — broken |

### 5.4 Other usable visuals

- `docs/image/sprint_analysis_page.jpeg`, `ingestion_page.jpeg` — real UI screenshots → §3 or §6 qualitative example.
- `docs/image/sprint_analysis_report.pdf`, `artifacts/inference_history/*.json` — source for a case-study box (one cited recommendation, one zero-citation failure).
- Mermaid diagrams in `PRESENTATION_SLIDES.md` (Slide 4 pipeline, Slide 11 RAG sequence, Slide 12 agents, Slide 7 label rule) are the most accurate architecture diagrams; re-export as vector (fix Slide 7 to match `RiskLabeler` code).
- `artifacts/*_slide.png` (chromadb_overview, data_cleaning_flow, dataset_overview, embedding_stats, feature_evolution, rag_chromadb) — not reviewed in detail; slide-format renders, likely need redrawing.

---

## 6. Recommended paper outline (IEEE conference, ~8 pages incl. refs)

Working title (honest scope): *"Grounded, Local Sprint-Health Analysis with Small-LLM Agents and Retrieval: A System and a Cautionary Evaluation"*

| § | Section (≈ length) | Content | Reuse from |
|---|---|---|---|
| — | Abstract (150–200 w) | Problem, system, data (17 OSS repos, 280K docs), key findings incl. leakage finding and n of agentic eval | Rewrite; do **not** reuse proposal abstract |
| 1 | Introduction (0.75 p) | Small-team sprint-health gap; local/privacy constraint; need for grounded explanations; contributions (3–4 bullets, all evidenced) | `proposal.tex` §Introduction/Motivation (strip uncited stats), Slide 2, Slide 15 "Contributions" |
| 2 | Related Work (1 p) | (a) sprint/iteration delivery & effort estimation; (b) MSR & risk/defect prediction; (c) LLMs & multi-agent systems for SE; (d) RAG and attribution evaluation; (e) synthetic data & leakage | `references.bib` after fixes + §4.4 list. Do not use `gap_similar_research.md` |
| 3 | System Design (1.25 p) | Ingestion (GitHub API + local-git hybrid), 14-day windowing, features (25 → 13 leakage-free), Chroma corpus, LangGraph graph (10 classes / 12 nodes, 4 LLM agents, rule fallbacks, abstention at similarity < 0.35), strict vs resilient modes, guardrails | README; `DATA_PIPELINE.md`; `planning/local_ingestion_strategy.md`; `COMPLETE_PIPELINE_GUIDE.md`; Slides 4, 11, 12; `deep_llm_agent_architecture.md` (agent roles, after alignment); `src/agents/orchestrator.py` for the figure |
| 4 | Data (0.75 p) | Repo selection & stats (D2, D4, table), sprint proxy definition, label construction (exact `RiskLabeler` formula), synthetic generator (personas, calibration anchor, KS results — full table incl. failures) | Working-tree `data_statistics.md`, `synthetic_data_validation.md`; `chromadb_summary.json`; `COMPLETE_PIPELINE_GUIDE.md` KS list; mid-report persona table |
| 5 | Experimental Setup (0.75 p) | RQs (as in §2.3), splits (state real counts after reconciliation), baselines B1–B4 + AG, ablations (no-RAG, single-prompt), metrics (F1 with bootstrap CIs, parse rate, fallback rate, citation validity, latency), hardware | Slides 3, 9, App. B/C (hyper-grid, prompt verbatim); `final_experiment.py` |
| 6 | Results (1.5 p) | **6.1 Label leakage**: full vs leakage-free features (B1/B2/B3) — key methodological result. **6.2 Synthetic augmentation** (leakage-free, CIs). **6.3 Agentic pipeline**: operational metrics over all logged runs (`artifacts/runs/`, 28 runs), agentic F1 with n and CI clearly stated, the empty-feature-vector bug as a case study. **6.4 Retrieval analysis**: D11, D12, D10 | `final_benchmark.json` (rerun), `artifacts/runs/*`, `inference_history/*`, poster D-figures, Slide 10 interpretation (corrected) |
| 7 | Discussion & Threats to Validity (0.75 p) | Construct (rule label ≠ real outcomes; 14-day proxy), internal (tuning on eval slice, n=8), external (17 large OSS repos ≠ startups; 60% unknown authors; bots), conclusion (no CIs, single seed), reproducibility (dataset provenance) | `PRESENTATION_PREP.md` §4.2, §5; Slide 14; working-tree `data_statistics.md` caveats |
| 8 | Ethics & Responsible Use (0.3 p) | Who is affected, representation gaps, hallucinated-risk failure mode, consent / no contributor-level scoring, abstention + human-in-the-loop | `docs/ethics_reflection.md` (nearly verbatim, condensed) |
| 9 | Conclusion & Future Work (0.3 p) | Observed-milestone labels, no-RAG/single-prompt ablations at scale, human trust study, LoRA, hybrid BM25+dense, multi-repo UI | Slide 14 future-work table; `evaluation_research_comprehensive.md` human-study protocol |
| — | Artifact availability | Repo URL, commit hash, data manifest | — |

### Pre-writing checklist (blocking)

1. Reconcile real-sprint count: 81 (files on disk) vs 1,541 (`final_benchmark.json`, `chromadb_summary.json`) vs 344 unique sprints; regenerate the benchmark from a committed script + data manifest.
2. Re-run B1–B3 on `LEAKAGE_FREE_FEATURES`; rename B1 (not an oracle) or make it the exact labeler; report bootstrap CIs.
3. Either run B4 (zero-shot LLM) on the same test set and log it, or drop the 0.60 number.
4. Evaluate AG on a larger held-out set not used for debugging (or report it as a case study, not a metric).
5. Make slide/paper label formula match `src/data/features.py::RiskLabeler.label_sprint`.
6. Fix `references.bib` (Choetkiertikul, Wang, Li, Ribeiro type, LoRA venue); remove unsupported statistics; add missing areas.
7. Commit `docs/ethics_reflection.md`; mark G1 docs as "archived plan" (e.g., move to `docs/archive/`) and delete the duplicate evaluation doc and broken `docs/README.md` links.
8. Regenerate figures: architecture (vector), results (with n + CIs), D10 palette, D13 → table, remove all proposal illustration PNGs from the paper.
