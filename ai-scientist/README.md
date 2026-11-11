# Multi-Agent AI Scientist – Autonomous Research Loop

> **Phase 1: project skeleton.** This repository currently contains the
> architecture and placeholder modules only. No LLM calls, no experiments, and
> no iteration logic are implemented yet.

## Project Overview

The AI Scientist is a multi-agent system that autonomously runs research
iterations. A user describes a research goal, and a team of specialized agents
plans the work, proposes hypotheses, runs experiments, reviews the results, and
decides whether to iterate again or stop.

The system is built with **native Python orchestration** (no LangGraph, CrewAI,
or similar frameworks) so the control flow stays explicit and easy to extend
toward agentic tree search, research memory, and a research knowledge base in
later phases.

## System Architecture

The system is composed of five main components:

| Component | Responsibility |
| --- | --- |
| **Planner Agent** | Turns the user request into a structured research plan. |
| **Idea Generator Agent** | Expands the plan into testable hypotheses. |
| **Experiment Agent** | Executes experiments for each idea. |
| **Reviewer Agent** | Evaluates results and provides feedback. |
| **Iteration Manager** | Records history and decides whether to continue or stop. |

The **Research Loop** orchestrator wires these together and drives the workflow.

## Planned Research Workflow

```text
User Input
   │
   ▼
Planner Agent ──► Idea Generator Agent ──► Experiment Agent ──► Reviewer Agent
                                                                      │
                                                                      ▼
                                                            Iteration Manager
                                                                      │
                                                     ┌────────────────┴───────────┐
                                                     ▼                            ▼
                                             Repeat (next iteration)        Stop (done)
```

## Module Descriptions

### `config/`
Centralized, typed configuration loaded from environment variables / `.env`
via `pydantic-settings`. Import the shared `settings` object from here.

- `settings.py` – the `Settings` model and shared `settings` instance.

### `core/`
Framework-agnostic building blocks. Agents depend on `core`, never the reverse.

- `schemas.py` – Pydantic contracts exchanged between agents (`ResearchPlan`,
  `ResearchIdea`, `ExperimentResult`, `Review`, `IterationRecord`).
- `state.py` – `ResearchState`, the mutable object carried through a run.
- `iteration_manager.py` – history recording and stop/continue decisions.
- `research_loop.py` – the top-level `ResearchLoop` orchestrator.

### `agents/`
The four research agents plus their shared base class. Each agent has a single
responsibility and communicates only through `core.schemas`.

- `base_agent.py` – `BaseAgent` contract (name, LLM client, prompt template).
- `planner.py` – `PlannerAgent`.
- `idea_generator.py` – `IdeaGeneratorAgent`.
- `experiment_agent.py` – `ExperimentAgent`.
- `reviewer.py` – `ReviewerAgent`.

### `tools/`
Reusable, agent-agnostic utilities (mechanics, not research policy).

- `llm_client.py` – provider-agnostic `LLMClient` wrapper.
- `experiment_runner.py` – low-level `ExperimentRunner`.
- `metrics.py` – shared evaluation metrics.

### `experiments/`
Concrete, runnable experiment definitions. `baseline.py` is the reference
template new experiments follow.

### `storage/`
Persistence layer. `Database` wraps SQLite and is the root for the future
research memory and knowledge base.

### `prompts/`
Prompt templates for the agents (`planner.txt`, `idea_generator.txt`,
`reviewer.txt`). Phase 1 contains placeholders only.

### `outputs/`
Runtime artifacts and the SQLite database. Contents are git-ignored; the
directory is kept via `.gitkeep`.

### `tests/`
Skeleton `pytest` tests verifying construction and that unimplemented behavior
raises `NotImplementedError`.

### `main.py`
Command-line entry point that assembles and runs the research loop.

## Directory Structure

```text
ai-scientist/
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── config/
│   ├── __init__.py
│   └── settings.py
├── core/
│   ├── __init__.py
│   ├── research_loop.py
│   ├── iteration_manager.py
│   ├── state.py
│   └── schemas.py
├── agents/
│   ├── __init__.py
│   ├── base_agent.py
│   ├── planner.py
│   ├── idea_generator.py
│   ├── experiment_agent.py
│   └── reviewer.py
├── tools/
│   ├── __init__.py
│   ├── llm_client.py
│   ├── experiment_runner.py
│   └── metrics.py
├── experiments/
│   ├── __init__.py
│   └── baseline.py
├── storage/
│   ├── __init__.py
│   └── database.py
├── prompts/
│   ├── planner.txt
│   ├── idea_generator.txt
│   └── reviewer.txt
├── outputs/
│   └── .gitkeep
├── tests/
│   ├── __init__.py
│   ├── test_research_loop.py
│   ├── test_agents.py
│   └── test_iteration_manager.py
└── main.py
```

## Technology Stack

- Python 3.11+
- Pydantic / pydantic-settings
- SQLite
- Docker
- pytest
- Git

## Environment Setup

> Run all commands from inside the `ai-scientist/` directory.

### 1. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Or install as an editable package with dev extras:

```bash
pip install -e ".[dev]"
```

### 3. Configure environment variables

```bash
cp .env.example .env    # Windows PowerShell: Copy-Item .env.example .env
```

Then edit `.env` as needed. (LLM credentials are reserved for Phase 2+.)

### 4. Run the tests

```bash
pytest
```

### 5. Run the entry point

```bash
python main.py "example research request"
```

In Phase 1 this prints a clear "not implemented yet" message by design.

## Running with Docker

```bash
docker compose build
docker compose up
```

## Phase 1 Development Roadmap

Phase 1 delivers a clean, modular skeleton. Recommended implementation order:

1. **`core/schemas.py`** – already modeled; refine fields as the contract firms up.
2. **`storage/database.py`** – implement SQLite connection, schema, and history persistence.
3. **`tools/llm_client.py`** – implement provider-agnostic completions.
4. **`agents/planner.py`** – first agent to come online (depends on LLM client).
5. **`agents/idea_generator.py`** and **`agents/reviewer.py`** – LLM-driven agents.
6. **`tools/experiment_runner.py`** + **`experiments/baseline.py`** – experiment execution.
7. **`agents/experiment_agent.py`** – wires the runner to the pipeline.
8. **`core/iteration_manager.py`** – stop/continue policy and history recording.
9. **`core/research_loop.py`** – orchestrate the full loop end to end.

### Future phases

- Agentic tree search over ideas/experiments.
- Research memory and a persistent knowledge base.
- Real LLM API integration and richer metrics.
```
