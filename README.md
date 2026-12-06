<div align="center">

🌐 **English** | [Tiếng Việt](README.vi.md)

# Self-Evolving AI Research Agent via Hypothesis–Experiment–Critique Loop

**Nghiên cứu và phát triển tác tử AI nghiên cứu tự tiến hóa thông qua vòng lặp Giả thuyết – Thực nghiệm – Phản biện**

*Specialized Project (Đồ án Chuyên ngành) — Semester 1, 2026–2027 (HK261-DAGD1-546)*  
*Ho Chi Minh City University of Technology (HCMUT) — Faculty of Computer Science and Engineering*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20Benchmarks-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3%2B-1C3C3C)](https://github.com/langchain-ai/langchain)
[![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063)](https://docs.pydantic.dev/)
[![Tests](https://img.shields.io/badge/Unit%20Tests-73%2F73%20Passing-15803D)](ai-scientist/tests/)
[![ESR](https://img.shields.io/badge/Sandbox%20ESR-100%25%20(44%2F44)-0E7C7B)](#-controlled-1-to-1-evaluation-16-runs)
[![Report (EN)](https://img.shields.io/badge/Final%20Report%20(EN)-PDF-1D4ED8?logo=adobeacrobatreader&logoColor=white)](ai-scientist/report/DACN_FinalReport_EN.pdf)
[![Report (VI)](https://img.shields.io/badge/Final%20Report%20(VI)-PDF-B91C1C?logo=adobeacrobatreader&logoColor=white)](ai-scientist/report/DACN_FinalReport_VI.pdf)
[![Runs Archive](https://img.shields.io/badge/Evidence%20Runs-Google%20Drive-0F9D58?logo=googledrive&logoColor=white)](https://drive.google.com/drive/folders/1CZP9Lqwec4lqMlNkTfEYH3Z877aY7HXE?usp=sharing)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

</div>

---

## Overview

Most automated scientific discovery agents either follow a linear single-pass pipeline or optimize implementation code around a fixed initial hypothesis. When updating ideas across short-term iterations without an immutable reference anchor or cumulative memory, LLM agents are prone to a **domino effect**: goal drift, repeated failed directions, conflating programming errors with flawed hypotheses, and biased self-evaluation.

This repository implements a modular multi-agent research system orchestrated with **LangChain** and **Pydantic v2**, contrasting a formalized **4-parameter baseline loop (`baseline`)** against our **proposed self-evolving loop (`proposed`, 6 of 8 core parameters)** with optional **3-gate human-in-the-loop Co-pilot control**.

### Formulation: Baseline (4p) vs. Improved Loop (8+p)

- **Baseline loop (Markov-1, 4 parameters):**
  $$I_{t+1}^{\text{baseline}} = f_{\text{base}}(I_t, L_t, E_t, R_t)$$
- **Improved self-evolving loop (8+ parameters):**
  $$I_{t+1}^{\text{proposed}} = f_{\text{ours}}(I_t, L_t, E_t, R_t, M_t, G, D_t, \mathcal{O}_t, [B_t])$$

Within this **Specialized Project (ĐACN)**, we implement **6 of 8 core parameters** ($I, L, E, R$, original reference anchor $G$, and cumulative memory $M$ enforcing $\Delta > 0$), preliminary call/experiment budget counters ($B$), multi-idea fan-out selection (`SelectionStrategy`), time-limited child-process execution (`SandboxRunner`, $\le 120\text{s}$), and 3 Co-pilot control gates (`Gate 1`, `Gate 2`, `Gate 3`). Automatic causal diagnosis ($D$), tree-search evolution operators ($\mathcal{O}$), USD cost accounting, and Docker/Cloud GPU isolation form our **Graduation Thesis (ĐATN)** roadmap.

---

## System Architecture & Core Flows

### 1. Five-Module Architecture & Shared Infrastructure
<p align="center">
  <img src="ai-scientist/report/graphics/system_architecture_en.png" alt="System Architecture" width="92%"/>
</p>

### 2. Closed-Loop Comparison: Baseline (`baseline`) vs. Proposed (`proposed`)
<p align="center">
  <img src="ai-scientist/report/graphics/flow_4p_vs_6p_en.png" alt="Baseline vs Proposed Closed Loop" width="92%"/>
</p>

### 3. Human-in-the-Loop Co-pilot Mode (Control Gates 1–3)
<p align="center">
  <img src="ai-scientist/report/graphics/copilot_3gates_flow_en.png" alt="Co-pilot 3 Control Gates Flow" width="92%"/>
</p>

---

## Controlled 1-to-1 Evaluation (16 Runs)

All **16 controlled runs** (`2 modes × 2 benchmarks × 4 scenarios`, totaling 48 iterations with 44 executed sandbox experiments and 4 deliberate Gate-1 stops) were executed on CPU (`Python 3.13.2`, `PyTorch 2.15.0+cpu`, `gemini-flash-lite-latest`, `seed = 0`, `3 iterations/run`, self-repair limit $K \le 3$, timeout `120s`). The original reference anchors were measured on `Python 3.10.11`, `PyTorch 2.14.1+cpu` (`seed = 0`). Raw JSON records (`iteration_001..003.json`, `results[].diff_patch`, `human_feedback`) and saved `train.py` files are publicly archived in [Google Drive (`runs/`)](https://drive.google.com/drive/folders/1CZP9Lqwec4lqMlNkTfEYH3Z877aY7HXE?usp=sharing).

### Headline Reliability Metrics
| Metric | Baseline (`baseline`) | Proposed (`proposed`) |
| :--- | :---: | :---: |
| **Sandbox Execution Success Rate (ESR)** | 100% (22/22) | **100% (22/22)** *(42/44 first-try, 2/44 self-repaired)* |
| **ReviewAgent Critique Reliability** | Falsely rejected **13/21** (~62%) positive gains *(5 FMNIST + 8 Toy)* | Accepted **19/19** positive gains; rejected **3/3** regressions at `4.0/10` |
| **LLM Call Overhead** | 16–18 (Single/Co-pilot), 36–38 (Multi $N=3$) | **15–19** (Single/Co-pilot), **34–38** (Multi $N=3$) |
| **Independent Rerun (`repro_check`, `seed = 0`)** | — | **2/2 exact match** rerunning saved `train.py` (`0.808` / `1.1380271058927225`) |

### Benchmark 1: Reduced Fashion-MNIST (`Accuracy ↑`, Original Reference Anchor $m_0 = 0.688$)
`proposed` outperforms `baseline` in **4/4 scenarios** and increases steadily through Iteration 3 in every scenario, whereas `baseline` declines at Iteration 3 in all 4 scenarios:

| Scenario | Mode | Iter 1 | Iter 2 | Iter 3 | Best ↑ | Exps | Calls |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Single-Idea ($N=1$)** *(passive `y` on `proposed`)* | `baseline` | 0.756 | 0.776 | 0.712 | 0.776 | 3/3 | 18 |
| | `proposed` | 0.756 | 0.792 | **0.808** | **0.808** | 3/3 | 19 |
| **2. Multi-Idea ($N=3$)** | `baseline` | 0.756 | 0.730 | 0.690 | 0.756 | 3/3 | 38 |
| | `proposed` | 0.602* | 0.756 | **0.792** | **0.792** | 3/3 | 34 |
| **3. Co-pilot Gate-1 Reject** | `baseline` | Rej. | 0.860 | 0.854 | 0.860 | 2/2 | 18 |
| | `proposed` | Rej. | 0.860 | **0.880** | **0.880** | 2/2 | **15** |
| **4. Co-pilot Expert Steering** | `baseline` | 0.756 | 0.874 | 0.786 | 0.874 | 3/3 | 17 |
| | `proposed` | 0.756 | 0.868 | **0.885** | **0.885** | 3/3 | 18 |

<p align="center">
  <img src="ai-scientist/report/graphics/chart_fmnist_1to1_en.png" alt="Fashion-MNIST 1-to-1 Results" width="72%"/>
</p>

### Benchmark 2: Toy Diffusion 2D (`KL Divergence ↓`, Original Reference Anchor $m_0 = 1.3866$)
2–2 tie on single-seed best KL (lower is better), while `proposed` prevents `baseline`'s 8/10 false rejections on Toy Diffusion 2D (13/21 overall across both benchmarks):

| Scenario | Mode | Iter 1 | Iter 2 | Iter 3 | Best ↓ | Exps | Calls |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Single-Idea ($N=1$)** *(passive `y` on `proposed`)* | `baseline` | **1.113** | 1.129 | 1.242 | **1.113** *(3/3 falsely rejected)* | 3/3 | 17 |
| | `proposed` | 1.314 | 1.138 | 1.407* | 1.138 | 3/3 | 19 |
| **2. Multi-Idea ($N=3$)** | `baseline` | 1.177 | 1.398 | 1.213 | 1.177 | 3/3 | 36 |
| | `proposed` | 1.534* | 1.318 | **1.167** | **1.167** | 3/3 | 38 |
| **3. Co-pilot Gate-1 Reject** | `baseline` | Rej. | 0.736 | 0.584 | 0.584 | 2/2 | 16 |
| | `proposed` | Rej. | **0.576** | 0.736 | **0.576** | 2/2 | **15** |
| **4. Co-pilot Expert Steering** | `baseline` | 1.247 | **0.429** | 0.599 | **0.429** | 3/3 | 17 |
| | `proposed` | 1.090 | 0.628 | 0.748 | 0.628 | 3/3 | 19 |

<p align="center">
  <img src="ai-scientist/report/graphics/chart_toy_1to1_en.png" alt="Toy Diffusion 2D 1-to-1 Results" width="72%"/>
</p>

> *Note:* In Scenario 4, the strong performance jumps reflect direct human architectural/schedule guidance combined with LLM code generation, not the contribution of cumulative memory $M$ alone.

---

## Repository Structure

```text
self-evolving-research-agent/
├── LICENSE
├── README.md                     # English overview (this file)
├── README.vi.md                  # Vietnamese overview
└── ai-scientist/
    ├── configs/                  # Loop & model YAML configs (default, baseline, multi-idea, models)
    ├── benchmarks/               # PyTorch benchmarks (f_mnist, toy_diffusion) & output_contract.py
    ├── src/
    │   ├── core/                 # schema.py (12 Pydantic v2 models), budget, store, selection_strategy, iteration_manager
    │   ├── llm/                  # Shared multi-provider LLMClient (REST, 429/503 retry, json_mode fallback)
    │   ├── agents/               # planner, idea_generator, novelty_checker, experiment_agent, review_agent
    │   ├── execution/            # sandbox_runner (120s subprocess), arxiv_search (+ OpenAlex API fallback)
    │   └── main.py               # End-to-end CLI entrypoint
    ├── tests/                    # 73 offline unit & integration tests (pytest)
    ├── report/                   # LaTeX sources (report.tex / report_en.tex) & Final Reports (VI & EN PDFs)
    └── requirements.txt
```

---

## Quick Start

### 1. Installation
```bash
git clone https://github.com/cau26/self-evolving-research-agent.git
cd self-evolving-research-agent/ai-scientist
pip install -r requirements.txt
```

### 2. Configure API Key
Copy `.env.example` to `.env` and set your Gemini (or OpenAI-compatible) API key:
```bash
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY=...
```

### 3. Run Offline Unit Tests (`73/73`)
```bash
pytest -q
```

### 4. Run Research Loops
```bash
# Proposed 6-parameter loop (Fashion-MNIST, single-idea)
python -m src.main --config configs/default.yaml

# Multi-idea fan-out (N = 3 candidates/iteration)
python -m src.main --config configs/e2e_fmnist_multi.yaml

# 4-parameter baseline loop for 1-to-1 comparison
python -m src.main --config configs/e2e_fmnist_baseline.yaml

# Interactive Co-pilot mode (Gates 1, 2, and 3)
python -m src.main --config configs/default.yaml --interactive
```

---

## Documentation

- **Final Report — English (PDF):** [`ai-scientist/report/DACN_FinalReport_EN.pdf`](ai-scientist/report/DACN_FinalReport_EN.pdf)
- **Final Report — Vietnamese (PDF):** [`ai-scientist/report/DACN_FinalReport_VI.pdf`](ai-scientist/report/DACN_FinalReport_VI.pdf)
- **Raw 16-Run Evidence Archive (`runs/`):** [Google Drive Public Folder](https://drive.google.com/drive/folders/1CZP9Lqwec4lqMlNkTfEYH3Z877aY7HXE?usp=sharing)
- **Developer Guide & Config Reference:** [`ai-scientist/README.md`](ai-scientist/README.md)

---

## Team & Advisors

**Students (HCMUT — Faculty of Computer Science and Engineering):**
- **Nguyễn Hữu Cầu** (`2352129`, Team Lead) — Core Orchestrator, Pydantic v2 Schema, Shared `LLMClient`, Co-pilot Gates 1–3, Controlled 16-Run Evaluation
- **Nguyễn Chí Nhân** (`2312430`) — Literature Survey, PyTorch Benchmarks, `SandboxRunner`, `ExperimentAgent`
- **Phan Trần Quốc Tuấn** (`2353273`) — `Planner`, `IdeaGenerator`, `NoveltyChecker`, `ArxivSearch`, `ReviewAgent`

**Advisors:**
- **TS. Nguyễn Quang Hùng**
- **PGS. TS. Thoại Nam**

---

## License

This project is released under the [MIT License](LICENSE).
