# Research Agent Loop

Project skeleton cho hệ thống nghiên cứu tự động bằng nhiều agent, dùng
Python 3.11 trở lên.

## Trạng thái hiện tại

Đã hoàn thiện toàn bộ luồng End-to-End cho cả chế độ `baseline` (4 tham số, phản hồi Markov bậc 1) và `proposed` (bật bộ nhớ tích lũy `CumulativeMemory` cưỡng chế $\Delta > 0$ cùng 3 cổng Co-pilot Gates 1--3): schema Pydantic v2 (`src/core/schema.py`), LLM client đa nhà cung cấp (`src/llm/client.py`), 5 tác tử (`Planner`, `IdeaGenerator`, `NoveltyChecker`, `ExperimentAgent`, `ReviewAgent`), bộ điều phối (`Budget`, `Store`, `SelectionStrategy`, `IterationManager`, `src/main.py`), và 2 benchmark chạy thật (`benchmarks/f_mnist/`, `benchmarks/toy_diffusion/`). Toàn bộ **73 unit tests** trong `tests/` đều pass.

## Cấu trúc

```text
ai-scientist/
├── benchmarks/                  # Codebase baseline chạy thật & output mẫu
│   ├── f_mnist/                 # Fashion-MNIST classification (train.py, baseline_out/)
│   ├── toy_diffusion/           # Toy Diffusion 2D (train.py, baseline_out/)
│   ├── output_contract.py       # Chuẩn hóa metrics.json đầu ra
│   └── requirements.txt
├── configs/
│   ├── default.yaml             # Cấu hình vòng lặp, benchmark, sandbox timeout
│   └── models.yaml              # Cấu hình LLM theo từng agent
├── report/                      # Báo cáo LaTeX (HCMUT template)
├── src/
│   ├── agents/
│   │   ├── planner.py           # [DONE] Lập kế hoạch G (ResearchPlan)
│   │   ├── idea_generator.py    # [DONE - M1] Sinh ý tưởng It (ResearchIdea)
│   │   ├── novelty_checker.py   # [DONE] Kiểm tra tính mới Lt (arXiv)
│   │   ├── experiment_agent.py  # [DONE] Sửa code & tự debug <= 3 lần
│   │   └── review_agent.py      # [DONE] Phản biện Rt (khóa điểm khi delta <= 0)
│   ├── core/
│   │   ├── schema.py            # [DONE] Pydantic v2 Data Contracts
│   │   ├── store.py             # [DONE] Lưu/đọc TreeNode & IterationRecord
│   │   ├── selection_strategy.py# [DONE] Chọn ý tưởng (novelty_first / highest_score)
│   │   ├── iteration_manager.py # [DONE] Điều phối vòng lặp, nạp B0 & bộ nhớ Mt
│   │   └── budget.py            # [DONE] Đồng bộ ngân sách với LLMClient.call_count
│   ├── execution/
│   │   ├── arxiv_search.py      # [DONE] Tìm tối đa 3 abstract arXiv (30s timeout)
│   │   └── sandbox_runner.py    # [DONE] Chạy code cô lập, giữ primary_goal & cache
│   ├── llm/
│   │   └── client.py            # [DONE] LangChain wrapper (REST, json_mode, 429/503)
│   └── main.py                  # [DONE] Entry point End-to-End & Co-pilot Gates 1--3
├── tests/                       # 73 unit tests (unittest)
├── runs/                        # Logs, artifacts và lịch sử chạy thực nghiệm
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

`research-agent-loop` là tên dự án; thư mục checkout có thể mang tên khác.
Các thư mục Python sử dụng namespace packages, không cần `__init__.py`.

## Vai trò các thành phần

| Thành phần | Trách nhiệm |
| --- | --- |
| `agents` | Lập kế hoạch ($G$), sinh ý tưởng ($I_t$), kiểm tra novelty ($L_t$), thí nghiệm ($E_t$), phản biện ($R_t$) |
| `core/schema.py` | Định nghĩa toàn bộ Pydantic v2 contracts cho cả chế độ `baseline` (4 tham số) và `proposed` (8+ tham số) |
| `core/iteration_manager.py` | Điều phối vòng lặp nghiên cứu (`baseline` 4p thuần vs. `proposed` 6p với $M_t, G$, 3 cổng Co-pilot) |
| `core/selection_strategy.py` | Lọc ứng viên chưa phản biện và ưu tiên `is_novel = true` (kèm nhánh dự phòng) |
| `core/store.py` | Lưu và đọc lịch sử từng lần chạy xuống `runs/` |
| `core/budget.py` | Theo dõi giới hạn gọi LLM và số thí nghiệm ($B_t$) |
| `execution` | Thực thi thí nghiệm trong subprocess có timeout (`sandbox_runner.py`) và truy vấn tài liệu (`arxiv_search.py`) |
| `llm` | Giao diện chung để gọi mô hình ngôn ngữ qua LangChain (REST, tự chờ 429/503, fallback `json_mode`) |
| `benchmarks` | Codebase baseline cho Fashion-MNIST và Toy Diffusion 2D |
| `runs` | Kết quả, checkpoint, logs và artifacts sinh ra khi chạy |

## Kiến trúc Vòng lặp Nghiên cứu (Architecture)

```mermaid
flowchart TD
    Req(["Research Request"]) --> Planner["Planner<br/>(ResearchPlan; +B0/G in proposed)"]
    Planner --> IdeaGen["Idea Generator<br/>(N Hypotheses It)"]
    IdeaGen --> Novelty["Novelty Checker (xN)<br/>(arXiv Abstracts Lt)"]
    Novelty --> Gate1{{"Co-pilot Gate 1<br/>Approve Hypothesis?"}}
    Gate1 -->|Yes| Select["Selection Strategy<br/>(novelty_first / fallback -> It*)"]
    Select --> ExpAgent["Experiment Agent<br/>(Code Edit + Self-Repair <= 3)"]
    ExpAgent --> Sandbox["Sandbox Runner<br/>(Subprocess 120s -> Et)"]
    Sandbox --> Gate2{{"Co-pilot Gate 2<br/>Approve Experiment?"}}
    Gate2 -->|Yes| Review["Review Agent<br/>(Critique Rt; Delta Guard in proposed)"]
    Review --> Gate3{{"Co-pilot Gate 3<br/>Human Steering?"}}
    Gate3 --> Store[("Store & Memory Mt<br/>iteration_XXX.json in runs/")]
    Store --> IterMgr{"Iteration Manager<br/>Continue / Stop?"}
    IterMgr -->|"Baseline (4p): Markov-1<br/>Proposed (6p): M_t + G + notes"| IdeaGen
    IterMgr -->|Budget / Max Iter| Done(["Final Best Solution & Report"])
```

## Chạy

Mọi lệnh dưới đây chạy trong thư mục `ai-scientist`.

Chuẩn bị môi trường:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -B -m pip install --no-compile -r requirements.txt
Copy-Item .env.example .env
```

Dependencies huấn luyện cho các bài toán mẫu được khai báo trong
`benchmarks/requirements.txt`. Cài thêm PyTorch bản CPU nếu máy chưa có:

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install matplotlib numpy
```

Điền khóa vào `.env`. File này đã được git bỏ qua. `configs/models.yaml` để
`model` là `null`, nên tên mô hình lấy từ `LLM_MODEL`.

```text
GOOGLE_API_KEY=khóa_gemini
LLM_MODEL=gemini-flash-lite-latest
```

`gemini-flash-lite-latest` là mô hình mặc định trong `LLMClient` và `.env.example` (giới hạn miễn phí khoảng 15 lời gọi mỗi phút, tự động chờ khi chạm RPM).

### Baseline viết tay

Hai lệnh này không gọi LLM. Mỗi lệnh ghi `metrics.json` và biểu đồ vào
`baseline_out/` của bài toán đó.

```powershell
python benchmarks/toy_diffusion/train.py
python benchmarks/f_mnist/train.py
```

### Vòng baseline end-to-end

`configs/default.yaml` dùng mẫu `benchmarks/f_mnist`, chế độ `baseline`,
3 vòng và 3 ý tưởng mỗi vòng. Một ý tưởng được chọn sẽ chạy trong sandbox
tối đa 120 giây, và Experiment Agent được sửa tối đa 3 lần.

```powershell
python -m src.main --help
python -m src.main --request "Improve the reduced Fashion-MNIST classifier so test accuracy rises above the seed-0 baseline while staying inside the sandbox time limit." --loop-mode baseline --max-iterations 3
```

Log nằm trong `runs/`. Thêm `--run-dir runs/eval_base4p_fmnist_3` để ghi vào
một thư mục riêng. Thêm `--interactive` nếu muốn dừng ở ba cổng duyệt Co-pilot
(Gate 1--3). Dùng `--loop-mode baseline` (4 tham số thuần) hoặc
`--loop-mode proposed` (6 tham số có bộ nhớ $M_t$, neo $G$ và khóa cứng $\Delta$).

Ví dụ chạy với 1 ý tưởng mỗi vòng (`configs/e2e_fmnist_baseline.yaml`) hoặc 3 ý
tưởng mỗi vòng (`configs/e2e_fmnist_multi.yaml`):

```powershell
python -m src.main --config configs/e2e_fmnist_baseline.yaml --request "Improve the reduced Fashion-MNIST classifier so test accuracy rises above the seed-0 baseline while staying inside the sandbox time limit." --loop-mode baseline --max-iterations 3 --run-dir runs/e2e_fmnist_baseline
```

Khi xong, terminal in trạng thái từng vòng. Chi tiết nằm ở
`runs/e2e_fmnist_baseline/iteration_001.json` đến `iteration_003.json`, cùng
`metrics.json` trong thư mục `iter_00N_<idea_id>/baseline_out/`.

Lần đo Toy Diffusion 2D dùng cùng kiểu cấu hình:

```powershell
python -m src.main --config configs/e2e_toy_diffusion_baseline.yaml --request "Reduce the KL divergence of the 2D toy diffusion baseline below the seed-0 baseline while staying inside the sandbox time limit." --loop-mode baseline --max-iterations 3 --run-dir runs/e2e_toy_diffusion_baseline
```

Log tương ứng nằm ở `runs/e2e_toy_diffusion_baseline/`.

## Planner — mốc 1

Chạy từ thư mục `ai-scientist`, sau khi cài dependencies và cấu hình API key
trong `.env`. Đặt `LLM_MODEL` hoặc `agents.planner` trong `configs/models.yaml`
thành model có sẵn trên tài khoản của bạn; cũng có thể truyền `--model`.
Provider/model cần hỗ trợ structured output của LangChain.

```powershell
python -m src.agents.planner "Cải thiện Fashion-MNIST trên CPU, tối đa 2 vòng, mỗi thí nghiệm dưới 120 giây"
```

Lệnh in JSON theo schema `ResearchPlan`: `objective`, `benchmark_name`,
`baseline_metrics`, `steps`, `constraints`, `max_iterations`. Tên benchmark
theo schema chung là `fashion_mnist` hoặc `toy_diffusion`. Số liệu baseline
chưa được cung cấp sẽ để trống; Planner chỉ lập kế hoạch, chưa chạy thí nghiệm.
Giới hạn thời gian và số vòng trong kế hoạch cần được bộ điều phối thực thi.

Sử dụng trong Python:

```python
from src.agents.planner import Planner

plan = Planner().run("Giảm KL divergence cho Toy Diffusion 2D trên CPU")
print(plan.model_dump_json(indent=2))
```

Chạy test Planner không gọi API (bao gồm đường đi qua LLM client chung):

```powershell
python -m unittest discover -s tests -v
```

## Idea Generator — mốc 1

Nhận `ResearchPlan` và trả về `list[ResearchIdea]` cho vòng đầu tiên; mặc định
3 ý tưởng, có thể truyền `num_ideas`. Dùng `agents.idea_generator` trong
`configs/models.yaml`, `LLM_MODEL` hoặc `--model` để chọn model.

```python
from src.agents.planner import Planner
from src.agents.idea_generator import IdeaGenerator
from src.llm.client import LLMClient

client = LLMClient()
plan = Planner(client).run("Cải thiện Fashion-MNIST trên CPU, mỗi lần chạy dưới 120 giây")
ideas = IdeaGenerator(client).run(plan, num_ideas=3)
for idea in ideas:
    print(idea.model_dump_json(indent=2))
```

Mỗi ý tưởng có `title`, `hypothesis`, `rationale`, `observable_prediction`
và `code_changes_plan`. Mã nguồn tự gán ID duy nhất, `iteration=1` và
`parent_idea_id=None`; từ chối kết quả thiếu nội dung, sai số lượng hoặc trùng
giả thuyết sau khi chuẩn hóa chữ hoa/thường và khoảng trắng. Kiểm tra này
chưa phát hiện ý tưởng giống nhau về ngữ nghĩa và chưa xác nhận novelty.
Các ràng buộc thực nghiệm được đưa vào prompt; cần kiểm chứng khi chạy
thí nghiệm. Cập nhật ý tưởng từ kết quả và phản biện thuộc mốc 2.

Chạy riêng với tệp `plan.json` chứa đối tượng `ResearchPlan`:

```powershell
.\.venv\Scripts\python.exe -B -m src.agents.idea_generator plan.json --num-ideas 3
```

Lệnh in một mảng JSON các ý tưởng. Có thể tạo `plan.json` bằng Python để giữ
đúng UTF-8 trên Windows:

```python
from pathlib import Path

Path("plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")
```

Test Planner, Idea Generator và luồng nối hai agent, không gọi API:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

## Novelty Checker — mốc 1

Nhận một `ResearchIdea` và danh sách ý tưởng đã thử, trả về
`NoveltyAssessment`. Các bước:

1. Phát hiện giả thuyết trùng lịch sử sau khi chuẩn hóa chữ hoa/thường và
   khoảng trắng; trường hợp này không gọi LLM hoặc arXiv.
2. Dùng LLM sinh một truy vấn kỹ thuật bằng tiếng Anh, tối đa 300 ký tự.
3. Dùng `ArxivAPIWrapper.get_summaries_as_docs()` lấy tối đa **3 abstract**,
   không tải PDF. Tiến trình tìm kiếm riêng có thời hạn **30 giây** mặc định;
   mỗi abstract đưa vào LLM giới hạn 2.000 ký tự.
4. Dùng LLM so sánh ý tưởng với lịch sử và bằng chứng vừa truy xuất.

```python
from src.agents.novelty_checker import NoveltyChecker

checker = NoveltyChecker(client)
assessment = checker.run(ideas[0], history=[])
print(assessment.model_dump_json(indent=2))
```

Đầu ra gồm `idea_id`, `is_novel`, `rationale`, `matched_papers`, `queries_used`.
`matched_papers` lưu URL của các bài thực sự dùng làm bằng chứng, không đồng
nghĩa tất cả các bài đó đều trùng ý tưởng. ID, URL và truy vấn được mã nguồn
gán từ dữ liệu thực tế, không lấy từ LLM. `is_novel=True` chỉ là đánh giá tương
đối trong phạm vi lịch sử và tối đa 3 abstract; chưa chứng minh tính mới toàn cầu.

Không có kết quả tìm kiếm thì trả `is_novel=False` kèm lý do chưa đủ bằng chứng;
điều đó không khẳng định ý tưởng đã bị trùng. Lỗi API, quá thời gian hoặc đầu ra
sai schema sẽ báo lỗi thay vì tạo kết luận giả. Thời hạn 30 giây chỉ áp dụng cho
tìm kiếm arXiv; thời gian gọi LLM theo cấu hình của provider.

Lưu một ý tưởng ra JSON (khác với mảng JSON của toàn bộ Idea Generator):

```python
Path("idea.json").write_text(ideas[0].model_dump_json(indent=2), encoding="utf-8")
```

Chạy riêng; thêm `--history history.json` nếu có mảng các ý tưởng trước đó:

```powershell
.\.venv\Scripts\python.exe -B -m src.agents.novelty_checker idea.json --top-k 3 --timeout-seconds 30
```

Có thể truyền `--query "Fashion MNIST learning rate"` để dùng truy vấn tự chọn,
bỏ bước LLM sinh truy vấn. Model chọn qua `agents.novelty_checker`, `LLM_MODEL`
hoặc `--model`. Dependencies trong `requirements.txt` gồm package `arxiv`.
Test bao gồm luồng Planner → Idea Generator → Novelty Checker, wrapper arXiv
với dữ liệu giả và cơ chế xử lý quá thời gian; không gọi API thật.
