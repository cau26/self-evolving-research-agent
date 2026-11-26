# Research Agent Loop

Project skeleton cho hệ thống nghiên cứu tự động bằng nhiều agent, dùng
Python 3.11 trở lên.

## Trạng thái hiện tại

Đã có cấu trúc thư mục, schema Pydantic v2, LLM client dùng LangChain,
Planner trả về `ResearchPlan` và Idea Generator sinh ý tưởng vòng đầu qua
structured output. LLM client nạp `.env`
và `configs/models.yaml`, hỗ trợ Gemini và API tương thích OpenAI.
Planner, Idea Generator và Novelty Checker có test độc lập với LLM và arXiv
giả lập, không cần API key hay truy cập mạng.

Novelty Checker tra cứu abstract arXiv và đánh giá novelty tương đối.
Experiment Agent, Review Agent, sandbox,
lưu lịch sử và vòng lặp nghiên cứu vẫn là skeleton. `configs/default.yaml`
chưa được nạp vào vòng lặp.

## Cấu trúc

```text
research-agent-loop/
├── configs/
│   ├── default.yaml
│   └── models.yaml
├── src/
│   ├── agents/
│   │   ├── planner.py
│   │   ├── idea_generator.py
│   │   ├── novelty_checker.py
│   │   ├── experiment_agent.py
│   │   └── review_agent.py
│   ├── core/
│   │   ├── iteration_manager.py
│   │   ├── selection_strategy.py
│   │   ├── schema.py
│   │   ├── store.py
│   │   └── budget.py
│   ├── execution/
│   │   └── sandbox_runner.py
│   ├── llm/
│   │   └── client.py
│   └── main.py
├── templates/
│   └── fashion_mnist/
│       ├── train.py
│       ├── evaluate.py
│       ├── requirements.txt
│       └── README.md
├── tests/
│   └── .gitkeep
├── runs/
│   └── .gitkeep
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

`research-agent-loop` là tên dự án; thư mục checkout có thể mang tên khác.
Các thư mục Python sử dụng namespace packages, không cần `__init__.py`.

## Vai trò các thành phần

| Thành phần | Trách nhiệm dự kiến |
| --- | --- |
| `agents` | Lập kế hoạch, sinh ý tưởng, kiểm tra novelty, thí nghiệm, đánh giá |
| `core/iteration_manager.py` | Điều phối vòng nghiên cứu và điều kiện dừng |
| `core/selection_strategy.py` | Chọn ý tưởng dựa trên novelty và lịch sử đánh giá |
| `core/schema.py` | Định nghĩa dữ liệu trao đổi giữa các thành phần |
| `core/store.py` | Lưu và đọc lịch sử từng lần chạy |
| `core/budget.py` | Theo dõi giới hạn gọi LLM và số thí nghiệm |
| `execution` | Thực thi thí nghiệm trong môi trường cách ly |
| `llm` | Giao diện chung để gọi mô hình ngôn ngữ |
| `templates` | Mã mẫu cho từng bài toán thí nghiệm |
| `runs` | Kết quả, checkpoint, logs và lịch sử sinh ra khi chạy |

Luồng dự kiến:

```text
Yêu cầu → Planner → Idea Generator → Novelty Checker → Selection
                                                          ↓
                                                   Experiment Agent
                                                          ↓
                                                     Review Agent
                                                          ↓
                                      Iteration Manager + Store + Budget
                                                          ↓
                                                   Lặp tiếp / Dừng
```

## Kiểm tra entry point

Chạy từ thư mục gốc của dự án:

```powershell
python -m src.main
python -m src.main --help
```

Entry point chỉ thông báo skeleton đã sẵn sàng, chưa chạy nghiên cứu.
Không cần cài thư viện để chạy bước này.

Chuẩn bị môi trường để dùng Planner:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -B -m pip install --no-compile -r requirements.txt
Copy-Item .env.example .env
```

Dependencies huấn luyện sẽ được khai báo riêng trong
`templates/fashion_mnist/requirements.txt` khi triển khai baseline.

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
