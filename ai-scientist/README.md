# Research Agent Loop

Project skeleton cho hệ thống nghiên cứu tự động bằng nhiều agent, dùng
Python 3.11 trở lên.

## Trạng thái hiện tại

Đã có cấu trúc thư mục, các hợp đồng dữ liệu bằng dataclass và giao diện
của từng thành phần. Các hàm nghiệp vụ ném `NotImplementedError`.
Chưa tích hợp LLM, kiểm tra novelty, chạy thí nghiệm, sandbox, lưu lịch sử
hay thực thi vòng lặp nghiên cứu. YAML và `.env.example` là khung cấu hình;
chưa được nạp vào ứng dụng. Thư mục `tests/` chưa có test.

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

Khi triển khai bộ nạp cấu hình, có thể chuẩn bị môi trường như sau:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Dependencies huấn luyện sẽ được khai báo riêng trong
`templates/fashion_mnist/requirements.txt` khi triển khai baseline.
