<div align="center">

🌐 [English](README.md) | **Tiếng Việt**

# Nghiên cứu và phát triển tác tử AI nghiên cứu tự tiến hóa thông qua vòng lặp Giả thuyết – Thực nghiệm – Phản biện

**Self-Evolving AI Research Agent via Hypothesis–Experiment–Critique Loop**

*Đồ án Chuyên ngành (Specialized Project) — Học kỳ 1, 2026–2027 (HK261-DAGD1-546)*  
*Trường Đại học Bách khoa – ĐHQG TP.HCM (HCMUT) — Khoa Khoa học và Kỹ thuật Máy tính*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20Benchmarks-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3%2B-1C3C3C)](https://github.com/langchain-ai/langchain)
[![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063)](https://docs.pydantic.dev/)
[![Tests](https://img.shields.io/badge/Kiểm%20thử-73%2F73%20Đạt-15803D)](ai-scientist/tests/)
[![ESR](https://img.shields.io/badge/Sandbox%20ESR-100%25%20(44%2F44)-0E7C7B)](#-đánh-giá-đối-chứng-1-1-16-đợt-chạy)
[![Báo cáo (VI)](https://img.shields.io/badge/Báo%20cáo%20(VI)-PDF-B91C1C?logo=adobeacrobatreader&logoColor=white)](ai-scientist/report/DACN_FinalReport_VI.pdf)
[![Báo cáo (EN)](https://img.shields.io/badge/Báo%20cáo%20(EN)-PDF-1D4ED8?logo=adobeacrobatreader&logoColor=white)](ai-scientist/report/DACN_FinalReport_EN.pdf)
[![Kho runs/](https://img.shields.io/badge/Bằng%20chứng%20runs%2F-Google%20Drive-0F9D58?logo=googledrive&logoColor=white)](https://drive.google.com/drive/folders/1CZP9Lqwec4lqMlNkTfEYH3Z877aY7HXE?usp=sharing)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

</div>

---

## Tổng quan

Phần lớn các hệ thống tác tử AI nghiên cứu khoa học tự động hiện nay chỉ chạy theo quy trình tuyến tính một lượt hoặc tối ưu mã nguồn quanh một giả thuyết ban đầu cố định. Khi cập nhật ý tưởng qua các vòng lặp ngắn hạn mà thiếu mốc tham chiếu gốc và bộ nhớ tích lũy, hệ thống dễ gặp **hiệu ứng domino**: trôi dạt mục tiêu, lặp lại hướng đi thất bại, đánh đồng lỗi lập trình với giả thuyết sai, và đánh giá sai lệch do ảo giác của Mô hình Ngôn ngữ Lớn (LLM).

Kho mã nguồn này hiện thực hệ thống đa tác tử mô-đun điều phối bằng **LangChain** và **Pydantic v2**, đối chứng trực tiếp giữa **vòng lặp cơ sở bốn tham số (`baseline`)** và **vòng lặp đề xuất (`proposed`, 6 trên 8 tham số cốt lõi)** có hỗ trợ **chế độ Co-pilot với 3 cổng kiểm soát**.

### Hình thức hóa bài toán: Vòng lặp cơ sở (4p) vs. Vòng lặp cải tiến (8+p)

- **Vòng lặp cơ sở (Markov bậc 1, 4 tham số):**
  $$I_{t+1}^{\text{baseline}} = f_{\text{base}}(I_t, L_t, E_t, R_t)$$
- **Vòng lặp cải tiến (8+ tham số):**
  $$I_{t+1}^{\text{proposed}} = f_{\text{ours}}(I_t, L_t, E_t, R_t, M_t, G, D_t, \mathcal{O}_t, [B_t])$$

Trong phạm vi **Đồ án Chuyên ngành (ĐACN)**, nhóm hiện thực **6 trên 8 tham số cốt lõi** ($I, L, E, R$, mốc tham chiếu gốc $G$ và bộ nhớ tích lũy $M$ chỉ ghi nhận khi $\Delta > 0$), bộ đếm ngân sách sơ lược ($B$), chiến lược lọc đa ý tưởng (`SelectionStrategy`), thực thi trong tiến trình con tách biệt có giới hạn thời gian (`SandboxRunner`, $\le 120\text{s}$), và 3 cổng kiểm soát Co-pilot (`Gate 1`, `Gate 2`, `Gate 3`). Chẩn đoán nguyên nhân tự động ($D$), toán tử tìm kiếm cây ($\mathcal{O}$), hạch toán chi phí USD và triển khai cô lập trên Docker/Cloud GPU thuộc lộ trình **Đồ án Tốt nghiệp (ĐATN)**.

---

## Kiến trúc hệ thống & Luồng vận hành

### 1. Kiến trúc năm khối mô-đun và hạ tầng dùng chung
<p align="center">
  <img src="ai-scientist/report/graphics/system_architecture.png" alt="Kiến trúc hệ thống" width="92%"/>
</p>

### 2. Đối chiếu luồng khép kín: Vòng lặp cơ sở (`baseline`) vs. Vòng lặp đề xuất (`proposed`)
<p align="center">
  <img src="ai-scientist/report/graphics/flow_4p_vs_6p.png" alt="Đối chiếu vòng lặp cơ sở và đề xuất" width="92%"/>
</p>

### 3. Chế độ Co-pilot với ba cổng kiểm soát (Gate 1–3)
<p align="center">
  <img src="ai-scientist/report/graphics/copilot_3gates_flow.png" alt="Luồng chế độ Co-pilot 3 cổng" width="92%"/>
</p>

---

## Đánh giá đối chứng 1-1 (16 đợt chạy)

Toàn bộ **16 đợt chạy đối chứng** (`2 chế độ × 2 bài toán chuẩn × 4 kịch bản`, gồm 48 vòng lặp với 44 thí nghiệm sandbox thực thi và 4 vòng dừng chủ động tại Gate 1) được chạy trên CPU (`Python 3.13.2`, `PyTorch 2.15.0+cpu`, `gemini-flash-lite-latest`, `seed = 0`, `3 vòng/đợt`, tự sửa lỗi tối đa $K \le 3$, giới hạn `120s`). Hai mốc tham chiếu gốc được đo trên `Python 3.10.11`, `PyTorch 2.14.1+cpu` (`seed = 0`). Toàn bộ bản ghi JSON gốc (`iteration_001..003.json`, `results[].diff_patch`, `human_feedback`) và tệp `train.py` đã lưu được công khai tại [Google Drive (`runs/`)](https://drive.google.com/drive/folders/1CZP9Lqwec4lqMlNkTfEYH3Z877aY7HXE?usp=sharing).

### Tổng hợp các chỉ số độ tin cậy
| Thước đo | Vòng lặp cơ sở (`baseline`) | Vòng lặp đề xuất (`proposed`) |
| :--- | :---: | :---: |
| **Tỉ lệ thực thi thành công (ESR)** | 100% (22/22) | **100% (22/22)** *(42/44 đạt lần đầu, 2/44 tự sửa thành công)* |
| **Độ tin cậy phản biện (`ReviewAgent`)** | Bác bỏ nhầm **13/21** (~62%) vòng cải thiện dương *(5 FMNIST + 8 Toy)* | Chấp thuận đúng **19/19** vòng dương; bác đúng **3/3** vòng suy giảm (`4.0/10`) |
| **Chi phí gọi LLM** | 16–18 (Đơn/Co-pilot), 36–38 (Đa ý tưởng $N=3$) | **15–19** (Đơn/Co-pilot), **34–38** (Đa ý tưởng $N=3$) |
| **Chạy lại độc lập (`repro_check`, `seed = 0`)** | — | **Trùng khớp 2/2** khi chạy lại trực tiếp tệp `train.py` đã lưu (`0.808` / `1.1380271058927225`) |

### Bài toán chuẩn 1: Fashion-MNIST thu gọn (`Accuracy ↑`, Mốc tham chiếu gốc $m_0 = 0.688$)
`proposed` đạt độ chính xác cao hơn `baseline` ở **4/4 kịch bản** và tăng đều đến vòng 3 ở cả 4 kịch bản, trong khi `baseline` suy giảm ở vòng 3 trên cả 4 kịch bản:

| Kịch bản | Chế độ | V1 | V2 | V3 | Tốt nhất ↑ | Exps | Calls |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Đơn ý tưởng ($N=1$)** *(duyệt thụ động `y` ở `proposed`)* | `baseline` | 0.756 | 0.776 | 0.712 | 0.776 | 3/3 | 18 |
| | `proposed` | 0.756 | 0.792 | **0.808** | **0.808** | 3/3 | 19 |
| **2. Đa ý tưởng ($N=3$)** | `baseline` | 0.756 | 0.730 | 0.690 | 0.756 | 3/3 | 38 |
| | `proposed` | 0.602* | 0.756 | **0.792** | **0.792** | 3/3 | 34 |
| **3. Co-pilot Gate-1 Reject** | `baseline` | Rej. | 0.860 | 0.854 | 0.860 | 2/2 | 18 |
| | `proposed` | Rej. | 0.860 | **0.880** | **0.880** | 2/2 | **15** |
| **4. Co-pilot Expert Steering** | `baseline` | 0.756 | 0.874 | 0.786 | 0.874 | 3/3 | 17 |
| | `proposed` | 0.756 | 0.868 | **0.885** | **0.885** | 3/3 | 18 |

<p align="center">
  <img src="ai-scientist/report/graphics/chart_fmnist_1to1.png" alt="Kết quả đối chứng Fashion-MNIST" width="72%"/>
</p>

### Bài toán chuẩn 2: Toy Diffusion 2D (`KL Divergence ↓`, Mốc tham chiếu gốc $m_0 = 1.3866$)
Hòa **2–2** về chỉ số KL tốt nhất trên một hạt giống (càng thấp càng tốt), đồng thời `proposed` tránh được 8/10 vòng bác bỏ nhầm của `baseline` trên Toy Diffusion 2D (tổng cộng 13/21 vòng trên cả hai bài toán):

| Kịch bản | Chế độ | V1 | V2 | V3 | Tốt nhất ↓ | Exps | Calls |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Đơn ý tưởng ($N=1$)** *(duyệt thụ động `y` ở `proposed`)* | `baseline` | **1.113** | 1.129 | 1.242 | **1.113** *(3/3 bị bác nhầm)* | 3/3 | 17 |
| | `proposed` | 1.314 | 1.138 | 1.407* | 1.138 | 3/3 | 19 |
| **2. Đa ý tưởng ($N=3$)** | `baseline` | 1.177 | 1.398 | 1.213 | 1.177 | 3/3 | 36 |
| | `proposed` | 1.534* | 1.318 | **1.167** | **1.167** | 3/3 | 38 |
| **3. Co-pilot Gate-1 Reject** | `baseline` | Rej. | 0.736 | 0.584 | 0.584 | 2/2 | 16 |
| | `proposed` | Rej. | **0.576** | 0.736 | **0.576** | 2/2 | **15** |
| **4. Co-pilot Expert Steering** | `baseline` | 1.247 | **0.429** | 0.599 | **0.429** | 3/3 | 17 |
| | `proposed` | 1.090 | 0.628 | 0.748 | 0.628 | 3/3 | 19 |

<p align="center">
  <img src="ai-scientist/report/graphics/chart_toy_1to1.png" alt="Kết quả đối chứng Toy Diffusion 2D" width="72%"/>
</p>

> *Lưu ý:* Ở Kịch bản 4, bước nhảy hiệu năng mạnh ở cả hai chế độ phản ánh vai trò dẫn dắt trực tiếp từ ghi chú kỹ thuật của con người kết hợp khả năng sinh mã của tác tử, không phải đóng góp riêng của bộ nhớ tích lũy $M$.

---

## Cấu trúc kho mã nguồn

```text
self-evolving-research-agent/
├── LICENSE
├── README.md                     # Giới thiệu bằng tiếng Anh
├── README.vi.md                  # Giới thiệu bằng tiếng Việt (tệp này)
└── ai-scientist/
    ├── configs/                  # Tệp cấu hình YAML (default, baseline, multi-idea, models)
    ├── benchmarks/               # Hai bài toán chuẩn PyTorch (f_mnist, toy_diffusion) & output_contract.py
    ├── src/
    │   ├── core/                 # schema.py (12 lớp Pydantic v2), budget, store, selection_strategy, iteration_manager
    │   ├── llm/                  # Lớp LLMClient dùng chung (REST, tự chờ 429/503, dự phòng json_mode)
    │   ├── agents/               # planner, idea_generator, novelty_checker, experiment_agent, review_agent
    │   ├── execution/            # sandbox_runner (tiến trình con 120s), arxiv_search (+ dự phòng OpenAlex API)
    │   └── main.py               # Điểm vào CLI toàn luồng
    ├── tests/                    # 73 bài kiểm thử đơn vị và tích hợp ngoại tuyến (pytest)
    ├── report/                   # Mã nguồn LaTeX (report.tex / report_en.tex) & Báo cáo bản cuối (VI & EN PDF)
    └── requirements.txt
```

---

## Hướng dẫn chạy nhanh

### 1. Cài đặt môi trường
```bash
git clone https://github.com/cau26/self-evolving-research-agent.git
cd self-evolving-research-agent/ai-scientist
pip install -r requirements.txt
```

### 2. Cấu hình khóa API
Sao chép `.env.example` thành `.env` và điền khóa API Gemini (hoặc API tương thích OpenAI):
```bash
cp .env.example .env
# Mở .env và điền GOOGLE_API_KEY=...
```

### 3. Chạy kiểm thử đơn vị ngoại tuyến (`73/73`)
```bash
pytest -q
```

### 4. Chạy các cấu hình vòng lặp
```bash
# Vòng lặp đề xuất 6 tham số (Fashion-MNIST, đơn ý tưởng)
python -m src.main --config configs/default.yaml

# Chế độ đa ý tưởng (N = 3 ứng viên mỗi vòng)
python -m src.main --config configs/e2e_fmnist_multi.yaml

# Vòng lặp cơ sở 4 tham số để đối chứng 1-1
python -m src.main --config configs/e2e_fmnist_baseline.yaml

# Chế độ Co-pilot tương tác (Gate 1, Gate 2, Gate 3)
python -m src.main --config configs/default.yaml --interactive
```

---

## Tài liệu & Bằng chứng

- **Báo cáo cuối kỳ — Tiếng Việt (PDF):** [`ai-scientist/report/DACN_FinalReport_VI.pdf`](ai-scientist/report/DACN_FinalReport_VI.pdf)
- **Báo cáo cuối kỳ — Tiếng Anh (PDF):** [`ai-scientist/report/DACN_FinalReport_EN.pdf`](ai-scientist/report/DACN_FinalReport_EN.pdf)
- **Kho bằng chứng gốc 16 đợt chạy (`runs/`):** [Thư mục Google Drive công khai](https://drive.google.com/drive/folders/1CZP9Lqwec4lqMlNkTfEYH3Z877aY7HXE?usp=sharing)
- **Hướng dẫn phát triển & cấu hình:** [`ai-scientist/README.md`](ai-scientist/README.md)

---

## Nhóm thực hiện & Giảng viên hướng dẫn

**Sinh viên thực hiện (ĐHBK TP.HCM — Khoa Khoa học và Kỹ thuật Máy tính):**
- **Nguyễn Hữu Cầu** (`2352129`, Nhóm trưởng) — Bộ điều phối lõi, Lược đồ Pydantic v2, `LLMClient`, Ba cổng kiểm soát Co-pilot, Đánh giá đối chứng 16 đợt chạy
- **Nguyễn Chí Nhân** (`2312430`) — Khảo sát tài liệu, Hai bài toán chuẩn PyTorch, `SandboxRunner`, `ExperimentAgent`
- **Phan Trần Quốc Tuấn** (`2353273`) — `Planner`, `IdeaGenerator`, `NoveltyChecker`, `ArxivSearch`, `ReviewAgent`

**Giảng viên hướng dẫn:**
- **TS. Nguyễn Quang Hùng**
- **PGS. TS. Thoại Nam**

---

## Giấy phép

Dự án được phát hành theo [Giấy phép MIT](LICENSE).
