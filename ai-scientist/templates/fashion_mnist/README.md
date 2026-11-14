# Fashion-MNIST template

Khung thí nghiệm phân loại ảnh Fashion-MNIST.

- `train.py`: giao diện huấn luyện, dự kiến trả về đường dẫn checkpoint.
- `evaluate.py`: giao diện đánh giá checkpoint, dự kiến trả về metrics.
- `requirements.txt`: nơi khai báo dependencies riêng của thí nghiệm.

Hiện tại các hàm đều ném `NotImplementedError`. Chưa tải dataset, huấn luyện
hay đánh giá mô hình. Khi triển khai, lưu checkpoint, metrics và logs trong
thư mục riêng của từng lần chạy dưới `runs/`.
