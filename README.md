# Gói checkpoint và model dùng cho demo

Đây là thư mục cần giao cho người xây dựng demo. Gói chứa checkpoint thật, model loader và hàm sinh Top-K. Không cần chạy lại quá trình huấn luyện.

## Lưu ý khi clone từ GitHub

Repo chỉ chứa code, cấu hình và dữ liệu nhỏ. Các file sau **không** nằm trong repo vì vượt giới hạn 100MB/file của GitHub (tổng ~1,5GB):

- `checkpoints/**/*.pth`, `checkpoints/**/*.pt` — trọng số Baseline / DDC. Tải riêng và đặt đúng đường dẫn như trong `checksums.sha256`, rồi chạy `python verify_package.py` để kiểm tra.
- `demo_app/cache/*.npz` — sinh lại tự động từ checkpoint bằng `python demo_app/precompute.py` (`demo_app/run.sh` tự gọi khi chưa có cache).
- `artifacts/yelp/` — không phát hành lại do điều khoản của Yelp Open Dataset. Demo Streamlit chỉ dùng Amazon-Book nên không bị ảnh hưởng.

Chạy demo Streamlit:

```bash
bash demo_app/run.sh
```

## Cấu hình chạy được ngay

| Dataset | Backbone | Baseline | DDC |
| --- | --- | --- | --- |
| Yelp | LightGCN | Có | Có |
| Amazon-Book | MF | Có | Có |
| Amazon-Book | LightGCN | Có | Có |

Checkpoint Tmall cũng được lưu trong `checkpoints/tmall/lightgcn`, nhưng chưa thể sinh Top-K theo user vì lần bàn giao hiện không có `id_map`, split và embedding inference của Tmall.

## Cài đặt

```bash
pip install -r requirements.txt
```

Kiểm tra checkpoint sau khi sao chép hoặc tải lên Kaggle:

```bash
python verify_package.py
```

Trên Kaggle có thể chỉ cần:

```bash
pip install -q recbole==1.2.1 numpy==1.26.4 scipy==1.12.0
```

## Chạy trực tiếp

So sánh Baseline và DDC cho cùng một user:

```bash
python demo.py --dataset yelp --model lightgcn --variant both --user-index 100 --topk 10
```

Amazon-Book với MF:

```bash
python demo.py --dataset amazon-book --model mf --variant both --user-index 100 --topk 10
```

Xuất JSON để giao diện Streamlit hoặc web đọc:

```bash
python demo.py --dataset yelp --model lightgcn --variant both --user-index 100 --json
```

## Dùng như một Python package

```python
from ddc_demo import DemoRecommender

model = DemoRecommender(
    dataset="yelp",
    backbone="lightgcn",
    variant="ddc",
    device="cpu",
)

result = model.recommend(user_index=100, topk=10)
history = model.history(user_index=100)
```

`result["recommendations"]` trả về:

- `rank`
- `item_id`
- `score`
- `train_popularity`
- `is_test_item`

Người làm giao diện chỉ cần gọi hai instance có `variant="baseline"` và `variant="ddc"`, sau đó hiển thị hai danh sách cạnh nhau.

## Cấu trúc cần giữ nguyên

```text
DDC_DEMO_PACKAGE/
├── checkpoints/        # Checkpoint thật và metrics
├── artifacts/          # ID map, split và item popularity
├── ddc_demo/           # Lớp model dùng cho demo
├── demo.py             # CLI chạy thử
├── example_api.py      # Ví dụ tích hợp vào ứng dụng
└── requirements.txt
```

Baseline LightGCN dựng lại embedding cuối từ checkpoint và đồ thị train ở lần gọi đầu. DDC đọc trực tiếp `ddc_inference.pt`, nên khởi động nhanh hơn. Giữ một instance model trong bộ nhớ khi làm Streamlit để tránh dựng lại LightGCN sau mỗi thao tác.

