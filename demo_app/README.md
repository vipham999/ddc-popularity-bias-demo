# Demo tương tác Directional Decomposition and Correction (DDC) – Amazon-Book

## Chạy demo

```bash
cd DDC_DEMO_PACKAGE
./demo_app/run.sh            # mở http://localhost:8501
```

Lần đầu (nếu chưa có `demo_app/cache/`), script tự chạy `precompute.py` (~1–2 phút).

## Dữ liệu

| | |
|---|---|
| Nguồn | Amazon Reviews 2023, nhóm Books (bản RecBole `Amazon_Books`) |
| Gốc | 10,3 triệu người dùng · 4,4 triệu sách · 29,1 triệu tương tác |
| Sau lọc 10-core | **139.089 người dùng · 113.175 sách · 3.344.074 tương tác**, khớp Bảng 1 của bài báo |
| Một tương tác | Một người dùng viết đánh giá (review) cho một cuốn sách, tức phản hồi ngầm: chỉ biết *có* hay *không* |
| Độ thưa | 0,02% ô có dữ liệu |
| Chia tập | Ngẫu nhiên 80/10/10: huấn luyện 2.675.260 · kiểm định 334.407 · test 334.407 |
| Độ phổ biến | = số lượt tương tác của sách trong tập huấn luyện. Trung vị 14, cao nhất 3.556 |
| Nhóm trong app | 🔥 Phổ biến = top 1% (≥174 lượt) · 📘 Trung bình = top 1–10% (42–173) · 🌱 Ngách = 90% còn lại (<42) |
| Đuôi dài | 1% sách phổ biến nhất chiếm 14% lượt tương tác; 10% sách phổ biến nhất chiếm 41% |
| Người dùng | Trung vị 12 sách trong tập huấn luyện, chỉ 2 sách cần đoán trong tập test |

Mô hình: Matrix Factorization và LightGCN, mỗi mô hình có bản gốc (Baseline) và bản DDC.
App tính sẵn Top-10 cho toàn bộ người dùng và kiểm tra rằng các chỉ số tính lại khớp `*_metrics.json`.

## 4 tab

| Tab | Trả lời câu hỏi |
|---|---|
| ① Hướng độ phổ biến e_pop | Có thật sự tồn tại một "trục độ phổ biến" trong vector sách không? |
| ② Baseline vs DDC | Với một người dùng cụ thể, DDC gợi ý khác gì mô hình gốc? |
| ③ Tự tay chỉnh α, β | Mỗi hướng sửa (α theo e_pop, β theo e_pref) làm gì? |
| ④ Kết quả toàn bộ | Trên toàn bộ 139K người dùng, DDC tốt hơn bao nhiêu? |

## Kịch bản trình bày (~8 phút)

Số liệu bên dưới tính từ checkpoint trong thư mục này.

1. **Giới thiệu dữ liệu (thanh bên)**: 139K người dùng, 113K sách; 10% sách chiếm 41% lượt tương tác.
2. **Tab ①, Matrix Factorization**: điểm trung bình (đường đen) đi lên đều theo độ phổ biến
   (Pearson theo nhóm = 0,87; LightGCN 0,95). Bài báo báo cáo r = 0,99 trên hình minh hoạ.
3. **Tab ②, preset "DDC đoán trúng, Baseline trượt", người dùng #76809**:
   lịch sử gồm 7 sách phổ biến / 16 trung bình / 2 ngách.
   Baseline gợi ý 9 phổ biến / 1 trung bình, trúng 0/10. DDC gợi ý 1 / 7 / 2, trúng 4/10.
   Độ phổ biến trung bình giảm 845 → 103. DDC đưa danh sách về gần đúng gu của người dùng.
4. **Tab ②, preset "Người đọc sách ngách", #6666**: lịch sử 8/13 là sách ngách.
   Baseline vẫn gợi ý 5 sách phổ biến. DDC gợi ý 10/10 sách ngách, trúng 1 (Baseline 0).
   Đây là tình huống "An" trong slide 2, trên dữ liệu thật.
5. **Tab ③ với #76809**: bấm lần lượt *Baseline (0,0)* (trúng 0) → *Chỉ β\** (trúng 4, vẫn 5 sách phổ biến)
   → *Chỉ α\** (trúng 3, độ phổ biến 845 → 156) → *DDC (α\*, β\*)* (trúng 4, độ phổ biến 103).
   β mang lại độ chính xác, α kéo danh sách khỏi sách phổ biến. Kéo α lên +2 thì danh sách lại toàn sách phổ biến.
6. **Đổi sang LightGCN, vẫn #76809**: trúng 0 → 4, nhưng độ phổ biến chỉ giảm 514 → 378.
7. **Tab ④**: MRR@10 tăng 0,0557 → 0,0663 (Matrix Factorization) và 0,0709 → 0,0814 (LightGCN), khớp bài báo.
   Trung thực: Average Popularity@10 chỉ giảm rõ với Matrix Factorization; bài báo chỉ báo cáo chỉ số này trên Tmall.
   Khoảng 95% người dùng có số sách trúng như nhau giữa hai mô hình (đa số là 0, vì mỗi người chỉ có ~2 sách test).
8. **Kết thúc, preset "Trường hợp DDC kém hơn", Matrix Factorization #87437**:
   người dùng này thích sách phổ biến. Baseline 10/10 sách phổ biến, trúng 2. DDC đẩy khỏi sách phổ biến nên trúng 0.
   Sang tab ③ kéo α lên +2 thì trúng 2 trở lại. Phương pháp không phải lúc nào cũng thắng.

## Tên sách (tuỳ chọn)

Mặc định app hiện mã ASIN, bấm vào để mở trang sách trên amazon.com. Nếu có file `Amazon_Books.item`:

```bash
.venv/bin/python demo_app/extract_titles.py /path/to/Amazon_Books.item
```
