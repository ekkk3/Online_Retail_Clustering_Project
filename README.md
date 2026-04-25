# Online Retail Clustering Project

Phân cụm khách hàng (Customer Segmentation) cho doanh nghiệp bán lẻ trực tuyến tại Anh,
sử dụng tập dữ liệu **Online Retail** (UCI Machine Learning Repository) và mô hình **RFM**
kết hợp với thuật toán **K-means** / **Bisecting K-means**.

## Cấu trúc dự án

```
Online_Retail_Clustering_Project/
├── data/
│   ├── raw/            # Online Retail.xlsx (dữ liệu gốc UCI)
│   └── processed/      # RFM, kết quả phân cụm, model đã lưu
├── src/
│   ├── preprocessing/  # cleaning, rfm_transform, normalization
│   ├── models/         # kmeans, bisecting_kmeans
│   └── evaluation/     # metrics (SSE/Elbow), post_processing
├── ui/                 # app Streamlit + biểu đồ trực quan
├── scripts/            # feedback_loop, retrain_scheduler
├── docs/               # report.pdf, presentation.pptx
└── requirements.txt
```

## Cài đặt

```bash
pip install -r requirements.txt
```

## Chạy hệ thống

### 1. Pipeline đầy đủ (preprocessing → train → save)

```bash
python -m src.pipeline
```

### 2. Giao diện trực quan (Streamlit)

```bash
streamlit run ui/app.py
```

### 3. Vòng lặp phản hồi & Tái huấn luyện

```bash
python scripts/feedback_loop.py        # ghi nhận phản hồi người dùng
python scripts/retrain_scheduler.py    # lập lịch re-train định kỳ
```

## Quy trình thực hiện (theo yêu cầu giảng viên)

1. **Bài toán & Dataset** — Phân cụm khách hàng, dataset Online Retail (UCI).
2. **Tiền xử lý** — Cleaning + RFM transform + chuẩn hóa (Z-score / MAD).
3. **Thuật toán** — K-means + Bisecting K-means (Python / scikit-learn).
4. **Đánh giá** — SSE + phương pháp Elbow + Silhouette.
5. **UI/UX** — Streamlit + biểu đồ phân tán & radar.
6. **Mở rộng** — Vòng lặp phản hồi + lịch re-train hàng tuần / hàng tháng.
