# Chạy giao diện trực quan cho người dùng cuối (không dùng màn hình dòng lệnh)
"""Streamlit dashboard cho hệ thống phân cụm khách hàng.

Chạy: ``streamlit run ui/app.py``
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing.normalization import RFM_COLS, apply_params
from ui.visualizations import (
    scatter_3d, scatter_2d, radar_chart, elbow_chart, cluster_size_bar,
)

PROCESSED = ROOT / "data" / "processed"

st.set_page_config(page_title="Online Retail Clustering", layout="wide")
st.title("Khai phá dữ liệu khách hàng — Phân cụm Online Retail")
st.caption("Đồ án cuối kỳ · K-means / Bisecting K-means trên RFM · UCI dataset")


@st.cache_data
def load_outputs():
    rfm_path = PROCESSED / "rfm_clustered.csv"
    summary_path = PROCESSED / "cluster_summary.csv"
    elbow_path = PROCESSED / "elbow_report.json"
    if not rfm_path.exists():
        return None
    rfm = pd.read_csv(rfm_path)
    summary = pd.read_csv(summary_path, index_col=0)
    elbow = json.loads(elbow_path.read_text(encoding="utf-8")) if elbow_path.exists() else None
    return rfm, summary, elbow


@st.cache_resource
def load_model():
    path = PROCESSED / "model.joblib"
    return joblib.load(path) if path.exists() else None


outputs = load_outputs()
model = load_model()

if outputs is None:
    st.warning(
        "Chưa có kết quả phân cụm. Vui lòng chạy pipeline trước:\n\n"
        "```bash\npython -m src.pipeline\n```"
    )
    st.stop()

rfm, summary, elbow = outputs

# ──────────────────────────── Sidebar ────────────────────────────
st.sidebar.header("Bộ lọc")
segments = ["(Tất cả)"] + sorted(rfm["Segment"].dropna().unique().tolist()) \
    if "Segment" in rfm.columns else ["(Tất cả)"]
segment_pick = st.sidebar.selectbox("Phân khúc", segments)
if segment_pick != "(Tất cả)":
    rfm_view = rfm[rfm["Segment"] == segment_pick]
else:
    rfm_view = rfm

# ──────────────────────────── KPIs ────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.metric("Khách hàng", f"{len(rfm):,}")
c2.metric("Số cụm", int(summary.shape[0]))
if elbow:
    c3.metric("K tối ưu", elbow["optimal_k"])
    c4.metric("SSE cuối", f"{elbow['final_sse']:.2f}")

st.divider()

# ──────────────────────────── Tabs ────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Tổng quan", "Trực quan hóa 3D/2D", "Radar phân khúc",
    "Đánh giá & Elbow", "Dự đoán khách mới",
])

with tab1:
    st.subheader("Hồ sơ trung bình từng phân khúc")
    st.dataframe(summary, use_container_width=True)
    st.plotly_chart(cluster_size_bar(rfm), use_container_width=True)

with tab2:
    st.plotly_chart(scatter_3d(rfm_view), use_container_width=True)
    col_a, col_b = st.columns(2)
    col_a.plotly_chart(scatter_2d(rfm_view, "Recency", "Monetary"), use_container_width=True)
    col_b.plotly_chart(scatter_2d(rfm_view, "Frequency", "Monetary"), use_container_width=True)

with tab3:
    st.plotly_chart(radar_chart(summary), use_container_width=True)
    st.markdown(
        "_Recency được đảo chiều: thanh dài hơn = giao dịch gần đây hơn._"
    )

with tab4:
    if elbow:
        st.plotly_chart(
            elbow_chart(elbow["k_values"], elbow["sse"], elbow["silhouette"], elbow["optimal_k"]),
            use_container_width=True,
        )
        if elbow.get("post_actions"):
            st.subheader("Hậu xử lý đã áp dụng")
            for a in elbow["post_actions"]:
                st.write("· ", a)
    else:
        st.info("Chưa có báo cáo Elbow.")

with tab5:
    st.subheader("Dự đoán phân khúc cho khách hàng mới")
    if model is None:
        st.info("Chưa có model.joblib — vui lòng chạy pipeline trước.")
    else:
        with st.form("predict_form"):
            r = st.number_input("Recency (số ngày kể từ giao dịch cuối)", min_value=0, value=30)
            f = st.number_input("Frequency (số hóa đơn)", min_value=1, value=5)
            m = st.number_input("Monetary (tổng chi tiêu, GBP)", min_value=0.0, value=500.0)
            submitted = st.form_submit_button("Phân loại")
        if submitted:
            new_df = pd.DataFrame([[r, f, m]], columns=RFM_COLS)
            scaled = apply_params(new_df, model["norm_params"])[RFM_COLS].to_numpy()
            distances = np.linalg.norm(model["centroids"] - scaled, axis=1)
            cluster_id = int(np.argmin(distances))
            segment = (
                summary.loc[cluster_id, "Segment"] if cluster_id in summary.index else f"Cluster {cluster_id}"
            )
            st.success(f"Khách hàng thuộc cụm **{cluster_id}** — phân khúc **{segment}**.")
            st.write(
                pd.DataFrame({
                    "Cluster": list(range(len(distances))),
                    "Distance": distances.round(3),
                }).sort_values("Distance")
            )

    st.divider()
    st.subheader("Phản hồi từ chuyên gia (vòng lặp phản hồi)")
    with st.form("feedback_form"):
        cust = st.text_input("CustomerID")
        suggested = st.selectbox(
            "Nhãn cụm đề xuất lại",
            sorted(rfm["Cluster"].unique().tolist()),
        )
        note = st.text_area("Ghi chú")
        ok = st.form_submit_button("Gửi phản hồi")
    if ok:
        from scripts.feedback_loop import record_feedback
        record_feedback(customer_id=cust, suggested_cluster=int(suggested), note=note)
        st.success("Đã ghi nhận phản hồi vào data/processed/feedback.csv")
