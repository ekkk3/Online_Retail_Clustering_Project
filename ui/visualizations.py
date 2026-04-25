# Biểu diễn kết quả qua biểu đồ phân tán đa chiều và biểu đồ radar
"""Các biểu đồ trực quan hóa cho UI Streamlit."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def scatter_3d(rfm: pd.DataFrame) -> go.Figure:
    fig = px.scatter_3d(
        rfm,
        x="Recency", y="Frequency", z="Monetary",
        color=rfm["Segment"] if "Segment" in rfm.columns else rfm["Cluster"].astype(str),
        title="Phân bổ khách hàng trên không gian RFM",
        opacity=0.75,
        hover_data=["CustomerID", "Cluster"],
    )
    fig.update_traces(marker=dict(size=4))
    return fig


def scatter_2d(rfm: pd.DataFrame, x: str, y: str) -> go.Figure:
    fig = px.scatter(
        rfm, x=x, y=y,
        color=rfm["Segment"] if "Segment" in rfm.columns else rfm["Cluster"].astype(str),
        title=f"{x} vs {y}",
        opacity=0.7,
        hover_data=["CustomerID", "Cluster"],
    )
    return fig


def radar_chart(summary: pd.DataFrame) -> go.Figure:
    cols = ["Recency", "Frequency", "Monetary"]
    norm = summary[cols].copy()
    for c in cols:
        rng = norm[c].max() - norm[c].min() or 1.0
        norm[c] = (norm[c] - norm[c].min()) / rng
    norm["Recency"] = 1 - norm["Recency"]  # đảo: recency thấp = tốt

    fig = go.Figure()
    for cluster_id, row in norm.iterrows():
        label = summary.loc[cluster_id, "Segment"] if "Segment" in summary.columns else f"Cluster {cluster_id}"
        fig.add_trace(go.Scatterpolar(
            r=row[cols].tolist() + [row[cols[0]]],
            theta=cols + [cols[0]],
            fill="toself",
            name=f"#{cluster_id} — {label}",
        ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        title="Hồ sơ các phân khúc khách hàng (radar)",
    )
    return fig


def elbow_chart(k_values, sse, silhouette, optimal_k) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=k_values, y=sse, mode="lines+markers", name="SSE", yaxis="y1"))
    fig.add_trace(go.Scatter(
        x=k_values, y=silhouette, mode="lines+markers", name="Silhouette",
        yaxis="y2", line=dict(dash="dot"),
    ))
    fig.add_vline(x=optimal_k, line_color="red", line_dash="dash",
                  annotation_text=f"Optimal K = {optimal_k}")
    fig.update_layout(
        title="Phương pháp Elbow + Silhouette",
        xaxis_title="K",
        yaxis=dict(title="SSE"),
        yaxis2=dict(title="Silhouette", overlaying="y", side="right"),
    )
    return fig


def cluster_size_bar(rfm: pd.DataFrame) -> go.Figure:
    counts = rfm.groupby(["Cluster"]).size().reset_index(name="Size")
    if "Segment" in rfm.columns:
        seg = rfm.groupby("Cluster")["Segment"].first().reset_index()
        counts = counts.merge(seg, on="Cluster")
        x = counts["Cluster"].astype(str) + " — " + counts["Segment"]
    else:
        x = counts["Cluster"].astype(str)
    fig = px.bar(x=x, y=counts["Size"], labels={"x": "Cluster", "y": "Số khách hàng"},
                 title="Quy mô từng phân khúc")
    return fig
