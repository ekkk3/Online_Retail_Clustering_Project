# Đo lường mô hình bằng chỉ số SSE và tìm K tối ưu qua phương pháp "khuỷu tay"
"""Các chỉ số đánh giá phân cụm: SSE, Silhouette, Elbow.

Phương pháp khuỷu tay (Elbow): chạy K-means với K trong [k_min, k_max],
ghi lại SSE, tìm K tại điểm "gãy" — nơi đường cong SSE giảm chậm lại đột ngột.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np
from sklearn.metrics import silhouette_score

from src.models.kmeans import fit_kmeans


@dataclass
class ElbowReport:
    k_values: list[int]
    sse: list[float]
    silhouette: list[float]
    optimal_k: int


def compute_sse(X: np.ndarray, labels: np.ndarray, centroids: np.ndarray) -> float:
    sse = 0.0
    for c, centroid in enumerate(centroids):
        members = X[labels == c]
        if members.size:
            sse += float(((members - centroid) ** 2).sum())
    return sse


def _knee_point(ks: Sequence[int], sse: Sequence[float]) -> int:
    """Tìm K theo phương pháp distance-from-line — biến thể đơn giản của Kneedle."""
    if len(ks) < 3:
        return ks[0]
    p1 = np.array([ks[0], sse[0]], dtype=float)
    p2 = np.array([ks[-1], sse[-1]], dtype=float)
    line_vec = p2 - p1
    line_len = np.linalg.norm(line_vec) or 1.0
    line_unit = line_vec / line_len
    distances = []
    for k_, s_ in zip(ks, sse):
        p = np.array([k_, s_], dtype=float) - p1
        proj = np.dot(p, line_unit) * line_unit
        distances.append(float(np.linalg.norm(p - proj)))
    return int(ks[int(np.argmax(distances))])


def elbow_analysis(
    X: np.ndarray,
    k_min: int = 2,
    k_max: int = 10,
    *,
    random_state: int = 42,
) -> ElbowReport:
    ks = list(range(k_min, k_max + 1))
    sse_values: list[float] = []
    sil_values: list[float] = []
    for k in ks:
        result = fit_kmeans(X, k, random_state=random_state)
        sse_values.append(result.sse)
        try:
            sil = float(silhouette_score(X, result.labels)) if k > 1 else float("nan")
        except Exception:
            sil = float("nan")
        sil_values.append(sil)
    optimal_k = _knee_point(ks, sse_values)
    return ElbowReport(
        k_values=ks,
        sse=sse_values,
        silhouette=sil_values,
        optimal_k=optimal_k,
    )
