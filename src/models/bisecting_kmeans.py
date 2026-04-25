# Kỹ thuật K-means phân đôi (Bisecting K-means) để tạo cấu trúc phân cụm ổn định
"""Bisecting K-means.

Bắt đầu với 1 cụm tổng thể, mỗi vòng lặp chọn cụm có SSE cao nhất rồi
phân chia nhị phân (k=2). Lặp tới khi đạt đủ K cụm. Cách làm này ổn định
hơn K-means thuần, ít phụ thuộc vào khởi tạo ngẫu nhiên ban đầu.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.cluster import KMeans


@dataclass
class BisectingResult:
    labels: np.ndarray
    centroids: np.ndarray
    sse: float
    k: int


def _cluster_sse(X: np.ndarray, centroid: np.ndarray) -> float:
    return float(((X - centroid) ** 2).sum())


def fit_bisecting_kmeans(
    X: np.ndarray,
    k: int,
    *,
    n_init: int = 10,
    max_iter: int = 300,
    random_state: int = 42,
) -> BisectingResult:
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    labels = np.zeros(n, dtype=int)
    centroids = [X.mean(axis=0)]
    sse = [_cluster_sse(X, centroids[0])]

    rng = np.random.default_rng(random_state)
    next_id = 1
    while len(centroids) < k:
        worst = int(np.argmax(sse))
        members = np.where(labels == worst)[0]
        if members.size < 2:
            sse[worst] = -1.0  # không thể chia nữa
            if all(s < 0 for s in sse):
                break
            continue

        sub = X[members]
        seed = int(rng.integers(0, 1_000_000))
        split = KMeans(
            n_clusters=2, init="k-means++", n_init=n_init,
            max_iter=max_iter, random_state=seed,
        ).fit(sub)

        sub_labels = split.labels_
        c0, c1 = split.cluster_centers_
        labels[members[sub_labels == 0]] = worst
        labels[members[sub_labels == 1]] = next_id
        centroids[worst] = c0
        centroids.append(c1)
        sse[worst] = _cluster_sse(X[labels == worst], c0)
        sse.append(_cluster_sse(X[labels == next_id], c1))
        next_id += 1

    centroids_arr = np.vstack(centroids)
    total_sse = float(sum(s for s in sse if s >= 0))
    return BisectingResult(
        labels=labels,
        centroids=centroids_arr,
        sse=total_sse,
        k=len(centroids),
    )
