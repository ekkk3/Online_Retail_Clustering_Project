# Triển khai thuật toán K-means dựa trên độ đo Euclit
"""K-means wrapper sử dụng scikit-learn (theo gợi ý của giảng viên: dùng thư viện có sẵn).

Quy trình 4 giai đoạn:
    1. Khởi tạo K tâm điểm (k-means++).
    2. Gán mỗi điểm vào cụm có tâm gần nhất theo Euclidean distance.
    3. Tái tính toán tâm điểm = trung bình cộng các thành viên trong cụm.
    4. Hội tụ khi tâm ổn định hoặc đạt số vòng lặp tối đa.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.cluster import KMeans


@dataclass
class KMeansResult:
    labels: np.ndarray
    centroids: np.ndarray
    sse: float
    n_iter: int
    k: int


def fit_kmeans(
    X: np.ndarray,
    k: int,
    *,
    n_init: int = 10,
    max_iter: int = 300,
    random_state: int = 42,
) -> KMeansResult:
    model = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=n_init,
        max_iter=max_iter,
        random_state=random_state,
    )
    labels = model.fit_predict(X)
    return KMeansResult(
        labels=labels,
        centroids=model.cluster_centers_,
        sse=float(model.inertia_),
        n_iter=int(model.n_iter_),
        k=k,
    )
