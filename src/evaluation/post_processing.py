# Xử lý tinh lọc: loại bỏ cụm siêu nhỏ, phân tách cụm lỏng lẻo và hợp nhất cụm gần nhau
"""Hậu xử lý phân cụm theo 3 chiến lược (báo cáo Mục 6):

1. Loại bỏ cụm siêu nhỏ — số thành phần < `min_size` thường là nhiễu / lỗi dữ liệu.
2. Phân tách cụm lỏng lẻo — SSE nội tại quá cao → chia đôi bằng K-means(2).
3. Hợp nhất cụm gần nhau — khoảng cách tâm điểm < `merge_threshold` → trộn lại.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.cluster import KMeans


@dataclass
class PostProcessResult:
    labels: np.ndarray
    centroids: np.ndarray
    actions: list[str]


def _recompute_centroids(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    uniq = sorted(set(labels.tolist()))
    return np.vstack([X[labels == c].mean(axis=0) for c in uniq])


def _relabel_dense(labels: np.ndarray) -> np.ndarray:
    mapping = {old: new for new, old in enumerate(sorted(set(labels.tolist())))}
    return np.array([mapping[l] for l in labels])


def remove_tiny(X, labels, centroids, min_size: int) -> tuple[np.ndarray, list[str]]:
    actions: list[str] = []
    sizes = np.bincount(labels)
    for c, size in enumerate(sizes):
        if size < min_size and size > 0:
            members = np.where(labels == c)[0]
            other_centroids = np.delete(centroids, c, axis=0)
            other_ids = [i for i in range(len(centroids)) if i != c]
            for idx in members:
                d = np.linalg.norm(other_centroids - X[idx], axis=1)
                labels[idx] = other_ids[int(np.argmin(d))]
            actions.append(f"Removed tiny cluster {c} (size={size}, < {min_size})")
    return labels, actions


def split_loose(X, labels, sse_threshold: float) -> tuple[np.ndarray, list[str]]:
    actions: list[str] = []
    next_id = labels.max() + 1
    for c in sorted(set(labels.tolist())):
        members = np.where(labels == c)[0]
        if members.size < 4:
            continue
        sub = X[members]
        centroid = sub.mean(axis=0)
        sse = float(((sub - centroid) ** 2).sum() / members.size)
        if sse > sse_threshold:
            split = KMeans(n_clusters=2, n_init=10, random_state=42).fit(sub)
            sub_labels = split.labels_
            labels[members[sub_labels == 1]] = next_id
            actions.append(f"Split loose cluster {c} → {c}, {next_id} (avg SSE={sse:.3f})")
            next_id += 1
    return labels, actions


def merge_close(X, labels, merge_threshold: float) -> tuple[np.ndarray, list[str]]:
    actions: list[str] = []
    centroids = _recompute_centroids(X, labels)
    ids = sorted(set(labels.tolist()))
    merged = True
    while merged and len(ids) > 1:
        merged = False
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                d = float(np.linalg.norm(centroids[i] - centroids[j]))
                if d < merge_threshold:
                    src, dst = ids[j], ids[i]
                    labels[labels == src] = dst
                    actions.append(f"Merged clusters {src} → {dst} (distance={d:.3f})")
                    centroids = _recompute_centroids(X, labels)
                    ids = sorted(set(labels.tolist()))
                    merged = True
                    break
            if merged:
                break
    return labels, actions


def post_process(
    X: np.ndarray,
    labels: np.ndarray,
    *,
    min_size: int = 10,
    sse_threshold: float = 5.0,
    merge_threshold: float = 0.5,
) -> PostProcessResult:
    labels = labels.copy()
    actions: list[str] = []

    centroids = _recompute_centroids(X, labels)
    labels, log = remove_tiny(X, labels, centroids, min_size)
    actions.extend(log)
    labels = _relabel_dense(labels)

    labels, log = split_loose(X, labels, sse_threshold)
    actions.extend(log)
    labels = _relabel_dense(labels)

    labels, log = merge_close(X, labels, merge_threshold)
    actions.extend(log)
    labels = _relabel_dense(labels)

    centroids = _recompute_centroids(X, labels)
    return PostProcessResult(labels=labels, centroids=centroids, actions=actions)
