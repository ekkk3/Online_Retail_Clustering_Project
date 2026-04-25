"""End-to-end pipeline: load → clean → RFM → normalize → train → evaluate → save.

Chạy bằng: ``python -m src.pipeline``
"""
from __future__ import annotations  # <--- Dòng này BẮT BUỘC phải đứng trước mọi thứ

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"



import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.preprocessing.cleaning import load_and_clean
from src.preprocessing.rfm_transform import build_rfm
from src.preprocessing.normalization import normalize, RFM_COLS
from src.models.kmeans import fit_kmeans
from src.models.bisecting_kmeans import fit_bisecting_kmeans
from src.evaluation.metrics import elbow_analysis, compute_sse
from src.evaluation.post_processing import post_process

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)


def label_segment(row: pd.Series, ranks: dict) -> str:
    """Quy ước nhãn nghiệp vụ dựa trên trung bình R/F/M của từng cụm."""
    r, f, m = ranks["R"][row.name], ranks["F"][row.name], ranks["M"][row.name]
    if m == 0 and f <= 1:
        return "Bán buôn chiến lược"
    if r >= 2 and f == 0:
        return "Nguy cơ rời bỏ"
    if r == 0 and f <= 1:
        return "Khách lẻ trung thành"
    if f == 0 and m == 0:
        return "Khách giá trị thấp"
    return "Khách phổ thông"


def run(method: str = "bisecting", k_range: tuple[int, int] = (2, 8)) -> dict:
    print(">>> 1/6  Load + clean Online Retail.xlsx")
    df = load_and_clean()
    print(f"    {len(df):,} clean rows, {df['CustomerID'].nunique():,} customers")

    print(">>> 2/6  Build RFM matrix")
    rfm = build_rfm(df)
    rfm.to_csv(PROCESSED / "rfm.csv", index=False)

    print(">>> 3/6  Normalize features")
    rfm_scaled, params = normalize(rfm, method="log_zscore")
    X = rfm_scaled[RFM_COLS].to_numpy()

    print(">>> 4/6  Elbow analysis")
    report = elbow_analysis(X, k_min=k_range[0], k_max=k_range[1])
    optimal_k = report.optimal_k
    print(f"    SSE = {[round(s, 2) for s in report.sse]}")
    print(f"    Silhouette = {[round(s, 3) for s in report.silhouette]}")
    print(f"    => optimal K = {optimal_k}")

    print(f">>> 5/6  Train {method} K-means with K={optimal_k}")
    if method == "bisecting":
        result = fit_bisecting_kmeans(X, optimal_k)
    else:
        result = fit_kmeans(X, optimal_k)

    pp = post_process(X, result.labels, min_size=10, sse_threshold=4.0, merge_threshold=0.4)
    final_sse = compute_sse(X, pp.labels, pp.centroids)
    print(f"    SSE before/after post-processing: {result.sse:.2f} → {final_sse:.2f}")
    for action in pp.actions:
        print(f"    · {action}")

    rfm_out = rfm.copy()
    rfm_out["Cluster"] = pp.labels

    cluster_summary = rfm_out.groupby("Cluster")[RFM_COLS].mean().round(2)
    cluster_summary["Size"] = rfm_out.groupby("Cluster").size()
    ranks = {
        "R": cluster_summary["Recency"].rank(method="dense").astype(int) - 1,
        "F": cluster_summary["Frequency"].rank(method="dense", ascending=False).astype(int) - 1,
        "M": cluster_summary["Monetary"].rank(method="dense", ascending=False).astype(int) - 1,
    }
    cluster_summary["Segment"] = cluster_summary.apply(lambda r: label_segment(r, ranks), axis=1)
    print("\n", cluster_summary, "\n", sep="")

    rfm_out = rfm_out.merge(
        cluster_summary["Segment"].reset_index(), on="Cluster", how="left"
    )
    rfm_out.to_csv(PROCESSED / "rfm_clustered.csv", index=False)
    cluster_summary.to_csv(PROCESSED / "cluster_summary.csv")

    joblib.dump(
        {
            "method": method,
            "k": int(pp.centroids.shape[0]),
            "centroids": pp.centroids,
            "norm_params": params,
            "feature_columns": RFM_COLS,
        },
        PROCESSED / "model.joblib",
    )
    with (PROCESSED / "elbow_report.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "k_values": report.k_values,
                "sse": report.sse,
                "silhouette": [None if np.isnan(s) else s for s in report.silhouette],
                "optimal_k": optimal_k,
                "final_sse": final_sse,
                "post_actions": pp.actions,
            },
            f, ensure_ascii=False, indent=2,
        )

    print(">>> 6/6  Saved model + reports to data/processed/")
    return {"k": optimal_k, "sse": final_sse, "summary": cluster_summary}


if __name__ == "__main__":
    run()
