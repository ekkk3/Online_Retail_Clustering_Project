# Chuẩn hóa dữ liệu bằng Phương sai trị tuyệt đối trung bình (Mean Absolute Deviation)
"""Chuẩn hóa RFM trước khi đưa vào K-means.

Cung cấp 3 chế độ:
    - "zscore": (x - mean) / std
    - "mad"   : (x - mean) / mean_absolute_deviation  (mạnh với outlier wholesale)
    - "log_zscore": log1p rồi z-score (giảm skew của Monetary/Frequency).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RFM_COLS = ["Recency", "Frequency", "Monetary"]


def _mad(series: pd.Series) -> float:
    return float((series - series.mean()).abs().mean()) or 1.0


def normalize(rfm: pd.DataFrame, method: str = "log_zscore") -> tuple[pd.DataFrame, dict]:
    out = rfm.copy()
    params: dict = {"method": method, "stats": {}}

    if method == "log_zscore":
        for col in RFM_COLS:
            v = np.log1p(out[col].clip(lower=0))
            mean, std = float(v.mean()), float(v.std() or 1.0)
            out[col] = (v - mean) / std
            params["stats"][col] = {"mean": mean, "std": std, "log": True}
    elif method == "zscore":
        for col in RFM_COLS:
            mean, std = float(out[col].mean()), float(out[col].std() or 1.0)
            out[col] = (out[col] - mean) / std
            params["stats"][col] = {"mean": mean, "std": std}
    elif method == "mad":
        for col in RFM_COLS:
            mean, mad = float(out[col].mean()), _mad(out[col])
            out[col] = (out[col] - mean) / mad
            params["stats"][col] = {"mean": mean, "mad": mad}
    else:
        raise ValueError(f"Unknown normalization method: {method}")

    return out, params


def apply_params(rfm: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Tái sử dụng tham số chuẩn hóa cho dữ liệu mới (re-train pipeline)."""
    out = rfm.copy()
    method = params["method"]
    for col, p in params["stats"].items():
        v = np.log1p(out[col].clip(lower=0)) if p.get("log") else out[col]
        if method == "mad":
            out[col] = (v - p["mean"]) / (p["mad"] or 1.0)
        else:
            out[col] = (v - p["mean"]) / (p["std"] or 1.0)
    return out
