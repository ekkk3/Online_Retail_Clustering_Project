# Chuyển đổi dữ liệu định danh và thời gian thành mô hình RFM (Recency, Frequency, Monetary)
"""Tổng hợp giao dịch theo CustomerID thành ma trận RFM.

- Recency  (R): số ngày kể từ giao dịch cuối tới `snapshot_date`.
- Frequency(F): số hóa đơn duy nhất.
- Monetary (M): tổng chi tiêu = sum(Quantity * UnitPrice).
"""
from __future__ import annotations

from datetime import timedelta
import pandas as pd


def build_rfm(df: pd.DataFrame, snapshot_date: pd.Timestamp | None = None) -> pd.DataFrame:
    if "LineTotal" not in df.columns:
        df = df.assign(LineTotal=df["Quantity"] * df["UnitPrice"])
    if snapshot_date is None:
        snapshot_date = df["InvoiceDate"].max() + timedelta(days=1)

    rfm = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda s: (snapshot_date - s.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("LineTotal", "sum"),
    ).reset_index()

    rfm = rfm[rfm["Monetary"] > 0]
    return rfm
