# Xử lý các giá trị thiếu và loại bỏ các hóa đơn bị hủy (bắt đầu bằng 'c')
"""Data cleaning cho tập Online Retail (UCI).

- Loại bỏ bản ghi thiếu CustomerID/Description.
- Loại bỏ giao dịch bị hủy (InvoiceNo bắt đầu bằng 'C').
- Loại bỏ Quantity / UnitPrice không hợp lệ (<= 0).
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

DEFAULT_RAW = Path(__file__).resolve().parents[2] / "data" / "raw" / "Online Retail.xlsx"


def load_raw(path: str | Path = DEFAULT_RAW) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path, dtype={"InvoiceNo": str, "StockCode": str})
    return pd.read_csv(path, dtype={"InvoiceNo": str, "StockCode": str})


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.dropna(subset=["CustomerID", "Description"])
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df = df[~df["InvoiceNo"].str.upper().str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate"])
    df["CustomerID"] = df["CustomerID"].astype(int)
    df["LineTotal"] = df["Quantity"] * df["UnitPrice"]
    return df.reset_index(drop=True)


def load_and_clean(path: str | Path = DEFAULT_RAW) -> pd.DataFrame:
    return clean(load_raw(path))
