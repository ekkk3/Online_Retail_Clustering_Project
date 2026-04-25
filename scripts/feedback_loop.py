# Thu thập phản hồi để chuyên gia kinh doanh có thể gắn nhãn lại các cụm
"""Vòng lặp phản hồi (giống ChatGPT hỏi đúng/sai).

Ghi phản hồi vào ``data/processed/feedback.csv`` để chu kỳ re-train kế tiếp
có thể tích hợp vào quá trình huấn luyện như một dạng ràng buộc miền.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FEEDBACK_FILE = ROOT / "data" / "processed" / "feedback.csv"
FIELDS = ["timestamp", "customer_id", "suggested_cluster", "note"]


def record_feedback(customer_id: str, suggested_cluster: int, note: str = "") -> Path:
    FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    new_file = not FEEDBACK_FILE.exists()
    with FEEDBACK_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({
            "timestamp": datetime.utcnow().isoformat(timespec="seconds"),
            "customer_id": customer_id,
            "suggested_cluster": suggested_cluster,
            "note": note,
        })
    return FEEDBACK_FILE


def list_feedback() -> list[dict]:
    if not FEEDBACK_FILE.exists():
        return []
    with FEEDBACK_FILE.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    parser = argparse.ArgumentParser(description="Ghi nhận phản hồi của chuyên gia.")
    parser.add_argument("--customer-id", required=True)
    parser.add_argument("--cluster", required=True, type=int, help="Nhãn cụm đề xuất")
    parser.add_argument("--note", default="")
    parser.add_argument("--list", action="store_true", help="Liệt kê phản hồi đã thu thập")
    args = parser.parse_args()

    if args.list:
        for row in list_feedback():
            print(row)
        return

    path = record_feedback(args.customer_id, args.cluster, args.note)
    print(f"Saved feedback → {path}")


if __name__ == "__main__":
    main()
