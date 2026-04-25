# Lên lịch tự động tái huấn luyện (re-train) mô hình theo chu kỳ hàng tuần/tháng
"""Bộ lập lịch re-train.

Sử dụng thư viện ``schedule`` (cron-like trong Python). Mặc định chạy lại
``src.pipeline.run`` mỗi Thứ Hai 02:00 (chu kỳ tuần) và ngày 1 hàng tháng
(chu kỳ tháng). Có thể chạy thủ công với ``--once``.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LOG_FILE = ROOT / "data" / "processed" / "retrain.log"
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE, encoding="utf-8"), logging.StreamHandler()],
)
log = logging.getLogger("retrain")


def retrain_once() -> None:
    from src.pipeline import run
    log.info("=== Re-train started ===")
    try:
        result = run()
        log.info("Re-train finished. K=%s · SSE=%.2f", result["k"], result["sse"])
    except Exception as exc:
        log.exception("Re-train FAILED: %s", exc)


def schedule_loop() -> None:
    import schedule  # type: ignore[import-not-found]

    schedule.every().monday.at("02:00").do(retrain_once)        # tuần
    schedule.every(30).days.at("02:30").do(retrain_once)        # tháng (xấp xỉ)

    log.info("Scheduler started · weekly: Monday 02:00 · monthly: every 30 days 02:30")
    log.info("Now = %s", datetime.now().isoformat(timespec="seconds"))
    while True:
        schedule.run_pending()
        time.sleep(30)


def main() -> None:
    parser = argparse.ArgumentParser(description="Lập lịch re-train mô hình phân cụm.")
    parser.add_argument("--once", action="store_true", help="Chạy ngay 1 lần rồi thoát")
    args = parser.parse_args()

    if args.once:
        retrain_once()
    else:
        schedule_loop()


if __name__ == "__main__":
    main()
