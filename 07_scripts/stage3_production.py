"""Resumable Stage 3 production panorama download and verification."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, ImageStat

from baidu_common import BaiduClient, CircuitOpenError, InterfaceFormatError
from stage2_pilot import (
    OUT,
    DownloadStore,
    atomic_csv,
    atomic_json,
    download_pano,
)

AVERAGE_PANO_MB = 1.070364


def configure_logger() -> logging.Logger:
    logger = logging.getLogger("stage3_production")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (
        logging.FileHandler(OUT / "logs" / "stage3_production.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def atomic_text(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def is_cached(cached: dict[str, Any] | None) -> bool:
    if not cached:
        return False
    path = Path(cached.get("path", ""))
    return path.is_file() or "404" in str(cached.get("error", ""))


def verify_manifest(manifest: pd.DataFrame, logger: logging.Logger) -> dict[str, Any]:
    invalid = []
    records = manifest[manifest["bytes"] > 0].to_dict("records")
    started = time.monotonic()
    for index, record in enumerate(records, 1):
        try:
            path = Path(record["path"])
            if path.stat().st_size != int(record["bytes"]):
                raise ValueError("File size differs from manifest")
            with Image.open(path) as image:
                image.load()
                size_ok = image.size == (4096, 2048)
                middle_std = float(ImageStat.Stat(
                    image.crop((0, 512, 4096, 1536)).convert("L")
                ).stddev[0])
            if not size_ok or middle_std <= 1.0:
                invalid.append({"pid": record["pid"], "size_ok": size_ok, "middle_std": middle_std})
        except Exception as exc:
            invalid.append({"pid": record["pid"], "error": str(exc)})
        if index % 5000 == 0 or index == len(records):
            elapsed = max(time.monotonic() - started, 1e-6)
            eta_hours = (len(records) - index) / (index / elapsed) / 3600
            logger.info(
                "Verification progress=%d/%d invalid=%d ETA_h=%.2f",
                index, len(records), len(invalid), eta_hours,
            )
    return {"checked_files": len(records), "invalid": invalid}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(OUT / "census" / "quality_gated_selected.csv"))
    parser.add_argument("--manifest", default="manifest_inner.csv")
    parser.add_argument("--report", default="stage3_inner_report.json")
    parser.add_argument("--verify-report", default="verify_report_inner.txt")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rate", type=float, default=8.0)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--jpeg-quality", type=int, default=92)
    parser.add_argument("--retry-passes", type=int, default=2)
    parser.add_argument("--min-free-gb", type=float, default=20.0)
    args = parser.parse_args()

    started = time.monotonic()
    logger = configure_logger()
    logger.info("Stage 3 production started: %s", vars(args))
    connection = sqlite3.connect(OUT / "state.sqlite", check_same_thread=False, timeout=60)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA busy_timeout=60000")
    store = DownloadStore(connection)
    client = BaiduClient(rate=args.rate, concurrency=args.concurrency, logger=logger)

    selected = pd.read_csv(args.source, dtype={"sel_pid": str, "yyyymm": str, "capture_date": str})
    if not selected["sel_pid"].is_unique:
        raise ValueError("Source selected pids are not unique")
    selected = selected.sort_values("sel_pid")
    if args.limit is not None and len(selected) > args.limit:
        selected = selected.sample(n=args.limit, random_state=args.seed).sort_values("sel_pid")
    records = selected.to_dict("records")

    results: dict[str, dict[str, Any]] = {}
    pending = []
    cached_count = 0
    for record in records:
        pid = record["sel_pid"]
        cached = store.cached("pano_downloads", pid)
        if is_cached(cached):
            cached = dict(cached)
            cached["capture_date"] = record.get("capture_date")
            results[pid] = cached
            store.save_result("pano_downloads", pid, cached)
            cached_count += 1
        else:
            pending.append(record)
    store.flush()
    estimated_remaining_gb = len(pending) * AVERAGE_PANO_MB / 1000.0
    initial_free_gb = shutil.disk_usage("D:\\").free / 1e9
    logger.info(
        "Selected=%d cached=%d pending=%d estimated_remaining_GB=%.2f disk_free_GB=%.2f",
        len(records), cached_count, len(pending), estimated_remaining_gb, initial_free_gb,
    )
    if initial_free_gb < estimated_remaining_gb + args.min_free_gb:
        raise RuntimeError(
            f"Insufficient disk space: free={initial_free_gb:.2f} GB, "
            f"required estimate plus reserve={estimated_remaining_gb + args.min_free_gb:.2f} GB"
        )

    tiles_done = sum(int(item.get("tiles_ok", 0)) + int(item.get("tiles_bad", 0)) for item in results.values())
    processed = 0
    last_periodic_log = time.monotonic()

    def run_pass(items: list[dict[str, Any]], label: str) -> list[dict[str, Any]]:
        nonlocal tiles_done, processed, last_periodic_log
        retry = []
        if not items:
            return retry
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = {
                executor.submit(download_pano, record, client, store, args.jpeg_quality): record
                for record in items
            }
            for future in as_completed(futures):
                record = futures[future]
                pid = record["sel_pid"]
                try:
                    result = future.result()
                except (CircuitOpenError, InterfaceFormatError):
                    for other in futures:
                        other.cancel()
                    raise
                result["capture_date"] = record.get("capture_date")
                store.save_result("pano_downloads", pid, result)
                previous = results.get(pid)
                if previous:
                    tiles_done -= int(previous.get("tiles_ok", 0)) + int(previous.get("tiles_bad", 0))
                results[pid] = result
                tiles_done += int(result.get("tiles_ok", 0)) + int(result.get("tiles_bad", 0))
                processed += 1
                if result.get("status") == "request_error" and "404" not in str(result.get("error", "")):
                    retry.append(record)
                now = time.monotonic()
                if processed % 500 == 0 or now - last_periodic_log >= 1800 or (label == "pass_0" and len(results) == len(records)):
                    elapsed = max(now - started, 1e-6)
                    remaining = len(records) - len(results)
                    eta_hours = remaining / (processed / elapsed) / 3600 if processed else None
                    free_gb = shutil.disk_usage("D:\\").free / 1e9
                    logger.info(
                        "%s progress=%d/%d processed=%d tiles=%d request_rate=%.2f/s "
                        "error_rate=%.2f%% ETA_h=%s disk_free_GB=%.1f",
                        label, len(results), len(records), processed, tiles_done,
                        client.stats.attempts / elapsed, client.stats.error_rate * 100,
                        f"{eta_hours:.2f}" if eta_hours is not None else "unknown", free_gb,
                    )
                    if free_gb < args.min_free_gb:
                        raise RuntimeError(f"Disk reserve reached: only {free_gb:.2f} GB free")
                    last_periodic_log = now
                store.flush()
        return retry

    current = pending
    pass_number = 0
    while current:
        retry = run_pass(current, f"pass_{pass_number}")
        if not retry:
            break
        if pass_number >= args.retry_passes:
            break
        pass_number += 1
        retry_pids = {record["sel_pid"] for record in retry}
        logger.warning("Retrying %d panoramas after 30 seconds; pass=%d", len(retry), pass_number)
        time.sleep(30)
        current = [record for record in retry if record["sel_pid"] in retry_pids]

    store.flush()
    missing = [record["sel_pid"] for record in records if record["sel_pid"] not in results]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} panorama results")
    manifest = pd.DataFrame([results[record["sel_pid"]] for record in records])
    manifest_path = OUT / args.manifest
    atomic_csv(manifest, manifest_path)
    network_seconds = max(time.monotonic() - started, 1e-6)
    logger.info("Download passes complete; verifying %d generated files", int((manifest["bytes"] > 0).sum()))
    verification = verify_manifest(manifest, logger)

    valid = manifest[manifest["bytes"] > 0]
    failed = manifest[manifest["status"] == "request_error"]
    partial = manifest[manifest["status"] == "partial"]
    report = {
        "stage": "3_production",
        "arguments": vars(args),
        "source_selected": args.source,
        "selected_panoramas": len(manifest),
        "cached_at_start": cached_count,
        "success": int((manifest["status"] == "ok").sum()),
        "partial": len(partial),
        "failed": len(failed),
        "success_rate": float((manifest["status"] == "ok").mean()),
        "bad_tiles": int(manifest["tiles_bad"].sum()),
        "decode_failures": int(manifest.get("decode_failures", pd.Series(dtype=float)).fillna(0).sum()),
        "wrong_size_tiles": int(manifest.get("wrong_size", pd.Series(dtype=float)).fillna(0).sum()),
        "low_std_tiles": int(manifest.get("low_std", pd.Series(dtype=float)).fillna(0).sum()),
        "average_MB": float(valid["bytes"].mean()) / 1e6 if len(valid) else 0.0,
        "total_GB": int(valid["bytes"].sum()) / 1e9,
        "request_stats": {
            "attempts": client.stats.attempts,
            "successes": client.stats.successes,
            "failures": client.stats.failures,
            "error_rate": client.stats.error_rate,
            "measured_attempts_per_second": client.stats.attempts / network_seconds if client.stats.attempts else 0.0,
        },
        "verification": verification,
        "failed_pids": failed["pid"].tolist(),
        "partial_pids": partial["pid"].tolist(),
        "manifest": str(manifest_path),
        "disk_free_GB": shutil.disk_usage("D:\\").free / 1e9,
        "processing_seconds": time.monotonic() - started,
        "processing_hours": (time.monotonic() - started) / 3600,
    }
    atomic_json(OUT / "census" / args.report, report)

    lines = [
        "STAGE 3 PRODUCTION VERIFICATION",
        f"selected={len(manifest)}",
        f"success={report['success']}",
        f"partial={report['partial']}",
        f"failed={report['failed']}",
        f"checked_files={verification['checked_files']}",
        f"invalid_files={len(verification['invalid'])}",
        "",
        "FAILED PIDS",
        *failed["pid"].tolist(),
        "",
        "INVALID FILES",
        *[json.dumps(item, ensure_ascii=False) for item in verification["invalid"]],
        "",
        "PARTIAL PIDS",
        *partial["pid"].tolist(),
        "",
    ]
    atomic_text(OUT / args.verify_report, "\n".join(lines))
    connection.close()
    logger.info(
        "Stage 3 production finished in %.1f seconds: success=%d partial=%d failed=%d invalid=%d",
        time.monotonic() - started, report["success"], report["partial"], report["failed"], len(verification["invalid"]),
    )
    print(json.dumps({key: value for key, value in report.items() if key not in {"failed_pids", "partial_pids", "verification"}}, ensure_ascii=False, indent=2))
    print(json.dumps({"verification": verification}, ensure_ascii=False, indent=2))
    if len(failed) > max(10, int(len(manifest) * 0.01)) or verification["invalid"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
