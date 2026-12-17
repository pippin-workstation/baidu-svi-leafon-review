"""Stage 2: download a stratified 500-panorama pilot and build contact sheets."""

from __future__ import annotations

import argparse
import io
import json
import logging
import math
import os
import shutil
import sqlite3
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageStat

from baidu_common import BaiduClient, CircuitOpenError, InterfaceFormatError

OUT = Path(r"D:\XZP\baidu_svi_leafon_2026-12")
SOURCE = OUT / "census" / "fast_benchmark" / "quality_gated_selected.csv"
FULL_INNER_RING_POINTS = 70424


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_name(path.name + ".part")
    frame.to_csv(temporary, index=False, encoding="utf-8", lineterminator="\n")
    os.replace(temporary, path)


def save_jpeg(image: Image.Image, path: Path, quality: int) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    image.save(temporary, format="JPEG", quality=quality, optimize=False)
    os.replace(temporary, path)
    return path.stat().st_size


def configure_logger() -> logging.Logger:
    logger = logging.getLogger("stage2")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (
        logging.FileHandler(OUT / "logs" / "stage2.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


class DownloadStore:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection
        self.lock = threading.Lock()
        self.pending = 0
        self.last_commit = time.monotonic()
        with self.lock:
            self.connection.executescript("""
                CREATE TABLE IF NOT EXISTS pano_downloads (
                    pid TEXT PRIMARY KEY, result_json TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS full_downloads (
                    pid TEXT PRIMARY KEY, result_json TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tile_audit (
                    pid TEXT NOT NULL, pos TEXT NOT NULL, bytes INTEGER,
                    decode_ok INTEGER, size_ok INTEGER, std_ok INTEGER,
                    pixel_stddev REAL, PRIMARY KEY (pid,pos)
                );
            """)
            self.connection.commit()

    def _commit_locked(self, force: bool = False) -> None:
        self.pending += 1
        if not force and self.pending < 100 and time.monotonic() - self.last_commit < 1.0:
            return
        self.connection.commit()
        self.pending = 0
        self.last_commit = time.monotonic()

    def flush(self) -> None:
        with self.lock:
            self._commit_locked(force=True)

    def cached(self, table: str, pid: str) -> dict[str, Any] | None:
        if table not in {"pano_downloads", "full_downloads"}:
            raise ValueError(table)
        with self.lock:
            row = self.connection.execute(
                f"SELECT result_json FROM {table} WHERE pid=?", (pid,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def save_result(self, table: str, pid: str, result: dict[str, Any]) -> None:
        if table not in {"pano_downloads", "full_downloads"}:
            raise ValueError(table)
        with self.lock:
            self.connection.execute(
                f"INSERT OR REPLACE INTO {table} VALUES (?,?,?)",
                (pid, json.dumps(result, ensure_ascii=False), utc_now()),
            )
            self._commit_locked()

    def save_tile(self, audit: dict[str, Any]) -> None:
        with self.lock:
            self.connection.execute(
                "INSERT OR REPLACE INTO tile_audit VALUES (?,?,?,?,?,?,?)",
                (audit["pid"], audit["pos"], audit["bytes"], int(audit["decode_ok"]),
                 int(audit["size_ok"]), int(audit["std_ok"]), audit["pixel_stddev"]),
            )
            self._commit_locked()


def decode_tile(pid: str, row: int, col: int, payload: bytes) -> tuple[Image.Image, dict[str, Any]]:
    decode_ok = True
    try:
        with Image.open(io.BytesIO(payload)) as source:
            source.load()
            size_ok = source.size == (512, 512)
            pixel_std = float(ImageStat.Stat(source.convert("L")).stddev[0])
            image = source.convert("RGB")
    except Exception:
        decode_ok = False
        size_ok = False
        pixel_std = 0.0
        image = Image.new("RGB", (512, 512), "black")
    std_ok = pixel_std > 10.0
    if not (decode_ok and size_ok and std_ok):
        image = Image.new("RGB", (512, 512), "black")
    audit = {
        "pid": pid, "pos": f"{row}_{col}", "bytes": len(payload),
        "decode_ok": decode_ok, "size_ok": size_ok, "std_ok": std_ok,
        "pixel_stddev": pixel_std,
    }
    return image, audit


def download_pano(
    record: dict[str, Any], client: BaiduClient, store: DownloadStore, jpeg_quality: int
) -> dict[str, Any]:
    pid, yyyymm = record["sel_pid"], str(record["yyyymm"])
    year = yyyymm[:4]
    destination = OUT / "panos" / year / f"{pid}.jpg"
    cached = store.cached("pano_downloads", pid)
    if cached and (Path(cached["path"]).exists() or "404" in str(cached.get("error", ""))):
        return cached
    canvas = Image.new("RGB", (4096, 2048), "black")
    audits = []
    try:
        for row in (1, 2):
            for col in range(8):
                payload = client.tile(pid, row, col)
                image, audit = decode_tile(pid, row, col, payload)
                store.save_tile(audit)
                audits.append(audit)
                canvas.paste(image, (col * 512, row * 512))
    except (InterfaceFormatError, CircuitOpenError):
        raise
    except Exception as exc:
        return {
            "pid": pid, "yyyymm": yyyymm, "path": str(destination),
            "tiles_ok": 0, "tiles_bad": 16, "bytes": 0,
            "downloaded_at": utc_now(), "status": "request_error", "error": str(exc),
        }
    bad = [audit for audit in audits if not (audit["decode_ok"] and audit["size_ok"] and audit["std_ok"])]
    byte_count = save_jpeg(canvas, destination, jpeg_quality)
    return {
        "pid": pid, "yyyymm": yyyymm, "path": str(destination),
        "tiles_ok": 16 - len(bad), "tiles_bad": len(bad), "bytes": byte_count,
        "downloaded_at": utc_now(), "status": "ok" if not bad else "partial",
        "decode_failures": sum(not audit["decode_ok"] for audit in audits),
        "wrong_size": sum(audit["decode_ok"] and not audit["size_ok"] for audit in audits),
        "low_std": sum(audit["decode_ok"] and audit["size_ok"] and not audit["std_ok"] for audit in audits),
    }


def download_full_sample(
    record: dict[str, Any], client: BaiduClient, store: DownloadStore, jpeg_quality: int
) -> dict[str, Any]:
    pid, yyyymm = record["sel_pid"], str(record["yyyymm"])
    year = yyyymm[:4]
    destination = OUT / "pilot_full" / year / f"{pid}.jpg"
    cached = store.cached("full_downloads", pid)
    if cached and Path(cached["path"]).exists():
        return cached
    main_result = store.cached("pano_downloads", pid)
    if not main_result or not Path(main_result["path"]).exists():
        raise RuntimeError(f"Missing middle-band panorama for full sample {pid}")
    audits = []
    with Image.open(main_result["path"]) as source:
        canvas = source.convert("RGB")
    for row in (0, 3):
        for col in range(8):
            payload = client.tile(pid, row, col)
            image, audit = decode_tile(pid, row, col, payload)
            store.save_tile(audit)
            audits.append(audit)
            canvas.paste(image, (col * 512, row * 512))
    bad = [audit for audit in audits if not (audit["decode_ok"] and audit["size_ok"] and audit["std_ok"])]
    byte_count = save_jpeg(canvas, destination, jpeg_quality)
    return {
        "pid": pid, "yyyymm": yyyymm, "path": str(destination),
        "extra_tiles_ok": 16 - len(bad), "extra_tiles_bad": len(bad),
        "bytes": byte_count, "downloaded_at": utc_now(),
        "status": "ok" if not bad else "partial",
        "decode_failures": sum(not audit["decode_ok"] for audit in audits),
        "wrong_size": sum(audit["decode_ok"] and not audit["size_ok"] for audit in audits),
        "low_std": sum(audit["decode_ok"] and audit["size_ok"] and not audit["std_ok"] for audit in audits),
    }


def stratified_sample(selected: pd.DataFrame, count: int, seed: int) -> pd.DataFrame:
    selected = selected.copy()
    selected["year"] = selected["yyyymm"].astype(str).str[:4]
    counts = selected["year"].value_counts().to_dict()
    total = len(selected)
    raw = {year: count * value / total for year, value in counts.items()}
    allocation = {year: min(counts[year], max(1, int(math.floor(value)))) for year, value in raw.items()}
    while sum(allocation.values()) < count:
        candidates = [year for year in counts if allocation[year] < counts[year]]
        year = max(candidates, key=lambda item: raw[item] - allocation[item])
        allocation[year] += 1
    while sum(allocation.values()) > count:
        candidates = [year for year in counts if allocation[year] > 1]
        year = max(candidates, key=lambda item: allocation[item] - raw[item])
        allocation[year] -= 1
    pieces = []
    for year, group in selected.groupby("year"):
        pieces.append(group.sample(n=allocation[year], random_state=seed + int(year)))
    return pd.concat(pieces).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def make_contact_sheets(manifest: pd.DataFrame, logger: logging.Logger) -> dict[str, str]:
    paths = {}
    for year, group in manifest[manifest["bytes"] > 0].groupby(manifest["yyyymm"].astype(str).str[:4]):
        records = list(group.to_dict("records"))
        columns, thumb_w, thumb_h, label_h = 5, 256, 128, 20
        rows = math.ceil(len(records) / columns)
        sheet = Image.new("RGB", (columns * thumb_w, rows * (thumb_h + label_h)), "#202020")
        draw = ImageDraw.Draw(sheet)
        for index, record in enumerate(records):
            x = (index % columns) * thumb_w
            y = (index // columns) * (thumb_h + label_h)
            with Image.open(record["path"]) as source:
                thumb = source.convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
            sheet.paste(thumb, (x, y))
            draw.text((x + 3, y + thumb_h + 3), f"{record['yyyymm']} {record['pid'][-12:]}", fill="white")
        destination = OUT / "pilot_sheets" / f"{year}.jpg"
        save_jpeg(sheet, destination, quality=88)
        paths[str(year)] = str(destination)
        logger.info("Contact sheet year=%s panos=%d path=%s", year, len(records), destination)
    return paths


def verify_files(manifest: pd.DataFrame) -> dict[str, Any]:
    invalid = []
    for record in manifest[manifest["bytes"] > 0].to_dict("records"):
        try:
            with Image.open(record["path"]) as image:
                image.load()
                size_ok = image.size == (4096, 2048)
                middle_std = float(ImageStat.Stat(image.crop((0, 512, 4096, 1536)).convert("L")).stddev[0])
            if not size_ok or middle_std <= 1.0:
                invalid.append({"pid": record["pid"], "size_ok": size_ok, "middle_std": middle_std})
        except Exception as exc:
            invalid.append({"pid": record["pid"], "error": str(exc)})
    return {"checked_files": int((manifest["bytes"] > 0).sum()), "invalid": invalid}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rate", type=float, default=8.0)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--jpeg-quality", type=int, default=92)
    args = parser.parse_args()
    started = time.monotonic()
    logger = configure_logger()
    logger.info("Stage 2 pilot started: %s", vars(args))
    connection = sqlite3.connect(OUT / "state.sqlite", check_same_thread=False)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    store = DownloadStore(connection)
    client = BaiduClient(rate=args.rate, concurrency=args.concurrency, logger=logger)
    selected = pd.read_csv(SOURCE, dtype={"sel_pid": str, "yyyymm": str})
    pilot = stratified_sample(selected, min(args.count, len(selected)), args.seed)
    records = pilot.to_dict("records")
    logger.info("Pilot selected %d unique panoramas", len(records))

    results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = {executor.submit(download_pano, record, client, store, args.jpeg_quality): record
                   for record in records}
        next_tile_log = 1000
        for future in as_completed(futures):
            record = futures[future]
            result = future.result()
            store.save_result("pano_downloads", record["sel_pid"], result)
            results[record["sel_pid"]] = result
            tiles_done = sum(item["tiles_ok"] + item["tiles_bad"] for item in results.values())
            if len(results) % 25 == 0 or tiles_done >= next_tile_log or len(results) == len(records):
                elapsed = max(time.monotonic() - started, 1e-6)
                eta = (len(records) - len(results)) / (len(results) / elapsed)
                logger.info(
                    "pilot progress=%d/%d tiles=%d request_rate=%.2f/s error_rate=%.2f%% ETA=%.1f min",
                    len(results), len(records), tiles_done, client.stats.attempts / elapsed,
                    client.stats.error_rate * 100.0, eta / 60.0,
                )
                while tiles_done >= next_tile_log:
                    next_tile_log += 1000
            store.flush()
    store.flush()
    manifest = pd.DataFrame([results[record["sel_pid"]] for record in records])
    atomic_csv(manifest, OUT / "manifest.csv")

    full_records = []
    available_pids = set(manifest.loc[manifest["bytes"] > 0, "pid"])
    for _, group in pilot.groupby(pilot["yyyymm"].astype(str).str[:4]):
        group = group[group["sel_pid"].isin(available_pids)]
        full_records.extend(group.head(min(5, len(group))).to_dict("records"))
    logger.info("Downloading %d full-panorama audit samples", len(full_records))
    full_results = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = {executor.submit(download_full_sample, record, client, store, args.jpeg_quality): record
                   for record in full_records}
        for future in as_completed(futures):
            result = future.result()
            store.save_result("full_downloads", result["pid"], result)
            full_results.append(result)
    store.flush()
    full_manifest = pd.DataFrame(full_results)
    atomic_csv(full_manifest, OUT / "pilot_full" / "manifest.csv")
    network_seconds = max(time.monotonic() - started, 1e-6)

    sheets = make_contact_sheets(manifest, logger)
    verification = verify_files(manifest)
    full_verification = verify_files(full_manifest)
    valid_manifest = manifest[manifest["bytes"] > 0]
    average_bytes = float(valid_manifest["bytes"].mean())
    total_bytes = int(valid_manifest["bytes"].sum())
    estimated_unique = round(FULL_INNER_RING_POINTS * len(selected) / 1000)
    estimated_tile_requests = estimated_unique * 16
    measured_rate = client.stats.attempts / network_seconds
    report = {
        "stage": "2_pilot",
        "arguments": vars(args),
        "source_selected": str(SOURCE),
        "pilot_panoramas": len(manifest),
        "success": int((manifest["status"] == "ok").sum()),
        "partial": int((manifest["status"] == "partial").sum()),
        "failed": int((manifest["status"] == "request_error").sum()),
        "success_rate": float((manifest["status"] == "ok").mean()),
        "bad_tiles": int(manifest["tiles_bad"].sum()),
        "decode_failures": int(manifest["decode_failures"].sum()),
        "wrong_size_tiles": int(manifest["wrong_size"].sum()),
        "low_std_tiles": int(manifest["low_std"].sum()),
        "average_bytes": average_bytes,
        "average_MB": average_bytes / 1e6,
        "median_MB": float(valid_manifest["bytes"].median()) / 1e6,
        "total_GB": total_bytes / 1e9,
        "full_audit_samples": len(full_manifest),
        "full_audit_bad_tiles": int(full_manifest["extra_tiles_bad"].sum()),
        "request_stats": {
            "attempts": client.stats.attempts,
            "successes": client.stats.successes,
            "failures": client.stats.failures,
            "error_rate": client.stats.error_rate,
            "network_seconds": network_seconds,
            "measured_attempts_per_second": measured_rate,
        },
        "verification": verification,
        "full_verification": full_verification,
        "contact_sheets": sheets,
        "full_estimate": {
            "estimated_unique_pid": estimated_unique,
            "tile_requests": estimated_tile_requests,
            "output_GB_using_measured_average": estimated_unique * average_bytes / 1e9,
            "days_at_measured_rate": estimated_tile_requests / measured_rate / 86400.0,
            "hours_at_measured_rate": estimated_tile_requests / measured_rate / 3600.0,
        },
        "disk_free_GB": shutil.disk_usage("D:\\").free / 1e9,
        "processing_seconds": time.monotonic() - started,
    }
    atomic_json(OUT / "census" / "stage2_report.json", report)
    connection.close()
    logger.info("Stage 2 pilot finished in %.1f seconds", time.monotonic() - started)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
