"""Stage 1: baseline and adaptive high-quality leaf-on timeline census."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import random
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

from baidu_common import BaiduClient, CircuitOpenError, InterfaceFormatError
from coordinates import EARTH_RADIUS_M, haversine_m, sdata_xy_to_wgs84, wgs84_to_bd09mc

OUT = Path(r"D:\XZP\baidu_svi_leafon_2026-12")
INNER_RING_COUNT = 70424
DIRECTIONS = ("E", "NE", "N", "NW", "W", "SW", "S", "SE")
STRATEGY_VERSION = "hq_adaptive_v1"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_text(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_name(path.name + ".part")
    frame.to_csv(temporary, index=False, encoding="utf-8", lineterminator="\n")
    os.replace(temporary, path)


def configure_logger() -> logging.Logger:
    logger = logging.getLogger("stage1")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (
        logging.FileHandler(OUT / "logs" / "stage1.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def finite_or_none(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return float(value)


def offset_lon_lat(lon: float, lat: float, radius_m: float, direction: str) -> tuple[float, float]:
    angle = {"E": 0.0, "NE": 45.0, "N": 90.0, "NW": 135.0,
             "W": 180.0, "SW": 225.0, "S": 270.0, "SE": 315.0}[direction]
    radians = math.radians(angle)
    dx = radius_m * math.cos(radians)
    dy = radius_m * math.sin(radians)
    out_lat = lat + math.degrees(dy / EARTH_RADIUS_M)
    out_lon = lon + math.degrees(dx / (EARTH_RADIUS_M * math.cos(math.radians(lat))))
    return out_lon, out_lat


def safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class CensusRunner:
    def __init__(self, client: BaiduClient, connection: sqlite3.Connection, logger: logging.Logger) -> None:
        self.client = client
        self.connection = connection
        self.logger = logger
        self.db_lock = threading.Lock()
        self.counter_lock = threading.Lock()
        self.api_calls: Counter[str] = Counter()
        self.metadata_statuses: dict[str, str] = {}
        self.strategy_version = STRATEGY_VERSION
        self.batch_size = 1
        self.pending_writes = 0
        self.last_commit = time.monotonic()
        self._create_tables()

    def _commit_locked(self, force: bool = False) -> None:
        self.pending_writes += 1
        if self.batch_size > 1 and not force:
            if self.pending_writes < self.batch_size and time.monotonic() - self.last_commit < 1.0:
                return
        self.connection.commit()
        self.pending_writes = 0
        self.last_commit = time.monotonic()

    def flush(self) -> None:
        with self.db_lock:
            if self.pending_writes:
                self.connection.commit()
                self.pending_writes = 0
                self.last_commit = time.monotonic()

    def _create_tables(self) -> None:
        with self.db_lock:
            self.connection.executescript("""
                CREATE TABLE IF NOT EXISTS census_qsdata (
                    request_key TEXT PRIMARY KEY,
                    response_json TEXT NOT NULL,
                    fetched_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS census_sdata (
                    pid TEXT PRIMARY KEY,
                    response_json TEXT NOT NULL,
                    fetched_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS hq_points (
                    relpath TEXT PRIMARY KEY,
                    strategy_version TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
            """)
            self.connection.commit()

    def _increment(self, category: str) -> None:
        with self.counter_lock:
            self.api_calls[category] += 1

    def get_cached_result(self, relpath: str) -> dict[str, Any] | None:
        with self.db_lock:
            row = self.connection.execute(
                "SELECT strategy_version,result_json FROM hq_points WHERE relpath=?", (relpath,)
            ).fetchone()
        if row and row[0] == self.strategy_version:
            return json.loads(row[1])
        return None

    def save_result(self, result: dict[str, Any]) -> None:
        with self.db_lock:
            self.connection.execute(
                "INSERT OR REPLACE INTO hq_points VALUES (?,?,?,?)",
                (result["relpath"], self.strategy_version,
                 json.dumps(result, ensure_ascii=False), utc_now()),
            )
            self._commit_locked()

    def qsdata(self, key: str, lon: float, lat: float, category: str) -> str | None:
        with self.db_lock:
            row = self.connection.execute(
                "SELECT response_json FROM census_qsdata WHERE request_key=?", (key,)
            ).fetchone()
        if row is None:
            self._increment(category)
            mcx, mcy = wgs84_to_bd09mc(lon, lat)
            payload = self.client.qsdata(mcx, mcy)
            with self.db_lock:
                self.connection.execute(
                    "INSERT OR REPLACE INTO census_qsdata VALUES (?,?,?)",
                    (key, json.dumps(payload, ensure_ascii=False), utc_now()),
                )
                self._commit_locked()
        else:
            payload = json.loads(row[0])
        content = payload.get("content")
        if content is None or content == {}:
            return None
        if not isinstance(content, dict):
            raise InterfaceFormatError(f"Unexpected qsdata content for {key}: {content}")
        pid = content.get("id")
        if pid is None or pid == "":
            return None
        if not isinstance(pid, str):
            raise InterfaceFormatError(f"Unexpected qsdata content.id for {key}: {pid}")
        return pid

    def sdata(self, pid: str, category: str) -> dict[str, Any]:
        with self.db_lock:
            row = self.connection.execute(
                "SELECT response_json FROM census_sdata WHERE pid=?", (pid,)
            ).fetchone()
        if row is None:
            self._increment(category)
            payload = self.client.sdata(pid)
            with self.db_lock:
                self.connection.execute(
                    "INSERT OR REPLACE INTO census_sdata VALUES (?,?,?)",
                    (pid, json.dumps(payload, ensure_ascii=False), utc_now()),
                )
                self._commit_locked()
        else:
            payload = json.loads(row[0])

        def empty_metadata(status: str) -> dict[str, Any]:
            with self.counter_lock:
                self.metadata_statuses[pid] = status
            return {
                "pid": pid, "status": status, "date": None, "yyyymm": None,
                "lon": None, "lat": None, "heading": None, "movedir": None,
                "timeline": [],
            }

        result_info = payload.get("result")
        error_code = result_info.get("error") if isinstance(result_info, dict) else None
        if error_code not in (None, 0, "0"):
            status = "no_data" if str(error_code) == "400" else f"error_{error_code}"
            return empty_metadata(status)
        content = payload.get("content")
        if content is None or content == [] or content == [{}]:
            return empty_metadata("no_data")
        if not isinstance(content, list) or not isinstance(content[0], dict):
            return empty_metadata("invalid")
        first = content[0]
        try:
            raw_x, raw_y = float(first["X"]), float(first["Y"])
            lon, lat = sdata_xy_to_wgs84(raw_x, raw_y)
        except (KeyError, TypeError, ValueError, OverflowError):
            return empty_metadata("invalid")
        timeline = []
        raw_timeline = first.get("TimeLine", [])
        if isinstance(raw_timeline, list):
            for item in raw_timeline:
                if not isinstance(item, dict) or "ID" not in item or "TimeLine" not in item:
                    continue
                item_pid = str(item["ID"])
                yyyymm = str(item["TimeLine"])
                if len(yyyymm) == 6 and yyyymm.isdigit():
                    timeline.append({"pid": item_pid, "yyyymm": yyyymm})
        date = str(first.get("Date") or "")
        with self.counter_lock:
            self.metadata_statuses[pid] = "ok"
        return {
            "pid": pid,
            "status": "ok",
            "date": date or None,
            "yyyymm": date[:6] if len(date) >= 6 else None,
            "lon": lon,
            "lat": lat,
            "heading": safe_float(first.get("Heading")),
            "movedir": safe_float(first.get("MoveDir")),
            "timeline": timeline,
        }

    def evaluate(self, lon: float, lat: float, current_pids: list[str], base_pid: str | None) -> dict[str, Any]:
        current_pids = list(dict.fromkeys(current_pids))
        cur_pid = base_pid if base_pid in current_pids else (current_pids[0] if current_pids else None)
        cur_meta = self.sdata(cur_pid, "sdata_current") if cur_pid else None
        cur_valid = cur_meta is not None and cur_meta["status"] == "ok"
        cur_dist = haversine_m(lon, lat, cur_meta["lon"], cur_meta["lat"]) if cur_valid else None
        candidates: dict[str, str] = {}
        current_metadata = []
        for current_pid in current_pids:
            metadata = self.sdata(current_pid, "sdata_current")
            current_metadata.append(metadata)
            if metadata["status"] != "ok":
                continue
            for item in metadata["timeline"]:
                yyyymm = item["yyyymm"]
                if yyyymm[:4].isdigit() and yyyymm[4:].isdigit() and 4 <= int(yyyymm[4:]) <= 10:
                    candidates[item["pid"]] = yyyymm
        result: dict[str, Any] = {
            "current_pids": current_pids,
            "cur_pid": cur_pid,
            "cur_sdata_status": cur_meta["status"] if cur_meta else "no_pid",
            "cur_yyyymm": cur_meta["yyyymm"] if cur_valid else None,
            "cur_dist_m": finite_or_none(cur_dist),
            "sel_pid": None,
            "sel_yyyymm": None,
            "sel_dist_m": None,
            "gap_years": None,
            "n_leafon_candidates": len(candidates),
            "requested_latest_yyyymm": max(candidates.values()) if candidates else None,
            "metadata_fallback": False,
            "metadata_missing_pids": [],
            "selected_meta": None,
        }
        if not current_pids:
            result["status"] = "no_current_pano"
            return result
        if not candidates:
            result["status"] = "no_leafon" if any(item["status"] == "ok" for item in current_metadata) else "metadata_missing"
            return result
        requested_latest = max(candidates.values())
        choices = []
        selected_yyyymm = None
        missing_pids = []
        for yyyymm in sorted(set(candidates.values()), reverse=True):
            month_pids = sorted(pid for pid, candidate_month in candidates.items() if candidate_month == yyyymm)
            for pid in month_pids:
                metadata = self.sdata(pid, "sdata_selected")
                if metadata["status"] != "ok":
                    missing_pids.append(pid)
                    continue
                distance = haversine_m(lon, lat, metadata["lon"], metadata["lat"])
                choices.append((distance, pid, metadata))
            if choices:
                selected_yyyymm = yyyymm
                break
        result["metadata_missing_pids"] = missing_pids
        if not choices or selected_yyyymm is None:
            result["status"] = "metadata_missing"
            return result
        distance, selected_pid, selected_meta = min(choices, key=lambda choice: (choice[0], choice[1]))
        gap = None
        if cur_valid and cur_meta["yyyymm"] and cur_meta["yyyymm"][:4].isdigit():
            gap = int(cur_meta["yyyymm"][:4]) - int(selected_yyyymm[:4])
        metadata_fallback = selected_yyyymm < requested_latest
        if distance > 50.0:
            status = "spatial_review"
        elif distance > 30.0:
            status = "review_30_50"
        elif metadata_fallback:
            status = "metadata_fallback"
        else:
            status = "ok"
        result.update({
            "sel_pid": selected_pid,
            "sel_yyyymm": selected_yyyymm,
            "sel_dist_m": float(distance),
            "gap_years": gap,
            "status": status,
            "metadata_fallback": metadata_fallback,
            "selected_meta": selected_meta,
        })
        return result

    @staticmethod
    def needs_expansion(evaluation: dict[str, Any]) -> bool:
        if evaluation["status"] in {"no_current_pano", "no_leafon", "metadata_missing", "metadata_fallback", "review_30_50", "spatial_review"}:
            return True
        if evaluation["cur_dist_m"] is not None and evaluation["cur_dist_m"] > 30.0:
            return True
        return evaluation["gap_years"] is not None and evaluation["gap_years"] >= 5

    def process_point(self, point: dict[str, Any]) -> dict[str, Any]:
        relpath, lon, lat = point["relpath"], float(point["lon"]), float(point["lat"])
        base_pid = self.qsdata(f"{relpath}|base", lon, lat, "qsdata_base")
        current_pids = [base_pid] if base_pid else []
        candidate_rounds = {base_pid: 0} if base_pid else {}
        baseline = self.evaluate(lon, lat, current_pids, base_pid)
        final = copy.deepcopy(baseline)
        search_round = 0
        while self.needs_expansion(final) and search_round < 2:
            search_round += 1
            radius = 30.0 * search_round
            for direction in DIRECTIONS:
                offset_lon, offset_lat = offset_lon_lat(lon, lat, radius, direction)
                key = f"{relpath}|{int(radius)}m|{direction}"
                pid = self.qsdata(key, offset_lon, offset_lat, f"qsdata_expand_{int(radius)}m")
                if pid and pid not in candidate_rounds:
                    candidate_rounds[pid] = search_round
                if pid:
                    current_pids.append(pid)
            current_pids = list(dict.fromkeys(current_pids))
            final = self.evaluate(lon, lat, current_pids, base_pid)
        return {
            "relpath": relpath,
            "zone": point["zone"],
            "lon": lon,
            "lat": lat,
            "dist_to_inner_ring_m": point.get("dist_to_inner_ring_m"),
            "baseline": baseline,
            "final": final,
            "candidate_rounds": candidate_rounds,
            "search_round": search_round,
        }

    def build_timeline_rows(self, result: dict[str, Any]) -> list[dict[str, Any]]:
        rows = []
        for current_pid in result["final"]["current_pids"]:
            metadata = self.sdata(current_pid, "sdata_current")
            for item in metadata["timeline"]:
                rows.append({
                    "relpath": result["relpath"],
                    "pid": item["pid"],
                    "yyyymm": item["yyyymm"],
                    "cur_pid": current_pid,
                    "discovered_round": result["candidate_rounds"].get(current_pid, 0),
                })
        return rows


def metric_summary(points: list[dict[str, Any]], strategy: str) -> dict[str, Any]:
    evaluations = [point[strategy] for point in points]
    selected = [item for item in evaluations if item["sel_pid"]]
    distances = [item["sel_dist_m"] for item in selected if item["sel_dist_m"] is not None]
    current_distances = [item["cur_dist_m"] for item in evaluations if item["cur_dist_m"] is not None]
    gaps = [item["gap_years"] for item in selected if item["gap_years"] is not None]
    n = len(evaluations)
    return {
        "points": n,
        "current_success": sum(item.get("cur_sdata_status") == "ok" for item in evaluations),
        "current_failed": sum(item.get("cur_sdata_status") != "ok" for item in evaluations),
        "no_leafon": sum(item["status"] == "no_leafon" for item in evaluations),
        "no_current_pano": sum(item["status"] == "no_current_pano" for item in evaluations),
        "selected_points": len(selected),
        "selected_unique_pids": len({item["sel_pid"] for item in selected}),
        "current_distance_p50_m": finite_or_none(float(np.percentile(current_distances, 50))) if current_distances else None,
        "current_distance_p90_m": finite_or_none(float(np.percentile(current_distances, 90))) if current_distances else None,
        "current_over_30m_points": sum(distance > 30.0 for distance in current_distances),
        "current_over_30m_percent": round(100.0 * sum(distance > 30.0 for distance in current_distances) / len(current_distances), 3) if current_distances else None,
        "distance_p50_m": finite_or_none(float(np.percentile(distances, 50))) if distances else None,
        "distance_p90_m": finite_or_none(float(np.percentile(distances, 90))) if distances else None,
        "over_30m_points": sum(distance > 30.0 for distance in distances),
        "over_30m_percent_of_selected": round(100.0 * sum(distance > 30.0 for distance in distances) / len(distances), 3) if distances else None,
        "over_50m_points": sum(distance > 50.0 for distance in distances),
        "gap_p50_years": finite_or_none(float(np.percentile(gaps, 50))) if gaps else None,
        "gap_p90_years": finite_or_none(float(np.percentile(gaps, 90))) if gaps else None,
        "gap_max_years": max(gaps) if gaps else None,
        "status_counts": dict(Counter(item["status"] for item in evaluations)),
    }


def yyyymm_crosstab(points_frame: pd.DataFrame) -> dict[str, dict[str, int]]:
    selected = points_frame[points_frame["sel_yyyymm"].notna()].copy()
    if selected.empty:
        return {}
    selected["year"] = selected["sel_yyyymm"].astype(str).str[:4]
    selected["month"] = selected["sel_yyyymm"].astype(str).str[4:6]
    table = pd.crosstab(selected["year"], selected["month"])
    return {str(year): {str(month): int(value) for month, value in row.items() if value}
            for year, row in table.iterrows()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zones", default="inner_ring")
    parser.add_argument("--max-buffer-m", type=float, default=1000.0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--rate", type=float, default=5.0)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    started = time.monotonic()
    logger = configure_logger()
    logger.info("Stage 1 high-quality census started: %s", vars(args))
    points = pd.read_csv(OUT / "data" / "points.csv")
    zones = {zone.strip() for zone in args.zones.split(",") if zone.strip()}
    scope = points[points["zone"].isin(zones)].copy()
    if "buffer_3km" in zones:
        keep = ((scope["zone"] == "inner_ring")
                | ((scope["zone"] == "buffer_3km")
                   & (scope["dist_to_inner_ring_m"] <= args.max_buffer_m)))
        scope = scope[keep]
    if args.limit is not None and len(scope) > args.limit:
        scope = scope.sample(n=args.limit, random_state=args.seed)
    scope = scope.sort_values("relpath")
    point_dicts = scope.to_dict("records")
    logger.info("Scoped points: %d", len(point_dicts))

    connection = sqlite3.connect(OUT / "state.sqlite", check_same_thread=False)
    client = BaiduClient(rate=args.rate, concurrency=args.concurrency, logger=logger)
    runner = CensusRunner(client, connection, logger)
    results: dict[str, dict[str, Any]] = {}
    pending = []
    for point in point_dicts:
        cached = runner.get_cached_result(point["relpath"])
        if cached is not None:
            results[point["relpath"]] = cached
        else:
            pending.append(point)
    logger.info("Resume cache: %d completed, %d pending", len(results), len(pending))

    fatal_error: BaseException | None = None
    if pending:
        executor = ThreadPoolExecutor(max_workers=args.concurrency)
        futures = {executor.submit(runner.process_point, point): point for point in pending}
        try:
            for future in as_completed(futures):
                point = futures[future]
                result = future.result()
                runner.save_result(result)
                results[point["relpath"]] = result
                done = len(results)
                if done % 25 == 0 or done == len(point_dicts):
                    elapsed = max(time.monotonic() - started, 1e-6)
                    remaining = len(point_dicts) - done
                    eta = remaining / (done / elapsed) if done else None
                    logger.info(
                        "census progress=%d/%d request_rate=%.2f/s error_rate=%.2f%% ETA=%s",
                        done, len(point_dicts), client.stats.attempts / elapsed,
                        client.stats.error_rate * 100.0,
                        f"{eta / 60.0:.1f} min" if eta is not None else "unknown",
                    )
        except BaseException as exc:
            fatal_error = exc
            for future in futures:
                future.cancel()
            logger.error("Stage 1 stopped: %s", exc)
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
        if fatal_error:
            connection.close()
            raise fatal_error

    ordered = [results[point["relpath"]] for point in point_dicts]
    points_rows = []
    timeline_rows = []
    review_rows = []
    for result in ordered:
        baseline, final = result["baseline"], result["final"]
        baseline_dist = baseline["sel_dist_m"]
        final_dist = final["sel_dist_m"]
        points_rows.append({
            "relpath": result["relpath"],
            "zone": result["zone"],
            "lon": result["lon"],
            "lat": result["lat"],
            "cur_pid": final["cur_pid"],
            "cur_yyyymm": final["cur_yyyymm"],
            "cur_sdata_status": final["cur_sdata_status"],
            "sel_pid": final["sel_pid"],
            "sel_yyyymm": final["sel_yyyymm"],
            "gap_years": final["gap_years"],
            "status": final["status"],
            "baseline_cur_pid": baseline["cur_pid"],
            "baseline_cur_yyyymm": baseline["cur_yyyymm"],
            "baseline_cur_dist_m": baseline["cur_dist_m"],
            "baseline_sel_pid": baseline["sel_pid"],
            "baseline_sel_yyyymm": baseline["sel_yyyymm"],
            "baseline_sel_dist_m": baseline_dist,
            "baseline_gap_years": baseline["gap_years"],
            "baseline_status": baseline["status"],
            "cur_dist_m": final["cur_dist_m"],
            "sel_dist_m": final_dist,
            "n_current_candidates": len(final["current_pids"]),
            "n_leafon_candidates": final["n_leafon_candidates"],
            "requested_latest_yyyymm": final["requested_latest_yyyymm"],
            "metadata_fallback": final["metadata_fallback"],
            "metadata_missing_count": len(final["metadata_missing_pids"]),
            "search_round": result["search_round"],
            "qc_flag": final["status"],
            "selection_changed": baseline["sel_pid"] != final["sel_pid"],
            "selection_distance_change_m": (baseline_dist - final_dist)
                if baseline_dist is not None and final_dist is not None else None,
        })
        timeline_rows.extend(runner.build_timeline_rows(result))
        if max(distance for distance in (baseline_dist, final_dist, 0.0) if distance is not None) > 30.0:
            review_rows.append(points_rows[-1])

    points_frame = pd.DataFrame(points_rows)
    timeline_frame = pd.DataFrame(timeline_rows, columns=[
        "relpath", "pid", "yyyymm", "cur_pid", "discovered_round"
    ])
    selected_groups: dict[str, list[dict[str, Any]]] = {}
    for row in points_rows:
        if row["sel_pid"]:
            selected_groups.setdefault(row["sel_pid"], []).append(row)
    selected_rows = []
    for pid, linked in sorted(selected_groups.items()):
        metadata = next(result["final"]["selected_meta"] for result in ordered
                        if result["final"]["sel_pid"] == pid)
        distances = [float(row["sel_dist_m"]) for row in linked]
        selected_rows.append({
            "sel_pid": pid,
            "yyyymm": linked[0]["sel_yyyymm"],
            "lon_wgs84": metadata["lon"],
            "lat_wgs84": metadata["lat"],
            "heading": metadata["heading"],
            "movedir": metadata["movedir"],
            "n_points_linked": len(linked),
            "dist_to_nearest_point_m": min(distances),
            "dist_to_farthest_point_m": max(distances),
            "mean_linked_distance_m": float(np.mean(distances)),
            "n_points_over_30m": sum(distance > 30.0 for distance in distances),
            "sdata_status": "ok",
            "qc_flag": "spatial_review" if max(distances) > 50.0 else ("review" if max(distances) > 30.0 else "ok"),
        })
    selected_frame = pd.DataFrame(selected_rows)

    atomic_write_csv(points_frame, OUT / "census" / "points.csv")
    atomic_write_csv(timeline_frame, OUT / "census" / "timeline.csv")
    atomic_write_csv(selected_frame, OUT / "census" / "selected.csv")
    atomic_write_csv(pd.DataFrame(review_rows), OUT / "census" / "spatial_review.csv")
    baseline_metrics = metric_summary(ordered, "baseline")
    final_metrics = metric_summary(ordered, "final")
    both_with_selection = [(result["baseline"], result["final"]) for result in ordered
                           if result["baseline"]["sel_pid"] and result["final"]["sel_pid"]]
    comparison = {
        "recovered_leafon_points": sum(not result["baseline"]["sel_pid"] and bool(result["final"]["sel_pid"]) for result in ordered),
        "newer_selection_points": sum(
            result["baseline"]["sel_yyyymm"] is not None
            and result["final"]["sel_yyyymm"] is not None
            and result["final"]["sel_yyyymm"] > result["baseline"]["sel_yyyymm"]
            for result in ordered),
        "changed_selection_points": sum(result["baseline"]["sel_pid"] != result["final"]["sel_pid"] for result in ordered),
        "closer_selection_points": sum(final["sel_dist_m"] < baseline["sel_dist_m"] - 0.001
                                       for baseline, final in both_with_selection),
        "expanded_points": sum(result["search_round"] > 0 for result in ordered),
        "expanded_30m_points": sum(result["search_round"] == 1 for result in ordered),
        "expanded_60m_points": sum(result["search_round"] == 2 for result in ordered),
    }
    elapsed = max(time.monotonic() - started, 1e-6)
    logical_qsdata = connection.execute("SELECT COUNT(*) FROM census_qsdata").fetchone()[0]
    logical_sdata = connection.execute("SELECT COUNT(*) FROM census_sdata").fetchone()[0]
    logical_cache_requests = logical_qsdata + logical_sdata
    previous_stats = None
    previous_elapsed = None
    previous_report_path = OUT / "census" / "stage1_report.json"
    if previous_report_path.exists():
        try:
            previous_document = json.loads(previous_report_path.read_text(encoding="utf-8"))
            previous_stats = previous_document.get("request_stats")
            previous_elapsed = previous_document.get("processing_elapsed_seconds", previous_document.get("elapsed_seconds"))
        except (json.JSONDecodeError, OSError):
            previous_stats = None
            previous_elapsed = None
    for (cached_pid,) in connection.execute("SELECT pid FROM census_sdata").fetchall():
        runner.sdata(cached_pid, "cached_audit")
    scale = INNER_RING_COUNT / len(ordered) if ordered else 0.0
    estimated_unique = final_metrics["selected_unique_pids"] * scale
    estimated_download_requests = estimated_unique * 16
    estimates = {
        "basis": "Linear extrapolation from this pilot; actual full-run deduplication and adaptive expansion will change totals.",
        "estimated_full_inner_ring_unique_sel_pid": round(estimated_unique),
        "stage3_tile_requests_at_16_per_pid": round(estimated_download_requests),
        "stage3_output_GB_at_2_MB_per_pano": round(estimated_unique * 2.0 / 1000.0, 3),
        "stage3_days_at_5_requests_per_second": round(estimated_download_requests / (5.0 * 86400.0), 3),
        "stage1_requests_linear_estimate": round(logical_cache_requests * scale),
        "stage1_days_at_5_requests_per_second": round(logical_cache_requests * scale / (5.0 * 86400.0), 3),
        "combined_stage1_and_stage3_days_at_5_requests_per_second": round(
            (estimated_download_requests + logical_cache_requests * scale) / (5.0 * 86400.0), 3),
    }
    report = {
        "stage": "1_high_quality_pilot",
        "strategy_version": STRATEGY_VERSION,
        "arguments": vars(args),
        "points": len(ordered),
        "baseline": baseline_metrics,
        "high_quality": final_metrics,
        "comparison": comparison,
        "sel_yyyymm_year_month": yyyymm_crosstab(points_frame),
        "gap_years_counts": {str(key): int(value) for key, value in
                             points_frame["gap_years"].value_counts(dropna=True).sort_index().items()},
        "api_calls_this_run_by_category": dict(runner.api_calls),
        "logical_cached_requests": {
            "qsdata": logical_qsdata,
            "sdata": logical_sdata,
            "total": logical_cache_requests,
        },
        "metadata_status_counts": dict(Counter(runner.metadata_statuses.values())),
        "request_stats": ({
            "attempts": client.stats.attempts,
            "successes": client.stats.successes,
            "failures": client.stats.failures,
            "error_rate": client.stats.error_rate,
            "measured_attempts_per_second": client.stats.attempts / elapsed,
        } if client.stats.attempts or not previous_stats else previous_stats),
        "estimates": estimates,
        "outputs": {
            "points": str(OUT / "census" / "points.csv"),
            "timeline": str(OUT / "census" / "timeline.csv"),
            "selected": str(OUT / "census" / "selected.csv"),
            "spatial_review": str(OUT / "census" / "spatial_review.csv"),
        },
        "processing_elapsed_seconds": max(float(previous_elapsed or 0.0), elapsed) if client.stats.attempts == 0 else round(elapsed, 3),
        "report_generation_seconds": round(elapsed, 3),
    }
    atomic_write_json(OUT / "census" / "stage1_report.json", report)
    connection.close()
    logger.info("Stage 1 high-quality pilot finished in %.1f seconds", elapsed)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
