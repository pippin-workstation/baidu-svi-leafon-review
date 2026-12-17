"""Fast two-phase targeted Stage 1 census with single-flight request caching."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import sqlite3
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from baidu_common import BaiduClient
from stage1_census import (
    DIRECTIONS,
    INNER_RING_COUNT,
    OUT,
    CensusRunner,
    atomic_write_csv,
    atomic_write_json,
    metric_summary,
    offset_lon_lat,
    yyyymm_crosstab,
)

VERSION = "hq_targeted_fast_v2"
RESCUE_STATUSES = {"no_current_pano", "no_leafon", "metadata_missing", "metadata_fallback", "spatial_review"}


def configure_logger() -> logging.Logger:
    logger = logging.getLogger("stage1_fast")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (
        logging.FileHandler(OUT / "logs" / "stage1_fast.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


class FastCensusRunner(CensusRunner):
    def __init__(self, client: BaiduClient, connection: sqlite3.Connection, logger: logging.Logger) -> None:
        super().__init__(client, connection, logger)
        self.strategy_version = VERSION
        self.batch_size = 100
        self.flight_lock = threading.Lock()
        self.flight_locks: dict[str, threading.Lock] = {}

    def _key_lock(self, key: str) -> threading.Lock:
        with self.flight_lock:
            return self.flight_locks.setdefault(key, threading.Lock())

    def qsdata(self, key: str, lon: float, lat: float, category: str) -> str | None:
        # A second caller waits on this lock and then reads the first caller's cache row.
        with self._key_lock(f"qs:{key}"):
            return super().qsdata(key, lon, lat, category)

    def sdata(self, pid: str, category: str) -> dict[str, Any]:
        # Single-flight prevents concurrent duplicate requests for the same panorama.
        with self._key_lock(f"sd:{pid}"):
            return super().sdata(pid, category)


def needs_rescue(evaluation: dict[str, Any]) -> bool:
    return evaluation["status"] in RESCUE_STATUSES


def process_expansion(runner: FastCensusRunner, point: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    relpath, lon, lat = point["relpath"], float(point["lon"]), float(point["lat"])
    base_pid = baseline["cur_pid"]
    current_pids = list(baseline["current_pids"])
    candidate_rounds = {pid: 0 for pid in current_pids}
    final = copy.deepcopy(baseline)
    search_round = 0
    while needs_rescue(final) and search_round < 2:
        search_round += 1
        radius = 30.0 * search_round
        for direction in DIRECTIONS:
            offset_lon, offset_lat = offset_lon_lat(lon, lat, radius, direction)
            pid = runner.qsdata(
                f"{relpath}|{int(radius)}m|{direction}", offset_lon, offset_lat,
                f"qsdata_expand_{int(radius)}m",
            )
            if pid and pid not in candidate_rounds:
                candidate_rounds[pid] = search_round
            if pid:
                current_pids.append(pid)
        current_pids = list(dict.fromkeys(current_pids))
        final = runner.evaluate(lon, lat, current_pids, base_pid)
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


def flatten_result(result: dict[str, Any]) -> dict[str, Any]:
    baseline, final = result["baseline"], result["final"]
    targeted = needs_rescue(baseline)
    return {
        "relpath": result["relpath"], "zone": result["zone"],
        "lon": result["lon"], "lat": result["lat"],
        "cur_pid": final["cur_pid"], "cur_yyyymm": final["cur_yyyymm"],
        "cur_sdata_status": final["cur_sdata_status"],
        "sel_pid": final["sel_pid"], "sel_yyyymm": final["sel_yyyymm"],
        "gap_years": final["gap_years"], "status": final["status"],
        "baseline_cur_pid": baseline["cur_pid"],
        "baseline_cur_yyyymm": baseline["cur_yyyymm"],
        "baseline_cur_dist_m": baseline["cur_dist_m"],
        "baseline_sel_pid": baseline["sel_pid"],
        "baseline_sel_yyyymm": baseline["sel_yyyymm"],
        "baseline_sel_dist_m": baseline["sel_dist_m"],
        "baseline_gap_years": baseline["gap_years"],
        "baseline_status": baseline["status"],
        "cur_dist_m": final["cur_dist_m"], "sel_dist_m": final["sel_dist_m"],
        "n_current_candidates": len(final["current_pids"]),
        "n_leafon_candidates": final["n_leafon_candidates"],
        "requested_latest_yyyymm": final["requested_latest_yyyymm"],
        "metadata_fallback": final["metadata_fallback"],
        "metadata_missing_count": len(final["metadata_missing_pids"]),
        "targeted_expansion": targeted,
        "search_round": result["search_round"],
        "selection_changed": baseline["sel_pid"] != final["sel_pid"],
    }


def select_rows(results: list[dict[str, Any]], linked_rows: list[dict[str, Any]], strategy: str) -> pd.DataFrame:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in linked_rows:
        if pd.notna(row["sel_pid"]) and row["sel_pid"]:
            groups.setdefault(row["sel_pid"], []).append(row)
    output = []
    result_by_path = {result["relpath"]: result for result in results}
    for pid, linked in sorted(groups.items()):
        source = linked[0]
        metadata = result_by_path[source["relpath"]][strategy]["selected_meta"]
        distances = [float(row["sel_dist_m"]) for row in linked]
        output.append({
            "sel_pid": pid, "yyyymm": source["sel_yyyymm"],
            "lon_wgs84": metadata["lon"], "lat_wgs84": metadata["lat"],
            "heading": metadata["heading"], "movedir": metadata["movedir"],
            "n_points_linked": len(linked),
            "dist_to_nearest_point_m": min(distances),
            "dist_to_farthest_point_m": max(distances),
            "mean_linked_distance_m": float(np.mean(distances)),
            "sdata_status": "ok",
        })
    return pd.DataFrame(output)


def apply_quality_gate(results: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for result in results:
        baseline, final = result["baseline"], result["final"]
        rescue = needs_rescue(baseline)
        final_ok = final["sel_pid"] is not None and final["sel_dist_m"] <= 50.0
        baseline_ok = baseline["sel_pid"] is not None and baseline["sel_dist_m"] <= 50.0
        if rescue and final_ok:
            chosen, source, strategy = final, "adaptive_rescue", "final"
        elif baseline_ok:
            chosen, source, strategy = baseline, "baseline", "baseline"
        elif final["sel_pid"] is not None:
            chosen, source, strategy = final, "spatial_review", "final"
        elif baseline["sel_pid"] is not None:
            chosen, source, strategy = baseline, "spatial_review", "baseline"
        else:
            chosen, source, strategy = final, "no_leafon", "final"
        distance = chosen["sel_dist_m"]
        accepted = distance is not None and distance <= 50.0
        rows.append({
            "relpath": result["relpath"], "zone": result["zone"],
            "lon": result["lon"], "lat": result["lat"],
            "sel_pid": chosen["sel_pid"], "sel_yyyymm": chosen["sel_yyyymm"],
            "sel_dist_m": distance, "gap_years": chosen["gap_years"],
            "selection_source": source, "selection_strategy": strategy,
            "accepted": accepted,
            "qc_flag": ("no_leafon" if chosen["sel_pid"] is None else
                        "spatial_review" if not accepted else
                        "review_30_50" if distance > 30.0 else "ok"),
            "search_round": result["search_round"],
        })
    return pd.DataFrame(rows), pd.DataFrame()


def make_gated_selected(results: list[dict[str, Any]], gated: pd.DataFrame) -> pd.DataFrame:
    by_path = {result["relpath"]: result for result in results}
    rows = []
    accepted = gated[gated["accepted"]]
    for pid, group in accepted.groupby("sel_pid"):
        first = group.iloc[0]
        metadata = by_path[first["relpath"]][first["selection_strategy"]]["selected_meta"]
        distances = group["sel_dist_m"].astype(float)
        rows.append({
            "sel_pid": pid, "yyyymm": first["sel_yyyymm"],
            "lon_wgs84": metadata["lon"], "lat_wgs84": metadata["lat"],
            "heading": metadata["heading"], "movedir": metadata["movedir"],
            "n_points_linked": len(group),
            "dist_to_nearest_point_m": float(distances.min()),
            "dist_to_farthest_point_m": float(distances.max()),
            "sdata_status": "ok",
        })
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--rate", type=float, default=8.0)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--zones", default="inner_ring")
    parser.add_argument("--initial-cache-total", type=int)
    parser.add_argument("--measured-rate-override", type=float)
    args = parser.parse_args()
    output_dir = OUT / "census" / "fast_benchmark"
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    logger = configure_logger()
    logger.info("Fast Stage 1 benchmark started: %s", vars(args))
    connection = sqlite3.connect(OUT / "state.sqlite", check_same_thread=False)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    client = BaiduClient(rate=args.rate, concurrency=args.concurrency, logger=logger)
    runner = FastCensusRunner(client, connection, logger)
    initial_qs = connection.execute("SELECT COUNT(*) FROM census_qsdata").fetchone()[0]
    initial_sd = connection.execute("SELECT COUNT(*) FROM census_sdata").fetchone()[0]
    resume_initial_total = initial_qs + initial_sd
    benchmark_initial_total = args.initial_cache_total if args.initial_cache_total is not None else resume_initial_total

    points = pd.read_csv(OUT / "data" / "points.csv")
    old_paths = {row[0] for row in connection.execute(
        "SELECT relpath FROM hq_points WHERE strategy_version<>?", (VERSION,)
    ).fetchall()}
    scope = points[(points["zone"] == "inner_ring") & (~points["relpath"].isin(old_paths))].copy()
    if len(scope) > args.limit:
        scope = scope.sample(n=args.limit, random_state=args.seed)
    scope = scope.sort_values("relpath")
    point_dicts = scope.to_dict("records")
    results: dict[str, dict[str, Any]] = {}
    pending = []
    for point in point_dicts:
        cached = runner.get_cached_result(point["relpath"])
        if cached:
            results[point["relpath"]] = cached
        else:
            pending.append(point)
    logger.info("Benchmark points=%d cached_results=%d pending=%d", len(point_dicts), len(results), len(pending))

    def run_parallel(items: list[Any], function: Callable[[Any], Any], label: str) -> dict[str, Any]:
        values: dict[str, Any] = {}
        if not items:
            return values
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = {executor.submit(function, item): item for item in items}
            for future in as_completed(futures):
                item = futures[future]
                values[item["relpath"]] = future.result()
                if len(values) % 100 == 0 or len(values) == len(items):
                    elapsed = max(time.monotonic() - started, 1e-6)
                    logger.info(
                        "%s progress=%d/%d request_rate=%.2f/s error_rate=%.2f%%",
                        label, len(values), len(items), client.stats.attempts / elapsed,
                        client.stats.error_rate * 100.0,
                    )
        return values

    def baseline_task(item: dict[str, Any]) -> dict[str, Any]:
        lon, lat = float(item["lon"]), float(item["lat"])
        pid = runner.qsdata(f"{item['relpath']}|base", lon, lat, "qsdata_base")
        current = [pid] if pid else []
        return runner.evaluate(lon, lat, current, pid)

    baselines = run_parallel(pending, baseline_task, "baseline")
    targets = []
    for point in pending:
        baseline = baselines[point["relpath"]]
        if needs_rescue(baseline):
            targets.append(point)
        else:
            result = {
                "relpath": point["relpath"], "zone": point["zone"],
                "lon": float(point["lon"]), "lat": float(point["lat"]),
                "dist_to_inner_ring_m": point.get("dist_to_inner_ring_m"),
                "baseline": baseline, "final": copy.deepcopy(baseline),
                "candidate_rounds": {pid: 0 for pid in baseline["current_pids"]},
                "search_round": 0,
            }
            runner.save_result(result)
            results[point["relpath"]] = result
    runner.flush()
    logger.info("Baseline complete: targeted_expansion=%d/%d", len(targets), len(pending))
    expanded = run_parallel(targets, lambda point: process_expansion(
        runner, point, baselines[point["relpath"]]
    ), "targeted_expansion")
    for relpath, result in expanded.items():
        runner.save_result(result)
        results[relpath] = result
    runner.flush()

    ordered = [results[point["relpath"]] for point in point_dicts]
    points_frame = pd.DataFrame([flatten_result(result) for result in ordered])
    timeline_rows = []
    for result in ordered:
        timeline_rows.extend(runner.build_timeline_rows(result))
    timeline_frame = pd.DataFrame(timeline_rows, columns=[
        "relpath", "pid", "yyyymm", "cur_pid", "discovered_round"
    ])
    linked_rows = points_frame.to_dict("records")
    selected_frame = select_rows(ordered, linked_rows, "final")
    gated, _ = apply_quality_gate(ordered)
    gated_selected = make_gated_selected(ordered, gated)
    atomic_write_csv(points_frame, output_dir / "points.csv")
    atomic_write_csv(timeline_frame, output_dir / "timeline.csv")
    atomic_write_csv(selected_frame, output_dir / "selected.csv")
    atomic_write_csv(gated, output_dir / "quality_gated_points.csv")
    atomic_write_csv(gated_selected, output_dir / "quality_gated_selected.csv")
    atomic_write_csv(gated[~gated["accepted"]], output_dir / "quality_gate_excluded.csv")

    elapsed = max(time.monotonic() - started, 1e-6)
    final_qs = connection.execute("SELECT COUNT(*) FROM census_qsdata").fetchone()[0]
    final_sd = connection.execute("SELECT COUNT(*) FROM census_sdata").fetchone()[0]
    for (pid,) in connection.execute("SELECT pid FROM census_sdata").fetchall():
        runner.sdata(pid, "cached_audit")
    accepted = gated[gated["accepted"]]
    distances = accepted["sel_dist_m"].astype(float)
    baseline_metrics = metric_summary(ordered, "baseline")
    final_metrics = metric_summary(ordered, "final")
    logical_new = final_qs + final_sd - benchmark_initial_total
    attempts_before_resume = resume_initial_total - benchmark_initial_total
    scale = INNER_RING_COUNT / len(ordered)
    measured_rate = client.stats.attempts / elapsed if client.stats.attempts else (args.measured_rate_override or 0.01)
    estimated_unique = len(gated_selected) * scale
    tile_requests = estimated_unique * 16
    report = {
        "stage": "1_fast_targeted_benchmark",
        "strategy_version": VERSION,
        "arguments": vars(args),
        "points": len(ordered),
        "new_points_excluding_old_pilot": True,
        "baseline": baseline_metrics,
        "expanded": final_metrics,
        "targeted_expansion_points": int(points_frame["targeted_expansion"].sum()),
        "quality_gate": {
            "accepted_points": len(accepted),
            "accepted_unique_pids": len(gated_selected),
            "accepted_percent": 100.0 * len(accepted) / len(gated),
            "adaptive_rescue_points": int((gated["selection_source"] == "adaptive_rescue").sum()),
            "baseline_points": int((gated["selection_source"] == "baseline").sum()),
            "spatial_review_points": int((gated["qc_flag"] == "spatial_review").sum()),
            "no_leafon_points": int((gated["qc_flag"] == "no_leafon").sum()),
            "distance_p50_m": float(np.percentile(distances, 50)),
            "distance_p90_m": float(np.percentile(distances, 90)),
            "over_30m_points": int((distances > 30.0).sum()),
        },
        "sel_yyyymm_year_month": yyyymm_crosstab(gated[gated["accepted"]]),
        "api_calls_by_category": dict(runner.api_calls),
        "logical_cache": {
            "benchmark_initial_requests": benchmark_initial_total,
            "resume_initial_requests": resume_initial_total,
            "final_requests": final_qs + final_sd,
            "new_unique_requests": logical_new,
        },
        "metadata_status_counts": dict(Counter(runner.metadata_statuses.values())),
        "request_stats": {
            "attempts_before_resume": attempts_before_resume,
            "total_benchmark_attempts": attempts_before_resume + client.stats.attempts,
            "attempts": client.stats.attempts,
            "successes": client.stats.successes,
            "failures": client.stats.failures,
            "error_rate": client.stats.error_rate,
            "measured_attempts_per_second": measured_rate,
            "rate_basis": "current run" if client.stats.attempts else "observed network phase before cached report regeneration",
            "old_pilot_attempts_per_second": 5.006464869853493,
            "speed_multiplier_vs_old_pilot": measured_rate / 5.006464869853493,
        },
        "estimates": {
            "basis": "Linear pilot extrapolation; full-run cache reuse will change requests.",
            "stage1_full_inner_ring_requests": round(logical_new * scale),
            "stage1_days_at_measured_rate": round(logical_new * scale / measured_rate / 86400.0, 3),
            "stage3_estimated_unique_pid": round(estimated_unique),
            "stage3_tile_requests": round(tile_requests),
            "stage3_output_GB_at_2_MB": round(estimated_unique * 2.0 / 1000.0, 3),
            "stage3_days_at_measured_rate": round(tile_requests / measured_rate / 86400.0, 3),
        },
        "processing_seconds": round(elapsed, 3),
        "output_dir": str(output_dir),
    }
    atomic_write_json(output_dir / "stage1_fast_report.json", report)
    connection.close()
    logger.info("Fast benchmark finished in %.1f seconds", elapsed)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
