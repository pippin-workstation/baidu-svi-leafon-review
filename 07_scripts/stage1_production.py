"""Resumable full-scope Stage 1 production census with targeted expansion."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import sqlite3
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from baidu_common import BaiduClient, CircuitOpenError, InterfaceFormatError
from stage1_census import (
    OUT,
    CensusRunner,
    atomic_write_csv,
    atomic_write_json,
    metric_summary,
    yyyymm_crosstab,
)
from stage1_fast import (
    VERSION,
    FastCensusRunner,
    apply_quality_gate,
    flatten_result,
    make_gated_selected,
    needs_rescue,
    process_expansion,
    select_rows,
)


def configure_logger() -> logging.Logger:
    logger = logging.getLogger("stage1_production")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (
        logging.FileHandler(OUT / "logs" / "stage1_production.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def add_capture_dates(frame: pd.DataFrame, results: list[dict[str, Any]], gated: pd.DataFrame | None = None) -> pd.DataFrame:
    if frame.empty:
        return frame
    by_path = {result["relpath"]: result for result in results}
    dates: dict[str, Any] = {}
    if gated is None:
        for result in results:
            meta = result["final"].get("selected_meta") or {}
            if result["final"].get("sel_pid"):
                dates[result["final"]["sel_pid"]] = meta.get("date")
    else:
        accepted = gated[gated["accepted"]]
        for row in accepted.itertuples(index=False):
            result = by_path[row.relpath]
            meta = result[row.selection_strategy].get("selected_meta") or {}
            dates[row.sel_pid] = meta.get("date")
    output = frame.copy()
    output.insert(2, "capture_date", output["sel_pid"].map(dates))
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rate", type=float, default=8.0)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--zones", default="inner_ring")
    parser.add_argument("--max-buffer-m", type=float)
    parser.add_argument("--retry-passes", type=int, default=2)
    parser.add_argument("--output-dir", default=str(OUT / "census"))
    parser.add_argument("--report-name", default="stage1_full_inner_report.json")
    args = parser.parse_args()

    zones = {zone.strip() for zone in args.zones.split(",") if zone.strip()}
    if not zones:
        raise ValueError("At least one zone is required")
    if "buffer_3km" in zones and args.max_buffer_m is None:
        raise ValueError("--max-buffer-m is required when buffer_3km is included")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    logger = configure_logger()
    logger.info("Production Stage 1 started: %s", vars(args))

    connection = sqlite3.connect(OUT / "state.sqlite", check_same_thread=False, timeout=60)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA busy_timeout=60000")
    client = BaiduClient(rate=args.rate, concurrency=args.concurrency, logger=logger)
    runner = FastCensusRunner(client, connection, logger)
    runner.batch_size = 100
    initial_qs = connection.execute("SELECT COUNT(*) FROM census_qsdata").fetchone()[0]
    initial_sd = connection.execute("SELECT COUNT(*) FROM census_sdata").fetchone()[0]

    points = pd.read_csv(OUT / "data" / "points.csv")
    scope = points[points["zone"].isin(zones)].copy()
    if "buffer_3km" in zones:
        buffer_mask = scope["zone"] != "buffer_3km"
        buffer_mask |= scope["dist_to_inner_ring_m"].astype(float) <= args.max_buffer_m
        scope = scope[buffer_mask]
    scope = scope.sort_values("relpath")
    if args.limit is not None and len(scope) > args.limit:
        scope = scope.sample(n=args.limit, random_state=args.seed).sort_values("relpath")
    point_dicts = scope.to_dict("records")
    expected_paths = {point["relpath"] for point in point_dicts}

    cached_rows = connection.execute(
        "SELECT relpath,strategy_version,result_json FROM hq_points"
    ).fetchall()
    results: dict[str, dict[str, Any]] = {}
    strategy_counts: Counter[str] = Counter()
    for relpath, strategy, payload in cached_rows:
        if relpath in expected_paths:
            results[relpath] = json.loads(payload)
            strategy_counts[strategy] += 1
    pending = [point for point in point_dicts if point["relpath"] not in results]
    logger.info(
        "Scope points=%d cached=%d pending=%d strategies=%s initial_cache=%d",
        len(point_dicts), len(results), len(pending), dict(strategy_counts), initial_qs + initial_sd,
    )

    def point_task(point: dict[str, Any]) -> dict[str, Any]:
        lon, lat = float(point["lon"]), float(point["lat"])
        pid = runner.qsdata(f"{point['relpath']}|base", lon, lat, "qsdata_base")
        baseline = runner.evaluate(lon, lat, [pid] if pid else [], pid)
        if needs_rescue(baseline):
            return process_expansion(runner, point, baseline)
        return {
            "relpath": point["relpath"], "zone": point["zone"],
            "lon": lon, "lat": lat,
            "dist_to_inner_ring_m": point.get("dist_to_inner_ring_m"),
            "baseline": baseline, "final": copy.deepcopy(baseline),
            "candidate_rounds": {pid: 0 for pid in baseline["current_pids"]},
            "search_round": 0,
        }

    failures: dict[str, str] = {}
    processed = 0
    progress_lock = threading.Lock()

    def run_pass(items: list[dict[str, Any]], label: str) -> None:
        nonlocal processed
        if not items:
            return
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = {executor.submit(point_task, point): point for point in items}
            for future in as_completed(futures):
                point = futures[future]
                relpath = point["relpath"]
                try:
                    result = future.result()
                except (CircuitOpenError, InterfaceFormatError):
                    for other in futures:
                        other.cancel()
                    raise
                except Exception as exc:
                    failures[relpath] = f"{type(exc).__name__}: {exc}"
                    logger.warning("Point failed in %s: %s: %s", label, relpath, exc)
                    continue
                runner.save_result(result)
                results[relpath] = result
                failures.pop(relpath, None)
                processed += 1
                done = len(results)
                if processed % 1000 == 0 or done == len(point_dicts):
                    elapsed = max(time.monotonic() - started, 1e-6)
                    points_per_second = processed / elapsed
                    remaining = len(point_dicts) - done
                    eta_hours = remaining / points_per_second / 3600 if points_per_second else None
                    logger.info(
                        "%s progress=%d/%d processed=%d failed=%d request_rate=%.2f/s error_rate=%.2f%% ETA_h=%s",
                        label, done, len(point_dicts), processed, len(failures),
                        client.stats.attempts / elapsed, client.stats.error_rate * 100,
                        f"{eta_hours:.2f}" if eta_hours is not None else "unknown",
                    )

    current_pass = pending
    pass_number = 0
    while current_pass:
        run_pass(current_pass, f"pass_{pass_number}")
        current_pass = [point for point in current_pass if point["relpath"] not in results]
        if not current_pass:
            break
        if pass_number >= args.retry_passes:
            break
        pass_number += 1
        logger.warning("Retrying %d failed points after 30 seconds; pass=%d", len(current_pass), pass_number)
        time.sleep(30)

    runner.flush()
    if len(results) != len(point_dicts):
        missing = sorted(expected_paths - set(results))
        failure_report = {
            "stage": "1_production_incomplete",
            "arguments": vars(args),
            "expected_points": len(point_dicts),
            "completed_points": len(results),
            "missing_points": len(missing),
            "failures": {path: failures.get(path, "not completed") for path in missing},
            "processing_seconds": round(time.monotonic() - started, 3),
        }
        atomic_write_json(output_dir / "stage1_failures.json", failure_report)
        logger.error("Stage 1 incomplete: completed=%d missing=%d", len(results), len(missing))
        print(json.dumps(failure_report, ensure_ascii=False, indent=2))
        return 2

    logger.info("All points complete; building full census outputs")
    ordered = [results[point["relpath"]] for point in point_dicts]
    points_frame = pd.DataFrame([flatten_result(result) for result in ordered])
    timeline_rows = []
    for index, result in enumerate(ordered, 1):
        timeline_rows.extend(runner.build_timeline_rows(result))
        if index % 10000 == 0:
            logger.info("Timeline flatten progress=%d/%d rows=%d", index, len(ordered), len(timeline_rows))
    timeline_frame = pd.DataFrame(timeline_rows, columns=[
        "relpath", "pid", "yyyymm", "cur_pid", "discovered_round"
    ])
    selected_frame = select_rows(ordered, points_frame.to_dict("records"), "final")
    selected_frame = add_capture_dates(selected_frame, ordered)
    gated, _ = apply_quality_gate(ordered)
    gated_selected = make_gated_selected(ordered, gated)
    gated_selected = add_capture_dates(gated_selected, ordered, gated)

    if len(points_frame) != len(point_dicts) or points_frame["relpath"].nunique() != len(point_dicts):
        raise RuntimeError("Output point count or uniqueness validation failed")
    if gated["sel_pid"].dropna().nunique() != len(gated_selected) + gated.loc[~gated["accepted"], "sel_pid"].dropna().nunique():
        # Accepted and excluded sets can share a pid; exact relationships are checked below instead.
        logger.info("Accepted and excluded point sets share one or more pids")
    accepted = gated[gated["accepted"]]
    if len(gated_selected) != accepted["sel_pid"].nunique():
        raise RuntimeError("Accepted selected pid count does not match deduplicated output")
    if not accepted["sel_pid"].notna().all():
        raise RuntimeError("Accepted output contains an empty selected pid")
    if not (accepted["sel_dist_m"].astype(float) <= 50.0).all():
        raise RuntimeError("Accepted output contains a distance over 50 m")

    atomic_write_csv(points_frame, output_dir / "points.csv")
    atomic_write_csv(timeline_frame, output_dir / "timeline.csv")
    atomic_write_csv(selected_frame, output_dir / "selected.csv")
    atomic_write_csv(gated, output_dir / "quality_gated_points.csv")
    atomic_write_csv(gated_selected, output_dir / "quality_gated_selected.csv")
    atomic_write_csv(gated[~gated["accepted"]], output_dir / "quality_gate_excluded.csv")

    elapsed = max(time.monotonic() - started, 1e-6)
    final_qs = connection.execute("SELECT COUNT(*) FROM census_qsdata").fetchone()[0]
    final_sd = connection.execute("SELECT COUNT(*) FROM census_sdata").fetchone()[0]
    distances = accepted["sel_dist_m"].astype(float)
    baseline_metrics = metric_summary(ordered, "baseline")
    final_metrics = metric_summary(ordered, "final")
    unique_pids = len(gated_selected)
    tile_requests = unique_pids * 16
    average_pano_mb = 1.070364
    report = {
        "stage": "1_full_production",
        "strategy_version": VERSION,
        "arguments": vars(args),
        "points": len(ordered),
        "cached_result_strategies_at_start": dict(strategy_counts),
        "newly_processed_points": processed,
        "retry_passes_used": pass_number,
        "baseline": baseline_metrics,
        "expanded": final_metrics,
        "targeted_expansion_points": int(points_frame["targeted_expansion"].sum()),
        "quality_gate": {
            "accepted_points": len(accepted),
            "accepted_unique_pids": unique_pids,
            "accepted_percent": round(100.0 * len(accepted) / len(gated), 3),
            "adaptive_rescue_points": int((gated["selection_source"] == "adaptive_rescue").sum()),
            "baseline_points": int((gated["selection_source"] == "baseline").sum()),
            "spatial_review_points": int((gated["qc_flag"] == "spatial_review").sum()),
            "no_leafon_points": int((gated["qc_flag"] == "no_leafon").sum()),
            "distance_p50_m": float(np.percentile(distances, 50)),
            "distance_p90_m": float(np.percentile(distances, 90)),
            "over_30m_points": int((distances > 30.0).sum()),
            "missing_capture_date_pids": int(gated_selected["capture_date"].isna().sum()),
        },
        "sel_yyyymm_year_month": yyyymm_crosstab(accepted),
        "gap_years_counts": {str(key): int(value) for key, value in
                             accepted["gap_years"].value_counts(dropna=True).sort_index().items()},
        "api_calls_this_run_by_category": dict(runner.api_calls),
        "logical_cache": {
            "initial_requests": initial_qs + initial_sd,
            "final_requests": final_qs + final_sd,
            "new_unique_requests": final_qs + final_sd - initial_qs - initial_sd,
        },
        "metadata_status_counts_this_run": dict(Counter(runner.metadata_statuses.values())),
        "request_stats": {
            "attempts": client.stats.attempts,
            "successes": client.stats.successes,
            "failures": client.stats.failures,
            "error_rate": client.stats.error_rate,
            "measured_attempts_per_second": client.stats.attempts / elapsed if client.stats.attempts else 0.0,
        },
        "stage3_estimates": {
            "unique_pids": unique_pids,
            "tile_requests_at_16_per_pid": tile_requests,
            "output_GB_at_pilot_average_1_070364_MB": round(unique_pids * average_pano_mb / 1000.0, 3),
            "hours_at_8_requests_per_second": round(tile_requests / 8.0 / 3600.0, 3),
        },
        "timeline_rows": len(timeline_frame),
        "processing_seconds": round(elapsed, 3),
        "processing_minutes": round(elapsed / 60.0, 3),
        "output_dir": str(output_dir),
    }
    atomic_write_json(output_dir / args.report_name, report)
    connection.close()
    logger.info("Production Stage 1 finished in %.1f seconds", elapsed)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
