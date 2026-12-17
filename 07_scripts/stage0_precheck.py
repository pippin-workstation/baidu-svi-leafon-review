"""Stage 0: rebuild the point index, cache the Inner Ring, and run prechecks."""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import math
import os
import random
import shutil
import sqlite3
import sys
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageStat

from baidu_common import BaiduClient, InterfaceFormatError
from coordinates import EARTH_RADIUS_M, bd09mc_to_wgs84, haversine_m, sdata_xy_to_wgs84, wgs84_to_bd09mc
import test_coordinates

SOURCE = Path(r"D:\baidu_svi\baidu_pano_innerring_3km")
OUT = Path(r"D:\XZP\baidu_svi_leafon_2026-12")
VERIFY_REPORT = SOURCE / "verify_report.txt"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
OVERPASS_QUERY = """[out:json][timeout:90];
(
  way["highway"]["name"="内环高架路"](31.15,121.38,31.32,121.60);
  way["highway"]["name"="Inner Ring Elevated Road"](31.15,121.38,31.32,121.60);
  way["highway"]["name:en"="Inner Ring Elevated Road"](31.15,121.38,31.32,121.60);
);
out geom;"""
EXPECTED_COUNTS = {"inner_ring": 70424, "buffer_3km": 72997}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_text(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def configure_logger() -> logging.Logger:
    logger = logging.getLogger("stage0")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(OUT / "logs" / "stage0.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console)
    return logger


def progress_log(logger: logging.Logger, label: str, done: int, total: int, started: float,
                 client: BaiduClient | None = None) -> None:
    elapsed = max(time.monotonic() - started, 1e-6)
    rate = done / elapsed
    eta = (total - done) / rate if rate > 0 else None
    request_rate = client.stats.attempts / elapsed if client else 0.0
    error_rate = client.stats.error_rate if client else 0.0
    logger.info(
        "%s progress=%d/%d unit_rate=%.2f/s request_rate=%.2f/s error_rate=%.2f%% ETA=%s",
        label, done, total, rate, request_rate, error_rate * 100.0,
        f"{eta / 60.0:.1f} min" if eta is not None else "unknown",
    )


def scan_points(logger: logging.Logger) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    started = time.monotonic()
    for zone in ("inner_ring", "buffer_3km"):
        zone_dir = SOURCE / zone
        if not zone_dir.is_dir():
            raise FileNotFoundError(f"Missing source zone directory: {zone_dir}")
        grids = sorted((entry for entry in os.scandir(zone_dir) if entry.is_dir()), key=lambda x: x.name)
        for grid in grids:
            for entry in os.scandir(grid.path):
                if not entry.is_file() or not entry.name.lower().endswith(".jpg"):
                    continue
                stem = Path(entry.name).stem
                try:
                    lon_text, lat_text = stem.split("_")
                    lon, lat = float(lon_text), float(lat_text)
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"Invalid panorama filename: {entry.path}") from exc
                rows.append({
                    "relpath": f"{zone}/{grid.name}/{entry.name}",
                    "zone": zone,
                    "lon": lon,
                    "lat": lat,
                    "bytes": entry.stat().st_size,
                })
                if len(rows) % 1000 == 0:
                    progress_log(logger, "scan", len(rows), sum(EXPECTED_COUNTS.values()), started)
    frame = pd.DataFrame(rows, columns=["relpath", "zone", "lon", "lat", "bytes"])
    frame["dist_to_inner_ring_m"] = np.nan
    logger.info("Finished filename and size scan: %d rows", len(frame))
    return frame


def load_overpass_geometry(logger: logging.Logger) -> tuple[dict[str, Any], str]:
    destination = OUT / "data" / "inner_ring.geojson"
    if destination.exists():
        with destination.open("r", encoding="utf-8") as handle:
            cached = json.load(handle)
        logger.info("Using cached Inner Ring geometry: %s", destination)
        return cached, str(cached.get("source", OVERPASS_URL))
    logger.info("Requesting Inner Ring geometry from OSM Overpass")
    session = requests.Session()
    session.trust_env = False
    session.headers.update({"User-Agent": "Mozilla/5.0", "Referer": "https://map.baidu.com/"})
    response = session.post(OVERPASS_URL, data={"data": OVERPASS_QUERY}, timeout=120)
    response.raise_for_status()
    payload = response.json()
    features = []
    for element in payload.get("elements", []):
        geometry = element.get("geometry")
        if element.get("type") != "way" or not geometry:
            continue
        coordinates = [[float(node["lon"]), float(node["lat"])] for node in geometry]
        if len(coordinates) < 2:
            continue
        features.append({
            "type": "Feature",
            "properties": {
                "osm_id": element.get("id"),
                "name": element.get("tags", {}).get("name"),
                "name_en": element.get("tags", {}).get("name:en"),
            },
            "geometry": {"type": "LineString", "coordinates": coordinates},
        })
    if not features:
        raise RuntimeError("Overpass returned no matching Inner Ring ways")
    collection = {
        "type": "FeatureCollection",
        "source": OVERPASS_URL,
        "query": OVERPASS_QUERY,
        "fetched_at": utc_now(),
        "features": features,
    }
    atomic_write_json(destination, collection)
    logger.info("Cached %d Inner Ring ways at %s", len(features), destination)
    return collection, OVERPASS_URL


def geometry_segments(collection: dict[str, Any]) -> np.ndarray:
    segments = []
    for feature in collection["features"]:
        coordinates = feature["geometry"]["coordinates"]
        for first, second in zip(coordinates, coordinates[1:]):
            if first != second:
                segments.append([first[0], first[1], second[0], second[1]])
    if not segments:
        raise RuntimeError("Inner Ring geometry contains no segments")
    return np.asarray(segments, dtype=np.float64)


def nearest_segment_distance(lon: float, lat: float, segments: np.ndarray) -> float:
    """Project onto local equirectangular segments, then measure with haversine."""
    lon1, lat1, lon2, lat2 = (segments[:, index] for index in range(4))
    cos_lat = math.cos(math.radians(lat))
    x1 = np.radians(lon1 - lon) * EARTH_RADIUS_M * cos_lat
    x2 = np.radians(lon2 - lon) * EARTH_RADIUS_M * cos_lat
    y1 = np.radians(lat1 - lat) * EARTH_RADIUS_M
    y2 = np.radians(lat2 - lat) * EARTH_RADIUS_M
    dx, dy = x2 - x1, y2 - y1
    length2 = dx * dx + dy * dy
    numerator = -(x1 * dx + y1 * dy)
    t = np.clip(np.divide(numerator, length2, out=np.zeros_like(numerator), where=length2 > 0), 0.0, 1.0)
    proj_lon = lon1 + (lon2 - lon1) * t
    proj_lat = lat1 + (lat2 - lat1) * t
    phi1 = math.radians(lat)
    phi2 = np.radians(proj_lat)
    dphi = phi2 - phi1
    dlambda = np.radians(proj_lon - lon)
    a = np.sin(dphi / 2.0) ** 2 + math.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    distances = 2.0 * EARTH_RADIUS_M * np.arcsin(np.minimum(1.0, np.sqrt(a)))
    return float(np.min(distances))


def add_distances(frame: pd.DataFrame, collection: dict[str, Any], logger: logging.Logger) -> pd.DataFrame:
    segments = geometry_segments(collection)
    distances = np.empty(len(frame), dtype=np.float64)
    started = time.monotonic()
    total = len(frame)
    for index, (lon, lat) in enumerate(zip(frame["lon"], frame["lat"])):
        distances[index] = nearest_segment_distance(float(lon), float(lat), segments)
        done = index + 1
        if done % 1000 == 0:
            progress_log(logger, "distance", done, total, started)
    result = frame.copy()
    result["dist_to_inner_ring_m"] = distances
    logger.info("Finished distances against %d polyline segments", len(segments))
    return result


def write_points_csv(frame: pd.DataFrame) -> Path:
    destination = OUT / "data" / "points.csv"
    temporary = destination.with_name(destination.name + ".part")
    frame.to_csv(temporary, index=False, encoding="utf-8", float_format="%.9f",
                 lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    os.replace(temporary, destination)
    return destination


def run_unit_tests() -> dict[str, Any]:
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_coordinates)
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    rng = random.Random(42)
    points = [(121.4737, 31.2304), (121.4139038, 31.19485957)]
    points += [(rng.uniform(121.38, 121.60), rng.uniform(31.15, 31.32)) for _ in range(100)]
    errors = []
    for lon, lat in points:
        recovered = bd09mc_to_wgs84(*wgs84_to_bd09mc(lon, lat))
        errors.append(haversine_m(lon, lat, *recovered))
    return {
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "passed": result.wasSuccessful(),
        "max_roundtrip_error_m": max(errors),
        "threshold_m": 1.0,
        "output": stream.getvalue(),
    }


def probe_baidu_connectivity() -> dict[str, Any]:
    started = time.monotonic()
    session = requests.Session()
    session.trust_env = False
    session.headers.update({"User-Agent": "Mozilla/5.0", "Referer": "https://map.baidu.com/"})
    try:
        response = session.get("https://mapsv0.bdimg.com/", timeout=20)
        return {
            "ok": True,
            "http_status": response.status_code,
            "elapsed_ms": round((time.monotonic() - started) * 1000, 1),
        }
    except requests.RequestException as exc:
        return {"ok": False, "error": str(exc), "elapsed_ms": round((time.monotonic() - started) * 1000, 1)}


def validate_sample(point: pd.Series, client: BaiduClient) -> dict[str, Any]:
    lon, lat = float(point["lon"]), float(point["lat"])
    mcx, mcy = wgs84_to_bd09mc(lon, lat)
    qs = client.qsdata(mcx, mcy)
    content = qs.get("content")
    if not isinstance(content, dict) or not isinstance(content.get("id"), str) or not content["id"]:
        raise InterfaceFormatError(f"qsdata content.id missing for {point['relpath']}: {qs}")
    pid = content["id"]
    metadata = client.sdata(pid)
    sd_content = metadata.get("content")
    if not isinstance(sd_content, list) or not sd_content or not isinstance(sd_content[0], dict):
        raise InterfaceFormatError(f"sdata content[0] missing for pid {pid}: {metadata}")
    first = sd_content[0]
    required = ("Date", "X", "Y", "Heading", "MoveDir", "TimeLine")
    missing = [key for key in required if key not in first]
    if missing:
        raise InterfaceFormatError(f"sdata fields {missing} missing for pid {pid}")
    if not isinstance(first["TimeLine"], list):
        raise InterfaceFormatError(f"sdata TimeLine is not a list for pid {pid}")
    for item in first["TimeLine"]:
        if not isinstance(item, dict) or not all(key in item for key in ("ID", "TimeLine", "Year")):
            raise InterfaceFormatError(f"Unexpected TimeLine entry for pid {pid}: {item}")
    raw_x, raw_y = float(first["X"]), float(first["Y"])
    current_x, current_y = raw_x / 100.0, raw_y / 100.0
    current_lon, current_lat = sdata_xy_to_wgs84(raw_x, raw_y)
    current_distance = haversine_m(lon, lat, current_lon, current_lat)
    coordinates_ok = 121.0 <= current_lon <= 122.0 and 30.0 <= current_lat <= 32.0 and current_distance <= 200.0
    row, col = 2, 0
    tile_bytes = client.tile(pid, row, col)
    decode_ok = True
    try:
        with Image.open(io.BytesIO(tile_bytes)) as image:
            image.load()
            size_ok = image.size == (512, 512)
            pixel_std = float(ImageStat.Stat(image.convert("L")).stddev[0])
    except Exception:
        decode_ok = False
        size_ok = False
        pixel_std = 0.0
    std_ok = pixel_std > 10.0
    return {
        "relpath": point["relpath"],
        "zone": point["zone"],
        "lon": lon,
        "lat": lat,
        "input_mcx": mcx,
        "input_mcy": mcy,
        "pid": pid,
        "date": str(first["Date"]),
        "timeline_count": len(first["TimeLine"]),
        "sdata_raw_x": raw_x,
        "sdata_raw_y": raw_y,
        "current_mcx": current_x,
        "current_mcy": current_y,
        "current_wgs84_lon": current_lon,
        "current_wgs84_lat": current_lat,
        "input_to_current_distance_m": current_distance,
        "coordinates_ok": coordinates_ok,
        "tile_pos": f"{row}_{col}",
        "tile_bytes": len(tile_bytes),
        "decode_ok": decode_ok,
        "size_ok": size_ok,
        "pixel_stddev": pixel_std,
        "std_ok": std_ok,
        "ok": decode_ok and size_ok and std_ok and coordinates_ok,
        "validated_at": utc_now(),
    }


def dist_summary(values: pd.Series) -> dict[str, float]:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    return {
        "p50": round(float(clean.quantile(0.50)), 3),
        "p90": round(float(clean.quantile(0.90)), 3),
        "max": round(float(clean.max()), 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zones", default="inner_ring")
    parser.add_argument("--max-buffer-m", type=float, default=1000.0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--rate", type=float, default=5.0)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    started = time.monotonic()
    logger = configure_logger()
    logger.info("Stage 0 started with arguments: %s", vars(args))
    connection = sqlite3.connect(OUT / "state.sqlite")
    connection.execute("CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT)")
    connection.execute("""
        CREATE TABLE IF NOT EXISTS stage0_samples (
            relpath TEXT PRIMARY KEY, result_json TEXT NOT NULL, updated_at TEXT NOT NULL
        )
    """)
    connection.commit()

    points_path = OUT / "data" / "points.csv"
    points_state = connection.execute("SELECT value FROM state WHERE key='points_complete'").fetchone()
    if points_path.exists() and points_state and points_state[0] == "1":
        points = pd.read_csv(points_path)
        logger.info("Resuming with completed point index: %s", points_path)
    else:
        points = scan_points(logger)
        collection, _ = load_overpass_geometry(logger)
        points = add_distances(points, collection, logger)
        write_points_csv(points)
        connection.execute("INSERT OR REPLACE INTO state VALUES ('points_complete','1')")
        connection.commit()
    collection, geometry_source = load_overpass_geometry(logger)

    counts = {zone: int((points["zone"] == zone).sum()) for zone in EXPECTED_COUNTS}
    count_checks = {zone: {"actual": counts[zone], "expected": expected,
                           "match": counts[zone] == expected}
                    for zone, expected in EXPECTED_COUNTS.items()}
    vertices = sum(len(feature["geometry"]["coordinates"]) for feature in collection["features"])
    geometry_report = {
        "source": geometry_source,
        "path": str(OUT / "data" / "inner_ring.geojson"),
        "ways": len(collection["features"]),
        "vertices": vertices,
        "segments": len(geometry_segments(collection)),
    }
    disk = shutil.disk_usage("D:\\")
    disk_report = {
        "free_bytes": disk.free,
        "free_GB": round(disk.free / 1e9, 3),
        "required_GB": 100,
        "meets_100_GB": disk.free >= 100_000_000_000,
    }
    tests = run_unit_tests()
    atomic_write_json(OUT / "data" / "coordinate_test.json", tests)
    logger.info("Coordinate tests: passed=%s max_error=%.9f m", tests["passed"], tests["max_roundtrip_error_m"])
    connectivity = probe_baidu_connectivity()
    logger.info("Baidu connectivity: %s", connectivity)

    zones = {zone.strip() for zone in args.zones.split(",") if zone.strip()}
    unknown = zones - set(EXPECTED_COUNTS)
    if unknown:
        raise ValueError(f"Unknown zones: {sorted(unknown)}")
    scope = points[points["zone"].isin(zones)].copy()
    if "buffer_3km" in zones:
        inner = scope["zone"] == "inner_ring"
        buffer_ok = ((scope["zone"] == "buffer_3km")
                     & (scope["dist_to_inner_ring_m"] <= args.max_buffer_m))
        scope = scope[inner | buffer_ok]
    if args.limit is not None:
        scope = scope.head(args.limit)
    if len(scope) < 5:
        raise ValueError("At least five scoped points are required for interface validation")
    rng = random.Random(42)
    indices = rng.sample(list(scope.index), 5)
    samples = scope.loc[indices]
    client = BaiduClient(rate=args.rate, concurrency=args.concurrency, logger=logger)
    sample_results = []
    for _, point in samples.iterrows():
        cached = connection.execute(
            "SELECT result_json FROM stage0_samples WHERE relpath=?", (point["relpath"],)
        ).fetchone()
        if cached:
            result = json.loads(cached[0])
            if result.get("ok"):
                logger.info("Skipping completed interface sample: %s", point["relpath"])
                sample_results.append(result)
                continue
        result = validate_sample(point, client)
        connection.execute(
            "INSERT OR REPLACE INTO stage0_samples VALUES (?,?,?)",
            (point["relpath"], json.dumps(result, ensure_ascii=False), utc_now()),
        )
        connection.commit()
        sample_results.append(result)
        logger.info("Interface sample %s pid=%s tile_ok=%s", point["relpath"], result["pid"], result["ok"])

    samples_path = OUT / "data" / "interface_samples.csv"
    temporary = samples_path.with_name(samples_path.name + ".part")
    pd.DataFrame(sample_results).to_csv(temporary, index=False, encoding="utf-8", lineterminator="\n")
    os.replace(temporary, samples_path)
    report = {
        "stage": "0",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "points_csv": str(points_path),
        "total_rows": len(points),
        "counts": count_checks,
        "verify_report": str(VERIFY_REPORT),
        "geometry": geometry_report,
        "distance_by_zone": {zone: dist_summary(points.loc[points["zone"] == zone, "dist_to_inner_ring_m"])
                             for zone in EXPECTED_COUNTS},
        "distance_overall": dist_summary(points["dist_to_inner_ring_m"]),
        "disk": disk_report,
        "connectivity": connectivity,
        "interface_samples_path": str(samples_path),
        "interface_coordinate_convention": "sdata X/Y are integer hundredths of BD-09MC; divide by 100 before inverse conversion",
        "interface_samples_ok": sum(bool(result["ok"]) for result in sample_results),
        "interface_samples_total": len(sample_results),
        "coordinate_tests": {key: value for key, value in tests.items() if key != "output"},
        "request_stats": {
            "attempts": client.stats.attempts,
            "successes": client.stats.successes,
            "failures": client.stats.failures,
            "error_rate": client.stats.error_rate,
        },
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    atomic_write_json(OUT / "data" / "stage0_report.json", report)
    connection.execute("INSERT OR REPLACE INTO state VALUES ('stage0_complete','1')")
    connection.commit()
    connection.close()
    logger.info("Stage 0 finished in %.1f seconds", time.monotonic() - started)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
