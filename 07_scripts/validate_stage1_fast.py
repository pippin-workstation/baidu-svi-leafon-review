"""Validate the 1,000-point fast targeted benchmark outputs."""

from pathlib import Path
import json
import sqlite3

import pandas as pd

OUT = Path(r"D:\XZP\baidu_svi_leafon_2026-12")
DATA = OUT / "census" / "fast_benchmark"


def main() -> None:
    points = pd.read_csv(DATA / "points.csv")
    timeline = pd.read_csv(DATA / "timeline.csv")
    selected = pd.read_csv(DATA / "selected.csv")
    gated = pd.read_csv(DATA / "quality_gated_points.csv")
    gated_selected = pd.read_csv(DATA / "quality_gated_selected.csv")
    report = json.loads((DATA / "stage1_fast_report.json").read_text(encoding="utf-8"))
    assert len(points) == len(gated) == 1000
    assert points["relpath"].is_unique
    assert len(report["baseline"]) >= 1
    assert set(timeline["relpath"]) <= set(points["relpath"])
    linked = points[points["sel_pid"].notna()]
    assert len(linked) == int(selected["n_points_linked"].sum())
    accepted = gated[gated["accepted"]]
    assert (accepted["sel_dist_m"] <= 50.0).all()
    assert len(accepted) == int(gated_selected["n_points_linked"].sum())
    assert accepted["sel_pid"].nunique() == len(gated_selected)
    assert report["request_stats"]["error_rate"] < 0.20
    assert not list(OUT.rglob("*.part"))
    connection = sqlite3.connect(OUT / "state.sqlite")
    old_count = connection.execute(
        "SELECT COUNT(*) FROM hq_points WHERE strategy_version='hq_adaptive_v1'"
    ).fetchone()[0]
    new_count = connection.execute(
        "SELECT COUNT(*) FROM hq_points WHERE strategy_version='hq_targeted_fast_v2'"
    ).fetchone()[0]
    connection.close()
    assert old_count == 200
    assert new_count == 1000
    print("validation=OK")
    print(f"points={len(points)} timeline_rows={len(timeline)} accepted={len(accepted)}")
    print(f"raw_selected={len(selected)} gated_selected={len(gated_selected)}")
    print("rate=", report["request_stats"]["measured_attempts_per_second"])
    print("speed_multiplier=", report["request_stats"]["speed_multiplier_vs_old_pilot"])
    print("logical_new=", report["logical_cache"]["new_unique_requests"], "attempts=", report["request_stats"]["attempts"])


if __name__ == "__main__":
    main()
