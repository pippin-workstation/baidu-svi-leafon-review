"""Validate full inner-ring Stage 1 outputs before automatic downloading."""

from pathlib import Path
import json
import shutil
import sqlite3

import pandas as pd

OUT = Path(r"D:\XZP\baidu_svi_leafon_2026-12")
DATA = OUT / "census"


def main() -> None:
    points = pd.read_csv(DATA / "points.csv", dtype={"cur_pid": str, "sel_pid": str, "cur_yyyymm": str, "sel_yyyymm": str})
    timeline = pd.read_csv(DATA / "timeline.csv", dtype={"pid": str, "yyyymm": str, "cur_pid": str})
    selected = pd.read_csv(DATA / "selected.csv", dtype={"sel_pid": str, "yyyymm": str, "capture_date": str})
    gated = pd.read_csv(DATA / "quality_gated_points.csv", dtype={"sel_pid": str, "sel_yyyymm": str})
    gated_selected = pd.read_csv(DATA / "quality_gated_selected.csv", dtype={"sel_pid": str, "yyyymm": str, "capture_date": str})
    excluded = pd.read_csv(DATA / "quality_gate_excluded.csv", dtype={"sel_pid": str, "sel_yyyymm": str})
    report = json.loads((DATA / "stage1_full_inner_report.json").read_text(encoding="utf-8"))

    assert len(points) == len(gated) == 70424
    assert points["relpath"].is_unique and gated["relpath"].is_unique
    assert set(points["zone"]) == {"inner_ring"}
    assert set(gated["relpath"]) == set(points["relpath"])
    assert set(timeline["relpath"]) <= set(points["relpath"])
    assert selected["sel_pid"].is_unique and gated_selected["sel_pid"].is_unique
    linked = points[points["sel_pid"].notna()]
    assert len(linked) == int(selected["n_points_linked"].sum())
    accepted = gated[gated["accepted"]]
    assert len(accepted) == int(gated_selected["n_points_linked"].sum())
    assert accepted["sel_pid"].nunique() == len(gated_selected)
    assert (accepted["sel_dist_m"] <= 50.0).all()
    assert len(excluded) == len(gated) - len(accepted)
    assert not excluded["accepted"].any()
    assert len(gated_selected) == report["quality_gate"]["accepted_unique_pids"]
    assert len(timeline) == report["timeline_rows"]
    assert gated_selected["capture_date"].notna().all()
    assert (gated_selected["capture_date"].str[:6] == gated_selected["yyyymm"]).all()
    assert set(gated_selected["yyyymm"].str[4:6].astype(int)) <= set(range(4, 11))

    connection = sqlite3.connect(OUT / "state.sqlite")
    hq_count = connection.execute("SELECT COUNT(*) FROM hq_points").fetchone()[0]
    inner_hq_count = connection.execute(
        "SELECT COUNT(*) FROM hq_points WHERE relpath LIKE 'inner_ring/%'"
    ).fetchone()[0]
    connection.close()
    assert hq_count == inner_hq_count == 70424
    assert not list(DATA.glob("*.part"))

    summary = {
        "validation": "OK",
        "points": len(points),
        "timeline_rows": len(timeline),
        "raw_selected_unique_pids": len(selected),
        "accepted_points": len(accepted),
        "accepted_unique_pids": len(gated_selected),
        "excluded_points": len(excluded),
        "capture_dates_complete": bool(gated_selected["capture_date"].notna().all()),
        "estimated_output_GB": report["stage3_estimates"]["output_GB_at_pilot_average_1_070364_MB"],
        "estimated_download_hours": report["stage3_estimates"]["hours_at_8_requests_per_second"],
        "disk_free_GB": round(shutil.disk_usage("D:\\").free / 1e9, 3),
        "selected_bytes": (DATA / "quality_gated_selected.csv").stat().st_size,
        "state_sqlite_bytes": (OUT / "state.sqlite").stat().st_size,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
