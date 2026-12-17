"""Validate the Stage 1 pilot CSV outputs and their relational consistency."""

from pathlib import Path
import json

import pandas as pd

OUT = Path(r"D:\XZP\baidu_svi_leafon_2026-12")


def main() -> None:
    points = pd.read_csv(OUT / "census" / "points.csv")
    timeline = pd.read_csv(OUT / "census" / "timeline.csv")
    selected = pd.read_csv(OUT / "census" / "selected.csv")
    report = json.loads((OUT / "census" / "stage1_report.json").read_text(encoding="utf-8"))
    gated = pd.read_csv(OUT / "census" / "quality_gated_points.csv")
    gated_selected = pd.read_csv(OUT / "census" / "quality_gated_selected.csv")
    assert len(points) == 200
    assert points["relpath"].is_unique
    assert {"relpath", "zone", "lon", "lat", "cur_pid", "cur_yyyymm", "sel_pid",
            "sel_yyyymm", "gap_years", "status"}.issubset(points.columns)
    assert {"relpath", "pid", "yyyymm"}.issubset(timeline.columns)
    assert selected["sel_pid"].is_unique
    linked = points[points["sel_pid"].notna()]
    assert len(linked) == int(selected["n_points_linked"].sum())
    assert linked["sel_dist_m"].notna().all()
    assert set(linked["sel_pid"]) == set(selected["sel_pid"])
    assert set(timeline["relpath"]) <= set(points["relpath"])
    assert report["high_quality"]["selected_unique_pids"] == len(selected)
    accepted = gated[gated["accepted"]]
    assert len(accepted) == 176
    assert (accepted["sel_dist_m"] <= 50.0).all()
    assert len(gated_selected) == accepted["sel_pid"].nunique()
    assert int(gated_selected["n_points_linked"].sum()) == len(accepted)
    assert not list(OUT.rglob("*.part"))
    print("validation=OK")
    print(f"points={len(points)} timeline_rows={len(timeline)} selected_unique={len(selected)}")
    print("final_status_counts=", points["status"].value_counts().to_dict())
    print("expanded_points=", int((points["search_round"] > 0).sum()))
    print("metadata_fallback_points=", int(points["metadata_fallback"].sum()))


if __name__ == "__main__":
    main()
