"""Apply a 50 m quality gate to the adaptive and baseline census results."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(r"D:\XZP\baidu_svi_leafon_2026-12")


def atomic_csv(frame: pd.DataFrame, name: str) -> None:
    path = OUT / "census" / name
    temporary = path.with_name(path.name + ".part")
    frame.to_csv(temporary, index=False, encoding="utf-8", lineterminator="\n")
    os.replace(temporary, path)


def main() -> None:
    points = pd.read_csv(OUT / "census" / "points.csv")
    connection = sqlite3.connect(OUT / "state.sqlite")
    cached = {relpath: json.loads(payload) for relpath, payload in connection.execute(
        "SELECT relpath,result_json FROM hq_points"
    ).fetchall()}
    connection.close()
    rows = []
    for point in points.to_dict("records"):
        result = cached[point["relpath"]]
        final = result["final"]
        baseline = result["baseline"]
        final_ok = final["sel_pid"] is not None and final["sel_dist_m"] <= 50.0
        baseline_ok = baseline["sel_pid"] is not None and baseline["sel_dist_m"] <= 50.0
        rescue_eligible = baseline["status"] in {"no_leafon", "no_current_pano", "metadata_missing", "spatial_review"}
        if rescue_eligible and final_ok:
            chosen, source = final, "adaptive_rescue"
        elif baseline_ok:
            chosen, source = baseline, "baseline"
        elif final_ok:
            chosen, source = final, "adaptive_rescue"
        elif final["sel_pid"] is not None:
            chosen, source = final, "spatial_review"
        elif baseline["sel_pid"] is not None:
            chosen, source = baseline, "spatial_review"
        else:
            chosen, source = final, "no_leafon"
        distance = chosen["sel_dist_m"]
        accepted = distance is not None and distance <= 50.0
        qc_flag = ("no_leafon" if chosen["sel_pid"] is None else
                   "spatial_review" if not accepted else
                   "review_30_50" if distance > 30.0 else "ok")
        rows.append({
            "relpath": point["relpath"], "zone": point["zone"],
            "lon": point["lon"], "lat": point["lat"],
            "sel_pid": chosen["sel_pid"], "sel_yyyymm": chosen["sel_yyyymm"],
            "sel_dist_m": distance, "gap_years": chosen["gap_years"],
            "selection_source": source, "accepted": accepted, "qc_flag": qc_flag,
            "search_round": point["search_round"],
        })
    gated = pd.DataFrame(rows)
    atomic_csv(gated, "quality_gated_points.csv")
    atomic_csv(gated[~gated["accepted"]], "quality_gate_excluded.csv")

    selected_rows = []
    accepted = gated[gated["accepted"]]
    for pid, group in accepted.groupby("sel_pid"):
        source_row = group.iloc[0]
        source_result = cached[source_row["relpath"]]
        strategy = "baseline" if source_row["selection_source"] == "baseline" else "final"
        metadata = source_result[strategy]["selected_meta"]
        distances = group["sel_dist_m"].astype(float)
        selected_rows.append({
            "sel_pid": pid, "yyyymm": source_row["sel_yyyymm"],
            "lon_wgs84": metadata["lon"], "lat_wgs84": metadata["lat"],
            "heading": metadata["heading"], "movedir": metadata["movedir"],
            "n_points_linked": len(group),
            "dist_to_nearest_point_m": float(distances.min()),
            "dist_to_farthest_point_m": float(distances.max()),
            "sdata_status": "ok",
        })
    selected = pd.DataFrame(selected_rows)
    atomic_csv(selected, "quality_gated_selected.csv")
    distances = accepted["sel_dist_m"].astype(float)
    dated = accepted.copy()
    dated["year"] = dated["sel_yyyymm"].astype(str).str[:4]
    dated["month"] = dated["sel_yyyymm"].astype(str).str[4:6]
    year_month_table = pd.crosstab(dated["year"], dated["month"])
    year_month = {str(year): {str(month): int(value) for month, value in row.items() if value}
                  for year, row in year_month_table.iterrows()}
    report = {
        "strategy": "targeted_rescue_with_50m_quality_gate",
        "points": len(gated),
        "accepted_points": len(accepted),
        "accepted_unique_pids": len(selected),
        "accepted_percent": round(100.0 * len(accepted) / len(gated), 3),
        "targeted_expansion_points": int(gated["relpath"].isin(
            points.loc[points["baseline_status"].isin(["no_leafon", "no_current_pano", "metadata_missing", "spatial_review"]), "relpath"]
        ).sum()),
        "adaptive_rescue_points": int((gated["selection_source"] == "adaptive_rescue").sum()),
        "baseline_points": int((gated["selection_source"] == "baseline").sum()),
        "spatial_review_points": int((gated["qc_flag"] == "spatial_review").sum()),
        "no_leafon_points": int((gated["qc_flag"] == "no_leafon").sum()),
        "accepted_over_30m_points": int((distances > 30.0).sum()),
        "accepted_distance_p50_m": float(np.percentile(distances, 50)),
        "accepted_distance_p90_m": float(np.percentile(distances, 90)),
        "accepted_yyyymm_year_month": year_month,
        "accepted_gap_years_counts": {str(key): int(value) for key, value in
                                      accepted["gap_years"].value_counts().sort_index().items()},
        "outputs": {
            "points": str(OUT / "census" / "quality_gated_points.csv"),
            "selected": str(OUT / "census" / "quality_gated_selected.csv"),
            "excluded": str(OUT / "census" / "quality_gate_excluded.csv"),
        },
    }
    path = OUT / "census" / "quality_gate_report.json"
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
