"""Validate Stage 2 pilot files, manifests, full samples, and contact sheets."""

from pathlib import Path
import json

import pandas as pd
from PIL import Image, ImageStat

OUT = Path(r"D:\XZP\baidu_svi_leafon_2026-12")


def validate_image(path: str) -> None:
    with Image.open(path) as image:
        image.load()
        assert image.size == (4096, 2048)
        middle_std = ImageStat.Stat(image.crop((0, 512, 4096, 1536)).convert("L")).stddev[0]
        assert middle_std > 1.0


def main() -> None:
    manifest = pd.read_csv(OUT / "manifest.csv", dtype={"sel_pid": str, "pid": str, "yyyymm": str})
    full = pd.read_csv(OUT / "pilot_full" / "manifest.csv", dtype={"pid": str, "yyyymm": str})
    report = json.loads((OUT / "census" / "stage2_report.json").read_text(encoding="utf-8"))
    assert len(manifest) == 500
    assert manifest["pid"].is_unique
    assert ((manifest["tiles_ok"] + manifest["tiles_bad"]) == 16).all()
    assert (manifest.loc[manifest["status"] == "ok", "tiles_bad"] == 0).all()
    for record in manifest[manifest["bytes"] > 0].to_dict("records"):
        path = Path(record["path"])
        assert path.exists()
        assert path.stat().st_size == record["bytes"]
        validate_image(record["path"])
    for record in full[full["bytes"] > 0].to_dict("records"):
        validate_image(record["path"])
    for year, path in report["contact_sheets"].items():
        with Image.open(path) as image:
            image.load()
            assert image.width == 1280
            assert image.height > 128
    assert not report["verification"]["invalid"]
    assert not report["full_verification"]["invalid"]
    assert not list(OUT.rglob("*.part"))
    print("validation=OK")
    print(f"manifest={len(manifest)} full_samples={len(full)} sheets={len(report['contact_sheets'])}")
    print(f"average_MB={report['average_MB']:.6f} total_GB={report['total_GB']:.6f}")
    print(f"estimated_full_GB={report['full_estimate']['output_GB_using_measured_average']:.3f}")


if __name__ == "__main__":
    main()
