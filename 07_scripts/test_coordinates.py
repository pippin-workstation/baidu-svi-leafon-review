"""Unit tests for WGS84/GCJ-02/BD-09/BD-09MC conversions."""

from __future__ import annotations

import random
import unittest

from coordinates import (
    bd09mc_to_wgs84,
    bd09_to_gcj02,
    gcj02_to_bd09,
    gcj02_to_wgs84,
    haversine_m,
    sdata_xy_to_wgs84,
    wgs84_to_bd09mc,
    wgs84_to_gcj02,
)


class CoordinateConversionTests(unittest.TestCase):
    def test_shanghai_round_trip_under_one_metre(self) -> None:
        rng = random.Random(42)
        points = [(121.4737, 31.2304), (121.4139038, 31.19485957)]
        points += [(rng.uniform(121.38, 121.60), rng.uniform(31.15, 31.32)) for _ in range(100)]
        errors = []
        for lon, lat in points:
            mcx, mcy = wgs84_to_bd09mc(lon, lat)
            out_lon, out_lat = bd09mc_to_wgs84(mcx, mcy)
            errors.append(haversine_m(lon, lat, out_lon, out_lat))
        self.assertLess(max(errors), 1.0, f"Maximum round-trip error: {max(errors):.6f} m")

    def test_individual_forward_inverse_pairs(self) -> None:
        lon, lat = 121.4737, 31.2304
        gcj = wgs84_to_gcj02(lon, lat)
        recovered_wgs = gcj02_to_wgs84(*gcj)
        self.assertLess(haversine_m(lon, lat, *recovered_wgs), 0.001)
        bd = gcj02_to_bd09(*gcj)
        recovered_gcj = bd09_to_gcj02(*bd)
        self.assertLess(haversine_m(gcj[0], gcj[1], *recovered_gcj), 1.0)

    def test_mercator_coordinates_are_finite_and_scaled(self) -> None:
        mcx, mcy = wgs84_to_bd09mc(121.4737, 31.2304)
        self.assertAlmostEqual(mcx, 13522000, delta=50000)
        self.assertAlmostEqual(mcy, 3650000, delta=50000)

    def test_sdata_hundredths_of_mercator_units(self) -> None:
        lon, lat = sdata_xy_to_wgs84(1351953914, 364055481)
        self.assertLess(haversine_m(lon, lat, 121.4357589, 31.22745883), 10.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
