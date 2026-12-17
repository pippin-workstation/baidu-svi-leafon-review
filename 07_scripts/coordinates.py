"""Coordinate conversions and spherical geometry for the Baidu SVI workflow."""

from __future__ import annotations

import math

EARTH_RADIUS_M = 6378137.0
GCJ_A = 6378245.0
GCJ_EE = 0.00669342162296594323
X_PI = math.pi * 3000.0 / 180.0

LL_BANDS = (75.0, 60.0, 45.0, 30.0, 15.0, 0.0)
MC_BANDS = (12890594.86, 8362377.87, 5591021.0, 3481989.83, 1678043.12, 0.0)

LL2MC = (
    (-0.0015702102444, 111320.7020616939, 1704480524535203.0,
     -10338987376042340.0, 26112667856603880.0, -35149669176653700.0,
     26595700718403920.0, -10725012454188240.0, 1800819912950474.0, 82.5),
    (0.0008277824516172526, 111320.7020463578, 647795574.6671607,
     -4082003173.641316, 10774905663.51142, -15171875531.51559,
     12053065338.62167, -5124939663.577472, 913311935.9512032, 67.5),
    (0.00337398766765, 111320.7020202162, 4481351.045890365,
     -23393751.19931662, 79682215.47186455, -115964993.2797253,
     97236711.15602145, -43661946.33752821, 8477230.501135234, 52.5),
    (0.00220636496208, 111320.7020209128, 51751.86112841131,
     3796837.749470245, 992013.7397791013, -1221952.21711287,
     1340652.697009075, -620943.6990984312, 144416.9293806241, 37.5),
    (-0.0003441963504368392, 111320.7020576856, 278.2353980772752,
     2485758.690035394, 6070.750963243378, 54821.18345352118,
     9540.606633304236, -2710.55326746645, 1405.483844121726, 22.5),
    (-0.0003218135878613132, 111320.7020701615, 0.00369383431289,
     823725.6402795718, 0.46104986909093, 23517.316361454,
     1.35460920386673, 0.18630963252478, 0.0, 7.5),
)

MC2LL = (
    (1.410526172116255e-8, 0.00000898305509648872, -1.9939833816331,
     200.9824383106796, -187.2403703815547, 91.6087516669843,
     -23.38765649603339, 2.571213172961111, -0.03801003308653, 17337981.2),
    (-7.435856389565537e-9, 0.000008983055097726239, -0.78625201886289,
     96.32687599759846, -1.85204757529826, -59.36935905485877,
     47.40033549296737, -16.50741931063887, 2.28786674699375, 10260144.86),
    (-3.030883460898826e-8, 0.00000898305509983578, 0.30071316287616,
     59.74293618442277, 7.357984074871, -25.38371002664745,
     13.45380521110908, -3.29883767235584, 0.32710905363475, 6856817.37),
    (-1.981981304930552e-8, 0.000008983055099779535, 0.03278182852591,
     40.31678527705744, 0.65659298677277, -4.44255534477492,
     0.85341911805263, 0.12923347998204, -0.04625736007561, 4482777.06),
    (3.09191371068437e-9, 0.000008983055096812155, 0.00006995724062,
     23.10934304144901, -0.00023663490511, -0.6321817810242,
     -0.00663494467273, 0.03430082397953, -0.00466043876332, 2555164.4),
    (2.890871144776878e-9, 0.000008983055095805407, -3.068298e-8,
     7.47137025468032, -0.00000353937994, -0.02145144861037,
     -0.00001234426596, 0.00010322952773, -0.00000323890364, 826088.5),
)


def _transform_lat(lon: float, lat: float) -> float:
    value = -100.0 + 2.0 * lon + 3.0 * lat + 0.2 * lat * lat
    value += 0.1 * lon * lat + 0.2 * math.sqrt(abs(lon))
    value += (20.0 * math.sin(6.0 * lon * math.pi)
              + 20.0 * math.sin(2.0 * lon * math.pi)) * 2.0 / 3.0
    value += (20.0 * math.sin(lat * math.pi)
              + 40.0 * math.sin(lat / 3.0 * math.pi)) * 2.0 / 3.0
    value += (160.0 * math.sin(lat / 12.0 * math.pi)
              + 320.0 * math.sin(lat * math.pi / 30.0)) * 2.0 / 3.0
    return value


def _transform_lon(lon: float, lat: float) -> float:
    value = 300.0 + lon + 2.0 * lat + 0.1 * lon * lon
    value += 0.1 * lon * lat + 0.1 * math.sqrt(abs(lon))
    value += (20.0 * math.sin(6.0 * lon * math.pi)
              + 20.0 * math.sin(2.0 * lon * math.pi)) * 2.0 / 3.0
    value += (20.0 * math.sin(lon * math.pi)
              + 40.0 * math.sin(lon / 3.0 * math.pi)) * 2.0 / 3.0
    value += (150.0 * math.sin(lon / 12.0 * math.pi)
              + 300.0 * math.sin(lon / 30.0 * math.pi)) * 2.0 / 3.0
    return value


def _outside_china(lon: float, lat: float) -> bool:
    return not (72.004 <= lon <= 137.8347 and 0.8293 <= lat <= 55.8271)


def wgs84_to_gcj02(lon: float, lat: float) -> tuple[float, float]:
    if _outside_china(lon, lat):
        return lon, lat
    dlat = _transform_lat(lon - 105.0, lat - 35.0)
    dlon = _transform_lon(lon - 105.0, lat - 35.0)
    radlat = lat / 180.0 * math.pi
    magic = math.sin(radlat)
    magic = 1.0 - GCJ_EE * magic * magic
    sqrtmagic = math.sqrt(magic)
    dlat = dlat * 180.0 / ((GCJ_A * (1.0 - GCJ_EE))
                           / (magic * sqrtmagic) * math.pi)
    dlon = dlon * 180.0 / (GCJ_A / sqrtmagic * math.cos(radlat) * math.pi)
    return lon + dlon, lat + dlat


def gcj02_to_wgs84(lon: float, lat: float) -> tuple[float, float]:
    """Invert the GCJ offset iteratively for sub-millimetre local round trips."""
    if _outside_china(lon, lat):
        return lon, lat
    wlon, wlat = lon, lat
    for _ in range(12):
        glon, glat = wgs84_to_gcj02(wlon, wlat)
        dlon, dlat = glon - lon, glat - lat
        wlon -= dlon
        wlat -= dlat
        if max(abs(dlon), abs(dlat)) < 1e-11:
            break
    return wlon, wlat


def gcj02_to_bd09(lon: float, lat: float) -> tuple[float, float]:
    z = math.sqrt(lon * lon + lat * lat) + 0.00002 * math.sin(lat * X_PI)
    theta = math.atan2(lat, lon) + 0.000003 * math.cos(lon * X_PI)
    return z * math.cos(theta) + 0.0065, z * math.sin(theta) + 0.006


def bd09_to_gcj02(lon: float, lat: float) -> tuple[float, float]:
    x, y = lon - 0.0065, lat - 0.006
    z = math.sqrt(x * x + y * y) - 0.00002 * math.sin(y * X_PI)
    theta = math.atan2(y, x) - 0.000003 * math.cos(x * X_PI)
    return z * math.cos(theta), z * math.sin(theta)


def _convert_mercator(x: float, y: float, coeff: tuple[float, ...]) -> tuple[float, float]:
    out_x = coeff[0] + coeff[1] * abs(x)
    factor = abs(y) / coeff[9]
    out_y = coeff[2]
    for power in range(1, 7):
        out_y += coeff[2 + power] * factor ** power
    return math.copysign(out_x, x), math.copysign(out_y, y)


def bd09_to_bd09mc(lon: float, lat: float) -> tuple[float, float]:
    coeff = LL2MC[-1]
    for band, candidate in zip(LL_BANDS, LL2MC):
        if lat >= band:
            coeff = candidate
            break
    if lat < 0:
        for band, candidate in zip(LL_BANDS, LL2MC):
            if lat <= -band:
                coeff = candidate
                break
    return _convert_mercator(lon, lat, coeff)


def bd09mc_to_bd09(x: float, y: float) -> tuple[float, float]:
    coeff = MC2LL[-1]
    for band, candidate in zip(MC_BANDS, MC2LL):
        if abs(y) >= band:
            coeff = candidate
            break
    return _convert_mercator(x, y, coeff)


def wgs84_to_bd09mc(lon: float, lat: float) -> tuple[float, float]:
    return bd09_to_bd09mc(*gcj02_to_bd09(*wgs84_to_gcj02(lon, lat)))


def bd09mc_to_wgs84(x: float, y: float) -> tuple[float, float]:
    return gcj02_to_wgs84(*bd09_to_gcj02(*bd09mc_to_bd09(x, y)))


def sdata_xy_to_wgs84(x: float, y: float) -> tuple[float, float]:
    """Convert sdata's integer hundredths of BD-09MC units to WGS84."""
    return bd09mc_to_wgs84(x / 100.0, y / 100.0)


def haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = phi2 - phi1
    dlambda = math.radians(lon2 - lon1)
    a = (math.sin(dphi / 2.0) ** 2
         + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2)
    return 2.0 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))
