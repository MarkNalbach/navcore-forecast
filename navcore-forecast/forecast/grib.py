"""
Reading GRIB2 forecast files with ecCodes (ECMWF, Apache 2.0).

Each message is one field (one element at one valid time) on a grid. We only
need, for each lake sample point, the value at the nearest grid point, so the
grid's coordinates are matched to the sample points once per grid and reused
for every message on it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import eccodes

MISSING = 1.0e20
EARTH_KM = 6371.0


@dataclass
class Field:
    valid_ms: int        # valid time, ms since 1970 (UTC)
    ref_ms: int          # when the forecast was issued (reference time)
    short_name: str
    param: tuple         # (discipline, parameterCategory, parameterNumber)
    units: str
    values: np.ndarray   # float64, NaN = no data (land, outside the sector, not forecast)
    grid_key: str


@dataclass
class Grid:
    lats: np.ndarray
    lons: np.ndarray
    lat_min: float = field(init=False)
    lat_max: float = field(init=False)
    lon_min: float = field(init=False)
    lon_max: float = field(init=False)

    def __post_init__(self):
        self.lat_min, self.lat_max = float(np.min(self.lats)), float(np.max(self.lats))
        self.lon_min, self.lon_max = float(np.min(self.lons)), float(np.max(self.lons))


def _ms(date: int, time: int) -> int:
    """GRIB date (YYYYMMDD) and time (HHMM) to ms since 1970, UTC."""
    import calendar
    y, mo, d = date // 10000, (date // 100) % 100, date % 100
    h, mi = time // 100, time % 100
    return calendar.timegm((y, mo, d, h, mi, 0)) * 1000


def read_fields(data: bytes, grids: dict[str, Grid]) -> list[Field]:
    """All messages in a GRIB2 file. New grids are added to `grids`."""
    out: list[Field] = []
    pos = 0
    while True:
        start = data.find(b'GRIB', pos)
        if start < 0:
            break
        # GRIB2: total length is octets 9-16 of section 0.
        if len(data) < start + 16 or data[start + 7] != 2:
            pos = start + 4
            continue
        length = int.from_bytes(data[start + 8:start + 16], 'big')
        msg = data[start:start + length]
        pos = start + max(length, 4)
        gid = eccodes.codes_new_from_message(msg)
        try:
            lon_lat_key = eccodes.codes_get(gid, 'md5GridSection')
            if lon_lat_key not in grids:
                lats = eccodes.codes_get_array(gid, 'latitudes').astype(np.float64)
                lons = eccodes.codes_get_array(gid, 'longitudes').astype(np.float64)
                lons = np.where(lons > 180.0, lons - 360.0, lons)
                grids[lon_lat_key] = Grid(lats, lons)
            eccodes.codes_set(gid, 'missingValue', MISSING)
            vals = eccodes.codes_get_values(gid).astype(np.float64)
            vals[vals >= MISSING * 0.99] = np.nan
            out.append(Field(
                valid_ms=_ms(eccodes.codes_get(gid, 'validityDate'), eccodes.codes_get(gid, 'validityTime')),
                ref_ms=_ms(eccodes.codes_get(gid, 'dataDate'), eccodes.codes_get(gid, 'dataTime')),
                short_name=str(eccodes.codes_get(gid, 'shortName')),
                param=(eccodes.codes_get(gid, 'discipline'), eccodes.codes_get(gid, 'parameterCategory'),
                       eccodes.codes_get(gid, 'parameterNumber')),
                units=str(eccodes.codes_get(gid, 'units')),
                values=vals,
                grid_key=lon_lat_key,
            ))
        finally:
            eccodes.codes_release(gid)
    return out


def nearest_index(grid: Grid, lat: float, lon: float, max_km: float, k: int = 4) -> list[int]:
    """Up to k grid points within max_km of (lat, lon), nearest first."""
    pad = max_km / 111.0
    if not (grid.lat_min - pad <= lat <= grid.lat_max + pad and grid.lon_min - pad * 2 <= lon <= grid.lon_max + pad * 2):
        return []
    sel = np.nonzero((np.abs(grid.lats - lat) <= pad) & (np.abs(grid.lons - lon) <= pad / max(0.2, math.cos(math.radians(lat)))))[0]
    if sel.size == 0:
        return []
    dy = (grid.lats[sel] - lat) * math.pi / 180.0 * EARTH_KM
    dx = (grid.lons[sel] - lon) * math.pi / 180.0 * EARTH_KM * math.cos(math.radians(lat))
    d = np.hypot(dx, dy)
    order = np.argsort(d)
    return [int(sel[i]) for i in order[:k] if d[i] <= max_km]
