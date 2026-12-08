"""
Lake surface water temperature, one whole-lake grid per day in one request:
GLSEA (NOAA GLERL ERDDAP), or NASA JPL MUR (NOAA CoastWatch ERDDAP) when
GLERL's server doesn't answer. Land cells come back NaN and stay null.
"""
from __future__ import annotations

import math
from urllib.parse import quote

GLSEA_CSV = 'https://apps.glerl.noaa.gov/erddap/griddap/GLSEA_ACSPO_GCS.csv'
MUR_CSV = 'https://coastwatch.pfeg.noaa.gov/erddap/griddap/jplMURSST41.csv'


def glsea_url(b: dict, stride: int = 8) -> str:
    q = f"sst[(last)][({b['south']}):{stride}:({b['north']})][({b['west']}):{stride}:({b['east']})]"
    return f'{GLSEA_CSV}?{quote(q, safe="()[]:,.-")}'


def mur_url(b: dict, stride: int = 10) -> str:
    q = f"analysed_sst[(last)][({b['south']}):{stride}:({b['north']})][({b['west']}):{stride}:({b['east']})]"
    return f'{MUR_CSV}?{quote(q, safe="()[]:,.-")}'


def parse_erddap_csv(csv: str) -> dict | None:
    """ERDDAP CSV (header row, units row, then time,latitude,longitude,value in °C) to a grid in °F."""
    rows = [line.split(',') for line in csv.strip().splitlines()[2:]]
    recs = []
    for c in rows:
        try:
            lat, lon = float(c[1]), float(c[2])
        except (IndexError, ValueError):
            continue
        try:
            sst = float(c[3]) if len(c) > 3 and c[3] not in ('', 'NaN') else math.nan
        except ValueError:
            sst = math.nan
        recs.append((c[0], lat, lon, sst))
    if len(recs) < 4:
        return None
    lats = sorted({r[1] for r in recs})
    lons = sorted({r[2] for r in recs})
    if len(lats) < 2 or len(lons) < 2:
        return None
    grid = {
        'time': recs[0][0], 'lat0': lats[0], 'lon0': lons[0],
        'dlat': (lats[-1] - lats[0]) / (len(lats) - 1), 'dlon': (lons[-1] - lons[0]) / (len(lons) - 1),
        'nx': len(lons), 'ny': len(lats), 'f': [None] * (len(lats) * len(lons)),
    }
    li = {v: i for i, v in enumerate(lats)}
    lo = {v: i for i, v in enumerate(lons)}
    for _, lat, lon, sst in recs:
        # Lake water is between about -1 and 35 °C; anything else is a fill value.
        if math.isnan(sst) or sst < -2 or sst > 40:
            continue
        grid['f'][li[lat] * grid['nx'] + lo[lon]] = round((sst * 1.8 + 32) * 10) / 10
    return grid if any(v is not None for v in grid['f']) else None


def fetch_temp(box: dict, fetch_text, log) -> dict | None:
    for name, url in (('GLSEA', glsea_url(box)), ('MUR', mur_url(box))):
        text = fetch_text(url, 45)
        grid = parse_erddap_csv(text) if text else None
        if grid:
            grid['source'] = name
            return grid
        log(f'{name}: {"no lake data" if text else "not downloaded"}')
    return None
