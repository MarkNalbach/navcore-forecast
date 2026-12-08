"""
NavCore forecast job: one forecast file per Great Lake, built from whole-region
NOAA forecast grids. Every run rebuilds every lake from the newest files, so
no point is ever older than the forecast NOAA last issued.

Sources (all public NOAA data):
  * Wind speed, gusts, wind direction and wave height: the official National
    Weather Service forecast (National Digital Forecast Database, NDFD), the
    same forecast weather.gov shows. Central and Eastern Great Lakes sectors.
  * Wave period and wave direction: NOAA's Great Lakes Wave model (GLWU).
    NDFD has no period or direction. Used only where and when NDFD has a wave
    height, so the app never shows a period without the official height.
  * Water temperature: GLSEA (NOAA GLERL), NASA MUR as a backup (see temp.py).

Output, per lake: weather/<region>.json (gzip), format navcore-wx/1, read by
the app's src/weather/forecastField.ts. Missing values stay null: nothing is
filled in or guessed, except that the first forecast value also stands for at
most the one hour before it (so the map isn't blank between the top of the
hour and NOAA's first forecast time).
"""
from __future__ import annotations

import gzip
import json
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np

from .grib import Field, Grid, nearest_index, read_fields

HOUR_MS = 3_600_000
FORECAST_FORMAT = 'navcore-wx/1'
FORECAST_HOURS = 168
#: A value holds until the next forecast time, but never longer than this.
MAX_HOLD_HOURS = 6
#: Hours before NDFD's first forecast time that may use that first value.
LEAD_IN_HOURS = 1
#: Match a lake sample point to a grid point at most this far away: at least
#: this, and at least 0.75 grid spacings (just over half a cell's diagonal).
MAX_MATCH_KM = 3.0
#: Reuse the last water temperature for this long before asking again.
TEMP_REFRESH_HOURS = 12
TEMP_KEEP_HOURS = 72

NDFD_BASE = 'https://tgftp.nws.noaa.gov/SL.us008001/ST.opnl/DF.gr2/DC.ndfd'
#: The whole-country grid covers every lake; the Great Lakes sectors are the
#: fallback if a CONUS file can't be downloaded (they don't reach western Superior).
NDFD_SOURCES = [['conus'], ['crgrlake', 'ergrlake']]
NDFD_PERIODS = ['VP.001-003', 'VP.004-007']      # days 1-3, days 4-7
NDFD_ELEMENTS = {'wind': 'wspd', 'gust': 'wgust', 'windFrom': 'wdir', 'wave': 'waveh'}

GLWU_FILTER = 'https://nomads.ncep.noaa.gov/cgi-bin/filter_glwu.pl'
GLWU_FILES = 'https://nomads.ncep.noaa.gov/pub/data/nccf/com/glwu/prod'
GLWU_CYCLES = [19, 13, 7, 1]

USER_AGENT = 'NavCore Marine forecast job (applorers@gmail.com)'

KNOTS = {'m s**-1': 1.943844, 'm/s': 1.943844, 'm s-1': 1.943844, 'knots': 1.0, 'kt': 1.0, 'kts': 1.0}
FEET = {'m': 3.28084}
DEGREES = {'degree true', 'deg', 'degrees', 'degree', 'degree_true', 'deg true'}
SECONDS = {'s', 'sec', 'seconds'}


def ndfd_url(sector: str, period: str, element: str) -> str:
    return f'{NDFD_BASE}/AR.{sector}/{period}/ds.{element}.bin'


def glwu_urls(day: str, cycle: int) -> list[str]:
    """Only period and direction (small), then the whole file if the filter is down."""
    name = f'glwu.grlc_2p5km.t{cycle:02d}z.grib2'
    return [
        f'{GLWU_FILTER}?dir=%2Fglwu.{day}&file={name}&var_PERPW=on&var_DIRPW=on&lev_surface=on',
        f'{GLWU_FILES}/glwu.{day}/{name}',
    ]


# ---------------------------------------------------------------- lattices

@dataclass
class Lattice:
    region: str
    lat0: float
    lon0: float
    dlat: float
    dlon: float
    nx: int
    ny: int
    cells: list[int]

    def coordinate(self, cell: int) -> tuple[float, float]:
        return (round(self.lat0 + (cell // self.nx) * self.dlat, 4), round(self.lon0 + (cell % self.nx) * self.dlon, 4))

    @property
    def box(self) -> dict:
        return {'south': self.lat0, 'west': self.lon0,
                'north': round(self.lat0 + (self.ny - 1) * self.dlat, 3),
                'east': round(self.lon0 + (self.nx - 1) * self.dlon, 3)}


def load_lattices(path: str) -> list[Lattice]:
    with open(path, encoding='utf-8') as f:
        return [Lattice(**d) for d in json.load(f)]


# ---------------------------------------------------------------- sampling

class Sampler:
    """Values of grid fields at one lake's sample points (nearest grid point with data)."""

    def __init__(self, grids: dict[str, Grid], points: list[tuple[float, float]]):
        self.grids = grids
        self.points = points
        self._idx: dict[str, list[list[int]]] = {}

    def _index(self, key: str) -> list[list[int]]:
        idx = self._idx.get(key)
        if idx is None:
            g = self.grids[key]
            max_km = max(MAX_MATCH_KM, 0.75 * g.dx_km)
            # Search only the grid points near this lake (grids cover far more).
            la = np.array([p[0] for p in self.points]); lo = np.array([p[1] for p in self.points])
            near = np.nonzero((g.lats >= la.min() - 0.1) & (g.lats <= la.max() + 0.1)
                              & (g.lons >= lo.min() - 0.15) & (g.lons <= lo.max() + 0.15))[0]
            if near.size == 0:
                idx = [[] for _ in self.points]
            else:
                sub = Grid(g.lats[near], g.lons[near])
                idx = [[int(near[i]) for i in nearest_index(sub, a, b, max_km)] for a, b in self.points]
            self._idx[key] = idx
        return idx

    def sample(self, key: str, values: np.ndarray) -> np.ndarray:
        out = np.full(len(self.points), np.nan)
        for p, cands in enumerate(self._index(key)):
            for i in cands:
                v = values[i]
                if not math.isnan(v):
                    out[p] = v
                    break
        return out


def convert(f: Field, quantity: str) -> float | None:
    """Factor to the app's unit, or None for a unit we don't know (left out rather than guessed)."""
    u = f.units.strip().lower()
    if quantity == 'knots':
        return KNOTS.get(f.units.strip()) or KNOTS.get(u)
    if quantity == 'feet':
        return FEET.get(u)
    if quantity == 'degrees':
        return 1.0 if u in DEGREES else None
    if quantity == 'seconds':
        return 1.0 if u in SECONDS else None
    return None


@dataclass
class Series:
    """One element at the sample points: forecast times and values (points x times)."""
    times: list[int] = field(default_factory=list)
    values: list[np.ndarray] = field(default_factory=list)
    issued_ms: int = 0
    unknown_units: set = field(default_factory=set)


def merge_series(fields: Iterable[Field], lake: int, quantity: str) -> Series:
    """
    Fields of one element from any sectors and periods. For each forecast time,
    a point takes the first sector that has a value there (sectors overlap).
    """
    by_time: dict[int, np.ndarray] = {}
    s = Series()
    for f in fields:
        k = convert(f, quantity)
        if k is None:
            s.unknown_units.add(f.units)
            continue
        vals = f.values[lake] * k
        cur = by_time.get(f.valid_ms)
        if cur is None:
            by_time[f.valid_ms] = vals
        else:
            gap = np.isnan(cur)
            cur[gap] = vals[gap]
        s.issued_ms = max(s.issued_ms, f.ref_ms)
    for t in sorted(by_time):
        s.times.append(t)
        s.values.append(by_time[t])
    return s


def hourly_held(s: Series, start_ms: int, hours: int, n_points: int) -> np.ndarray:
    """
    NDFD values on the hour grid: each value holds from its forecast time until
    the next one (at most MAX_HOLD_HOURS), like the weather.gov gridpoint data.
    """
    out = np.full((n_points, hours), np.nan)
    if not s.times:
        return out
    for i, t in enumerate(s.times):
        nxt = s.times[i + 1] if i + 1 < len(s.times) else t + HOUR_MS
        end = min(nxt, t + MAX_HOLD_HOURS * HOUR_MS)
        first = t - LEAD_IN_HOURS * HOUR_MS if i == 0 else t
        h0 = max(0, math.ceil((first - start_ms) / HOUR_MS))
        h1 = min(hours, math.ceil((end - start_ms) / HOUR_MS))
        for h in range(h0, h1):
            col = out[:, h]
            gap = np.isnan(col)
            col[gap] = s.values[i][gap]
    return out


def hourly_exact(s: Series, start_ms: int, hours: int, n_points: int) -> np.ndarray:
    """Model output on the hour grid: only hours the model has (GLWU is hourly)."""
    out = np.full((n_points, hours), np.nan)
    for t, v in zip(s.times, s.values):
        if (t - start_ms) % HOUR_MS:
            continue
        h = (t - start_ms) // HOUR_MS
        if 0 <= h < hours:
            out[:, h] = v
    return out


def drop_filler_waves(wave: np.ndarray) -> np.ndarray:
    """
    Some offices publish 0 for the whole period where they don't forecast
    waves (Green Bay). A point whose every wave value is exactly 0 has no wave
    forecast, not a week of flat calm.
    """
    w = wave.copy()
    has = ~np.isnan(w)
    for p in range(w.shape[0]):
        if has[p].any() and np.all(w[p, has[p]] == 0.0):
            w[p, :] = np.nan
    return w


# ---------------------------------------------------------------- output

def scaled(arr: np.ndarray, k: float) -> list:
    return [None if math.isnan(v) else int(round(v * k)) for v in arr.tolist()]


def iso(ms: int) -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%S.000Z', time.gmtime(ms / 1000))


def build_file(lat: Lattice, start_ms: int, now_ms: int, arrays: dict[str, np.ndarray], issued_ms: int,
               temp: dict | None, has_glwu: bool) -> dict:
    """navcore-wx/1 for one lake. A sample point is listed when it has any wind forecast."""
    wind = arrays['wind']
    keep = [p for p in range(len(lat.cells)) if not np.all(np.isnan(wind[p]))]
    out = {
        'f': FORECAST_FORMAT, 'region': lat.region, 'generatedAt': iso(now_ms), 'start': iso(start_ms),
        'hours': FORECAST_HOURS,
        'lattice': {'lat0': lat.lat0, 'lon0': lat.lon0, 'dlat': lat.dlat, 'dlon': lat.dlon, 'nx': lat.nx, 'ny': lat.ny},
        'cells': [lat.cells[p] for p in keep],
        'updated': [iso(issued_ms) if issued_ms else None for _ in keep],
    }
    for key, src, k in [('windKt10', 'wind', 10), ('windFrom', 'windFrom', 1), ('gustKt10', 'gust', 10),
                        ('waveFt10', 'wave', 10), ('wavePeriod10', 'period', 10), ('waveFrom', 'waveFrom', 1)]:
        a = arrays[src]
        vals: list = []
        for p in keep:
            vals.extend(scaled(a[p], k))
        out[key] = vals
    out['temp'] = temp
    parts = ['NOAA National Weather Service forecast grids (NDFD)']
    if has_glwu:
        parts.append('wave period and direction from the NOAA Great Lakes Wave model (GLWU)')
    if temp:
        parts.append('MUR sea surface temperature (NASA JPL)' if temp.get('source') == 'MUR'
                     else 'GLSEA lake surface temperature (NOAA GLERL)')
    out['source'] = '; '.join(parts)
    return out


def gzip_json(value) -> bytes:
    return gzip.compress(json.dumps(value, separators=(',', ':')).encode('utf-8'), mtime=0)


def gunzip_json(data: bytes | None):
    if not data:
        return None
    try:
        raw = gzip.decompress(data) if data[:2] == b'\x1f\x8b' else data
        return json.loads(raw.decode('utf-8'))
    except Exception:
        return None


# ---------------------------------------------------------------- the job

Fetch = Callable[[str, float], bytes | None]   # url, timeout seconds -> body, or None on failure


def is_grib(data: bytes | None) -> bool:
    """GRIB data, possibly behind a WMO bulletin header (the NWS files have one per message)."""
    return bool(data) and b'GRIB' in data[:4096]


def latest_glwu(fetch: Fetch, now_ms: int, log) -> tuple[bytes | None, str | None]:
    """Newest GLWU cycle that is on the server (today's, then yesterday's)."""
    for back in (0, 1):
        day_ms = now_ms - back * 86_400_000
        day = time.strftime('%Y%m%d', time.gmtime(day_ms / 1000))
        for cycle in GLWU_CYCLES:
            cycle_ms = (day_ms // 86_400_000) * 86_400_000 + cycle * HOUR_MS
            if cycle_ms > now_ms:
                continue
            for url in glwu_urls(day, cycle):
                data = fetch(url, 300)
                if is_grib(data):
                    return data, f'{day} {cycle:02d}z'
            log(f'GLWU {day} {cycle:02d}z: not available')
    return None, None


def run(lattices: list[Lattice], fetch: Fetch, get_previous: Callable[[str], bytes | None],
        fetch_temp: Callable[[Lattice], dict | None], now_ms: int | None = None, log=print) -> list[dict]:
    """
    Builds every lake's file. Returns one result per lake:
    {'region', 'file' (dict or None when the lake has no wind forecast), 'summary'}.
    """
    now_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    start_ms = (now_ms // HOUR_MS) * HOUR_MS
    grids: dict[str, Grid] = {}

    samplers = [Sampler(grids, [lat.coordinate(c) for c in lat.cells]) for lat in lattices]

    def sample(key, values):
        return [sm.sample(key, values) for sm in samplers]

    # 1. NDFD: 4 elements x 2 periods, from the CONUS grid (or the two Great Lakes sectors).
    ndfd: dict[str, list[Field]] = {k: [] for k in NDFD_ELEMENTS}
    problems: list[str] = []
    details: list[str] = []
    for key, element in NDFD_ELEMENTS.items():
        for period in NDFD_PERIODS:
            got = False
            for group in NDFD_SOURCES:
                for sector in group:
                    url = ndfd_url(sector, period, element)
                    data = fetch(url, 180)
                    if not is_grib(data):
                        details.append(f'NDFD {sector} {period} {element}: not on the server')
                        continue
                    try:
                        fs = read_fields(data, grids, sample)
                        ndfd[key].extend(fs)
                        got = True
                        details.append(f'NDFD {sector} {period} {element}: {len(fs)} times, {len(data) // 1024} KB, '
                                       f'units {sorted({f.units for f in fs})}')
                    except Exception as e:  # a damaged file shouldn't stop the others
                        problems.append(f'NDFD {sector} {period} {element}: {e}')
                    del data
                if got:
                    break
            # NOAA posts gusts for days 1-3 only; anything else missing is a problem.
            if not got and not (element == 'wgust' and period != NDFD_PERIODS[0]):
                problems.append(f'NDFD {period} {element}: not downloaded')

    # 2. GLWU wave period and direction (one file, all lakes).
    glwu_data, glwu_cycle = latest_glwu(fetch, now_ms, log)
    has_glwu = bool(glwu_data)
    glwu: dict[str, list[Field]] = {'period': [], 'waveFrom': []}
    if glwu_data:
        try:
            for f in read_fields(glwu_data, grids, sample):
                # GRIB2 table 4.2-10-0: 10/0/11 primary wave mean period, 10/0/10 primary wave direction.
                if f.param == (10, 0, 11):
                    glwu['period'].append(f)
                elif f.param == (10, 0, 10):
                    glwu['waveFrom'].append(f)
            details.append(f'GLWU {glwu_cycle}: {len(glwu_data) // 1024} KB, {len(glwu["period"])} period and '
                           f'{len(glwu["waveFrom"])} direction times')
        except Exception as e:
            problems.append(f'GLWU: {e}')
    else:
        problems.append('GLWU: no cycle available (wave period and direction left out)')
    glwu_data = None
    for g in grids.values():
        details.append(f'grid {"x".join(map(str, g.shape))}, {g.dx_km:.2f} km, lat {g.lat_min:.2f}..{g.lat_max:.2f}, '
                       f'lon {g.lon_min:.2f}..{g.lon_max:.2f}')
    for p in problems + details:
        log(p)

    results = []
    for li, lat in enumerate(lattices):
        points = samplers[li].points
        n = len(points)
        series = {
            'wind': merge_series(ndfd['wind'], li, 'knots'),
            'gust': merge_series(ndfd['gust'], li, 'knots'),
            'windFrom': merge_series(ndfd['windFrom'], li, 'degrees'),
            'wave': merge_series(ndfd['wave'], li, 'feet'),
        }
        arrays = {k: hourly_held(s, start_ms, FORECAST_HOURS, n) for k, s in series.items()}
        arrays['wave'] = drop_filler_waves(arrays['wave'])
        per = merge_series(glwu['period'], li, 'seconds')
        dirn = merge_series(glwu['waveFrom'], li, 'degrees')
        no_wave = np.isnan(arrays['wave'])
        arrays['period'] = hourly_exact(per, start_ms, FORECAST_HOURS, n)
        arrays['waveFrom'] = hourly_exact(dirn, start_ms, FORECAST_HOURS, n)
        arrays['period'][no_wave] = np.nan
        arrays['waveFrom'][no_wave] = np.nan
        for k, s in list(series.items()) + [('period', per), ('waveFrom', dirn)]:
            if s.unknown_units:
                msg = f'{k}: unknown units {sorted(s.unknown_units)}, left out'
                if msg not in problems:
                    problems.append(msg)
                    log(msg)

        # Water temperature: reuse the last one for 12 h, then ask again.
        prev = gunzip_json(get_previous(lat.region))
        temp = None
        prev_temp, prev_at = (prev or {}).get('temp'), (prev or {}).get('tempFetchedAt', 0)
        if prev_temp and now_ms - prev_at < TEMP_REFRESH_HOURS * HOUR_MS:
            temp, temp_at = prev_temp, prev_at
        else:
            temp = fetch_temp(lat)
            temp_at = now_ms if temp else prev_at
            if not temp and prev_temp and now_ms - prev_at < TEMP_KEEP_HOURS * HOUR_MS:
                temp = prev_temp   # both sources down: keep the last one for up to 3 days

        issued = series['wind'].issued_ms
        has_wind = any(not np.all(np.isnan(arrays['wind'][p])) for p in range(n))
        file = build_file(lat, start_ms, now_ms, arrays, issued, temp, has_glwu) if has_wind else None
        if file is not None:
            file['tempFetchedAt'] = temp_at
        def count(a):
            return int(sum(1 for p in range(n) if not np.all(np.isnan(a[p]))))
        def last_hour(a):
            cols = np.nonzero(~np.all(np.isnan(a), axis=0))[0]
            return int(cols[-1]) if cols.size else -1
        summary = {
            'region': lat.region, 'points': n, 'withWind': count(arrays['wind']), 'withGust': count(arrays['gust']),
            'withWaves': count(arrays['wave']), 'withPeriod': count(arrays['period']),
            'lastWindHour': last_hour(arrays['wind']), 'lastWaveHour': last_hour(arrays['wave']),
            'issued': iso(issued) if issued else None, 'glwuCycle': glwu_cycle,
            'temp': (temp or {}).get('source', 'GLSEA') if temp else None,
            'noWind': [points[p] for p in range(n) if np.all(np.isnan(arrays['wind'][p]))],
        }
        results.append({'region': lat.region, 'file': file, 'summary': summary, 'problems': problems, 'details': details})
    return results
