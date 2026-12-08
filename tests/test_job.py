"""
Tests with GRIB2 files made here to the published layout (Lambert conformal
2.5 km grids like NDFD and GLWU), since this test machine can't reach NOAA.

  python -m unittest discover -s tests
"""
import calendar
import gzip
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import eccodes

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forecast import job, temp  # noqa: E402

HOUR = 3_600_000
NOW = calendar.timegm((2026, 12, 8, 15, 23, 0)) * 1000       # 15:23 UTC
ISSUED = calendar.timegm((2026, 12, 8, 14, 0, 0)) * 1000


def lambert(values_fn, valid_ms, ref_ms, param, units_hint, lat1=41.0, lon1=-89.0, nx=230, ny=260, missing_fn=None, dx=2539.703):
    """One GRIB2 message on a 2.5 km Lambert grid (NDFD-like: LoV -95, Latin 25)."""
    gid = eccodes.codes_grib_new_from_samples('GRIB2')
    try:
        eccodes.codes_set(gid, 'gridDefinitionTemplateNumber', 30)
        eccodes.codes_set(gid, 'shapeOfTheEarth', 6)
        for k, v in [('Nx', nx), ('Ny', ny), ('latitudeOfFirstGridPointInDegrees', lat1),
                     ('longitudeOfFirstGridPointInDegrees', lon1 % 360), ('LaDInDegrees', 25.0),
                     ('LoVInDegrees', 265.0), ('Latin1InDegrees', 25.0), ('Latin2InDegrees', 25.0),
                     ('DxInMetres', dx), ('DyInMetres', dx),
                     ('iScansNegatively', 0), ('jScansPositively', 1)]:
            eccodes.codes_set(gid, k, v)
        eccodes.codes_set_values(gid, np.zeros(nx * ny))
        d, c, n = param
        eccodes.codes_set(gid, 'discipline', d)
        eccodes.codes_set(gid, 'parameterCategory', c)
        eccodes.codes_set(gid, 'parameterNumber', n)
        rt = calendar.timegm(time_tuple(ref_ms))
        eccodes.codes_set(gid, 'dataDate', int(fmt(ref_ms, '%Y%m%d')))
        eccodes.codes_set(gid, 'dataTime', int(fmt(ref_ms, '%H%M')))
        eccodes.codes_set(gid, 'stepUnits', 1)
        eccodes.codes_set(gid, 'forecastTime', int((valid_ms - ref_ms) // HOUR))
        lats = eccodes.codes_get_array(gid, 'latitudes')
        lons = eccodes.codes_get_array(gid, 'longitudes')
        lons = np.where(lons > 180, lons - 360, lons)
        vals = np.array([values_fn(a, b) for a, b in zip(lats, lons)], dtype=float)
        if missing_fn is not None:
            eccodes.codes_set(gid, 'bitmapPresent', 1)
            eccodes.codes_set(gid, 'missingValue', 9999)
            mask = np.array([missing_fn(a, b) for a, b in zip(lats, lons)])
            vals[mask] = 9999
        eccodes.codes_set_values(gid, vals)
        assert rt  # silence
        return eccodes.codes_get_message(gid)
    finally:
        eccodes.codes_release(gid)


def time_tuple(ms):
    import time
    return time.gmtime(ms / 1000)


def fmt(ms, f):
    import time
    return time.strftime(f, time.gmtime(ms / 1000))


LAKE_ONLY = [l for l in job.load_lattices(str(ROOT / 'forecast' / 'lattices.json')) if l.region == 'lake-michigan']

# Forecast times like NDFD: hourly first, then 3-hourly (shortened for the test).
TIMES = [ISSUED + h * HOUR for h in [2, 3, 4, 5, 6, 9, 12]]


def wind_kt_at(lat, lon, valid):  # a smooth made-up field, m/s
    return 5.0 + (lat - 41) * 0.5 + (valid - ISSUED) / HOUR * 0.1


def build_files(include_glwu=True, filler_zero_green_bay=True, wave_units='m'):
    files = {}

    def ndfd(element, param, fn, missing=None):
        msgs = b''.join(lambert(lambda a, b, t=t: fn(a, b, t), t, ISSUED, param, '', missing_fn=missing) for t in TIMES)
        files[job.ndfd_url('crgrlake', 'VP.001-003', element)] = msgs

    ndfd('wspd', (0, 2, 1), wind_kt_at)
    # The NWS files carry a WMO bulletin header in front of each GRIB message.
    k = job.ndfd_url('crgrlake', 'VP.001-003', 'wspd')
    files[k] = b''.join(b'\x01\r\r\n123\r\r\nYCUZ98 KWBN 081448\r\r\n' + b'GRIB' + m
                        for m in files[k].split(b'GRIB')[1:])
    ndfd('wgust', (0, 2, 22), lambda a, b, t: wind_kt_at(a, b, t) + 3)
    ndfd('wdir', (0, 2, 0), lambda a, b, t: 350.0 if b < -87 else 10.0)

    def green_bay(a, b):
        return a > 44.5 and b < -87.4

    def wave(a, b, t):
        return 0.0 if (filler_zero_green_bay and green_bay(a, b)) else 1.0 + (t - ISSUED) / HOUR * 0.05
    ndfd('waveh', (10, 0, 5), wave)
    if include_glwu:
        cycle = calendar.timegm((2026, 12, 8, 13, 0, 0)) * 1000
        msgs = b''
        for h in range(0, 30):
            t = cycle + h * HOUR
            msgs += lambert(lambda a, b: 4.0, t, cycle, (10, 0, 11), '')
            msgs += lambert(lambda a, b: 200.0, t, cycle, (10, 0, 10), '')
            msgs += lambert(lambda a, b: 9.0, t, cycle, (10, 0, 3), '')   # wave height: not used
        files[job.glwu_urls('20261208', 13)[0]] = msgs
    return files


class FakeNet:
    def __init__(self, files):
        self.files = files
        self.asked = []

    def __call__(self, url, timeout):
        self.asked.append(url)
        return self.files.get(url)


def run(files, prev=None, temp_grid=None):
    net = FakeNet(files)
    logs = []
    res = job.run(LAKE_ONLY, net, get_previous=lambda r: prev, fetch_temp=lambda l: temp_grid,
                  now_ms=NOW, log=logs.append)
    return res[0], net, logs


def reading(file, cell_index, hour, key, k):
    v = file[key][cell_index * file['hours'] + hour]
    return None if v is None else v / k


class ForecastJobTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = build_files()
        cls.res, cls.net, cls.logs = run(cls.files)
        cls.file = cls.res['file']

    def test_format_matches_app(self):
        f = self.file
        self.assertEqual(f['f'], 'navcore-wx/1')
        self.assertEqual(f['region'], 'lake-michigan')
        self.assertEqual(f['start'], '2026-12-08T15:00:00.000Z')
        self.assertEqual(f['hours'], 168)
        n = len(f['cells']) * f['hours']
        for k in ['windKt10', 'windFrom', 'gustKt10', 'waveFt10', 'wavePeriod10', 'waveFrom']:
            self.assertEqual(len(f[k]), n, k)
        self.assertEqual(len(f['cells']), 217)       # every Lake Michigan point is inside the test grid
        self.assertEqual(f['updated'][0], '2026-12-08T14:00:00.000Z')

    def test_wind_converted_to_knots_and_held_between_times(self):
        f = self.file
        i = 0
        lat, lon = LAKE_ONLY[0].coordinate(f['cells'][i])
        # Hour 0 = 15:00 = ISSUED+1h: before the first forecast time (16:00), within the 1 h lead-in.
        first = wind_kt_at(lat, lon, TIMES[0]) * 1.943844
        self.assertAlmostEqual(reading(f, i, 0, 'windKt10', 10), first, delta=0.2)
        self.assertAlmostEqual(reading(f, i, 1, 'windKt10', 10), first, delta=0.2)    # 16:00
        # 3-hourly part: 20:00 (ISSUED+6) holds through 22:00, then 23:00 (ISSUED+9).
        at6 = wind_kt_at(lat, lon, ISSUED + 6 * HOUR) * 1.943844
        at9 = wind_kt_at(lat, lon, ISSUED + 9 * HOUR) * 1.943844
        self.assertAlmostEqual(reading(f, i, 5, 'windKt10', 10), at6, delta=0.2)
        self.assertAlmostEqual(reading(f, i, 7, 'windKt10', 10), at6, delta=0.2)
        self.assertAlmostEqual(reading(f, i, 8, 'windKt10', 10), at9, delta=0.2)
        # After the last forecast time (02:00 = ISSUED+12) holds 1 h only, then nothing.
        self.assertIsNotNone(reading(f, i, 11, 'windKt10', 10))
        self.assertIsNone(reading(f, i, 12, 'windKt10', 10))
        self.assertIsNone(reading(f, i, 100, 'windKt10', 10))

    def test_gust_and_direction(self):
        f = self.file
        self.assertAlmostEqual(reading(f, 0, 1, 'gustKt10', 10) - reading(f, 0, 1, 'windKt10', 10), 3 * 1.943844, delta=0.2)
        dirs = {f['windFrom'][i * 168 + 1] for i in range(len(f['cells']))}
        self.assertEqual(dirs, {350, 10})

    def test_waves_in_feet_with_period_and_direction_only_where_height(self):
        f = self.file
        lat_of = lambda i: LAKE_ONLY[0].coordinate(f['cells'][i])
        open_lake = next(i for i in range(len(f['cells'])) if lat_of(i)[1] > -87.2)
        self.assertAlmostEqual(reading(f, open_lake, 1, 'waveFt10', 10), (1.0 + 2 * 0.05) * 3.28084, delta=0.06)
        self.assertEqual(reading(f, open_lake, 1, 'wavePeriod10', 10), 4.0)
        self.assertEqual(reading(f, open_lake, 1, 'waveFrom', 1), 200)
        # GLWU height (9 m in the test file) is never used.
        self.assertTrue(all(v is None or v < 100 for v in f["waveFt10"]))

    def test_green_bay_filler_zero_is_no_wave_forecast(self):
        f = self.file
        gb = [i for i in range(len(f['cells'])) if (lambda c: c[0] > 44.6 and c[1] < -87.5)(LAKE_ONLY[0].coordinate(f['cells'][i]))]
        self.assertTrue(gb)
        for i in gb:
            row = slice(i * 168, (i + 1) * 168)
            self.assertTrue(all(v is None for v in f['waveFt10'][row]))
            self.assertTrue(all(v is None for v in f['wavePeriod10'][row]))
            self.assertIsNotNone(f['windKt10'][i * 168 + 1])     # wind still there

    def test_glwu_newest_cycle_first_and_today_first(self):
        glwu = [u for u in self.net.asked if 'glwu' in u]
        self.assertIn('t13z', glwu[0])        # 19z not run yet at 15:23
        self.assertIn('glwu.20261208', glwu[0])

    def test_without_glwu_period_left_out_not_guessed(self):
        res, _, logs = run(build_files(include_glwu=False))
        f = res['file']
        self.assertTrue(all(v is None for v in f['wavePeriod10']))
        self.assertTrue(any(v is not None for v in f['waveFt10']))
        self.assertTrue(any('GLWU' in l for l in logs))
        self.assertNotIn('Great Lakes Wave', f['source'])

    def test_no_wind_means_no_file(self):
        files = {k: v for k, v in build_files().items() if 'wspd' not in k}
        res, _, _ = run(files)
        self.assertIsNone(res['file'])
        self.assertEqual(res['summary']['withWind'], 0)

    def test_unknown_units_left_out(self):
        f = job.Field(valid_ms=0, ref_ms=0, short_name='x', param=(0, 0, 0), units='furlongs', values=np.zeros(1), grid_key='g')
        self.assertIsNone(job.convert(f, 'knots'))
        f.units = 'm s**-1'
        self.assertAlmostEqual(job.convert(f, 'knots'), 1.943844)

    def test_sectors_overlap_first_with_data_wins(self):
        files = build_files()
        # Eastern sector: a different grid further east with 99 m/s wind everywhere.
        files[job.ndfd_url('ergrlake', 'VP.001-003', 'wspd')] = b''.join(
            lambert(lambda a, b: 99.0, t, ISSUED, (0, 2, 1), '', lat1=40.5, lon1=-87.0) for t in TIMES)
        res, _, _ = run(files)
        self.assertTrue(all(v is None or v < 500 for v in res['file']['windKt10']))   # central sector kept

    def test_conus_grid_preferred_and_5km_grid_matched(self):
        files = build_files()
        # A coarser (5 km) whole-country grid with 20 m/s everywhere: used instead of the sectors,
        # and every point still finds a grid point (half a 5 km cell's diagonal is 3.6 km).
        files[job.ndfd_url('conus', 'VP.001-003', 'wspd')] = b''.join(
            lambert(lambda a, b: 20.0, t, ISSUED, (0, 2, 1), '', nx=120, ny=130, dx=5079.406) for t in TIMES)
        res, net, _ = run(files)
        f = res['file']
        self.assertEqual(len(f['cells']), 217)
        self.assertAlmostEqual(reading(f, 0, 1, 'windKt10', 10), 20 * 1.943844, delta=0.1)
        self.assertNotIn(job.ndfd_url('crgrlake', 'VP.001-003', 'wspd'), net.asked)
        self.assertIn(job.ndfd_url('crgrlake', 'VP.001-003', 'wdir'), net.asked)   # no CONUS wdir: fallback

    def test_missing_late_gusts_not_a_problem(self):
        res, _, _ = run(build_files())
        self.assertFalse(any('wgust' in p for p in res['problems']))
        self.assertTrue(any('VP.004-007 wspd' in p for p in res['problems']))   # test files have days 1-3 only

    def test_water_temperature_reused_for_12_hours(self):
        tgrid = {'time': 't', 'source': 'GLSEA', 'lat0': 41, 'lon0': -88, 'dlat': 1, 'dlon': 1, 'nx': 2, 'ny': 2, 'f': [40, 41, 42, None]}
        prev = gzip.compress(json.dumps({'temp': tgrid, 'tempFetchedAt': NOW - 5 * HOUR}).encode())
        res, _, _ = run(build_files(), prev=prev, temp_grid=None)
        self.assertEqual(res['file']['temp'], tgrid)
        self.assertEqual(res['file']['tempFetchedAt'], NOW - 5 * HOUR)
        old = gzip.compress(json.dumps({'temp': tgrid, 'tempFetchedAt': NOW - 100 * HOUR}).encode())
        res, _, _ = run(build_files(), prev=old, temp_grid=None)
        self.assertIsNone(res['file']['temp'])           # over 3 days old: dropped

    def test_lattices(self):
        lats = job.load_lattices(str(ROOT / 'forecast' / 'lattices.json'))
        self.assertEqual([l.region for l in lats], ['lake-michigan', 'lake-superior', 'lake-huron', 'lake-erie', 'lake-ontario'])
        for l in lats:
            self.assertTrue(l.cells)
            self.assertTrue(all(0 <= c < l.nx * l.ny for c in l.cells))


class TempTest(unittest.TestCase):
    def test_parse_erddap(self):
        csv = 'time,latitude,longitude,sst\nUTC,degrees_north,degrees_east,degree_C\n' \
              '2026-12-07T12:00:00Z,42.0,-87.0,5.0\n2026-12-07T12:00:00Z,42.0,-86.9,NaN\n' \
              '2026-12-07T12:00:00Z,42.1,-87.0,6.0\n2026-12-07T12:00:00Z,42.1,-86.9,-999\n'
        g = temp.parse_erddap_csv(csv)
        self.assertEqual(g['f'], [41.0, None, 42.8, None])
        self.assertEqual((g['nx'], g['ny']), (2, 2))

    def test_url(self):
        u = temp.glsea_url({'south': 41.6, 'north': 46.25, 'west': -88.1, 'east': -84.7})
        self.assertIn('sst[(last)][(41.6):8:(46.25)][(-88.1):8:(-84.7)]', u)


if __name__ == '__main__':
    unittest.main()
