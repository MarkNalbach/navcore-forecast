"""
Make the forecast sample points (one lattice per lake) from the Natural Earth
1:10m lakes outlines (public domain):
  https://github.com/nvkelso/natural-earth-vector/blob/master/geojson/ne_10m_lakes.geojson

  python tools/make_lattices.py ne_10m_lakes.geojson > forecast/lattices.json

A lattice point is kept when it falls inside the lake's outline. Lake Michigan
keeps the exact lattice the app already uses (made the same way earlier), so
existing forecasts line up.
"""
import json
import sys

LAKES = {
    # region id: (outline names, south, west, north, east)
    'lake-superior': (['Lake Superior'], 46.35, -92.25, 49.05, -84.3),
    'lake-huron': (['Lake Huron', 'Georgian Bay'], 42.95, -84.9, 46.6, -79.6),
    'lake-erie': (['Lake Erie', 'Lake Saint Clair'], 41.35, -83.7, 43.05, -78.8),
    'lake-ontario': (['Lake Ontario'], 43.15, -80.0, 44.75, -75.4),
}
DLAT, DLON = 0.15, 0.2

LAKE_MICHIGAN = {
    'region': 'lake-michigan', 'lat0': 41.6, 'lon0': -88.1, 'dlat': 0.15, 'dlon': 0.2, 'nx': 18, 'ny': 32,
    'cells': [21,22,23,24,39,40,41,42,43,57,58,59,60,61,74,75,76,77,78,79,80,92,93,94,95,96,97,98,110,111,112,113,114,115,116,117,128,129,130,131,132,133,134,135,146,147,148,149,150,151,152,153,164,165,166,167,168,169,170,171,182,183,184,185,186,187,188,189,199,200,201,202,203,204,205,206,207,218,219,220,221,222,223,224,236,237,238,239,240,241,254,255,256,257,258,259,272,273,274,275,276,277,278,291,292,293,294,295,296,309,310,311,312,313,314,327,328,329,330,331,332,345,346,347,348,349,350,351,361,364,365,366,367,368,369,379,382,383,384,385,386,387,388,398,399,401,402,403,404,405,406,409,417,419,420,421,422,423,425,427,435,436,438,439,440,441,442,443,444,445,454,455,457,458,459,460,461,462,463,464,473,474,475,476,477,478,479,480,481,482,483,491,492,493,494,495,496,497,498,500,501,511,513,514,515,516,517,518,519,520,532,533,534,535,536,537,553],
}


def inside_ring(x, y, ring):
    hit = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            hit = not hit
        j = i
    return hit


def inside_polygon(x, y, rings):
    return inside_ring(x, y, rings[0]) and not any(inside_ring(x, y, h) for h in rings[1:])


def polygons_of(geom):
    return [geom['coordinates']] if geom['type'] == 'Polygon' else geom['coordinates']


def main(path):
    features = json.load(open(path, encoding='utf-8'))['features']
    by_name = {}
    for f in features:
        name = f['properties'].get('name')
        if name:
            by_name.setdefault(name, []).extend(polygons_of(f['geometry']))
    out = [LAKE_MICHIGAN]
    for region, (names, south, west, north, east) in LAKES.items():
        polys = [p for n in names for p in by_name[n]]
        nx = int(round((east - west) / DLON)) + 1
        ny = int(round((north - south) / DLAT)) + 1
        cells = []
        for row in range(ny):
            for col in range(nx):
                lat, lon = south + row * DLAT, west + col * DLON
                if any(inside_polygon(lon, lat, p) for p in polys):
                    cells.append(row * nx + col)
        out.append({'region': region, 'lat0': south, 'lon0': west, 'dlat': DLAT, 'dlon': DLON,
                    'nx': nx, 'ny': ny, 'cells': cells})
    json.dump(out, sys.stdout, separators=(',', ':'))
    sys.stdout.write('\n')


if __name__ == '__main__':
    main(sys.argv[1])
