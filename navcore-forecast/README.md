# NavCore forecast

Builds the marine forecast files the NavCore Marine app shows on its map, one
per Great Lake, and uploads them to the Cloudflare R2 bucket the NavCore chart
server reads from (`weather/<lake>.json`). Runs every hour on GitHub Actions.

## Where the data comes from (all public NOAA data)

| What | Source |
|---|---|
| Wind speed, gusts, wind direction, wave height | NWS official forecast grids (National Digital Forecast Database), Central and Eastern Great Lakes sectors, from `tgftp.nws.noaa.gov` |
| Wave period and wave direction | NOAA Great Lakes Wave model (GLWU), from `nomads.ncep.noaa.gov`; only used where the NWS forecast has a wave height |
| Water temperature | GLSEA (NOAA GLERL), NASA JPL MUR as a backup, refreshed twice a day |

Nothing is filled in or guessed: a value NOAA doesn't publish stays empty.

## Setup (once)

1. In this repo: **Settings → Secrets and variables → Actions**, add
   - `CLOUDFLARE_API_TOKEN`: a Cloudflare API token with **Workers R2 Storage: Edit**
   - `CLOUDFLARE_ACCOUNT_ID`: your Cloudflare account ID
2. **Actions** tab → **NavCore forecast** → **Run workflow** to run it now.
   The run's summary page shows a table per lake.

## Running it on a computer

```
pip install -r requirements.txt
python -m forecast          # writes out/weather/<lake>.json, no upload
python -m unittest discover -s tests
```

## Files

- `forecast/job.py`: downloads, matches the grids to each lake's sample points, builds the files
- `forecast/grib.py`: reads the GRIB2 files (ecCodes)
- `forecast/temp.py`: water temperature
- `forecast/lattices.json`: sample points per lake (about 16 km apart), made by `tools/make_lattices.py` from Natural Earth lake outlines
- `.keepalive`: touched monthly by the workflow so GitHub keeps the schedule on
