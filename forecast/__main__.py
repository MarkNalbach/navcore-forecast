"""
Run the forecast job.

  python -m forecast                 # files in ./out/weather/, prints a summary
  python -m forecast --r2            # upload to the Cloudflare R2 bucket (needs
                                     # CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID)
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import job, temp

ROOT = Path(__file__).resolve().parent.parent
BUCKET = os.environ.get('NAVCORE_BUCKET', 'navcore-charts')


def fetch(url: str, timeout: float) -> bytes | None:
    """GET with retries for the occasional 5xx/429; None on failure."""
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': job.USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as res:
                return res.read()
        except urllib.error.HTTPError as e:
            print(f'{url}: HTTP {e.code}')
            if e.code < 500 and e.code != 429:
                return None
        except Exception as e:
            print(f'{url}: {type(e).__name__}: {e}')
        time.sleep(2 * (attempt + 1))
    return None


def fetch_text(url: str, timeout: float) -> str | None:
    data = fetch(url, timeout)
    return data.decode('utf-8', 'replace') if data else None


class LocalStore:
    def __init__(self, root: Path):
        self.root = root
        (root / 'weather').mkdir(parents=True, exist_ok=True)

    def get(self, key: str) -> bytes | None:
        p = self.root / key
        return p.read_bytes() if p.exists() else None

    def put(self, key: str, data: bytes) -> None:
        (self.root / key).write_bytes(data)


class R2Store:
    """The R2 bucket through wrangler (uses CLOUDFLARE_API_TOKEN / CLOUDFLARE_ACCOUNT_ID)."""

    def __init__(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='navcore-wx-'))

    def _wrangler(self, args: list[str]):
        return subprocess.run(['npx', '--no-install', 'wrangler', *args], cwd=ROOT, capture_output=True, text=True)

    def get(self, key: str) -> bytes | None:
        f = self.tmp / key.replace('/', '_')
        r = self._wrangler(['r2', 'object', 'get', f'{BUCKET}/{key}', '--file', str(f), '--remote'])
        return f.read_bytes() if r.returncode == 0 and f.exists() else None

    def put(self, key: str, data: bytes) -> None:
        f = self.tmp / key.replace('/', '_')
        f.write_bytes(data)
        r = self._wrangler(['r2', 'object', 'put', f'{BUCKET}/{key}', '--file', str(f), '--remote',
                            '--content-type', 'application/json', '--content-encoding', 'gzip'])
        if r.returncode != 0:
            tail = ' '.join((r.stderr or r.stdout).strip().splitlines()[-3:])
            raise RuntimeError(f'upload {key} failed: {tail}')


def main(argv: list[str]) -> int:
    store = R2Store() if '--r2' in argv else LocalStore(ROOT / 'out')
    lattices = job.load_lattices(str(ROOT / 'forecast' / 'lattices.json'))
    results = job.run(
        lattices, fetch,
        get_previous=lambda region: store.get(f'weather/{region}.json'),
        fetch_temp=lambda lat: temp.fetch_temp(lat.box, fetch_text, print),
    )
    rows = ['| Lake | Points | Wind | Gusts | Waves | Wave period | Wind to hour | Waves to hour | Water temp | Saved |',
            '|---|---|---|---|---|---|---|---|---|---|']
    failed = []
    for r in results:
        s = r['summary']
        saved = 'no'
        if r['file'] is not None:
            try:
                store.put(f"weather/{r['region']}.json", job.gzip_json(r['file']))
                saved = 'yes'
            except Exception as e:
                print(e)
                failed.append(r['region'])
        else:
            failed.append(r['region'])
        rows.append(f"| {s['region']} | {s['points']} | {s['withWind']} | {s['withGust']} | {s['withWaves']} | "
                    f"{s['withPeriod']} | {s['lastWindHour']} | {s['lastWaveHour']} | {s['temp'] or '—'} | {saved} |")
    first = results[0]['summary'] if results else {}
    text = '\n'.join([
        '## NavCore forecast',
        f"NWS forecast issued {first.get('issued') or '—'}; wave model run {first.get('glwuCycle') or 'not available'}.",
        '', *rows, '',
    ])
    problems = results[0].get('problems', []) if results else []
    if problems:
        text += '\n**Problems**\n\n' + '\n'.join(f'- {p}' for p in problems[:40]) + '\n'
    gaps = [f"- {r['region']}: " + ', '.join(f'{a:.2f},{b:.2f}' for a, b in r['summary']['noWind'][:25])
            + (' …' if len(r['summary']['noWind']) > 25 else '') for r in results if r['summary']['noWind']]
    if gaps:
        text += '\n**Points with no wind forecast**\n\n' + '\n'.join(gaps) + '\n'
    details = results[0].get('details', []) if results else []
    if details:
        text += '\n<details><summary>Details</summary>\n\n' + '\n'.join(f'- {d}' for d in details) + '\n</details>\n'
    print(text)
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as f:
            f.write(text + '\n')
    if failed:
        # The old file stays in the bucket (the app hides it once it's a day old).
        print(f'Not updated: {", ".join(failed)}')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
