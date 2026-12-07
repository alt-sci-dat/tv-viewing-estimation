"""Download ATUS single-year microdata files from bls.gov.

Usage:
    uv run python scripts/download_atus.py --years 2021 2022 2023

Each zip is saved to data/raw/zips/ and extracted to data/raw/<year>/.
Existing zips are skipped. A manifest with SHA-256 checksums is written to
data/raw/manifest.json so later runs (and readers) can verify the inputs.

bls.gov answers scripted requests with 403 unless the User-Agent carries the
requester's contact email (BLS policy for automated access). Set
ATUS_CONTACT_EMAIL to download, or save the zips by hand into data/raw/zips/
and rerun: existing zips are only extracted and checksummed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import requests

BASE_URL = "https://www.bls.gov/tus/datafiles/{name}-{year}.zip"
FILES = ("atusresp", "atussum", "atuscps", "atuswgts")
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def headers() -> dict[str, str]:
    """Identify the client to BLS, as its automated-access policy asks."""
    email = os.environ.get("ATUS_CONTACT_EMAIL")
    if not email:
        raise SystemExit(
            "bls.gov needs a contact email in the User-Agent for scripted downloads.\n"
            "Either: export ATUS_CONTACT_EMAIL=you@example.com and rerun,\n"
            f"or download the zips in a browser into {RAW / 'zips'} and rerun."
        )
    return {"User-Agent": f"tvest-atus-downloader/0.1 ({email})"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url: str, dest: Path) -> None:
    resp = requests.get(url, headers=headers(), timeout=120)
    resp.raise_for_status()
    if not resp.content.startswith(b"PK"):
        raise RuntimeError(f"{url} did not return a zip (blocked or moved?)")
    dest.write_bytes(resp.content)


def safe_extract(zip_path: Path, out_dir: Path) -> list[str]:
    """Extract only the data file(s) (.dat/.csv), refusing path traversal."""
    out_dir.mkdir(parents=True, exist_ok=True)
    extracted = []
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            name = Path(member).name
            if not name.lower().endswith((".dat", ".csv")):
                continue
            (out_dir / name).write_bytes(zf.read(member))
            extracted.append(name)
    return extracted


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", nargs="+", type=int, default=[2021, 2022, 2023])
    parser.add_argument("--files", nargs="+", default=list(FILES))
    args = parser.parse_args(argv)

    zips = RAW / "zips"
    zips.mkdir(parents=True, exist_ok=True)
    manifest_path = RAW / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    for year in args.years:
        for name in args.files:
            url = BASE_URL.format(name=name, year=year)
            zip_path = zips / f"{name}-{year}.zip"
            if zip_path.exists():
                print(f"skip  {zip_path.name} (exists)")
            else:
                print(f"fetch {url}")
                fetch(url, zip_path)
                time.sleep(1.0)  # be polite to bls.gov
            members = safe_extract(zip_path, RAW / str(year))
            manifest[zip_path.name] = {
                "url": url,
                "sha256": sha256(zip_path),
                "bytes": zip_path.stat().st_size,
                "extracted": members,
            }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"wrote {manifest_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
