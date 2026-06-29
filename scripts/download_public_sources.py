#!/usr/bin/env python3
"""Download public source files used by the AEL replication package."""

from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    {
        "name": "Brodkey prepared NBA odds",
        "url": (
            "https://raw.githubusercontent.com/davidbrodkey/nba_betting/"
            "master/preped_nba_betting_odds.csv"
        ),
        "path": ROOT / "data/raw/brodkey_odds.csv",
        "sha256": "e346249509868c47b141cc6b305b31f58dc3ce3fb18fcb10363cea0adb83b547",
    },
    {
        "name": "Neil Paine NBA Elo archive",
        "url": (
            "https://raw.githubusercontent.com/Neil-Paine-1/NBA-elo/"
            "main/nba_elo.csv"
        ),
        "path": ROOT / "data/raw/nba_elo_neil.csv",
        "sha256": "be12a0ffcf49820ec967bfc4e838d477728a345753e4ebcc8e1b455cc98d8bff",
    },
    {
        "name": "FiveThirtyEight NBA game forecasts",
        "url": (
            "https://raw.githubusercontent.com/fivethirtyeight/"
            "checking-our-work-data/f6d5b2e1d6da2889345d381c41431f9a4ee208dd/"
            "nba_games.csv"
        ),
        "path": (
            ROOT
            / "data/external/fivethirtyeight/checking_our_work_nba_games.csv"
        ),
        "sha256": "fb99d5a4870ae761684313b36433926f9f53b0e0d272b922c73aa287da20ab20",
    },
    {
        "name": "FiveThirtyEight NBA playoff forecasts",
        "url": (
            "https://raw.githubusercontent.com/fivethirtyeight/"
            "checking-our-work-data/f6d5b2e1d6da2889345d381c41431f9a4ee208dd/"
            "nba_playoffs.csv"
        ),
        "path": (
            ROOT
            / "data/external/fivethirtyeight/checking_our_work_nba_playoffs.csv"
        ),
        "sha256": "bdc30fdc749c86156cd349951610ec168ad3db5978965bf32fd909a93b413663",
    },
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(source: dict[str, object]) -> bool:
    path = source["path"]
    assert isinstance(path, Path)
    expected = source["sha256"]
    assert isinstance(expected, str)
    return path.is_file() and sha256(path) == expected


def download(source: dict[str, object], force: bool) -> None:
    name = source["name"]
    url = source["url"]
    path = source["path"]
    expected = source["sha256"]
    assert isinstance(name, str)
    assert isinstance(url, str)
    assert isinstance(path, Path)
    assert isinstance(expected, str)

    if verify(source) and not force:
        print(f"verified: {name} -> {path.relative_to(ROOT)}")
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "AEL-replication-source-downloader/1.0"},
    )
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        with urllib.request.urlopen(request) as response, temporary.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        actual = sha256(temporary)
        if actual != expected:
            raise RuntimeError(
                f"checksum mismatch for {name}: expected {expected}, got {actual}"
            )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"downloaded: {name} -> {path.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="verify existing files without downloading missing inputs",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="download sources again even when existing checksums match",
    )
    args = parser.parse_args()

    failures = []
    for source in SOURCES:
        if args.verify_only:
            if verify(source):
                print(f"verified: {source['name']}")
            else:
                failures.append(str(source["name"]))
        else:
            download(source, args.force)

    if failures:
        raise SystemExit("missing or invalid sources: " + ", ".join(failures))


if __name__ == "__main__":
    main()

