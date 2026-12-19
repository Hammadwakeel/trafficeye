#!/usr/bin/env python3
"""Fetch selected UA-DETRAC training sequences without downloading the whole 9.8 GB archive.

The official DETRAC-Images.zip (Google Drive link on the UA-DETRAC project page,
https://sites.google.com/view/daweidu/projects/ua-detrac) is served with HTTP range support, so
this script opens it as a seekable remote file, reads the zip central directory and extracts only
the frames of the requested sequences. Standard library only.

Usage:
  python3 scripts/eval/fetch_detrac.py --list
  python3 scripts/eval/fetch_detrac.py --seq MVI_20011 MVI_40131 --out data/detrac/images

Licence: UA-DETRAC is distributed for research use (CC BY-NC-SA 3.0); frames are never committed.
"""
from __future__ import annotations

import argparse
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

DRIVE_ID = "1fQC6CEWOeL9pnJ4ZdD7U2gromcnWDRgm"
URL = f"https://drive.usercontent.google.com/download?id={DRIVE_ID}&export=download&confirm=t"


class HttpRangeFile:
    """Read-only seekable file over HTTP range requests, with a small read-ahead block cache."""

    def __init__(self, url: str, block: int = 4 << 20) -> None:
        self.url, self.block, self.pos = url, block, 0
        self.size = self._size()
        self._cache: dict[int, bytes] = {}

    def _get(self, start: int, end: int) -> bytes:
        for attempt in range(6):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}",
                                                                "User-Agent": "trafficeye-fetch"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    return r.read()
            except Exception as e:  # noqa: BLE001 - network retries
                print(f"range {start}-{end} failed ({e}); retry {attempt + 1}", file=sys.stderr)
                time.sleep(2 + 3 * attempt)
        raise OSError(f"giving up on range {start}-{end}")

    def _size(self) -> int:
        req = urllib.request.Request(self.url, headers={"Range": "bytes=0-0", "User-Agent": "trafficeye-fetch"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return int(r.headers["Content-Range"].split("/")[-1])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        out = bytearray()
        while n > 0 and self.pos < self.size:
            b = self.pos // self.block
            if b not in self._cache:
                if len(self._cache) > 8:
                    self._cache.clear()
                s = b * self.block
                self._cache[b] = self._get(s, min(s + self.block, self.size) - 1)
            data = self._cache[b]
            o = self.pos - b * self.block
            chunk = data[o:o + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="list sequences and frame counts")
    ap.add_argument("--seq", nargs="*", default=[])
    ap.add_argument("--out", default="data/detrac/images")
    a = ap.parse_args()
    f = HttpRangeFile(URL)
    print(f"archive size {f.size / 1e9:.2f} GB", file=sys.stderr)
    z = zipfile.ZipFile(f)  # type: ignore[arg-type]
    names = z.namelist()
    if a.list:
        seqs: dict[str, int] = {}
        for nm in names:
            parts = nm.strip("/").split("/")
            if nm.endswith(".jpg") and len(parts) >= 2:
                key = "/".join(parts[:-1])
                seqs[key] = seqs.get(key, 0) + 1
        for k, v in sorted(seqs.items()):
            print(k, v)
        return
    out = Path(a.out)
    for seq in a.seq:
        members = [nm for nm in names if f"/{seq}/" in f"/{nm}" and nm.endswith(".jpg")]
        if not members:
            raise SystemExit(f"sequence {seq} not found")
        members.sort()
        d = out / seq
        d.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        for i, nm in enumerate(members):
            dst = d / Path(nm).name
            if not dst.exists():
                dst.write_bytes(z.read(nm))
            if i % 200 == 0:
                print(f"{seq}: {i}/{len(members)} ({time.time() - t0:.0f} s)", file=sys.stderr)
        print(f"{seq}: {len(members)} frames -> {d}")


if __name__ == "__main__":
    main()
