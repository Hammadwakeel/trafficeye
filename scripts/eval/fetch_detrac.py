#!/usr/bin/env python3
"""Fetch selected UA-DETRAC training sequences without downloading the whole 9.8 GB archive.

The official DETRAC-Images.zip (Google Drive link on the UA-DETRAC project page,
https://sites.google.com/view/daweidu/projects/ua-detrac) is served with HTTP range support but
slowly per connection (~0.1 MB/s measured), so this script opens it as a seekable remote file
whose reads are split into 4 MB blocks fetched by parallel connections, reads the zip central
directory, then prefetches the contiguous byte span of each requested sequence and extracts only
its frames. Standard library only.

Usage:
  python scripts/eval/fetch_detrac.py --list            # default source: Hugging Face mirror
  python scripts/eval/fetch_detrac.py --seq MVI_40201 MVI_63544 --out data/detrac/images

Licence: UA-DETRAC is distributed for research use (CC BY-NC-SA 3.0); frames are never committed.
"""
from __future__ import annotations

import argparse
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DRIVE_ID = "1fQC6CEWOeL9pnJ4ZdD7U2gromcnWDRgm"
SOURCES = {
    # official archive (Google Drive; per-connection ~0.1 MB/s and a daily download quota)
    "drive": f"https://drive.usercontent.google.com/download?id={DRIVE_ID}&export=download&confirm=t",
    # public Hugging Face mirror of the training set (abhineet123/ua_detrac), served by a CDN
    "hf": "https://huggingface.co/datasets/abhineet123/ua_detrac/resolve/main/ua_detrac_training_set.zip",
    "hf-test": "https://huggingface.co/datasets/abhineet123/ua_detrac/resolve/main/ua_detrac_test_set.zip",
}
BLOCK = 4 << 20


class HttpRangeFile:
    """Read-only seekable file over HTTP range requests; missing 4 MB blocks are fetched in parallel."""

    def __init__(self, url: str, workers: int = 12) -> None:
        self.url, self.pos, self.workers = url, 0, workers
        self.size = self._size()
        self.cache: dict[int, bytes] = {}

    def _get(self, start: int, end: int) -> bytes:
        for attempt in range(8):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}",
                                                                "User-Agent": "trafficeye-fetch"})
                with urllib.request.urlopen(req, timeout=300) as r:
                    data = r.read()
                if len(data) == end - start + 1:
                    return data
                raise OSError(f"short read {len(data)}")
            except Exception as e:  # noqa: BLE001 - network retries
                print(f"range {start}-{end} failed ({e}); retry {attempt + 1}", file=sys.stderr)
                time.sleep(3 + 5 * attempt)
        raise OSError(f"giving up on range {start}-{end}")

    def _size(self) -> int:
        req = urllib.request.Request(self.url, headers={"Range": "bytes=0-0", "User-Agent": "trafficeye-fetch"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return int(r.headers["Content-Range"].split("/")[-1])

    def prefetch(self, start: int, end: int) -> None:
        blocks = [b for b in range(start // BLOCK, min(end, self.size - 1) // BLOCK + 1) if b not in self.cache]
        if not blocks:
            return
        t0 = time.time()

        def fetch(b: int) -> tuple[int, bytes]:
            s = b * BLOCK
            return b, self._get(s, min(s + BLOCK, self.size) - 1)

        with ThreadPoolExecutor(self.workers) as ex:
            for i, (b, data) in enumerate(ex.map(fetch, blocks)):
                self.cache[b] = data
                if i % 10 == 9:
                    print(f"  {i + 1}/{len(blocks)} blocks ({time.time() - t0:.0f} s)", file=sys.stderr)
        mb = len(blocks) * BLOCK / 1e6
        dt = time.time() - t0
        print(f"  fetched {mb:.0f} MB in {dt:.0f} s ({mb / max(dt, 1e-6):.2f} MB/s)", file=sys.stderr)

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
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        self.prefetch(self.pos, self.pos + n - 1)
        out = bytearray()
        while n > 0:
            b = self.pos // BLOCK
            o = self.pos - b * BLOCK
            chunk = self.cache[b][o:o + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="list sequences and frame counts")
    ap.add_argument("--seq", nargs="*", default=[])
    ap.add_argument("--out", default="data/detrac/images")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--source", choices=sorted(SOURCES), default="hf")
    ap.add_argument("--ext", default=".jpg", help="member extension to extract")
    a = ap.parse_args()
    f = HttpRangeFile(SOURCES[a.source], a.workers)
    print(f"archive size {f.size / 1e9:.2f} GB; reading central directory", file=sys.stderr)
    z = zipfile.ZipFile(f)  # type: ignore[arg-type]
    infos = z.infolist()
    print(f"{len(infos)} entries", file=sys.stderr)
    if a.list:
        seqs: dict[str, int] = {}
        for zi in infos:
            parts = zi.filename.strip("/").split("/")
            if len(parts) >= 2 and not zi.is_dir():
                key = "/".join(parts[:-1])
                seqs[key] = seqs.get(key, 0) + 1
        for k, v in sorted(seqs.items()):
            print(k, v)
        return
    out = Path(a.out)
    for seq in a.seq:
        members = sorted((zi for zi in infos if f"/{seq}/" in f"/{zi.filename}" and zi.filename.endswith(a.ext)),
                         key=lambda zi: zi.filename)
        if not members:
            raise SystemExit(f"sequence {seq} not found")
        lo = min(zi.header_offset for zi in members)
        hi = max(zi.header_offset + 30 + len(zi.filename.encode()) + 256 + zi.compress_size for zi in members)
        print(f"{seq}: {len(members)} frames, span {(hi - lo) / 1e6:.0f} MB", file=sys.stderr)
        f.prefetch(lo, hi)
        d = out / seq
        d.mkdir(parents=True, exist_ok=True)
        for zi in members:
            dst = d / Path(zi.filename).name
            if not dst.exists():
                dst.write_bytes(z.read(zi))
        f.cache.clear()
        print(f"{seq}: {len(members)} frames -> {d}")


if __name__ == "__main__":
    main()
