#!/usr/bin/env python3
"""Download a large file with parallel HTTP range requests (stdlib only, resumable per 8 MB chunk).

  python3 scripts/eval/download_parallel.py URL OUT [--workers 8]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

CHUNK = 8 << 20


def size_of(url: str) -> int:
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "trafficeye-fetch"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Range"].split("/")[-1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    n = size_of(a.url)
    done_path = a.out + ".done"
    done = set(int(x) for x in open(done_path).read().split()) if os.path.exists(done_path) else set()
    if not os.path.exists(a.out):
        with open(a.out, "wb") as fh:
            fh.truncate(n)
    todo = [i for i in range((n + CHUNK - 1) // CHUNK) if i not in done]
    t0 = time.time()

    def get(i: int) -> int:
        s, e = i * CHUNK, min(n, (i + 1) * CHUNK) - 1
        for attempt in range(10):
            try:
                hdr = {"Range": f"bytes={s}-{e}", "User-Agent": "trafficeye-fetch"}
                req = urllib.request.Request(a.url, headers=hdr)
                with urllib.request.urlopen(req, timeout=300) as r:
                    data = r.read()
                if len(data) != e - s + 1:
                    raise OSError("short read")
                with open(a.out, "r+b") as fh:
                    fh.seek(s)
                    fh.write(data)
                return i
            except Exception as ex:  # noqa: BLE001
                print(f"chunk {i} retry {attempt + 1}: {ex}", file=sys.stderr)
                time.sleep(3 + 4 * attempt)
        raise OSError(f"chunk {i} failed")

    with ThreadPoolExecutor(a.workers) as ex, open(done_path, "a") as dl:
        for k, i in enumerate(ex.map(get, todo), 1):
            dl.write(f"{i}\n")
            dl.flush()
            if k % 50 == 0:
                mb = k * CHUNK / 1e6
                print(f"{k}/{len(todo)} chunks, {mb / (time.time() - t0):.1f} MB/s", file=sys.stderr)
    print(f"done {a.out} ({n / 1e9:.2f} GB) in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
