#!/usr/bin/env python3
"""make.fun entry entrypoint.

One Image: Dog Pretending It Never Touched the Sofa Cushion.

The picture -- a warm editorial-cartoon golden retriever sitting innocently in
the middle of an exploded sofa cushion -- is pre-rendered deterministically by
tools/render.py (Pillow + numpy) and committed next to this file as entry.png.

This entrypoint only needs the Python standard library: it copies those exact
bytes to $MAKEFUN_OUTPUT_DIR (or /output) as entry.png, so the output is
byte-for-byte identical on every run.
"""

import os
import shutil
import struct

MAX_BYTES = 1024 * 1024          # gate: at most 1 MiB
EXPECT = (1024, 1024)            # gate: exactly 1024x1024


def output_dir():
    return os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"


def png_size(path):
    """Return a PNG's (width, height) read from its IHDR chunk (stdlib only)."""
    with open(path, "rb") as fh:
        head = fh.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        raise SystemExit("entry.png is not a valid PNG")
    return struct.unpack(">II", head[16:24])


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "entry.png")

    # sanity-check the committed image against the gate before emitting it
    nbytes = os.path.getsize(src)
    if nbytes > MAX_BYTES:
        raise SystemExit("entry.png is %d bytes (over the 1 MiB cap)" % nbytes)
    dims = png_size(src)
    if dims != EXPECT:
        raise SystemExit("entry.png is %dx%d, expected 1024x1024" % dims)

    out = output_dir()
    os.makedirs(out, exist_ok=True)
    dst = os.path.join(out, "entry.png")
    tmp = dst + ".tmp"
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)           # atomic swap into place
    print("%s (%dx%d, %d bytes)" % (dst, dims[0], dims[1], nbytes))


if __name__ == "__main__":
    main()
