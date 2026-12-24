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


def output_dir():
    return os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "entry.png")
    out = output_dir()
    os.makedirs(out, exist_ok=True)
    dst = os.path.join(out, "entry.png")
    shutil.copyfile(src, dst)
    print(dst)


if __name__ == "__main__":
    main()
