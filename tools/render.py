#!/usr/bin/env python3
"""Renderer for the make.fun entry:

  "One Image: Dog Pretending It Never Touched the Sofa Cushion"

A proud, stiff, hilariously innocent golden retriever sits bolt upright in the
middle of an exploded living-room sofa cushion -- ripped teal fabric, clouds of
white cotton fluff everywhere, a chewed zipper dangling, and a tiny stray tuft
of stuffing perched on the dog's nose. Warm editorial-cartoon illustration.

Drawn entirely with Pillow + numpy primitives, supersampled at 2048px and
downscaled to 1024x1024 with LANCZOS for clean, anti-aliased edges. Fully
deterministic: all randomness is seeded, so the output bytes are identical on
every run. Outputs the committed `entry.png` plus a gitignored `preview_300.png`.

Pure local tool; not run by the grader. `main.py` copies the committed PNG.
"""

import math
import os
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SS = 2048          # supersample working resolution
OUT = 1024         # final square size
SEED = 20261224

ENTRY_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENTRY_PNG = os.path.join(ENTRY_DIR, "entry.png")
PREVIEW_PNG = os.path.join(ENTRY_DIR, "preview_300.png")
MAX_BYTES = 1024 * 1024

# ---------------------------------------------------------------------------
# Palette (warm editorial cartoon)
# ---------------------------------------------------------------------------
BG_CENTER = (253, 242, 216)
BG_MID = (238, 206, 158)
BG_EDGE = (176, 128, 80)
FLOOR = (208, 168, 120)

GOLD = (235, 183, 112)
GOLD_LIGHT = (248, 216, 162)
GOLD_HI = (254, 239, 206)
CREAM = (251, 237, 206)
GOLD_DARK = (201, 146, 84)
GOLD_SHADOW = (168, 112, 62)

NOSE = (44, 34, 34)
NOSE_HI = (104, 90, 90)
EYE_DARK = (52, 34, 26)
INK = (40, 30, 26)
WHITE = (255, 255, 255)

TEAL = (72, 126, 130)
TEAL_DARK = (44, 90, 96)
TEAL_LIGHT = (122, 170, 168)
TEAL_PIPE = (52, 102, 104)

FLUFF = (251, 251, 248)
FLUFF_SHAD = (214, 216, 214)
FLUFF_DEEP = (186, 190, 192)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def lerp(a, b, t):
    return a + (b - a) * t


def mix(c1, c2, t):
    return tuple(int(round(lerp(c1[i], c2[i], t))) for i in range(3))


# ---------------------------------------------------------------------------
# Background
# ---------------------------------------------------------------------------
def make_background(size):
    """Warm radial spotlight glow with a floor band and vignette."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy = size * 0.5, size * 0.46
    # radial distance normalized
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) / (size * 0.72)
    r = np.clip(r, 0.0, 1.0)

    def ramp(c0, c1, c2):
        out = np.empty((size, size), np.float32)
        t = r
        # two-stage ramp center->mid->edge
        a = np.clip(t / 0.55, 0, 1)
        b = np.clip((t - 0.55) / 0.45, 0, 1)
        out = c0 + (c1 - c0) * a
        out = out + (c2 - out) * b
        return out

    chans = []
    for i in range(3):
        chans.append(ramp(float(BG_CENTER[i]), float(BG_MID[i]), float(BG_EDGE[i])))
    arr = np.stack(chans, axis=-1)

    # floor band in lower third
    fl = np.clip((y - size * 0.66) / (size * 0.34), 0, 1)[..., None]
    floor = np.array(FLOOR, np.float32)
    arr = arr * (1 - fl * 0.55) + floor * (fl * 0.55)

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


# ---------------------------------------------------------------------------
# Soft shadow helper: draw shapes on a blank layer, blur, paste darkened
# ---------------------------------------------------------------------------
def soft_shadow(base, shapes, color=(40, 26, 18), blur=40, alpha=90):
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for kind, box in shapes:
        if kind == "ellipse":
            d.ellipse(box, fill=color + (255,))
        elif kind == "poly":
            d.polygon(box, fill=color + (255,))
    layer = layer.filter(ImageFilter.GaussianBlur(blur))
    a = np.array(layer, np.float32)
    a[..., 3] *= alpha / 255.0
    layer = Image.fromarray(a.astype(np.uint8), "RGBA")
    base.alpha_composite(layer)


# ---------------------------------------------------------------------------
# Cotton fluff puff: bumpy cloud of overlapping circles
# ---------------------------------------------------------------------------
def fluff_puff(draw, cx, cy, radius, rng, lobes=7, shade=True):
    """A clump of cotton stuffing: one matte irregular wad with a soft lower
    shadow crescent and a few wispy tendrils. Deliberately NOT circular/glossy
    so it reads as torn-cushion batting, never soap bubbles."""
    n = rng.randint(15, 22)
    raw = [rng.uniform(0.66, 1.12) for _ in range(n)]
    # smooth the radius bumps so the silhouette is lumpy, not spiky
    sm = [(raw[i - 1] + raw[i] + raw[(i + 1) % n]) / 3.0 for i in range(n)]
    pts = []
    for i in range(n):
        ang = 2 * math.pi * i / n
        rr = radius * sm[i]
        pts.append((cx + math.cos(ang) * rr, cy + math.sin(ang) * rr))

    # soft shadow crescent peeking below (gives cotton volume, not a hard ring)
    if shade:
        shp = [(cx + (x - cx) * 1.05, cy + (y - cy) * 1.05 + radius * 0.12)
               for (x, y) in pts]
        draw.polygon(shp, fill=FLUFF_SHAD + (150,))
    # the matte white wad
    draw.polygon(pts, fill=FLUFF)
    # a faint inner fold (hint of batting texture, very subtle)
    if shade and radius > 55:
        fx = cx + rng.uniform(-radius * 0.3, radius * 0.3)
        fy = cy + rng.uniform(0, radius * 0.35)
        draw.line([(fx - radius * 0.3, fy), (fx + radius * 0.25, fy + radius * 0.2)],
                  fill=FLUFF_SHAD + (70,), width=3)
    # short, soft fuzz at the rim (on top) -> fuzzy cotton edge, never needles
    for _ in range(rng.randint(3, 5)):
        ang = rng.uniform(0, 2 * math.pi)
        br = radius * rng.uniform(0.74, 0.92)
        bxp, byp = cx + math.cos(ang) * br, cy + math.sin(ang) * br
        ln = radius * rng.uniform(0.12, 0.26)
        exp, eyp = bxp + math.cos(ang) * ln, byp + math.sin(ang) * ln
        draw.line([(bxp, byp), (exp, eyp)], fill=FLUFF + (235,),
                  width=rng.choice([3, 4]))


# ---------------------------------------------------------------------------
# Dog
# ---------------------------------------------------------------------------
def build_dog_mask(size):
    """Union silhouette of the sitting dog, as an L-mode mask."""
    m = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(m)

    def ell(cx, cy, rx, ry):
        d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)

    # haunches / seat
    ell(1024, 1500, 430, 290)
    # torso
    ell(1024, 1180, 330, 340)
    # chest
    ell(1024, 1320, 300, 300)
    # neck
    ell(1024, 960, 240, 230)
    # front legs
    d.polygon([(905, 1150), (1000, 1150), (1012, 1620), (900, 1620)], fill=255)
    d.polygon([(1024, 1150), (1119, 1150), (1124, 1620), (1012, 1620)], fill=255)
    # paws
    ell(956, 1610, 95, 70)
    ell(1068, 1610, 95, 70)
    # head
    ell(1024, 650, 290, 275)
    # cheeks/jowls
    ell(880, 760, 150, 165)
    ell(1168, 760, 150, 165)
    # muzzle
    ell(1024, 810, 150, 130)
    return m


def draw_ears(img, rng):
    """Soft floppy feathered retriever ears hanging beside the face."""
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    left = [(840, 440), (778, 470), (702, 640), (688, 840), (726, 1010),
            (790, 1082), (862, 1030), (892, 860), (900, 660), (884, 500)]
    right = [(2048 - p[0], p[1]) for p in left]
    left_feather = [(726, 1010), (790, 1082), (862, 1030)]
    right_feather = [(2048 - p[0], p[1]) for p in left_feather]

    for pts in (left, right):
        d.polygon(pts, fill=GOLD_DARK + (255,))
    # vertical fur texture down each ear
    for pts in (left, right):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        for _ in range(260):
            sx = rng.uniform(x0, x1)
            sy = rng.uniform(y0 + 40, y1)
            ln = rng.uniform(40, 120)
            col = GOLD if rng.random() < 0.45 else GOLD_SHADOW
            d.line([(sx, sy), (sx + rng.uniform(-10, 10), sy + ln)],
                   fill=col + (rng.randint(50, 120),), width=rng.choice([2, 3, 3]))
    # clip texture to the ear shapes
    emask = Image.new("L", img.size, 0)
    ed = ImageDraw.Draw(emask)
    ed.polygon(left, fill=255)
    ed.polygon(right, fill=255)
    layer.putalpha(Image.composite(layer.getchannel("A"),
                                   Image.new("L", img.size, 0), emask))
    img.alpha_composite(layer)
    return left, right, left_feather, right_feather


def shade_region(img, mask, lights, shadows):
    """Paint soft highlight and shadow blobs, clipped to mask."""
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for (cx, cy, rx, ry, col, a) in shadows:
        d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=col + (a,))
    layer = layer.filter(ImageFilter.GaussianBlur(55))
    # clip
    layer.putalpha(Image.composite(layer.getchannel("A"),
                                   Image.new("L", img.size, 0), mask))
    img.alpha_composite(layer)

    layer2 = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d2 = ImageDraw.Draw(layer2)
    for (cx, cy, rx, ry, col, a) in lights:
        d2.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=col + (a,))
    layer2 = layer2.filter(ImageFilter.GaussianBlur(50))
    layer2.putalpha(Image.composite(layer2.getchannel("A"),
                                    Image.new("L", img.size, 0), mask))
    img.alpha_composite(layer2)


def fur_strokes(img, mask, rng):
    """Short tapered fur strokes clipped to the body mask."""
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    marr = np.array(mask)
    ys, xs = np.where(marr > 128)
    n = len(xs)
    for _ in range(4200):
        i = rng.randrange(n)
        x, y = int(xs[i]), int(ys[i])
        # direction generally downward-outward
        dx = (x - 1024) * 0.0016
        ang = math.pi / 2 + dx + rng.uniform(-0.5, 0.5)
        length = rng.uniform(14, 40)
        ex = x + math.cos(ang) * length
        ey = y + math.sin(ang) * length
        light = rng.random() < 0.66
        col = GOLD_LIGHT if light else GOLD_DARK
        a = rng.randint(28, 70)
        w = rng.choice([2, 2, 3])
        d.line([(x, y), (ex, ey)], fill=col + (a,), width=w)
    layer.putalpha(Image.composite(layer.getchannel("A"),
                                   Image.new("L", img.size, 0), mask))
    img.alpha_composite(layer)


def feather_edge(img, pts_list, rng, color, count=140):
    """Wispy feather strokes hanging off ear/tail/chest edges."""
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for pts in pts_list:
        for _ in range(count):
            p = pts[rng.randrange(len(pts))]
            ang = math.pi / 2 + rng.uniform(-0.45, 0.45)
            length = rng.uniform(30, 85)
            ex = p[0] + math.cos(ang) * length
            ey = p[1] + math.sin(ang) * length
            d.line([p, (ex, ey)], fill=color + (rng.randint(70, 150),),
                   width=rng.choice([3, 4, 5]))
    img.alpha_composite(layer)


def draw_face(img, rng):
    d = ImageDraw.Draw(img, "RGBA")

    # muzzle lighter cream
    d.ellipse([1024 - 170, 760, 1024 + 170, 980], fill=CREAM + (255,))
    # soft muzzle shadow sides
    muz = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dm = ImageDraw.Draw(muz)
    dm.ellipse([1024 - 175, 755, 1024 - 70, 960], fill=GOLD_DARK + (70,))
    dm.ellipse([1024 + 70, 755, 1024 + 175, 960], fill=GOLD_DARK + (70,))
    muz = muz.filter(ImageFilter.GaussianBlur(26))
    img.alpha_composite(muz)

    # nose
    nx, ny = 1024, 836
    d.ellipse([nx - 78, ny - 58, nx + 78, ny + 62], fill=NOSE + (255,))
    d.ellipse([nx - 60, ny - 52, nx + 36, ny - 4], fill=NOSE_HI + (150,))
    d.ellipse([nx - 30, ny + 6, nx - 6, ny + 30], fill=INK + (255,))
    d.ellipse([nx + 6, ny + 6, nx + 30, ny + 30], fill=INK + (255,))
    # philtrum + mouth (closed, prim innocent line)
    d.line([(nx, ny + 52), (nx, ny + 120)], fill=INK + (220,), width=7)
    d.arc([nx - 110, ny + 70, nx - 2, ny + 170], start=10, end=95,
          fill=INK + (220,), width=7)
    d.arc([nx + 2, ny + 70, nx + 110, ny + 170], start=85, end=170,
          fill=INK + (220,), width=7)

    # ---- EYES: wide innocent "whale eye" glancing to the side ----
    for side in (-1, 1):
        ex = 1024 + side * 168
        ey = 612
        # eye socket soft shadow / brow highlight patch
        # white sclera (wide open)
        d.ellipse([ex - 66, ey - 58, ex + 66, ey + 60], fill=WHITE + (255,))
        # irises rolled up-and-away, whites showing below: the "wasn't me" glance
        ix = ex - 14              # both shifted the same way -> looking aside
        iy = ey - 22
        d.ellipse([ix - 44, iy - 46, ix + 44, iy + 46], fill=EYE_DARK + (255,))
        d.ellipse([ix - 30, iy - 32, ix + 30, iy + 34], fill=(26, 18, 16, 255))
        # big catchlights -> endearing
        d.ellipse([ix - 24, iy - 30, ix - 2, iy - 8], fill=WHITE + (255,))
        d.ellipse([ix + 8, iy + 6, ix + 20, iy + 18], fill=(255, 255, 255, 180))
        # upper lid line + lashes
        d.arc([ex - 70, ey - 70, ex + 70, ey + 64], start=180, end=360,
              fill=INK + (255,), width=8)
        # lower lid faint
        d.arc([ex - 68, ey - 40, ex + 68, ey + 70], start=20, end=160,
              fill=(120, 80, 54, 180), width=5)

    # raised worried eyebrows (classic guilty look): little arcs above eyes
    d.arc([1024 - 232, 486, 1024 - 96, 586], start=200, end=320,
          fill=GOLD_SHADOW + (210,), width=12)
    d.arc([1024 + 96, 486, 1024 + 232, 586], start=220, end=340,
          fill=GOLD_SHADOW + (210,), width=12)

    # tiny nervous sweat bead near brow
    sb = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ds = ImageDraw.Draw(sb)
    bx, by = 1256, 540
    ds.ellipse([bx - 20, by - 10, bx + 20, by + 34], fill=(180, 220, 235, 230))
    ds.ellipse([bx - 12, by - 6, bx + 4, by + 10], fill=(255, 255, 255, 230))
    img.alpha_composite(sb)


def render_dog(canvas, rng):
    """Render the dog onto an RGBA layer and composite onto canvas."""
    size = canvas.size[0]
    dog = Image.new("RGBA", (size, size), (0, 0, 0, 0))

    # ears behind head
    left_ear, right_ear, left_feather, right_feather = draw_ears(dog, rng)

    mask = build_dog_mask(size)
    # base fill
    body = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    body.paste(GOLD + (255,), (0, 0), mask)
    dog.alpha_composite(body)

    # chest cream patch
    cl = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    dc = ImageDraw.Draw(cl)
    dc.ellipse([1024 - 158, 1040, 1024 + 158, 1500], fill=CREAM + (255,))
    dc.ellipse([1024 - 96, 1080, 1024 + 96, 1360], fill=GOLD_HI + (205,))
    cl = cl.filter(ImageFilter.GaussianBlur(34))
    cl.putalpha(Image.composite(cl.getchannel("A"),
                                Image.new("L", (size, size), 0), mask))
    dog.alpha_composite(cl)

    # shading
    shadows = [
        (1024, 1648, 400, 190, GOLD_SHADOW, 95),    # under belly
        (780, 1120, 180, 260, GOLD_SHADOW, 120),    # left flank
        (1268, 1120, 180, 260, GOLD_SHADOW, 120),   # right flank
        (1024, 920, 250, 140, GOLD_DARK, 120),      # under chin/neck
        (820, 700, 150, 180, GOLD_SHADOW, 120),     # left of head
        (1228, 700, 150, 180, GOLD_SHADOW, 120),    # right of head
        (960, 1610, 110, 70, GOLD_SHADOW, 120),
        (1088, 1610, 110, 70, GOLD_SHADOW, 120),
    ]
    lights = [
        (1024, 560, 220, 180, GOLD_HI, 150),        # forehead
        (1024, 1250, 230, 220, GOLD_LIGHT, 130),    # chest glow
        (940, 1250, 70, 300, GOLD_LIGHT, 110),      # leg highlight
        (1108, 1250, 70, 300, GOLD_LIGHT, 110),
    ]
    shade_region(dog, mask, lights, shadows)

    # fur texture
    fur_strokes(dog, mask, rng)

    # ear feathering (hangs straight down off the bottom tips)
    feather_edge(dog, [left_feather, right_feather], rng, GOLD_DARK, count=70)
    # soft shadow where each ear tucks behind the head
    es = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    de = ImageDraw.Draw(es)
    de.ellipse([862, 520, 952, 860], fill=GOLD_SHADOW + (110,))
    de.ellipse([1096, 520, 1186, 860], fill=GOLD_SHADOW + (110,))
    es = es.filter(ImageFilter.GaussianBlur(30))
    es.putalpha(Image.composite(es.getchannel("A"),
                                Image.new("L", (size, size), 0), mask))
    dog.alpha_composite(es)

    # chest feathering
    feather_edge(dog, [[(900, 1500), (1024, 1540), (1148, 1500)]], rng,
                 CREAM, count=60)

    # face on top
    draw_face(dog, rng)

    # soft warm rim so the dog separates from the background without a muddy edge
    outline = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    edge = mask.filter(ImageFilter.FIND_EDGES).filter(ImageFilter.GaussianBlur(3))
    outline.paste(GOLD_SHADOW + (90,), (0, 0), edge)
    dog.alpha_composite(outline)

    canvas.alpha_composite(dog)
    return mask


# ---------------------------------------------------------------------------
# Cushion + fluff scene
# ---------------------------------------------------------------------------
def draw_cushion(canvas, rng, front=False):
    size = canvas.size[0]
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    if not front:
        # teal sofa cushion slab on the floor (the dog sits on it)
        d.rounded_rectangle([296, 1512, 1752, 1912], radius=96,
                            fill=TEAL + (255,))
        # lighter top seating face
        d.rounded_rectangle([320, 1512, 1728, 1672], radius=90,
                            fill=TEAL_LIGHT + (255,))
        # piping seam + a little side shading
        d.line([(330, 1668), (1718, 1668)], fill=TEAL_PIPE + (255,), width=12)
        d.rounded_rectangle([296, 1820, 1752, 1912], radius=96,
                            fill=TEAL_DARK + (120,))
        # tufted buttons
        for bx in (470, 1024, 1578):
            d.ellipse([bx - 16, 1584, bx + 16, 1616], fill=TEAL_PIPE + (255,))
    else:
        # --- the rip: a jagged dark gash torn across the front face ---
        top = [(548, 1724)]
        x = 548
        while x < 1500:
            x += rng.uniform(46, 86)
            top.append((x, 1690 + rng.uniform(-46, 48)))
        bottom = []
        x = 1500
        while x > 548:
            x -= rng.uniform(46, 86)
            bottom.append((x, 1792 + rng.uniform(-30, 42)))
        interior = [(548, 1760)] + top + [(1500, 1760)] + bottom
        d.polygon(interior, fill=TEAL_DARK + (255,))
        # torn fabric lips (lighter teal) + frayed threads
        upper_lip = [(548, 1724)] + top + [(1500, 1724)]
        d.line(upper_lip, fill=TEAL_LIGHT + (235,), width=7)
        d.line([(548, 1792)] + bottom + [(1500, 1792)],
               fill=TEAL_PIPE + (235,), width=6)
        for p in top:
            ang = -math.pi / 2 + rng.uniform(-0.5, 0.5)
            ln = rng.uniform(16, 46)
            d.line([p, (p[0] + math.cos(ang) * ln, p[1] + math.sin(ang) * ln)],
                   fill=TEAL_LIGHT + (200,), width=3)
    canvas.alpha_composite(layer)


ZTAPE = (70, 90, 96)
ZTEETH = (170, 172, 178)
ZMETAL = (150, 152, 158)


def draw_zipper(canvas, rng):
    """A chewed, half-unzipped zipper dangling across the wreckage (drawn last
    so the comedic detail stays visible on top of the fluff)."""
    size = canvas.size[0]
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    ax, ay = 1548, 1862          # far end of the closed run
    bx, by = 1236, 1848          # the slider / split point
    d.line([(bx, by), (ax, ay)], fill=ZTAPE + (255,), width=18)
    for k in range(13):
        t = k / 12.0
        xx, yy = bx + (ax - bx) * t, by + (ay - by) * t
        if k in (4, 9):          # teeth chewed out
            continue
        off = 10 if k % 2 == 0 else -10
        d.rectangle([xx - 7, yy + off - 6, xx + 7, yy + off + 6],
                    fill=ZTEETH + (255,))
    # mangled slider body
    d.rounded_rectangle([bx - 26, by - 22, bx + 20, by + 30], radius=9,
                        fill=ZMETAL + (255,))
    d.rounded_rectangle([bx - 19, by - 15, bx + 13, by + 23], radius=6,
                        fill=(110, 112, 118, 255))
    # unzipped tapes splaying open to the left
    for (ex, ey) in [(bx - 250, by - 58), (bx - 262, by + 76)]:
        mx = (bx + ex) / 2 + rng.uniform(-14, 14)
        my = (by + ey) / 2 + rng.uniform(-14, 14)
        d.line([(bx, by), (mx, my), (ex, ey)], fill=ZTAPE + (255,), width=14)
        for k in range(8):
            t = k / 7.0
            xx = bx + (ex - bx) * t + rng.uniform(-3, 3)
            yy = by + (ey - by) * t + rng.uniform(-3, 3)
            if rng.random() < 0.22:
                continue
            d.rectangle([xx - 5, yy - 5, xx + 5, yy + 5], fill=ZTEETH + (255,))
    # dangling, gnawed pull tab
    px, py = bx - 4, by + 30
    d.line([(px, py), (px + 36, py + 118), (px + 2, py + 214)],
           fill=(122, 124, 132, 255), width=12)
    d.ellipse([px - 16, py + 200, px + 36, py + 252], fill=ZMETAL + (255,))
    d.ellipse([px - 3, py + 213, px + 23, py + 239], fill=TEAL_DARK + (255,))
    canvas.alpha_composite(layer)


def scatter_fluff(canvas, rng, band, count, rmin, rmax, blur=0, xrange=None):
    size = canvas.size[0]
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    y0, y1 = band
    x0, x1 = xrange if xrange else (120, size - 120)
    for _ in range(count):
        cx = rng.uniform(x0, x1)
        cy = rng.uniform(y0, y1)
        r = rng.uniform(rmin, rmax)
        fluff_puff(d, cx, cy, r, rng, lobes=rng.randint(5, 8))
    if blur:
        layer = layer.filter(ImageFilter.GaussianBlur(blur))
    canvas.alpha_composite(layer)


# ---------------------------------------------------------------------------
# Finishing
# ---------------------------------------------------------------------------
def add_vignette(img):
    size = img.size[0]
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy = size * 0.5, size * 0.47
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) / (size * 0.7)
    v = np.clip((r - 0.62) / 0.5, 0, 1) ** 1.6
    arr = np.array(img.convert("RGB"), np.float32)
    arr *= (1 - v[..., None] * 0.42)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def add_grain(img, rng_np):
    arr = np.array(img, np.float32)
    noise = rng_np.normal(0, 3.2, arr.shape[:2])[..., None]
    arr = np.clip(arr + noise, 0, 255)
    return Image.fromarray(arr.astype(np.uint8), "RGB")


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------
def render():
    rng = random.Random(SEED)
    rng_np = np.random.default_rng(SEED)

    bg = make_background(SS).convert("RGBA")

    # ground shadow under the cushion
    soft_shadow(bg, [("ellipse", [360, 1740, 1690, 1950])],
                color=(60, 38, 22), blur=70, alpha=130)

    # drifting stuffing in the air behind the dog (blurred for depth), balanced
    back_air = Image.new("RGBA", (SS, SS), (0, 0, 0, 0))
    ba = ImageDraw.Draw(back_air)
    air_spots = [(296, 560), (472, 912), (236, 1192), (712, 404),
                 (1752, 560), (1576, 912), (1812, 1192), (1336, 404),
                 (1024, 300)]
    for (px, py) in air_spots:
        jx = px + rng.uniform(-56, 56)
        jy = py + rng.uniform(-48, 48)
        fluff_puff(ba, jx, jy, rng.uniform(44, 80), rng, lobes=rng.randint(4, 6))
    back_air = back_air.filter(ImageFilter.GaussianBlur(4))
    bg.alpha_composite(back_air)

    # cushion slab behind/under the dog
    draw_cushion(bg, rng, front=False)
    # a few clumps peeking up behind the shoulders
    scatter_fluff(bg, rng, (880, 1120), 6, 70, 120, blur=3)

    # the dog
    render_dog(bg, rng)

    # torn cushion front face + chewed zipper, over the dog's lower body
    draw_cushion(bg, rng, front=True)

    # --- the explosion: stuffing bursting out of the rip ---
    burst = Image.new("RGBA", (SS, SS), (0, 0, 0, 0))
    bd = ImageDraw.Draw(burst)
    cxr, cyr = 1024, 1700
    for _ in range(28):
        ang = rng.uniform(0, 2 * math.pi)
        dist = abs(rng.gauss(0, 1)) * 300
        px = cxr + math.cos(ang) * dist * 1.6
        py = cyr + math.sin(ang) * dist * 0.72 - 40
        r = max(44, rng.uniform(58, 150) * (1.0 - dist / 1500))
        fluff_puff(bd, px, py, r, rng, lobes=rng.randint(5, 8))
    bg.alpha_composite(burst)

    # settled piles on the floor, balanced to each side
    scatter_fluff(bg, rng, (1716, 1912), 7, 72, 140, xrange=(150, 760))
    scatter_fluff(bg, rng, (1716, 1912), 7, 72, 140, xrange=(1288, 1898))

    # the chewed zipper, dangling across the wreckage (on top of the fluff)
    draw_zipper(bg, rng)

    # stray tufts: the smoking gun -- one on the nose bridge, one on an ear
    d = ImageDraw.Draw(bg)
    fluff_puff(d, 1024, 790, 30, rng, lobes=5)     # perched on the nose bridge
    fluff_puff(d, 726, 740, 44, rng, lobes=6)      # caught on the left ear

    # downscale
    bg_rgb = bg.convert("RGB")
    bg_rgb = add_vignette(bg_rgb)
    final = bg_rgb.resize((OUT, OUT), Image.LANCZOS)
    final = add_grain(final, rng_np)

    save_entry(final)
    final.resize((300, 300), Image.LANCZOS).save(PREVIEW_PNG)
    return final


def save_entry(img):
    img.save(ENTRY_PNG, "PNG", optimize=True)
    size = os.path.getsize(ENTRY_PNG)
    if size > MAX_BYTES:
        # quantize to shrink while keeping the cartoon look
        for colors in (256, 192, 128, 96, 64):
            q = img.quantize(colors=colors, method=Image.MAXCOVERAGE, dither=0)
            q.save(ENTRY_PNG, "PNG", optimize=True)
            size = os.path.getsize(ENTRY_PNG)
            if size <= MAX_BYTES:
                break
    return size


if __name__ == "__main__":
    render()
    sz = os.path.getsize(ENTRY_PNG)
    im = Image.open(ENTRY_PNG)
    print(f"entry.png {im.size[0]}x{im.size[1]} {sz} bytes ({sz/1024:.1f} KiB)")
