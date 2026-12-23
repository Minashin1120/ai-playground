#!/usr/bin/env python3
"""Generate Web logo SVG, favicon.ico, and PWA PNG icons from the Android app icon geometry.

The geometry mirrors `android/app/src/main/res/drawable/ic_playground.xml` and
`ic_launcher_foreground.xml` (108x108 viewport, #5356D8 indigo backdrop, white
speech bubble, #5356D8 four-point sparkle).

Uses only the Python standard library (analytical supersampled rasterizer) so
it runs cleanly without Pillow or CairoSVG.

Usage:
    python3 scripts/generate_web_logo_assets.py
"""
from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PWA_DIR = ROOT / "static" / "pwa"

VIEWPORT = 108.0
INDIGO_HEX = "#5356D8"
INDIGO_RGB = (0x53, 0x56, 0xD8)
WHITE_RGB = (0xFF, 0xFF, 0xFF)

# Same path data as android/app/src/main/res/drawable/ic_playground.xml
BUBBLE_PATH_D = "M25,27h58v43h-34l-16,13v-13h-8z"
SPARKLE_PATH_D = "M54,32l4,12l12,4l-12,4l-4,12l-4,-12l-12,-4l12,-4z"

# Exact vertices in 108x108 viewport coordinates
BUBBLE_POLY = [
    (25.0, 27.0),
    (83.0, 27.0),
    (83.0, 70.0),
    (49.0, 70.0),
    (33.0, 83.0),
    (33.0, 70.0),
    (25.0, 70.0),
]
SPARKLE_POLY = [
    (54.0, 32.0),
    (58.0, 44.0),
    (70.0, 48.0),
    (58.0, 52.0),
    (54.0, 64.0),
    (50.0, 52.0),
    (38.0, 48.0),
    (50.0, 44.0),
]

# Adaptive/maskable safe-zone scale from ic_launcher_foreground.xml
MASKABLE_SCALE = 0.78
ROUNDED_CORNER_RADIUS = 24.0


def _scale_poly(poly: list[tuple[float, float]], scale: float, cx: float = 54.0, cy: float = 54.0) -> list[tuple[float, float]]:
    return [(cx + (x - cx) * scale, cy + (y - cy) * scale) for x, y in poly]


def _point_in_poly(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    x1, y1 = poly[-1]
    for x2, y2 in poly:
        if (y1 > y) != (y2 > y):
            x_intersect = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_intersect:
                inside = not inside
        x1, y1 = x2, y2
    return inside


def _point_in_rounded_square(x: float, y: float, radius: float) -> bool:
    if radius <= 0.0:
        return True
    lo = radius
    hi = VIEWPORT - radius
    if lo <= x <= hi or lo <= y <= hi:
        return True
    cx = lo if x < lo else hi
    cy = lo if y < lo else hi
    dx = x - cx
    dy = y - cy
    return dx * dx + dy * dy <= radius * radius


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _encode_png_rgba(width: int, height: int, rgba_rows: list[bytes]) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    raw = b"".join(b"\x00" + row for row in rgba_rows)
    idat = zlib.compress(raw, level=9)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def _encode_png_rgb(width: int, height: int, rgb_rows: list[bytes]) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + row for row in rgb_rows)
    idat = zlib.compress(raw, level=9)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def render_icon_png(size: int, *, rounded: bool, scale: float = 1.0, supersample: int = 8) -> bytes:
    """Render the icon at `size x size` pixels with supersampled anti-aliasing."""
    bubble = _scale_poly(BUBBLE_POLY, scale)
    sparkle = _scale_poly(SPARKLE_POLY, scale)
    radius = ROUNDED_CORNER_RADIUS if rounded else 0.0

    # Bounding boxes in viewport space for fast skipping
    bx_min = min(p[0] for p in bubble)
    bx_max = max(p[0] for p in bubble)
    by_min = min(p[1] for p in bubble)
    by_max = max(p[1] for p in bubble)

    sx_min = min(p[0] for p in sparkle)
    sx_max = max(p[0] for p in sparkle)
    sy_min = min(p[1] for p in sparkle)
    sy_max = max(p[1] for p in sparkle)

    step = VIEWPORT / size
    sub_offsets = [(i + 0.5) / supersample for i in range(supersample)]
    total_samples = supersample * supersample

    ir, ig, ib = INDIGO_RGB
    wr, wg, wb = WHITE_RGB
    rows: list[bytes] = []

    for py in range(size):
        y0 = py * step
        y1 = (py + 1) * step
        row_in_bubble_y = not (y1 < by_min or y0 > by_max)
        row_in_corner_y = rounded and (y0 < radius or y1 > VIEWPORT - radius)
        row = bytearray(size * (4 if rounded else 3))

        for px in range(size):
            x0 = px * step
            x1 = (px + 1) * step
            near_corner = row_in_corner_y and (x0 < radius or x1 > VIEWPORT - radius)
            near_bubble = row_in_bubble_y and not (x1 < bx_min or x0 > bx_max)

            if not near_corner and not near_bubble:
                if rounded:
                    off = px * 4
                    row[off] = ir
                    row[off + 1] = ig
                    row[off + 2] = ib
                    row[off + 3] = 255
                else:
                    off = px * 3
                    row[off] = ir
                    row[off + 1] = ig
                    row[off + 2] = ib
                continue

            # Premultiplied RGBA accumulation across supersamples
            acc_r = 0
            acc_g = 0
            acc_b = 0
            acc_a = 0
            for oy in sub_offsets:
                vy = y0 + oy * step
                in_by = by_min <= vy <= by_max
                in_sy = sy_min <= vy <= sy_max
                for ox in sub_offsets:
                    vx = x0 + ox * step
                    if near_corner and not _point_in_rounded_square(vx, vy, radius):
                        continue
                    acc_a += 1
                    if in_by and bx_min <= vx <= bx_max and _point_in_poly(vx, vy, bubble):
                        if in_sy and sx_min <= vx <= sx_max and _point_in_poly(vx, vy, sparkle):
                            acc_r += ir
                            acc_g += ig
                            acc_b += ib
                        else:
                            acc_r += wr
                            acc_g += wg
                            acc_b += wb
                    else:
                        acc_r += ir
                        acc_g += ig
                        acc_b += ib

            if rounded:
                off = px * 4
                if acc_a == 0:
                    row[off] = 0
                    row[off + 1] = 0
                    row[off + 2] = 0
                    row[off + 3] = 0
                else:
                    row[off] = round(acc_r / acc_a)
                    row[off + 1] = round(acc_g / acc_a)
                    row[off + 2] = round(acc_b / acc_a)
                    row[off + 3] = round(255 * acc_a / total_samples)
            else:
                off = px * 3
                row[off] = round(acc_r / total_samples)
                row[off + 1] = round(acc_g / total_samples)
                row[off + 2] = round(acc_b / total_samples)

        rows.append(bytes(row))

    if rounded:
        return _encode_png_rgba(size, size, rows)
    return _encode_png_rgb(size, size, rows)


def encode_ico(png_frames: list[tuple[int, bytes]]) -> bytes:
    """Pack PNG-compressed frames into a standard multi-size Windows ICO file."""
    header = struct.pack("<HHH", 0, 1, len(png_frames))
    offset = 6 + 16 * len(png_frames)
    entries = []
    bodies = []
    for size, png_data in png_frames:
        dim = 0 if size >= 256 else size
        entries.append(struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(png_data), offset))
        bodies.append(png_data)
        offset += len(png_data)
    return header + b"".join(entries) + b"".join(bodies)


def build_logo_svg() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 108 108" width="108" height="108">\n'
        f'  <rect width="108" height="108" rx="{int(ROUNDED_CORNER_RADIUS)}" fill="{INDIGO_HEX}"/>\n'
        f'  <path fill="#FFFFFF" d="{BUBBLE_PATH_D}"/>\n'
        f'  <path fill="{INDIGO_HEX}" d="{SPARKLE_PATH_D}"/>\n'
        "</svg>\n"
    )


def main() -> int:
    PWA_DIR.mkdir(parents=True, exist_ok=True)

    (PWA_DIR / "logo.svg").write_text(build_logo_svg(), encoding="utf-8")

    # Small favicon PNGs & multi-size ICO (rounded square with transparent corners)
    png_16 = render_icon_png(16, rounded=True, scale=1.0, supersample=12)
    png_32 = render_icon_png(32, rounded=True, scale=1.0, supersample=10)
    png_48 = render_icon_png(48, rounded=True, scale=1.0, supersample=8)
    (PWA_DIR / "favicon-32.png").write_bytes(png_32)
    (PWA_DIR / "favicon.ico").write_bytes(encode_ico([(16, png_16), (32, png_32), (48, png_48)]))

    # Standard PWA icons (rounded square with transparent corners)
    (PWA_DIR / "icon-192.png").write_bytes(render_icon_png(192, rounded=True, scale=1.0, supersample=6))
    (PWA_DIR / "icon-512.png").write_bytes(render_icon_png(512, rounded=True, scale=1.0, supersample=4))

    # Maskable PWA icon (full-bleed opaque indigo + 0.78 safe-zone scale matching Android adaptive icon)
    (PWA_DIR / "icon-512-maskable.png").write_bytes(
        render_icon_png(512, rounded=False, scale=MASKABLE_SCALE, supersample=4)
    )

    # Apple touch icon (full-bleed opaque indigo — iOS applies its own mask and blackens transparency)
    (PWA_DIR / "apple-touch-icon.png").write_bytes(
        render_icon_png(180, rounded=False, scale=1.0, supersample=6)
    )

    print("Generated Web logo and PWA assets in", PWA_DIR)
    for name in (
        "logo.svg",
        "favicon.ico",
        "favicon-32.png",
        "apple-touch-icon.png",
        "icon-192.png",
        "icon-512.png",
        "icon-512-maskable.png",
    ):
        p = PWA_DIR / name
        print(f"  {name}: {p.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
