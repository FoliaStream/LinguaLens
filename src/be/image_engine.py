import io

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.be.fonts import font_for

MAX_SIDE = 2000
MIN_FONT = 7


def prepare_image(data: bytes) -> bytes:
    """Fixes phone rotation and caps the size. The AI and the drawing must use this same picture."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()

###################
# --- COLOURS -----
###################

def _lum(c):
    return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]


def _contrast(bg):
    return (0, 0, 0) if _lum(bg) > 140 else (255, 255, 255)


def _px(box, W, H):
    ymin, xmin, ymax, xmax = box
    x0, x1 = int(xmin * W / 1000), int(xmax * W / 1000)
    y0, y1 = int(ymin * H / 1000), int(ymax * H / 1000)
    x0, y0 = max(0, x0), max(0, y0)
    return x0, y0, min(W, max(x1, x0 + 1)), min(H, max(y1, y0 + 1))


def _background(arr, x0, y0, x1, y1):
    """Median colour of a ring just outside the box."""
    H, W = arr.shape[:2]
    m = max(3, int((y1 - y0) * 0.3))
    ex0, ey0, ex1, ey1 = max(0, x0 - m), max(0, y0 - m), min(W, x1 + m), min(H, y1 + m)
    region = arr[ey0:ey1, ex0:ex1]
    mask = np.ones(region.shape[:2], dtype=bool)
    mask[y0 - ey0:y1 - ey0, x0 - ex0:x1 - ex0] = False
    ring = region[mask]
    if ring.size == 0:
        ring = arr[y0:y1, x0:x1].reshape(-1, 3)
    return tuple(int(v) for v in np.median(ring, axis=0))


def _foreground(arr, x0, y0, x1, y1, bg):
    """Mean of the pixels furthest from the background inside the box = the ink colour."""
    inside = arr[y0:y1, x0:x1].reshape(-1, 3).astype(float)
    if inside.size == 0:
        return _contrast(bg)
    d = np.linalg.norm(inside - np.array(bg, dtype=float), axis=1)
    if d.max() < 40:
        return _contrast(bg)
    fg = tuple(int(v) for v in inside[d >= np.percentile(d, 90)].mean(axis=0))
    return fg if abs(_lum(fg) - _lum(bg)) >= 90 else _contrast(bg)

##################
# --- DRAWING ----
##################

def render_image(data: bytes, blocks: list[dict], target: str) -> Image.Image:
    """The picture with the translations. It gets taller where added text needs room."""
    from src.be import reflow
    orig = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    return reflow.render_picture(orig, blocks, target)


def to_png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


SAVE_FORMATS = {"png": ("PNG", {}), "jpg": ("JPEG", {"quality": 95}), "jpeg": ("JPEG", {"quality": 95}),
                "webp": ("WEBP", {"quality": 95})}


def save_as(img: Image.Image, ext: str) -> bytes:
    """The picture in the same format as the one that was uploaded."""
    fmt, kwargs = SAVE_FORMATS[ext.lower()]
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kwargs)
    return buf.getvalue()

###################
# --- HIGHLIGHT ---
###################

def highlight_png(data: bytes, blocks: list[dict], selected=None) -> bytes:
    """The original page with numbered boxes. Green = will be replaced, yellow = kept as it is.
    The selected block is drawn thick and the others are faded."""
    base = Image.open(io.BytesIO(data)).convert("RGBA")
    W, H = base.size
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    r = max(9, W // 80)
    try:
        font = font_for("a", "English").pil(int(r * 1.2))
    except Exception:
        font = ImageFont.load_default()

    for b in blocks:
        x0, y0, x1, y1 = _px(b["box"], W, H)
        color = (39, 174, 96) if b["apply"] else (241, 196, 15)
        sel = selected is None or b["n"] == selected
        d.rectangle([x0, y0, x1, y1], fill=color + ((70 if sel else 20),),
                    outline=color + ((255 if sel else 90),), width=4 if b["n"] == selected else 1)
        if sel:
            cx, cy = min(max(x0, r), W - r), min(max(y0, r), H - r)
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color + (235,))
            label = str(b["n"])
            bb = d.textbbox((0, 0), label, font=font)
            d.text((cx - (bb[2] - bb[0]) / 2 - bb[0], cy - (bb[3] - bb[1]) / 2 - bb[1]),
                   label, fill=(255, 255, 255, 255), font=font)
    return to_png(Image.alpha_composite(base, overlay).convert("RGB"))