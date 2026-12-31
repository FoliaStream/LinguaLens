"""Writes translations without shrinking or cutting: the page gets taller where room is needed.

Original lines that are kept are never redrawn. Added lines go under their source, everything below moves down.
Only a block whose original lines changed (something deleted or edited) is erased and written again.
"""
import io
import re

import numpy as np
from PIL import Image, ImageDraw

from src.be.fonts import Fonts, wrap_text
from src.be import image_engine

LINE = 1.2


def added_lines(old: str, new: str):
    """The extra lines if every original line is still there in order, otherwise None."""
    rest, extra = [l.strip() for l in old.split("\n")], []
    for line in new.split("\n"):
        if rest and line.strip() == rest[0]:
            rest.pop(0)
        elif line.strip():
            extra.append(line.strip())
    return None if rest else extra


def unwrap(text):
    """Joins lines that were only broken because the original box was narrow, so the text can flow again."""
    return re.sub(r"\n(?=[a-zà-ỹđ]|\d+\))", " ", text)


def ink_mask(img: Image.Image) -> np.ndarray:
    """True where there is writing. Long straight lines (table borders) do not count."""
    g = np.asarray(img.convert("L"), dtype=np.int16)
    base = np.median(g[::4, ::4])
    ink = np.abs(g - base) > 45
    H, W = ink.shape
    for axis, length in ((1, max(40, W // 12)), (0, max(30, H // 40))):
        a = ink if axis == 1 else ink.T
        lines = np.zeros_like(a)
        for i, row in enumerate(a):
            edges = np.flatnonzero(np.diff(np.r_[0, row.view(np.int8), 0]))
            for s, e in zip(edges[::2], edges[1::2]):
                if e - s >= length:
                    lines[i, s:e] = True
        ink = ink & ~(lines if axis == 1 else lines.T)
    return ink


def pieces(mask, gap=14):
    """Boxes [x0, y0, x1, y1] of the pieces of writing really on the page: touching letters and words."""
    boxes, parent, prev = [], [], []

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for y, row in enumerate(mask):
        xs = np.flatnonzero(row)
        cur = []
        if xs.size:
            cut = np.flatnonzero(np.diff(xs) > gap)
            for x0, x1 in zip(xs[np.r_[0, cut + 1]], xs[np.r_[cut, xs.size - 1]] + 1):
                i = len(boxes)
                boxes.append([int(x0), y, int(x1), y + 1])
                parent.append(i)
                for px0, px1, j in prev:
                    if px0 < x1 and x0 < px1:
                        parent[find(j)] = find(i)
                cur.append((x0, x1, i))
        prev = cur
    out = {}
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        r = out.setdefault(find(i), [x0, y0, x1, y1])
        r[:] = min(r[0], x0), min(r[1], y0), max(r[2], x1), max(r[3], y1)
    return [r for r in out.values() if r[2] - r[0] > 1 and r[3] - r[1] > 1]


def real_boxes(mask, rough):
    """Replaces the rough boxes of the AI by the exact area of the writing that belongs to each of them,
    so that no word is left behind. Returns [(box, height of a text line)]."""
    found = pieces(mask)
    heights = [y1 - y0 for _, y0, _, y1 in found if 10 <= y1 - y0 <= 80]
    lh = float(np.median(heights)) if heights else 20.0
    mine = [[] for _ in rough]
    for x0, y0, x1, y1 in found:
        if x0 <= mask.shape[1] * 0.015 or x1 >= mask.shape[1] * 0.985:
            continue                                           # scan shadow at the edge of the page
        if y1 - y0 > 3 * lh:
            continue                                           # a drawing, or lines that touch: see below
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        best = None
        for i, (a0, b0, a1, b1) in enumerate(rough):
            dx, dy = max(a0 - cx, 0, cx - a1), max(b0 - cy, 0, cy - b1)
            if dy < 1.3 * lh and dx < 4 * lh and (best is None or (dy * 3 + dx) < best[0]):
                best = (dy * 3 + dx, i)
        if best:
            mine[best[1]].append((x0, y0, x1, y1))
    result = []
    for box, got in zip(rough, mine):
        if not got:
            result.append((box, lh))
            continue
        area = (min(g[0] for g in got), min(g[1] for g in got), max(g[2] for g in got), max(g[3] for g in got))
        # never trust an area much smaller than the AI's box (touching lines): then the whole box is erased too
        if area[3] - area[1] < 0.8 * (box[3] - box[1]) or area[2] - area[0] < 0.8 * (box[2] - box[0]):
            area = (min(area[0], box[0]), min(area[1], box[1]), max(area[2], box[2]), max(area[3], box[3]))
        tall = [y1 - y0 for _, y0, _, y1 in got if y1 - y0 >= 10]
        result.append((area,
                       float(np.median(tall)) if tall else lh))
    return result


def cell_right(img, x0, y0, x1, y1, page_right):
    """The vertical table line to the right of a text, or the right margin of the page if there is none."""
    g = np.asarray(img.convert("L"), dtype=np.int16)
    start, end = int(x0 + 0.6 * (x1 - x0)), img.width
    part = g[max(0, y0 - 5):y1 + 5, start:end]
    if part.size:
        line = (np.abs(part - np.median(part)) > 18).mean(axis=0) > 0.97   # dark over the whole height
        if line.any():
            return start + int(line.argmax()) - 6
    return int(page_right)


def right_limit(img, mask, x0, y0, x1, y1, page_right):
    """How far a line may run to the right: never over a table line, the next writing or the margin."""
    cell = cell_right(img, x0, y0, x1, y1, page_right)
    x = x1
    while x < cell and not mask[y0:y1, x:x + 8].any():
        x += 1
    return max(x0 + 20, min(x, cell))


def safe_rows(img: Image.Image, mask):
    """Rows where the page can be opened: no writing, only background and vertical borders."""
    g = np.asarray(img.convert("L"), dtype=np.int16)
    blank = ~mask.any(axis=1)
    horizontal = (np.abs(g - np.median(g[::4, ::4])) > 25).mean(axis=1)
    same = np.r_[True, np.abs(np.diff(g, axis=0)).mean(axis=1) < 3]
    return blank & (same | (horizontal < 0.05))


def keep_whole(safe, spans):
    """The page is never opened inside a block, even where the neighbouring cells are empty."""
    for top, bottom in spans:
        safe[max(0, int(top)):max(0, int(bottom))] = False
    return safe


def layout(blocks, boxes, safe, H, spans=()):
    """blocks[i] needs need[i] extra height below boxes[i] (x0, top, x1, bottom; need).
    Returns cuts {y: extra height} and the position of every new text as (y on the old page, offset within a cut)."""
    cuts, places = {}, [None] * len(blocks)
    order = sorted(range(len(boxes)), key=lambda i: boxes[i][3])
    for i in order:
        x0, _, x1, bottom, need = boxes[i]
        if need <= 0:
            continue
        y = int(min(H - 1, bottom + 1))
        while y < H - 1 and not safe[y]:
            y += 1
        below = [t for t, _ in spans if t >= bottom - 8]
        if below and y > min(below) and need > 0:
            y = int(max(bottom, min(below) - 1))
        y = next((c for c in cuts if abs(c - y) <= 8), y)     # cells of one row share one cut
        offset = 0
        for j in order:                                       # text already placed above in this column, same cut
            if places[j] and places[j][1] == y and min(x1, boxes[j][2]) > max(x0, boxes[j][0]):
                offset = max(offset, places[j][2] + boxes[j][4])
        places[i] = (bottom, y, offset)
        cuts[y] = max(cuts.get(y, 0), int(np.ceil(offset + need)))
    return cuts, places


def moved(y, cuts):
    return y + sum(h for c, h in cuts.items() if c <= y)


def stretch(img: Image.Image, cuts) -> Image.Image:
    """Opens the picture at every cut; the row at the cut is repeated, so borders and cell colours continue."""
    W, H = img.size
    out = Image.new("RGB", (W, H + sum(cuts.values())), "white")
    src_y = dst_y = 0
    for c in sorted(cuts):
        out.paste(img.crop((0, src_y, W, c)), (0, dst_y))
        dst_y += c - src_y
        out.paste(img.crop((0, c, W, c + 1)).resize((W, cuts[c])), (0, dst_y))
        dst_y += cuts[c]
        src_y = c
    out.paste(img.crop((0, src_y, W, H)), (0, dst_y))
    return out


def render_picture(orig: Image.Image, blocks, target) -> Image.Image:
    arr = np.asarray(orig)
    mask = ink_mask(orig)
    W, H = orig.size
    fonts = Fonts(target)
    erased = orig.copy()
    draw = ImageDraw.Draw(erased)
    jobs, boxes = [], []
    exact = real_boxes(mask, [image_engine._px(b["box"], W, H) for b in blocks])
    page_right = max((e[0][2] for e in exact), default=W)
    for b, (box, line_h) in zip(blocks, exact):
        if not b["apply"] or b["translation"] == b["text"]:
            continue
        x0, y0, x1, y1 = box
        if int(b.get("lines", 1)) >= 3:                       # a paragraph: erase at least all of the AI's box
            a0, b0, a1, b1 = image_engine._px(b["box"], W, H)
            x0, y0, x1, y1 = min(x0, a0), min(y0, b0), max(x1, a1), max(y1, b1)
        size = max(image_engine.MIN_FONT, int(round(line_h)))
        bg = image_engine._background(arr, x0, y0, x1, y1)
        fg = image_engine._foreground(arr, x0, y0, x1, y1, bg)
        extra = added_lines(b["text"], b["translation"])
        text = unwrap(b["translation"]) if extra is None else "\n".join(extra)
        if extra is None:
            draw.rectangle([x0 - 1, y0 - 1, x1 + 1, y1 + 1], fill=bg)
        if not text.strip():
            continue
        limit = right_limit(orig, mask, x0, y0, x1, y1, page_right)
        centred = b.get("align") == "center"
        width = min(x1 - x0, limit - x0) if centred else (limit - x0)
        lines = wrap_text(text, lambda t, s=size: fonts.pil_width(t, s), width)
        height = len(lines) * size * LINE
        if extra is None:                                     # rewritten in place, room only for the overflow
            top, need = y0, height - (y1 - y0)
        else:
            top, need = y1 + 2, height + 4
        jobs.append((b, x0, width, top, lines, size, fg, extra is None))
        boxes.append((x0, top, x0 + width, y1, max(0, need)))
    spans = [(e[0][1], e[0][3]) for e in exact]               # all blocks, also the unchanged ones
    cuts, places = layout(jobs, boxes, keep_whole(safe_rows(erased, ink_mask(erased)), spans), H, spans)
    page = stretch(erased, cuts) if cuts else erased
    draw = ImageDraw.Draw(page)
    written = []                                              # (left, right, bottom) of the text already drawn
    for (b, x0, width, top, lines, size, fg, rewrite), place in zip(jobs, places):
        if rewrite:
            y = moved(top, {c: h for c, h in cuts.items() if c <= top})
        else:
            bottom, cut, offset = place
            y = moved(bottom, {c: h for c, h in cuts.items() if c < cut}) + offset + 2
        y = max([y] + [e + 2 for l, r, e in written if x0 < r and l < x0 + width and e > y])
        end = y + len(lines) * size * LINE
        written.append((x0, x0 + width, end))
        if end > page.height:                                 # never lose the last lines
            taller = Image.new("RGB", (page.width, int(end) + 20), "white")
            taller.paste(page, (0, 0))
            page, draw = taller, ImageDraw.Draw(taller)
        for line in lines:
            w = fonts.pil_width(line, size)
            align = b.get("align", "left")
            x = x0 if align == "left" else x0 + (width - w) / 2 if align == "center" else x0 + width - w
            for f, run in fonts.runs(line):
                draw.text((x, y), run, font=f.pil(size), fill=fg)
                x += f.pil(size).getlength(run)
            y += size * LINE
    return page


###############
# --- PDF ---
###############

def render_pdf(data: bytes, blocks, target, kinds, pages=None) -> bytes:
    """Every page of the PDF (or only `pages`), made taller where needed and split into normal-sized pages."""
    from src.be import pdf_engine as P
    pm = P.pymupdf
    src, out = P.open_pdf(data), pm.open()
    fonts = Fonts(target)
    try:
        for pno in pages or range(1, src.page_count + 1):
            todo = [b for b in blocks if b["page"] == pno and b["apply"] and b["translation"] != b["text"]]
            if not todo:
                out.insert_pdf(src, from_page=pno - 1, to_page=pno - 1)
                continue
            on_page = [b for b in blocks if b["page"] == pno]
            _pdf_page(pm, P, src, out, pno, todo, on_page, kinds[pno - 1], target, fonts)
        try:
            out.subset_fonts()
        except Exception:
            pass
        return out.tobytes(garbage=4, deflate=True)
    finally:
        src.close()
        out.close()


def _pdf_page(pm, P, src, out, pno, todo, on_page, kind, target, fonts):
    one = pm.open()
    one.insert_pdf(src, from_page=pno - 1, to_page=pno - 1)
    page = one[0]
    page.remove_rotation()
    W, H = page.rect.width, page.rect.height
    k = P.SCAN_DPI / 72                                       # picture pixels per point

    def shot(p):
        pix = p.get_pixmap(dpi=P.SCAN_DPI)
        return Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")

    before = shot(page)
    if kind in ("scan", "ocr"):                               # pictures: same method as for image files
        result = render_picture(before, on_page, target)
        ph = before.height
        rows = safe_rows(result, ink_mask(result))
        for top, bottom in _page_breaks(rows, result.height, ph, int(36 * k)):
            sheet = Image.new("RGB", (before.width, ph), "white")
            sheet.paste(result.crop((0, top, before.width, bottom)), (0, int(36 * k) if top else 0))
            buf = io.BytesIO()
            sheet.save(buf, format="JPEG", quality=92)
            out.new_page(width=W, height=H).insert_image(pm.Rect(0, 0, W, H), stream=buf.getvalue())
        return

    mask = ink_mask(before)
    jobs, boxes, erase = [], [], []
    page_right = max(b["box"][3] for b in on_page) / 1000 * before.width
    for b in todo:
        r = P._rect(b["box"], W, H)
        extra = added_lines(b["text"], b["translation"])
        text = b["translation"] if extra is None else "\n".join(extra)
        if extra is None:
            erase.append(r)
        if not text.strip():
            continue
        size = max(4.0, b["size"])
        px = [int(v * k) for v in (r.x0, r.y0, r.x1, r.y1)]
        limit = right_limit(before, mask, *px, page_right) / k
        width = min(r.width + 0.5, limit - r.x0) if b["align"] == "center" else limit - r.x0
        lines = wrap_text(text, lambda t, s=size: fonts.width(t, s), width)
        height = len(lines) * size * LINE
        top, need = (r.y0, height - r.height) if extra is None else (r.y1 + 1, height + 2)
        jobs.append((b, r.x0, width, top, lines, size, extra is None))
        boxes.append((r.x0 * k, top * k, (r.x0 + width) * k, r.y1 * k, max(0, need * k)))
    if erase:
        P._redact(page, erase)
    after = shot(page)
    spans = [(b["box"][0] / 1000 * after.height, b["box"][2] / 1000 * after.height) for b in on_page]
    cuts, places = layout(jobs, boxes, keep_whole(safe_rows(after, ink_mask(after)), spans), after.height)
    cuts_pt = {c / k: h / k for c, h in cuts.items()}

    tall = pm.open()
    total = H + sum(cuts_pt.values())
    canvas = tall.new_page(width=W, height=total)
    src_y = dst_y = 0.0
    for c in sorted(cuts_pt) + [H]:
        if c > src_y:
            canvas.show_pdf_page(pm.Rect(0, dst_y, W, dst_y + c - src_y), one, 0,
                                 clip=pm.Rect(0, src_y, W, c))
            dst_y += c - src_y
        if c in cuts_pt:                                      # stretch a thin strip to continue the borders
            canvas.show_pdf_page(pm.Rect(0, dst_y, W, dst_y + cuts_pt[c]), one, 0,
                                 clip=pm.Rect(0, c, W, c + 0.5), keep_proportion=False)
            dst_y += cuts_pt[c]
        src_y = c

    registered = set()
    for (b, x0, width, top, lines, size, rewrite), place in zip(jobs, places):
        if rewrite:
            y = moved(top, cuts_pt)
        else:
            bottom, cut, offset = place
            y = bottom / k + sum(h for c, h in cuts_pt.items() if c < cut / k) + offset / k + 1
        for f, _ in fonts.runs("\n".join(lines).replace("\n", "")):
            if f.name not in registered:
                canvas.insert_font(fontname=f.name, fontbuffer=f.buffer)
                registered.add(f.name)
        y += fonts.ascender("".join(lines)) * size
        for line in lines:
            w = fonts.width(line, size)
            x = x0 if b["align"] == "left" else x0 + (width - w) / 2 if b["align"] == "center" else x0 + width - w
            for f, run in fonts.runs(line):
                P._insert(canvas, (x, y), run, size, f.name, b["color"], b["bold"])
                x += f.width(run, size)
            y += size * LINE

    img = shot(canvas)
    rows = safe_rows(img, ink_mask(img))
    margin = 36
    for top, bottom in _page_breaks(rows, img.height, int(H * k), int(margin * k)):
        y0, y1 = top / k, min(total, bottom / k)
        start = margin if top else 0
        out.new_page(width=W, height=H).show_pdf_page(
            pm.Rect(0, start, W, start + y1 - y0), tall, 0, clip=pm.Rect(0, y0, W, y1))


def _page_breaks(rows, total, page_h, margin):
    """(top, bottom) of each output page, breaking between lines of text."""
    top = 0
    while top < total:
        room = page_h - (2 * margin if top else margin)
        if total - top <= page_h - (margin if top else 0):
            yield top, total
            return
        y = top + room
        while y > top + room // 2 and not rows[y]:
            y -= 1
        if not rows[y]:
            y = top + room
        yield top, y
        top = y