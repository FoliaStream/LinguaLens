"""PDF pages: find the text, remove it, write the translation in the same place.

Pages with real text are handled directly on the PDF (exact positions, sizes and colours, no AI needed
to locate anything). Scanned pages are handled as pictures (see image_engine).
Boxes are stored on a 0-1000 scale relative to the page, [ymin, xmin, ymax, xmax].
"""
import io
import re
import statistics
from collections import Counter

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf


from src.be.fonts import Fonts, join_lines, wrap_text, HAS_LETTERS, CJK_CHAR
from src.be import image_engine

MAX_PAGES = 30
MIN_TEXT_CHARS = 15
SCAN_DPI = 150


def open_pdf(data: bytes):
    return pymupdf.open(stream=data, filetype="pdf")


def _invisible_share(page) -> float:
    """Share of the letters on the page that are not drawn (the hidden text layer of a scanned, OCR-ed page)."""
    try:
        total = hidden = 0
        for span in page.get_texttrace():
            n = len(span.get("chars", ()))
            total += n
            if span.get("type") == 3:                         # 3 = text that is not painted
                hidden += n
        return hidden / total if total else 0.0
    except Exception:
        return 0.0


def page_kind(page) -> str:
    """'text': real text. 'ocr': a picture of a page with a hidden text layer (the text is read from that layer,
    no AI needed). 'scan': a picture only (the AI has to read it)."""
    if len(page.get_text().strip()) < MIN_TEXT_CHARS:
        return "scan"
    return "ocr" if _invisible_share(page) > 0.8 else "text"


def page_kinds(data: bytes) -> list[str]:
    doc = open_pdf(data)
    try:
        if doc.page_count > MAX_PAGES:
            raise ValueError(f"This PDF has {doc.page_count} pages, the limit is {MAX_PAGES}. Split it first.")
        return [page_kind(p) for p in doc]
    finally:
        doc.close()

#################
# --- READING ---
#################

def _rgb(c: int):
    return ((c >> 16) & 255) / 255, ((c >> 8) & 255) / 255, (c & 255) / 255


def _clusters(lines):
    """Lines that belong together: they overlap horizontally and follow each other.
    Cells side by side in a table, or a number and its heading, are separate pieces."""
    parent = list(range(len(lines)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            a, b = lines[i][1], lines[j][1]
            overlap = min(a[2], b[2]) - max(a[0], b[0])
            h = min(a[3] - a[1], b[3] - b[1])
            gap = max(a[1], b[1]) - min(a[3], b[3])
            if overlap > 0 and -0.2 * h < gap < 0.9 * h:
                parent[find(i)] = find(j)
    groups = {}
    for i, item in enumerate(lines):
        groups.setdefault(find(i), []).append(item)
    return [sorted(g, key=lambda x: (x[1][1], x[1][0])) for g in groups.values()]


def _blocks_from(b, pno, W, H):
    lines = []
    for l in b["lines"]:
        if abs(l["dir"][1]) > 0.1:
            continue                                         # vertical or rotated text stays as it is
        spans = l["spans"]
        text = "".join(s["text"] for s in spans)
        if text.strip():
            lines.append((text.strip(), l["bbox"], spans))
    # characters stacked one per line are vertical writing: leave them untouched
    singles = [x for x in lines if len(x[0]) == 1 and CJK_CHAR.match(x[0])]
    if len(singles) >= 3:
        lines = [x for x in lines if x not in singles]
    return [blk for blk in (_block_from_lines(g, pno, W, H) for g in _clusters(lines)) if blk]


VIETNAMESE = re.compile(r"[ăâđêôơưĂÂĐÊÔƠƯ\u1ea0-\u1ef9àáãèéìíòóõùúý]")
CJK_LETTER = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")


def _line_lang(text: str) -> str:
    cjk = len(CJK_LETTER.findall(text))
    if cjk and cjk >= 0.3 * (cjk + len(re.findall(r"[A-Za-z]", text))):
        return "zh"
    return "vi" if VIETNAMESE.search(text) else "other"


def _block_from_lines(lines, pno, W, H):
    maxw = max(bb[2] - bb[0] for _, bb, _ in lines)
    text = lines[0][0]
    for i in range(1, len(lines)):
        prev_w = lines[i - 1][1][2] - lines[i - 1][1][0]
        a, b = _line_lang(lines[i - 1][0]), _line_lang(lines[i][0])
        # a short line followed by another one, or a change of language, is a real line break
        # (the same sentence in Chinese, English and Vietnamese on consecutive lines); otherwise a wrapped paragraph
        if prev_w < 0.7 * maxw or (a != b and "zh" in (a, b) or {a, b} == {"vi", "other"}):
            text = text + "\n" + lines[i][0]
        else:
            text = join_lines(text, lines[i][0])
    if not HAS_LETTERS.search(text):
        return None                                          # numbers and symbols stay as they are

    spans = [s for _, _, sp in lines for s in sp if s["text"].strip()]
    size = statistics.median(s["size"] for s in spans)
    color = Counter(s["color"] for s in spans for _ in s["text"]).most_common(1)[0][0]
    bold = sum(len(s["text"]) for s in spans if s["flags"] & 16 or "bold" in s["font"].lower()) > \
        sum(len(s["text"]) for s in spans) / 2

    x0, y0 = min(bb[0] for _, bb, _ in lines), min(bb[1] for _, bb, _ in lines)
    x1, y1 = max(bb[2] for _, bb, _ in lines), max(bb[3] for _, bb, _ in lines)
    centered = len(lines) == 1 and abs((x0 + x1) / 2 - W / 2) < 0.03 * W and (x1 - x0) < 0.7 * W
    return {
        "page": pno, "engine": "pdf", "text": text, "translation": text,
        "box": [y0 / H * 1000, x0 / W * 1000, y1 / H * 1000, x1 / W * 1000],
        "size": float(size), "color": _rgb(color), "bold": bool(bold),
        "align": "center" if centered else "left", "lines": len(lines), "apply": True,
    }


def extract_blocks(data: bytes, kinds: list[str]) -> list[dict]:
    """Text blocks of every 'text' page, in reading order, numbered 1..N."""
    doc = open_pdf(data)
    blocks = []
    try:
        for pno, page in enumerate(doc, 1):
            if kinds[pno - 1] == "scan":
                continue
            W, H = page.rect.width, page.rect.height
            d = page.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)
            page_blocks = []
            for b in d["blocks"]:
                if b["type"] == 0:
                    page_blocks += _blocks_from(b, pno, W, H)
            if kinds[pno - 1] == "ocr":
                for blk in page_blocks:
                    blk["engine"] = "img"                    # the visible text is in the picture: it is painted over
            blocks += page_blocks
    finally:
        doc.close()
    return blocks

#################
# --- WRITING ---
#################

def _rect(box, W, H):
    ymin, xmin, ymax, xmax = box
    return pymupdf.Rect(xmin / 1000 * W, ymin / 1000 * H, xmax / 1000 * W, ymax / 1000 * H)


def _insert(page, point, text, size, fontname, color, bold):
    if bold:
        try:                                                 # fill + a thin outline = faux bold
            page.insert_text(point, text, fontsize=size, fontname=fontname, color=color,
                             render_mode=2, border_width=size * 0.01)
            return
        except TypeError:                                    # older PyMuPDF without these options
            pass
    page.insert_text(point, text, fontsize=size, fontname=fontname, color=color)


def _write_block(page, b, rect, fonts, registered):
    text = b["translation"]
    for f, _ in fonts.runs(text):
        if f.name not in registered:
            page.insert_font(fontname=f.name, fontbuffer=f.buffer)
            registered.add(f.name)

    size0 = max(4.0, b["size"])
    min_size = max(4.5, size0 * 0.45)
    width = rect.width + 0.5
    size = size0
    while True:
        lines = wrap_text(text, lambda t, s=size: fonts.width(t, s), width)
        total = len(lines) * size * 1.2
        if total <= rect.height + 0.3 * size or size <= min_size:
            break
        size = max(min_size, size - 0.5)

    y = rect.y0 + fonts.ascender(text) * size
    for line in lines:
        w = fonts.width(line, size)
        x = rect.x0 if b["align"] == "left" else rect.x0 + (rect.width - w) / 2 if b["align"] == "center" \
            else rect.x1 - w
        for f, run in fonts.runs(line):
            _insert(page, (x, y), run, size, f.name, b["color"], b["bold"])
            x += f.width(run, size)
        y += size * 1.2


def _redact(page, rects):
    for r in rects:
        page.add_redact_annot(r + (0.3, 0.3, -0.3, -0.3), fill=False, cross_out=False)
    try:
        page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
    except (TypeError, AttributeError):
        page.apply_redactions(images=0)


def _edges(page):
    """Horizontal lines and box edges drawn on the page (table borders): (y, x0, x1)."""
    out = []
    try:
        for d in page.get_drawings():
            for it in d["items"]:
                if it[0] == "l":
                    p1, p2 = it[1], it[2]
                    if abs(p1.y - p2.y) < 0.8:
                        out.append((p1.y, min(p1.x, p2.x), max(p1.x, p2.x)))
                elif it[0] == "re":
                    r = it[1]
                    out += [(r.y0, r.x0, r.x1), (r.y1, r.x0, r.x1)]
    except Exception:
        pass
    return out


def _grow_limit(rect, others, edges, H):
    """How far down a text may grow: until the next text, a table border, or the page margin."""
    limit = H - 20
    for o in others:
        if o.y0 >= rect.y1 - 1 and min(o.x1, rect.x1) - max(o.x0, rect.x0) > 0:
            limit = min(limit, o.y0 - 1)
    for y, x0, x1 in edges:
        if y >= rect.y1 - 0.5 and min(x1, rect.x1) - max(x0, rect.x0) > 0.3 * rect.width:
            limit = min(limit, y - 1)
    return max(rect.y1, min(limit, rect.y1 + 4 * 14))


def _process_page(page, blocks, target, kind):
    W, H = page.rect.width, page.rect.height
    todo = [b for b in blocks if b["apply"]]                  # an empty translation deletes the text
    if not todo:
        return
    if kind in ("scan", "ocr"):
        png = page.get_pixmap(dpi=SCAN_DPI).tobytes("png")
        img = image_engine.render_image(png, todo, target)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        if kind == "ocr":
            _redact(page, [page.rect])                       # the hidden text layer would still hold the deleted words
        page.insert_image(page.rect, stream=buf.getvalue())
        return
    rects = [_rect(b["box"], W, H) for b in todo]
    edges = _edges(page)
    all_rects = [_rect(b["box"], W, H) for b in blocks]
    _redact(page, rects)
    registered, fonts = set(), Fonts(target)
    for b, r in zip(todo, rects):
        if b["translation"].strip():
            fit = pymupdf.Rect(r.x0, r.y0, r.x1, _grow_limit(r, [o for o in all_rects if o != r], edges, H))
            _write_block(page, b, fit, fonts, registered)


def render_pdf(data: bytes, blocks: list[dict], target: str, kinds: list[str]) -> bytes:
    """The whole PDF with every applied block translated; pages are added when the text needs room."""
    from src.be import reflow
    return reflow.render_pdf(data, blocks, target, kinds)

###################
# --- PREVIEWS ----
###################

def page_png(data: bytes, pno: int, dpi=90) -> bytes:
    doc = open_pdf(data)
    try:
        return doc[pno - 1].get_pixmap(dpi=dpi).tobytes("png")
    finally:
        doc.close()


def translated_page_png(data, blocks, target, kinds, pno, dpi=90) -> bytes:
    """The translation of one page for the preview (stacked if it now takes more than one page)."""
    from PIL import Image
    from src.be import reflow
    doc = open_pdf(reflow.render_pdf(data, blocks, target, kinds, pages=[pno]))
    try:
        shots = [Image.open(io.BytesIO(p.get_pixmap(dpi=dpi).tobytes("png"))).convert("RGB") for p in doc]
    finally:
        doc.close()
    sheet = Image.new("RGB", (max(s.width for s in shots), sum(s.height + 8 for s in shots)), (128, 128, 128))
    y = 0
    for s in shots:
        sheet.paste(s, (0, y))
        y += s.height + 8
    return image_engine.to_png(sheet)


def scan_page_jpeg(data: bytes, pno: int) -> bytes:
    """A scanned page as the picture that the AI reads and the preview draws on."""
    doc = open_pdf(data)
    try:
        png = doc[pno - 1].get_pixmap(dpi=SCAN_DPI).tobytes("png")
    finally:
        doc.close()
    return image_engine.prepare_image(png)