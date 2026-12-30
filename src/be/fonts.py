import io
import re
from functools import lru_cache
from pathlib import Path

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf
from PIL import ImageFont

HAS_LETTERS = re.compile(r"[^\W\d_]")
CJK_CHAR = re.compile(r"[\u2e80-\u9fff\uf900-\ufaff\uff00-\uffef\u3000-\u303f]")

CANDIDATES = {
    "latin": [
        "assets/fonts/NotoSans-Regular.ttf", "assets/fonts/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ],
    "cjk": [
        "assets/fonts/NotoSansSC-Regular.ttf",
    ],
}


class FontFile:
    def __init__(self, kind, path, index, buffer):
        self.kind, self.path, self.index, self.buffer = kind, path, index, buffer
        self.name = f"TR_{kind}"
        self._pdf_font = None
        self._pil = {}

    @property
    def pdf_font(self):
        if self._pdf_font is None:
            self._pdf_font = pymupdf.Font(fontbuffer=self.buffer)
        return self._pdf_font

    def width(self, text, size):
        return self.pdf_font.text_length(text, fontsize=size)

    @lru_cache(maxsize=4096)
    def has_glyph(self, ch):
        return bool(self.pdf_font.has_glyph(ord(ch)))

    @property
    def ascender(self):
        return self.pdf_font.ascender or 0.95

    def pil(self, size):
        size = int(size)
        if size not in self._pil:
            src = io.BytesIO(self.buffer)
            self._pil[size] = ImageFont.truetype(src, size, index=self.index)
        return self._pil[size]


@lru_cache(maxsize=None)
def get_font(kind: str) -> FontFile:
    for item in CANDIDATES[kind]:
        path, index = item if isinstance(item, tuple) else (item, 0)
        p = Path(path)
        if not p.is_absolute():
            p = Path.cwd() / p
        if p.exists():
            return FontFile(kind, str(p), index, p.read_bytes())
    if kind == "latin":                                       # the Chinese fallback has no Vietnamese letters
        raise RuntimeError("No font for Vietnamese was found. Put DejaVuSans.ttf in the assets/fonts folder.")
    return FontFile(kind, None, 0, pymupdf.Font("cjk").buffer)


def font_for(text: str, target: str) -> FontFile:
    return get_font("cjk" if target == "Chinese" or CJK_CHAR.search(text) else "latin")


def join_lines(a: str, b: str) -> str:
    if a and b and (CJK_CHAR.match(a[-1]) or CJK_CHAR.match(b[0])):
        return a + b
    return a + " " + b


def wrap_text(text, measure, max_w):
    lines = []
    for para in text.split("\n"):
        units = re.findall(r"[A-Za-z0-9\u00c0-\u1ef9][^\s\u2e80-\u9fff]*|\s+|.", para)
        cur = ""
        for u in units:
            if u.isspace():
                if cur and not cur.endswith(" "):
                    cur += " "
                continue
            trial = cur + u
            if not cur or measure(trial.rstrip()) <= max_w:
                cur = trial
            else:
                lines.append(cur.rstrip())
                cur = u
            while measure(cur) > max_w and len(cur) > 1:
                k = len(cur) - 1
                while k > 1 and measure(cur[:k]) > max_w:
                    k -= 1
                lines.append(cur[:k])
                cur = cur[k:]
        lines.append(cur.rstrip())
    return lines


class Fonts:
    def __init__(self, target: str):
        self.target = target
        self.latin, self.cjk = get_font("latin"), get_font("cjk")

    def pick(self, ch: str) -> FontFile:
        if CJK_CHAR.match(ch):
            return self.cjk
        if self.latin.has_glyph(ch):
            return self.latin
        if self.cjk.has_glyph(ch):
            return self.cjk
        return self.latin

    def runs(self, text: str):
        out = []
        for ch in text:
            f = self.pick(ch)
            if out and out[-1][0] is f:
                out[-1][1] += ch
            else:
                out.append([f, ch])
        return [(f, t) for f, t in out]

    def width(self, text: str, size: float) -> float:
        return sum(f.width(t, size) for f, t in self.runs(text))

    def pil_width(self, text: str, size: int) -> float:
        return sum(f.pil(size).getlength(t) for f, t in self.runs(text))

    def ascender(self, text: str) -> float:
        runs = self.runs(text)
        return max((f.ascender for f, _ in runs), default=0.95)