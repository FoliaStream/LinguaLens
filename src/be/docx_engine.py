"""Word files: the text is changed in place, so fonts, tables, headers, footers, numbering and images stay untouched."""
import copy
import io

import mammoth
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from src.be.fonts import CJK_CHAR

MC_FALLBACK = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"
CJK_FONTS = {"simsun", "nsimsun", "simhei", "fangsong", "kaiti", "microsoft yahei", "dengxian",
             "宋体", "黑体", "微软雅黑", "新宋体", "mingliu", "pmingliu", "ms mincho", "ms gothic"}


def _own_paragraph(el):
    a = el.getparent()
    while a is not None and a.tag != qn("w:p"):
        a = a.getparent()
    return a


def _collect_from(root, segments):
    """One segment per line: the text pieces of a paragraph between line breaks."""
    for p in root.iter(qn("w:p")):
        if any(a.tag == MC_FALLBACK for a in p.iterancestors()):
            continue                                           # duplicate copy of a text box
        cur, last_br = None, None
        for el in p.iter(qn("w:t"), qn("w:br")):
            if _own_paragraph(el) is not p:
                continue                                       # belongs to a nested paragraph
            if el.tag == qn("w:br"):
                if el.get(qn("w:type")) in (None, "textWrapping"):
                    if cur:
                        cur["br_after"] = el
                        segments.append(cur)
                        cur = None
                    last_br = el
            else:
                if cur is None:
                    cur = {"ts": [], "br_before": last_br, "br_after": None, "p": p}
                cur["ts"].append(el)
        if cur:
            segments.append(cur)
    for s in segments:
        if "text" not in s:
            s["text"] = "".join(t.text or "" for t in s["ts"])


def collect_segments(doc):
    segments = []
    _collect_from(doc.element.body, segments)
    for s in doc.sections:
        for hf in (s.header, s.footer, s.first_page_header, s.first_page_footer,
                   s.even_page_header, s.even_page_footer):
            if not hf.is_linked_to_previous:
                _collect_from(hf._element, segments)
    return segments


def docx_texts(data: bytes) -> list[str]:
    return [s["text"] for s in collect_segments(Document(io.BytesIO(data)))]


def _fix_font(t, text):
    """Chinese text needs an East Asian font; Latin text must not keep a Chinese-only font."""
    rpr = t.getparent().find(qn("w:rPr"))
    rfonts = rpr.find(qn("w:rFonts")) if rpr is not None else None
    if rfonts is None:
        return
    rfonts.attrib.pop(qn("w:hint"), None)
    if CJK_CHAR.search(text):
        if not rfonts.get(qn("w:eastAsia")):
            rfonts.set(qn("w:eastAsia"), "SimSun")
    elif (rfonts.get(qn("w:ascii")) or "").lower() in CJK_FONTS:
        for attr in ("w:ascii", "w:hAnsi", "w:cs"):
            rfonts.set(qn(attr), "Times New Roman")


def _detach(el):
    if el is not None and el.getparent() is not None:
        el.getparent().remove(el)


def _has_content(p) -> bool:
    if any((t.text or "").strip() for t in p.iter(qn("w:t"))):
        return True
    return any(True for _ in p.iter(qn("w:drawing"), qn("w:pict"), qn("w:object"), qn("w:fldChar"), qn("w:sdt")))


def apply_texts(data: bytes, new_texts: list[str]) -> bytes:
    """Writes each new text into its line. An empty text deletes the line (and its paragraph, if nothing is left);
    a text with line breaks gets extra lines right under the first one, with the same formatting."""
    doc = Document(io.BytesIO(data))
    segments = collect_segments(doc)
    if len(segments) != len(new_texts):
        raise ValueError("The document no longer matches the analysis. Translate it again.")
    touched = []
    for s, new in zip(segments, new_texts):
        if new == s["text"]:
            continue
        first, *rest = s["ts"]
        for t in rest:
            t.text = ""
        if not new.strip() and s["text"].strip():                # delete this line
            first.text = ""
            _detach(s["br_after"] if s["br_after"] is not None else s["br_before"])
            touched.append(s["p"])
            continue
        parts = new.split("\n")
        first.text = parts[0]
        first.set(XML_SPACE, "preserve")
        _fix_font(first, parts[0])
        anchor = s["ts"][-1].getparent()                         # the run that holds the end of this line
        for part in parts[1:]:
            run = copy.deepcopy(anchor)
            for child in list(run):
                if child.tag != qn("w:rPr"):
                    run.remove(child)
            run.append(OxmlElement("w:br"))
            t = OxmlElement("w:t")
            t.text = part
            t.set(XML_SPACE, "preserve")
            run.append(t)
            anchor.addnext(run)
            _fix_font(t, part)
            anchor = run
    for p in dict.fromkeys(touched):                              # paragraphs that lost all their text go away
        parent = p.getparent()
        if parent is None or _has_content(p):
            continue
        if parent.tag == qn("w:tc") and len(parent.findall(qn("w:p"))) == 1:
            continue                                              # a table cell must keep one paragraph
        parent.remove(p)
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


def docx_html(data: bytes) -> str:
    """A readable preview of a Word file (headings, lists, tables, bold), without any Word installation."""
    html = mammoth.convert_to_html(io.BytesIO(data)).value
    css = ("body{font-family:sans-serif;font-size:14px;line-height:1.45;margin:12px;color:#222}"
           "table{border-collapse:collapse;width:100%}td,th{border:1px solid #bbb;padding:4px;vertical-align:top}"
           "img{max-width:100%}")
    return f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>{html}</body></html>"
