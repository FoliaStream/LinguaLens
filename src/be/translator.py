"""Reads a file, finds its text, applies the language selection, and writes the file back in the same format.

The selection says which languages the final document must contain:
  - a language that is in the document but not selected is deleted (plain code, no AI),
  - a selected language that the document does not have is added under the text it translates (AI),
  - a selected language that the document already has is left exactly as it is.
"""
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from src.be import docx_engine, image_engine, languages, model_router, pdf_engine, review

BACKEND_VERSION = 2          # the page checks this, so an old file left in the project is reported instead of causing odd errors
LANGUAGES = ["Vietnamese", "Chinese", "English"]
CONTEXTS = ["Technical / QA document", "Work email", "Lesson material", "Chat message", "Other"]
TONES = ["Formal", "Polite", "Casual"]
IMAGE_TYPES = ["png", "jpg", "jpeg", "webp"]
UPLOAD_TYPES = ["pdf", "docx", "txt", "md"] + IMAGE_TYPES
SHORT = {"Vietnamese": "vi", "Chinese": "zh", "English": "en"}

MIME = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "txt": "text/plain", "md": "text/markdown",
    "png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp",
}

###############
# --- AI ---
###############

class DetectedBlock(BaseModel):
    text: str = Field(description="The text of this block exactly as printed, without correcting anything")
    lines: int = Field(description="How many lines of text the block occupies on the page")
    align: str = Field(description="One of: left, center, right")
    box: list[float] = Field(description="[ymin, xmin, ymax, xmax] on a 0-1000 scale relative to the page image, tight around the text of this block")

class DetectResult(BaseModel):
    blocks: list[DetectedBlock]

DETECT_SYSTEM = """You read the text on a page image and return it as blocks, so that it can be changed and written back in place.
Rules:
- Return every piece of readable text as a block: one block per separate line, label, table cell, heading or paragraph.
  A paragraph that wraps over several lines is ONE block. When a cell holds the same text in several languages, one line
  per language, return it as ONE block with the lines separated by line breaks. Never merge text from different cells or columns.
- Copy the text exactly as printed. Never translate, correct or summarise.
- box is [ymin, xmin, ymax, xmax] on a 0-1000 scale relative to this image, tight around the block.
- Skip logos, drawings, stamps and text you cannot read. Never invent text."""


def make_config(schema, system):
    def config(use_thinking=True):
        return types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0.2,
            max_output_tokens=32768,
            thinking_config=types.ThinkingConfig(thinking_level="low") if use_thinking else None,
        )
    return config

_make_config = make_config                                    # name used by the language module
_detect_config = make_config(DetectResult, DETECT_SYSTEM)


def _client(api_key, timeout_ms=300_000):
    return genai.Client(api_key=api_key.strip(), http_options=types.HttpOptions(timeout=timeout_ms))


def _add_usage(total, response):
    um = response.usage_metadata
    total["input"] += getattr(um, "prompt_token_count", 0) or 0
    total["output"] += getattr(um, "candidates_token_count", 0) or 0
    total["total"] += getattr(um, "total_token_count", 0) or 0


def detect_blocks(client, jpeg: bytes, page: int, usage: dict):
    """The text blocks of a picture or a scanned page (the AI only reads, it does not translate).
    Returns (blocks, usage of this call)."""
    contents = [types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"), "Return the text blocks of this page."]
    parsed, response, _ = model_router.generate_with_fallback(client, contents, _detect_config, DetectResult)
    _add_usage(usage, response)
    out = []
    for b in parsed.blocks:
        box = list(b.box)[:4]
        if len(box) != 4 or not b.text.strip():
            continue
        box = [max(0.0, min(1000.0, float(v))) for v in box]
        ymin, ymax = sorted((box[0], box[2]))
        xmin, xmax = sorted((box[1], box[3]))
        if ymax - ymin < 3 or xmax - xmin < 3:
            continue
        out.append({"page": page, "engine": "img", "text": b.text.strip(), "box": [ymin, xmin, ymax, xmax],
                    "lines": max(1, int(b.lines)), "align": b.align if b.align in ("left", "center", "right") else "left"})
    out.sort(key=lambda d: (d["box"][0], d["box"][1]))
    return out, usage

########################
# --- BUILDING A JOB ---
########################

def file_kind(name: str) -> str:
    ext = name.lower().rsplit(".", 1)[-1]
    if ext in IMAGE_TYPES:
        return "image"
    return {"pdf": "pdf", "docx": "docx"}.get(ext, "text")


def build_job(api_key, name, data, params, progress=None):
    """Reads the file, applies the language selection, and returns everything the review page needs."""
    kind, ext = file_kind(name), name.lower().rsplit(".", 1)[-1]
    client = _client(api_key)
    usage = {"input": 0, "output": 0, "total": 0}
    job = {"id": uuid.uuid4().hex[:8], "kind": kind, "ext": ext, "name": name, "params": params,
           "notes": [], "data": data}

    if kind == "text":
        text = data.decode("utf-8-sig", errors="ignore")
        job["trailing_newline"] = text.endswith("\n")
        units = text.splitlines()
    elif kind == "docx":
        units = docx_engine.docx_texts(data)
    else:
        if kind == "image":
            job["jpeg"] = image_engine.prepare_image(data)
            blocks, used = detect_blocks(client, job["jpeg"], 1, {"input": 0, "output": 0, "total": 0})
            for k in usage:
                usage[k] += used[k]
            job["kinds"] = ["scan"]
        else:
            kinds = pdf_engine.page_kinds(data)
            blocks = pdf_engine.extract_blocks(data, kinds)           # text and OCR-ed pages: read locally, no AI
            scans = [p for p, k in enumerate(kinds, 1) if k == "scan"]
            if scans:                                                 # only pictures without text need the AI to read them
                done = 0
                with ThreadPoolExecutor(max_workers=3) as pool:
                    futures = {pool.submit(detect_blocks, client, pdf_engine.scan_page_jpeg(data, p), p,
                                           {"input": 0, "output": 0, "total": 0}): p for p in scans}
                    for fut in as_completed(futures):
                        found_blocks, used = fut.result()
                        blocks += found_blocks
                        for k in usage:
                            usage[k] += used[k]
                        done += 1
                        if progress:
                            progress(done, len(scans))
            blocks.sort(key=lambda b: b["page"])                      # stable: keeps the reading order inside a page
            job["kinds"] = kinds
        units = [b["text"] for b in blocks]

    new, infos, notes, model, meta = languages.plan(client, params, units, usage, neighbours=kind in ("text", "docx"))
    job["changes"] = []
    if params.get("check"):
        new, job["changes"], check_notes = review.check(client, params, units, new, usage)
        notes += check_notes
        model = model or "see terminal"

    if kind in ("pdf", "image"):
        for n, (b, t, inf) in enumerate(zip(blocks, new, infos), 1):
            b.update(n=n, translation=t, apply=t != b["text"], found=sorted(inf["found"]), added=bool(inf["added"]))
        job["blocks"] = blocks
    else:
        job.update(texts=units, translations=new)
    job["found"] = [sorted(i["found"]) for i in infos]
    job["stats"] = {
        "found": {l: sum(1 for i in infos if languages.CODES[l] in i["found"]) for l in LANGUAGES},
        "deleted": sum(1 for i in infos if i["deleted"]),
        "added": sum(1 for i in infos if i["added"]),
        "units": len(units),
        "coverage": meta["coverage"],
        "to_add": meta["to_add"],
    }
    job.update(notes=notes, usage=usage, model=model)
    return job

#######################
# --- OUTPUT FILE -----
#######################

def build_output(job, edits):
    """The file in the same format as the one that was uploaded.
    edits = the (edited) new texts for text and Word files, or the (edited) blocks for PDFs and pictures.
    Returns (bytes, file extension, mime type)."""
    kind, ext = job["kind"], job["ext"]
    target = job["params"]["languages"][0]
    if kind == "text":
        lines = []
        for orig, new in zip(job["texts"], edits):
            if not orig.strip():
                lines.append(orig)                            # blank lines stay
            elif new.strip():
                lines.append(new)                             # a deleted line is simply left out
        text = "\n".join(lines) + ("\n" if job.get("trailing_newline") else "")
        data = text.encode("utf-8")
    elif kind == "docx":
        data = docx_engine.apply_texts(job["data"], list(edits))
    elif kind == "pdf":
        data = pdf_engine.render_pdf(job["data"], edits, target, job["kinds"])
    else:
        data = image_engine.save_as(image_engine.render_image(job["data"], edits, target), ext)
    return data, ext, MIME[ext]


def output_name(job) -> str:
    stem = job["name"].rsplit(".", 1)[0]
    tag = "-".join(SHORT[l] for l in job["params"]["languages"])
    return f"{stem}_{tag}.{job['ext']}"