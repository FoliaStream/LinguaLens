"""Which languages a text contains, which ones to delete, which ones to add.

Deleting is done here, with plain code and no AI. The AI is only asked for the translations that have to be
added, and (rarely) to split a line in which two languages are mixed so tightly that code cannot tell them apart.
"""
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel, Field

from src.be.fonts import CJK_CHAR

CJK_LETTER = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
LATIN_LETTER = re.compile(r"[^\W\d_]")
VI_MARK = re.compile(r"[ăâđêôơưĂÂĐÊÔƠƯ\u1ea0-\u1ef9ĩũĨŨàáãèéìíòóõùúýÀÁÃÈÉÌÍÒÓÕÙÚÝ]")
SEPARATOR = re.compile(r"(\s+/\s+|\s*\|\s*|\s{3,})")
NUMBERING = re.compile(r"^(\s*(?:\d+(?:\.\d+)*\.?|[•·▪●○■□\-–*])\s+)")
UNIT = re.compile(r"^[\(\[]?(?:[mcdkμµn]?(?:mol|g|l|m|s|a|v|n|hz|pa|j|w|eu|u)(?:/[mcdkμµn]?(?:mol|g|l|m|s|a|v|n|hz|pa|j|w))?"
                  r"|min|h|hr|hrs|rh|ph|iu)[\)\]\.,;:]*$", re.I)

NAMES = {"zh": "Chinese", "en": "English", "vi": "Vietnamese"}
CODES = {v: k for k, v in NAMES.items()}

##############
# --- PARSING ---
##############

def _tok_kind(tok: str) -> str:
    """vi = Vietnamese word, a = ordinary ASCII word, en = English acronym-like word (PASS), n = number, code or unit."""
    letters = LATIN_LETTER.findall(tok)
    if not letters:
        return "n"
    if VI_MARK.search(tok):
        return "vi"
    core = tok.strip("()[].,;:!?\"'")
    if any(c.isdigit() for c in core) or len(letters) <= 1 or UNIT.match(core):
        return "n"
    if core.isupper():
        return "en" if len(letters) >= 4 else "n"
    return "a"


def _latin_pieces(run: str):
    """A run of text without Chinese -> [(lang, text)] with lang in en / vi / n / mixed."""
    toks = list(re.finditer(r"\S+", run))
    if not toks:
        return []
    kinds = [_tok_kind(t.group()) for t in toks]
    has_vi = "vi" in kinds
    has_en = any(k in ("a", "en") for k in kinds)
    if not has_vi:
        return [("en" if has_en else "n", run.strip())]
    if not has_en:
        return [("vi", run.strip())]
    # Vietnamese and English words in one run: an English stretch needs two ordinary words, otherwise the
    # ASCII words (a unit, an acronym, "theo") belong to their Vietnamese neighbours.
    lab = ["v" if k == "vi" else ("e" if k in ("a", "en") else "n") for k in kinds]
    i = 0
    while i < len(lab):
        if lab[i] == "e":
            j = i
            while j < len(lab) and lab[j] in ("e", "n"):
                j += 1
            real = sum(1 for k in kinds[i:j] if k == "a")
            inside = i > 0 and j < len(lab)                  # names and terms in the middle of a Vietnamese sentence
            if real < 2 or inside:
                for t in range(i, j):
                    if lab[t] == "e":
                        lab[t] = "v"
            i = j
        else:
            i += 1
    groups = []                                              # consecutive tokens of the same language; "n" joins its neighbour
    for t, (m, l) in enumerate(zip(toks, lab)):
        l2 = l if l != "n" else (groups[-1][0] if groups else None)
        if groups and (l2 == groups[-1][0] or l2 is None):
            groups[-1][2] = m.end()
        else:
            groups.append([l2 or "n", m.start(), m.end()])
    langs = {g[0] for g in groups if g[0] != "n"}
    if len(langs) <= 1:
        return [({"v": "vi", "e": "en"}.get(next(iter(langs), "n"), "n"), run.strip())]
    if len(groups) > 3:
        return [("mixed", run.strip())]
    return [({"v": "vi", "e": "en", "n": "n"}[g[0]], run[g[1]:g[2]].strip()) for g in groups]


def _segment_pieces(seg: str):
    """One part of a line (between separators) -> [(lang, text)]."""
    cjk = len(CJK_LETTER.findall(seg))
    if not cjk:
        return _latin_pieces(seg)
    latin = len(re.findall(r"[A-Za-z\u00c0-\u1ef9]", seg))
    if cjk >= 0.3 * (cjk + latin):                            # a Chinese phrase, with any English words inside it
        toks = re.findall(r"\S+", seg)
        lead, trail = [], []
        while len(toks) > 1 and not LATIN_LETTER.search(toks[0]):
            lead.append(toks.pop(0))                          # a number or date in front of it is not Chinese
        while len(toks) > 1 and not LATIN_LETTER.search(toks[-1]):
            trail.insert(0, toks.pop())
        out = [("n", " ".join(lead))] if lead else []
        glued = re.match(r"^(\d+(?:[.,]\d+)?)(?=[\u3400-\u9fff])", toks[0])
        if glued:                                             # "12个月": the 12 belongs to the words that follow in the next language
            out.append(("num", glued.group(1)))
            toks[0] = toks[0][glued.end():]
        out.append(("zh", " ".join(toks)))
        return out + ([("n", " ".join(trail))] if trail else [])
    out = []
    for part in re.split(f"({CJK_CHAR.pattern}+)", seg):
        if not part.strip():
            continue
        out += [("zh", part.strip())] if CJK_CHAR.match(part) else _latin_pieces(part)
    return out


def parse_line(line: str):
    """A line -> list of pieces {lang, text, sep}. `sep` is what stood in front of the piece."""
    pieces, prefix = [], ""
    m = NUMBERING.match(line)
    if m and len(line) > len(m.group(1)):
        prefix, line = m.group(1), line[m.end():]
        pieces.append({"lang": "n", "text": prefix.strip(), "sep": "", "prefix": True})
    parts = SEPARATOR.split(line)
    sep = ""
    for k, part in enumerate(parts):
        if k % 2:
            sep = part
            continue
        for j, (lang, text) in enumerate(_segment_pieces(part)):
            if text:
                pieces.append({"lang": lang, "text": text, "sep": sep if j == 0 else " ", "prefix": False})
        sep = ""
    return pieces


def _balance(text: str) -> str:
    """Removes a closing bracket that lost its opening one (or the reverse) when a piece was deleted."""
    for o, c in (("(", ")"), ("[", "]")):
        while text.count(c) > text.count(o) and text.rstrip().endswith(c):
            text = text.rstrip()[:-1].rstrip()
        while text.count(o) > text.count(c) and text.lstrip().startswith(o):
            text = text.lstrip()[1:].lstrip()
    return text


def _join(kept):
    """Kept pieces -> text. Between two pieces the strongest separator that stood between them wins."""
    out = ""
    for k, p in enumerate(kept):
        if k:
            seps = p["gap"] + [p["sep"]]
            if kept[k - 1]["prefix"] or kept[k - 1]["lang"] == "num":
                glue = " "
            elif any("|" in s for s in seps):
                glue = next(s for s in seps if "|" in s)
            elif any("/" in s for s in seps):
                glue = next(s for s in seps if "/" in s)
            else:
                glue = " "
            out += glue
        out += p["text"]
    return _balance(out.strip(" /|"))

#################
# --- ANALYSIS ---
#################

def analyse(text: str, selected: list[str]):
    """What a text contains and what the text looks like once the languages that are not selected are removed.
    Returns {found, lines, pending, src}: `lines` holds the kept text of every original line (None = line deleted),
    `pending` lists lines with two languages so mixed that an AI has to split them."""
    keep = {CODES[l] for l in selected}
    found, pending = set(), []
    plan_lines = []                                           # per line: ("same", line) | ("cut", kept pieces) | ("neutral", kept pieces)
    for k, line in enumerate(text.split("\n")):
        pieces = parse_line(line)
        langs = {p["lang"] for p in pieces if p["lang"] in NAMES} | (
            {"en", "vi"} if any(p["lang"] == "mixed" for p in pieces) else set())
        found |= langs
        if not langs:
            plan_lines.append(("same", line))                 # numbers, codes, blanks: left alone
            continue
        kept, gap, deleted = [], [], False
        for p in pieces:
            drop = p["lang"] in NAMES and p["lang"] not in keep
            if p["lang"] == "mixed":
                both = {"en", "vi"} <= keep
                none = not ({"en", "vi"} & keep)
                drop = none
                if not both and not none:
                    pending.append(k)
            if drop:
                deleted = True
                gap.append(p["sep"])
                continue
            kept.append(dict(p, gap=gap))
            gap = []
        has_text = any(p["lang"] in NAMES or p["lang"] == "mixed" for p in kept)
        if not deleted:
            plan_lines.append(("same", line))
        else:
            plan_lines.append(("cut" if has_text else "neutral", kept))
    others = " ".join(_join(v) for kind, v in plan_lines if kind == "cut")
    others += " " + " ".join(v for kind, v in plan_lines if kind == "same")
    lines = []
    for kind, v in plan_lines:
        if kind == "same":
            lines.append(v)
        elif kind == "cut":
            lines.append(_join(v))
        else:                                                 # only numbers, dates or codes are left of this line
            keep_p = [p for p in v if not p["prefix"] and re.search(r"[A-Za-z0-9]", p["text"]) and p["text"] not in others]
            lines.append(_join(keep_p) if keep_p else None)
    return {"found": found, "lines": lines, "pending": pending, "src": text.split("\n")}

#############
# --- AI ---
#############

class Cleaned(BaseModel):
    id: int
    result: str

class CleanResult(BaseModel):
    lines: list[Cleaned]

class Insertion(BaseModel):
    after_line: int = Field(description="0-based index of the line under which the new line goes")
    text: str = Field(description="The new line, in the language to add")

class AddItem(BaseModel):
    id: int
    insertions: list[Insertion] = Field(description="Empty when nothing has to be added")

class AddResult(BaseModel):
    items: list[AddItem]
    notes: list[str] = Field(description="Up to 3 short remarks on assumptions. Empty if none.")

CLEAN_SYSTEM = """You delete one language from lines in which two languages are mixed (Vietnamese and English).
Return every id. `result` is the line with the words of the languages to delete removed. Change nothing else: no rewording,
no reordering, no corrections; numbers, units, codes and names stay. Never add words. If nothing has to be deleted, return the line unchanged."""

ADD_SYSTEM = """You complete multilingual documents. Each item is a piece of text made of numbered lines (0, 1, 2...). The lines
may be the same content in several languages (Chinese, English, Vietnamese). The items are consecutive parts of one document,
so a translation may be in the neighbouring item.
Rules:
- For each item, give the languages to add. If a language to add is really missing for a line (not in this item and not in the
  neighbouring ones), return its translation as a new line under the line it translates (`after_line` = index of that line).
  Several languages: one insertion each. If the item already has the language, or holds only numbers, units, codes,
  product or company names, return no insertion.
- Translate from whichever line gives the best source. Do not translate word for word: write what a native speaker would write in
  this kind of document, in the requested tone; follow the glossary; keep numbers, units, tolerances and codes exactly;
  keep terminology consistent across the document.
- The new line is placed in the same space as the original: use the shortest natural wording. Never add explanations.
- Items next to each other are often the same text in different languages (a group). Add a missing language once per group,
  under the last item of the group, and return no insertion for the other items of that group.
- Return every id (an empty list when nothing is added). Notes in English."""


def _subsequence(small: str, big: str) -> bool:
    it = iter(re.sub(r"\s+", "", big))
    return all(c in it for c in re.sub(r"\s+", "", small))


def _chunks(sizes, max_chars=6000):
    chunks, cur, total = [], [], 0
    for i, n in sizes:
        if cur and total + n > max_chars:
            chunks.append(cur)
            cur, total = [], 0
        cur.append(i)
        total += n + 30
    if cur:
        chunks.append(cur)
    return chunks


PARALLEL = 4                # translation requests running at the same time
ADD_THRESHOLD = 0.2        # a selected language that is in fewer than 20% of the pieces of text counts as "not in the document"


def _values(text):
    """Numbers, dates and codes' digits in a text (a list number like "2." in front of a heading does not count)."""
    text = " ".join(re.sub(r"^\s*\d+\.\s+", "", l) for l in text.split("\n"))
    return {re.sub(r"[.,]", "", v) for v in re.findall(r"\d+(?:[.,\-]\d+)*", text)}


def _protect_values(infos, texts, inserts=None):
    """Deleting a language must never delete information. If a number, date or code would disappear from a piece
    of text, the whole piece stays as it is. Returns how many pieces were kept for this reason."""
    def kept(i):
        added = [t for v in (inserts or {}).get(i, {}).values() for t in v]
        return "\n".join([l for l in infos[i]["lines"] if l is not None] + added)

    remaining = [kept(i) for i in range(len(texts))]
    protected = 0
    for i, src in enumerate(texts):
        lost = _values(src) - _values(remaining[i])
        # a model or product code (letters + digits) may also be in the translation right next to this piece
        around = " ".join(remaining[max(0, i - 1):i] + remaining[i + 1:i + 2])
        codes = {v for w in re.findall(r"\b[A-Z]+\d+\b", src) if w in around for v in _values(w)}
        if lost - codes:
            infos[i]["lines"] = src.split("\n")
            infos[i]["pending"] = []
            protected += 1
    return protected


def plan(client, params, texts, usage, neighbours=False):
    """Applies the selection to a list of texts (pieces of a document).
    neighbours=True (Word and text files): a language that sits in one of the two paragraphs before or after is
    taken to be the translation of this one, so nothing is added.
    A selected language is only added when the document does not have it (see ADD_THRESHOLD): a document that
    already has English in most places is never "completed", it is only cleaned. So choosing the languages that a
    document already contains never calls the AI.
    Returns (new texts, info per text, notes, model, meta)."""
    from src.be import translator as T
    from src.be.model_router import generate_with_fallback
    selected = params["languages"]
    keep = {CODES[l] for l in selected}
    notes, model = [], ""
    infos = [analyse(t, selected) for t in texts]

    # 1. lines with two languages mixed so tightly that code cannot split them (only when exactly one is wanted)
    jobs = [(i, k) for i, inf in enumerate(infos) for k in inf["pending"]]
    if jobs:
        drop = ", ".join(NAMES[c] for c in ("en", "vi") if c not in keep)
        config = T._make_config(CleanResult, CLEAN_SYSTEM)
        failed = 0
        for chunk in _chunks([(n, len(infos[i]["src"][k])) for n, (i, k) in enumerate(jobs)]):
            payload = json.dumps([{"id": n, "text": infos[jobs[n][0]]["src"][jobs[n][1]]} for n in chunk], ensure_ascii=False)
            parsed, response, model = generate_with_fallback(
                client, [f"Language to delete: {drop}.\n\nLines (JSON):\n{payload}"], config, CleanResult)
            T._add_usage(usage, response)
            got = {c.id: c.result for c in parsed.lines}
            for n in chunk:
                i, k = jobs[n]
                new = got.get(n)
                if new is not None and _subsequence(new, infos[i]["src"][k]):
                    infos[i]["lines"][k] = new.strip() or None
                else:
                    failed += 1                               # the AI changed more than a deletion: keep the line
        if failed:
            notes.append(f"{failed} mixed lines could not be split safely and were left as they are.")

    # 2. languages that are selected but not in the document: the only thing that is translated
    letters = [inf for inf in infos if inf["found"]]
    coverage = {c: (sum(1 for inf in letters if c in inf["found"]) / len(letters) if letters else 0.0) for c in NAMES}
    to_add = [c for c in selected_codes(selected) if coverage[c] < ADD_THRESHOLD]
    todo = []
    for i, inf in enumerate(infos):
        near = set()
        if neighbours:
            for j in range(max(0, i - 2), min(len(infos), i + 3)):
                if j != i:
                    near |= infos[j]["found"]
        missing = [NAMES[c] for c in to_add if c not in inf["found"] and c not in near]
        if inf["found"] and missing:
            inf["missing"] = missing
            todo.append(i)
    inserts = {i: {} for i in range(len(infos))}
    if todo:
        config = T._make_config(AddResult, ADD_SYSTEM)
        head = f"Document type: {params['context']}\nTone: {params['tone']}\n"
        if params["extra"].strip():
            head += f"Glossary / extra instructions:\n{params['extra'].strip()}\n"
        def ask(chunk):
            payload = json.dumps([{"id": i, "languages_to_add": infos[i]["missing"],
                                   "lines": infos[i]["src"]} for i in chunk], ensure_ascii=False)
            started = time.time()
            answer = generate_with_fallback(client, [f"{head}\nItems (JSON):\n{payload}"], config, AddResult)
            print(f"translated {len(chunk)} pieces in {time.time() - started:.0f} s", flush=True)
            return chunk, answer

        chunks = _chunks([(i, len(texts[i])) for i in todo])
        print(f"adding languages: {len(chunks)} requests, up to {PARALLEL} at a time", flush=True)
        with ThreadPoolExecutor(max_workers=PARALLEL) as pool:       # the waiting is done side by side
            for chunk, (parsed, response, model) in pool.map(ask, chunks):
                T._add_usage(usage, response)
                for item in parsed.items:
                    if item.id not in chunk:
                        continue
                    n_lines = len(infos[item.id]["src"])
                    for ins in item.insertions:
                        if ins.text.strip():
                            k = min(max(ins.after_line, 0), n_lines - 1)
                            inserts[item.id].setdefault(k, []).append(ins.text.strip())
                notes += parsed.notes

        # the AI sometimes skips items: ask again, one by one, only for those
        for i in [i for i in todo if not inserts[i]]:
            print(f"no translation came back for piece {i + 1}, asking again", flush=True)
            try:
                _, (parsed, response, model) = ask([i])
                T._add_usage(usage, response)
                for item in parsed.items:
                    for ins in item.insertions:
                        if item.id == i and ins.text.strip():
                            k = min(max(ins.after_line, 0), len(infos[i]["src"]) - 1)
                            inserts[i].setdefault(k, []).append(ins.text.strip())
            except Exception as e:
                print(f"retry failed: {e}", flush=True)

        # never delete the original of a piece whose translation did not arrive
        failed = [i for i in todo if not inserts[i]]
        for i in failed:
            infos[i]["lines"] = list(infos[i]["src"])
        if failed:
            notes.insert(0, f"{len(failed)} pieces could NOT be translated, so their original text was kept. "
                            "Analyse again or type the translation in the review box.")

    # nothing may be lost by deleting: checked now, so that an added translation counts as carrying the values
    protected = _protect_values(infos, texts, inserts)
    if protected:
        notes.insert(0, f"{protected} pieces were NOT deleted because numbers, dates or codes would have been lost. "
                        "Please edit them by hand.")

    # 3. put it together
    out = []
    for i, inf in enumerate(infos):
        lines = []
        for k, kept in enumerate(inf["lines"]):
            if kept is not None:
                lines.append(kept)
            lines += inserts[i].get(k, [])
        inf["added"] = [t for v in inserts[i].values() for t in v]
        inf["deleted"] = any(x is None or x != src for x, src in zip(inf["lines"], inf["src"]))
        out.append("\n".join(lines) if (inf["found"] or inf["added"]) else texts[i])
        if not any(l.strip() for l in lines) and not inf["found"]:
            out[-1] = texts[i]
    meta = {"coverage": {NAMES[c]: round(v, 2) for c, v in coverage.items()}, "to_add": [NAMES[c] for c in to_add]}
    return out, infos, notes[:5], model, meta


def selected_codes(selected):
    return [CODES[l] for l in selected]