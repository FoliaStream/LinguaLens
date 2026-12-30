"""Optional proofreading: the AI checks meaning, naturalness and tone of the text that will be in the result."""
import json
import re
from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel

from src.be import languages


class Fix(BaseModel):
    id: int
    line: int
    corrected: str
    reason: str


class ReviewResult(BaseModel):
    fixes: list[Fix]


SYSTEM = """You proofread a multilingual document (Vietnamese, Chinese, English). Each item has `lines` (numbered from 0),
the text that will be in the final document, and `reference`, the original text of the same place (it may include
languages that are being removed). Use the reference and the neighbouring items to check the meaning.
Report a line only if it has a real problem: wrong or missing meaning, unnatural wording, a grammar or spelling error,
wrong terminology, or a tone that does not fit the document type and requested tone. Do not report matters of taste.
`corrected` is the whole corrected line in the SAME language. Keep numbers, units, tolerances, codes, product and company
names exactly. Follow the glossary. `reason` is one short sentence in English. Return an empty list if all is well."""


def _numbers(text):
    return sorted(re.findall(r"\d+(?:[.,]\d+)*", text))


def check(client, params, originals, texts, usage):
    """Returns (corrected texts, changes, notes)."""
    from src.be import translator as T
    from src.be.model_router import generate_with_fallback
    todo = [i for i, t in enumerate(texts) if re.search(r"[^\W\d_]{2}|[\u3400-\u9fff]", t)]
    config = T.make_config(ReviewResult, SYSTEM)
    head = f"Document type: {params['context']}\nTone: {params['tone']}\n"
    if params["extra"].strip():
        head += f"Glossary / extra instructions:\n{params['extra'].strip()}\n"

    def ask(chunk):
        items = [{"id": i, "lines": texts[i].split("\n"), "reference": originals[i]} for i in chunk]
        payload = json.dumps(items, ensure_ascii=False)
        return chunk, generate_with_fallback(client, [f"{head}\nItems (JSON):\n{payload}"], config, ReviewResult)

    out, changes, rejected = list(texts), [], 0
    chunks = languages._chunks([(i, len(texts[i]) + len(originals[i])) for i in todo])
    print(f"checking the translations: {len(chunks)} requests", flush=True)
    with ThreadPoolExecutor(max_workers=languages.PARALLEL) as pool:
        for chunk, (parsed, response, _) in pool.map(ask, chunks):
            T._add_usage(usage, response)
            for fix in parsed.fixes:
                if fix.id not in chunk:
                    continue
                lines = out[fix.id].split("\n")
                new = fix.corrected.strip()
                if not (0 <= fix.line < len(lines)) or not new or new == lines[fix.line].strip():
                    continue
                if _numbers(new) != _numbers(lines[fix.line]):     # never let a correction change a value
                    rejected += 1
                    continue
                changes.append({"unit": fix.id, "before": lines[fix.line], "after": new, "reason": fix.reason})
                lines[fix.line] = new
                out[fix.id] = "\n".join(lines)
    notes = [f"{rejected} suggestions were ignored because they changed numbers."] if rejected else []
    return out, changes, notes