import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import os
import yaml

from src.fe.support_functions import setup_sidebar
from src.fe.styles import HIDE_SIDEBAR_NAV
from src.be import translator as T
from src.be import docx_engine, image_engine, pdf_engine

################
# --- SET UP ---
################

st.set_page_config(page_title="TRANSLATE", layout="wide")
st.markdown(HIDE_SIDEBAR_NAV, unsafe_allow_html=True)

with open(f"{os.getcwd()}/src/fe/config.yaml", "r") as config_file:
    config = yaml.safe_load(config_file)

selected_page = setup_sidebar(
    pages=config['pages'],
    main_page=config['main_page'])

if selected_page == "HOME":
    st.switch_page("HOME.py")
elif selected_page == "TRANSLATE":
    pass

# Everything this page keeps in st.session_state starts with "translate_".
TRANSLATE_KEYS = ("translate_job", "translate_out")
CODE_NAMES = {"zh": "Chinese", "en": "English", "vi": "Vietnamese"}


def _step(key, delta, n):
    st.session_state[key] = (st.session_state[key] + delta) % n


def _signature(job, edits):
    if job["kind"] in ("pdf", "image"):
        return hash(tuple((b["translation"], b["apply"]) for b in edits))
    return hash(tuple(edits))


def _found(codes):
    return ", ".join(CODE_NAMES[c] for c in codes) or "-"

# --- INPUT ---
st.title("Translation")
st.caption("Choose the languages the document should have. Languages you don't choose are deleted, "
           "missing ones are added under the text they translate, and the file comes back in the same format.")

col_input, col_details = st.columns([3, 2], gap="large")

# --- 1. Document ---
with col_input:
    st.subheader("1. Document")
    doc_file = st.file_uploader(
        "Upload the document",
        type=T.UPLOAD_TYPES,
        help="PDF (with text or scanned), Word (.docx), text (.txt, .md) or a picture (png, jpg, webp). "
             "An old .doc file has to be saved as .docx first.",
    )
    pasted = ""
    if doc_file is None:
        pasted = st.text_area("Or paste a text", height=220, placeholder="Paste the text here...")
    else:
        st.caption(f"{doc_file.name} · {doc_file.size / 1_000_000:.1f} MB")
        if T.file_kind(doc_file.name) == "image":
            st.image(doc_file, use_container_width=True)

# --- 2. Settings ---
with col_details:
    st.subheader("2. Settings")
    languages = st.multiselect(
        "Languages in the final document", T.LANGUAGES, default=["Vietnamese"],
        help="Languages in the document that you don't choose are deleted. Chosen languages the document "
             "doesn't have yet are added on a new line under the text they translate. "
             "Chosen languages that are already there are not touched.")
    context = st.selectbox("Type of document (for added translations)", T.CONTEXTS)
    if context == "Other":
        context = st.text_input("Describe the document", placeholder="e.g. rental contract")
    tone = st.selectbox("Tone (for added translations)", T.TONES)
    check = st.checkbox(
        "Also check meaning, tone and naturalness with AI", value=False,
        help="Sends the whole text to the AI, so it is slower and uses more tokens.")
    extra = st.text_area(
        "Glossary or extra instructions (optional)",
        placeholder="e.g. 半成品 = bán thành phẩm = semi-finished product. Use 'shall' for requirements.",
        height=110, max_chars=1500,
        help="Used for added translations and for the AI check.",
    )

# --- Submit ---
ready = (doc_file is not None or bool(pasted.strip())) and bool(languages)
if not languages:
    st.caption("Choose at least one language.")
elif not ready:
    st.caption("Upload a document or paste a text to continue.")

if st.button("Analyse and apply", type="primary", disabled=not ready):
    for k in TRANSLATE_KEYS:
        st.session_state.pop(k, None)
    params = {"languages": languages, "context": context or "not specified", "tone": tone, "extra": extra, "check": check}
    name, data = (doc_file.name, doc_file.getvalue()) if doc_file else ("text.txt", pasted.encode("utf-8"))
    bar = st.progress(0.0, text="Reading the document (no AI is used to find and delete languages)...")
    try:
        st.session_state["translate_job"] = T.build_job(
            st.secrets["GEMINI_API_KEY"], name, data, params,
            progress=lambda i, n: bar.progress(i / n, text=f"Reading scanned page {i} of {n} with AI..."))
    except Exception as e:
        st.error(f"Could not process the file: {e}")
    bar.empty()

job = st.session_state.get("translate_job")

#################
# --- REVIEW ----
#################

if job:
    params, kind = job["params"], job["kind"]
    stats = job["stats"]
    st.divider()
    st.header("3. Check and edit")

    chosen = set(params["languages"])
    in_doc = [l for l in T.LANGUAGES if stats["found"][l]]
    st.info(
        "**Found in the document:** " + (", ".join(f"{l} ({stats['found'][l]})" for l in in_doc) or "no text")
        + f"  \n**Deleted:** {', '.join(l for l in in_doc if l not in chosen) or 'nothing'}"
        + f" ({stats['deleted']} pieces of text)"
        + ("  \n**Added:** " + (f"{', '.join(stats['to_add'])} is not in the document, so it was added to {stats['added']} "
                          "pieces of text (by AI)" if stats["to_add"] and stats["added"]
                          else "nothing: the document already has the language(s) you chose")))
    for n in job["notes"]:
        st.caption(f"Note: {n}")

    if params.get("check"):
        if job["changes"]:
            st.markdown(f"**AI corrections ({len(job['changes'])})** are already in the new text. "
                        "To undo one, paste the old line back below.")
            st.dataframe(pd.DataFrame({
                "Before": [c["before"] for c in job["changes"]],
                "After": [c["after"] for c in job["changes"]],
                "Why": [c["reason"] for c in job["changes"]]}), use_container_width=True, hide_index=True)
        else:
            st.success("The AI check suggested no changes.")

    # ---------- PDF and pictures: page by page, side by side ----------
    if kind in ("pdf", "image"):
        blocks = job["blocks"]
        if not blocks:
            st.warning("No readable text was found.")
        else:
            key_sel = f"translate_sel_{job['id']}"
            c_prev, c_sel, c_next = st.columns([1, 8, 1])
            c_prev.button("◀", on_click=_step, args=(key_sel, -1, len(blocks)), use_container_width=True)
            c_next.button("▶", on_click=_step, args=(key_sel, 1, len(blocks)), use_container_width=True)
            i = c_sel.selectbox(
                "Piece of text", range(len(blocks)), key=key_sel, label_visibility="collapsed",
                format_func=lambda k: f"Page {blocks[k]['page']} · #{blocks[k]['n']} · {blocks[k]['text'][:60]}")
            b = blocks[i]
            page = b["page"]

            left, right = st.columns(2, gap="medium")      # filled below, after the edit has been read

            st.markdown(f"**Original** ({_found(b['found'])}):")
            st.code(b["text"], language=None)
            b["translation"] = st.text_area(
                "New text (leave empty to delete this text)", value=b["translation"],
                key=f"translate_edit_{job['id']}_{i}", height=110)
            b["apply"] = st.checkbox(
                "Change this text on the page", value=b["apply"], key=f"translate_apply_{job['id']}_{i}",
                help="Untick to keep the original text in this place.")

            cache = job.setdefault("orig_png", {})
            if page not in cache:
                cache[page] = pdf_engine.page_png(job["data"], page) if kind == "pdf" else job["jpeg"]
            page_blocks = [x for x in blocks if x["page"] == page]
            with left:
                st.caption(f"Original · page {page}")
                st.image(image_engine.highlight_png(cache[page], page_blocks, selected=b["n"]),
                         use_container_width=True)
            with right:
                st.caption(f"Result · page {page} (updates as you edit)")
                try:
                    if kind == "pdf":
                        shown = pdf_engine.translated_page_png(
                            job["data"], blocks, params["languages"][0], job["kinds"], page)
                    else:
                        shown = image_engine.to_png(image_engine.render_image(
                            job["jpeg"], blocks, params["languages"][0]))
                    st.image(shown, use_container_width=True)
                except Exception as e:
                    st.error(f"Could not draw the page: {e}")

            with st.expander("All pieces of text"):
                st.dataframe(pd.DataFrame({
                    "Page": [x["page"] for x in blocks], "#": [x["n"] for x in blocks],
                    "Found": [_found(x["found"]) for x in blocks],
                    "Change": [x["apply"] for x in blocks],
                    "Original": [x["text"] for x in blocks],
                    "New text": [x["translation"] for x in blocks]}),
                    use_container_width=True, hide_index=True)
        edits = blocks

    # ---------- Word and text: a table, plus a reading preview for Word ----------
    else:
        rows = [i for i, t in enumerate(job["texts"]) if t.strip()]
        df = pd.DataFrame({"Found": [_found(job["found"][i]) for i in rows],
                           "Original": [job["texts"][i] for i in rows],
                           "New text": [job["translations"][i] for i in rows]}, index=rows)
        st.caption("Edit any line in the table. An empty line is deleted; a line break adds a new line. "
                   "The file always uses the table as it is now.")
        edited = st.data_editor(df, disabled=["Found", "Original"], use_container_width=True, num_rows="fixed",
                                key=f"translate_review_{job['id']}")
        edits = list(job["translations"])
        for i, row in edited.iterrows():
            v = row["New text"]
            edits[i] = v if isinstance(v, str) else job["translations"][i]

        if kind == "docx":
            with st.expander("Preview side by side (text, tables and headings; not the exact pages)"):
                html = job.setdefault("html", {})
                if "orig" not in html:
                    html["orig"] = docx_engine.docx_html(job["data"])
                sig = _signature(job, edits)
                if sig not in html:
                    html[sig] = docx_engine.docx_html(docx_engine.apply_texts(job["data"], edits))
                p1, p2 = st.columns(2)
                with p1:
                    st.caption("Original")
                    components.html(html["orig"], height=560, scrolling=True)
                with p2:
                    st.caption("Result")
                    components.html(html[sig], height=560, scrolling=True)

    ##################
    # --- 4. FILE ----
    ##################
    st.subheader("4. Final file")
    file_name = T.output_name(job)
    st.caption(f"The result is a .{job['ext']} file, like the one you uploaded.")

    sig = _signature(job, edits)
    if st.button("Create the file", type="primary"):
        with st.spinner("Creating the file..."):
            try:
                data_out, ext, mime = T.build_output(job, edits)
                st.session_state["translate_out"] = {"sig": sig, "data": data_out, "mime": mime, "file": file_name}
            except Exception as e:
                st.error(f"Could not create the file: {e}")

    out = st.session_state.get("translate_out")
    if out:
        if out["sig"] != sig:
            st.caption("⚠️ You edited the text after this file was made. Press Create the file again.")
        st.download_button(f"⬇ Download {out['file']}", data=out["data"], file_name=out["file"], mime=out["mime"])

    u = job["usage"]
    if u["total"]:
        st.caption(f"Tokens used: {u['input']:,} in · {u['output']:,} out · {u['total']:,} total · model: {job['model']}")
    else:
        st.caption("No AI was used for this file.")