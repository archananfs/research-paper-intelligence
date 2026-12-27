"""Reading room for the existing Research Paper Intelligence Streamlit app."""
import hashlib
import os
import pymupdf
from . import pdf_assistant as pdf
from . import paper_comparison, literature_review

PAGES = ("PDF Research Assistant", "Paper Comparison", "Literature Review")


def reset(state):
    for key in ("room_files", "pdf_identity", "pdf_index", "pdf_turns", "pdf_comparison",
                "compare_papers", "lr_identity", "lr_output", "lr_docs", "lr_topic",
                "room_doc","room_page","room_preview"):
        state.pop(key, None)
    state["room_epoch"] = state.get("room_epoch", 0) + 1


def install(state, files, index):
    identity = tuple((name, hashlib.sha256(data).hexdigest()) for name, data in files)
    reset(state)
    state.update(room_files=files, pdf_identity=identity, pdf_index=index, pdf_turns=[])


def page_image(data, number):
    with pdf.PDF_LOCK, pymupdf.open(stream=data, filetype="pdf") as doc:
        page = doc[number - 1]
        scale = min(2, 1450 / max(page.rect.width, page.rect.height, 1))
        return page.get_pixmap(matrix=pymupdf.Matrix(scale,scale), alpha=False).tobytes("png")


def preview(st, files):
    state = st.session_state
    doc = st.selectbox("Paper", range(len(files)), key="room_doc",
                       format_func=lambda i: f"{i+1} · {files[i][0]}")
    data = files[doc][1]
    try:
        with pdf.PDF_LOCK, pymupdf.open(stream=data, filetype="pdf") as document:
            count = len(document)
        number = st.number_input(f"PDF page (1–{count})", min_value=1, max_value=count,
                                 value=1, step=1, key=f"room_number_{state.get('room_epoch',0)}_{doc}")
        st.image(page_image(data, int(number)), use_container_width=True)
        st.caption("Page numbers count from the first PDF page, including any cover.")
    except Exception as exc:
        st.warning(f"Page preview unavailable. {exc}")


def upload(st, loader, active):
    state = st.session_state
    st.caption("Use PDFs with selectable text. For scanned papers, apply OCR first.")
    files = st.file_uploader("Select papers", type=["pdf"], accept_multiple_files=True,
                             key=f"room_upload_{state.get('room_epoch',0)}")
    if active:
        st.info("Replacing this collection clears its chat, comparison and review after indexing succeeds.")
    if not st.button("Replace collection" if active else "Index PDFs", type="primary",
                     disabled=not files, key="room_index"):
        return
    try:
        raw = [(f.name,f.getvalue()) for f in files]
        if len({hashlib.sha256(data).digest() for _,data in raw}) != len(raw):
            st.warning("The same PDF was selected more than once. Remove duplicates and try again.")
            return
        with st.spinner("Extracting text and indexing passages…"):
            index = pdf.build_index(raw, loader().model)
    except Exception as exc:
        st.error(f"Indexing failed. {exc}")
        return
    install(state, raw, index)
    st.rerun()


def answer(st, loader, index):
    turns = st.session_state.setdefault("pdf_turns", [])
    st.subheader("Ask your papers")
    st.caption("Answers use retrieved passages. Check the numbered sources against the PDF.")
    with st.expander("Chat settings", expanded=False):
        follow = st.checkbox("Include the previous question", value=True, key="room_follow")
        if st.button("Clear conversation", disabled=not turns, key="room_clear_chat"):
            turns.clear()
            st.rerun()
    for i, turn in enumerate(turns,1):
        pdf.show_turn(st,turn,i)
    try:
        from src.rag.ollama_client import OllamaClient
        models = [m for m in OllamaClient().list_models() if "cloud" not in m.lower()]
    except Exception as exc:
        st.warning(f"Chat needs Ollama. The PDF reader still works. {exc}")
        return
    if not models:
        st.info("Install a local chat model in Ollama to ask questions.")
        return
    preferred = os.getenv("OLLAMA_MODEL","llama3.2:3b")
    model = st.selectbox("Local model",models,index=models.index(preferred) if preferred in models else 0,
                         key="room_model")
    q = st.chat_input("What methods did the authors use?",key="room_question")
    if q and q.strip():
        previous = turns[-1]["question"][:350] if follow and turns else ""
        try:
            with st.spinner("Locating evidence and checking citation numbers…"):
                hits = pdf.retrieve(index,loader().model,q.strip()+" "+previous)
                turn = pdf.generate(OllamaClient(model=model),q.strip(),hits,previous)
        except Exception as exc:
            st.error(f"Could not answer. Check the chosen Ollama model. {exc}")
            return
        turns.append(turn)
        st.rerun()


def render(page, load_search_engine):
    import streamlit as st
    state = st.session_state
    st.caption("READING ROOM   /   SESSION LIBRARY")
    index = state.get("pdf_index")
    files = state.get("room_files", [])
    if page == PAGES[0]:
        st.title("PDF research assistant")
    if index is None:
        if page != PAGES[0]:
            st.title(page)
        st.info("Index two or more papers together to compare findings or draft a literature review. One paper is enough for Q&A.")
        upload(st,load_search_engine,False)
        return
    count = len(state.get("pdf_identity") or files)
    a,b,c = st.columns(3)
    a.metric("Papers",count)
    b.metric("Text pages",index[2])
    c.metric("Indexed passages",len(index[0]))
    with st.expander("Manage papers"):
        for i,(name,_) in enumerate(state.get("pdf_identity") or [],1):
            st.text(f"{i}. {name}")
        upload(st,load_search_engine,True)
        confirmed = st.checkbox("Remove all papers and results from this session",
                                key=f"room_confirm_{state.get('room_epoch',0)}")
        if st.button("Clear collection",disabled=not confirmed,key="room_clear"):
            reset(state)
            st.rerun()
    if index[3]:
        with st.expander(f"{len(index[3])} pages excluded because no text was extracted"):
            st.text("\n".join(index[3]))
    show = bool(files) and st.checkbox("Show original PDF",value=page==PAGES[0],key="room_preview_"+str(PAGES.index(page)))
    if page==PAGES[0]:
        if show:
            left,right=st.columns([5,6],gap="large")
            with left:
                preview(st,files)
            with right:
                answer(st,load_search_engine,index)
        else:
            answer(st,load_search_engine,index)
    else:
        if show:
            with st.container(height=480):
                preview(st,files)
        if page==PAGES[1]:
            paper_comparison.render(load_search_engine)
        elif page==PAGES[2]:
            literature_review.render(load_search_engine)
