"""Streamlit research chat. Use research_chat.render(load_hybrid_engine)."""
import os
import re
from time import perf_counter
from collections.abc import Mapping

MODES = ["Research Q&A","Summarization","Literature Review","Research Gap Analysis"]
FIELDS = {"cs.AI":"Artificial Intelligence","cs.CL":"Computation and Language",
          "cs.CV":"Computer Vision","cs.LG":"Machine Learning","cs.RO":"Robotics"}
KEY = "ri_chat_turns"
PROMPTS = [
    "How do robots navigate rooms they have never seen before?",
    "Which methods reduce hallucinations in language models?",
    "What limits object detection in low light?",
]


def source_list(raw):
    if hasattr(raw,"to_dict") and hasattr(raw,"columns"):
        raw = raw.to_dict("records")
    if isinstance(raw,Mapping):
        raw = [raw] if "title" in raw else [
            dict(value, source_id=value.get("source_id", key)) if isinstance(value,Mapping)
            else {"source_id":key,"title":value} for key,value in raw.items()]
    if not isinstance(raw,(list,tuple)):
        return []
    sources = []
    for i,entry in enumerate(raw,1):
        obj = entry if isinstance(entry,Mapping) else {"title":str(entry)}
        sid = str(obj.get("source_id",obj.get("citation_id",obj.get("id",i)))).strip("[]")
        pid = str(obj.get("paper_id") or obj.get("arxiv_id") or obj.get("url") or "")
        match = re.fullmatch(r"(?:https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/)?(\d{4}\.\d{4,5}(?:v\d+)?)(?:\.pdf)?",pid)
        sources.append(dict(label=sid,title=str(obj.get("title") or pid or "Untitled"),
                            url="https://arxiv.org/abs/"+match[1] if match else "",
                            text=str(obj.get("excerpt") or obj.get("abstract") or "")))
    return sources


def ask(engine, question, mode, category, count, weight, context=""):
    prompt = question
    if context:
        prefix = "Previous question: "
        suffix = "\nCurrent question: "+question
        available = 1500-len(prefix)-len(suffix)
        if available < len(context):
            raise ValueError("Shorten the question or turn off previous-question context.")
        prompt = prefix+context+suffix
    start=perf_counter()
    result=engine.ask(question=prompt,mode=mode,category=category,top_k=count,alpha=weight)
    if not isinstance(result,Mapping) or not str(result.get("answer") or "").strip():
        raise ValueError("No answer returned. Check the Ollama model and search index.")
    warnings=result.get("warnings") or result.get("warning") or []
    if not isinstance(warnings,(list,tuple)):
        warnings=[warnings]
    return dict(question=question,answer=str(result["answer"]),mode=mode,category=category,
                seconds=perf_counter()-start,context=context,warnings=list(map(str,warnings)),
                sources=source_list(result.get("sources",result.get("references",[]))))


def show(st,turn):
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        field=FIELDS.get(turn["category"],"All fields")
        st.caption(f'{turn["mode"]}  ·  {field}  ·  {turn["seconds"]:.1f} s')
        if turn["context"]:
            st.caption("Includes the previous question as context.")
        st.markdown(turn["answer"])
        for warning in turn["warnings"]:
            st.warning(warning)
        sources=turn["sources"]
        if not sources:
            st.caption("No source list returned. Check any citations before using this answer.")
        else:
            with st.expander(f"View sources ({len(sources)})"):
                for i,src in enumerate(sources):
                    if i:
                        st.divider()
                    st.write(f'[{src["label"]}] {src["title"]}')
                    if src["text"]:
                        st.write(src["text"])
                    if src["url"]:
                        st.markdown(f'[Open on arXiv ↗]({src["url"]})')


def render(load_hybrid_engine):
    import streamlit as st
    turns=st.session_state.setdefault(KEY,[])
    st.caption("RESEARCH WORKSPACE   /   ASSISTANT")
    title,reset=st.columns([4,1])
    title.title("Research assistant")
    if reset.button("New chat",key="ri_chat_clear",disabled=not turns and not st.session_state.get("ri_chat_retry")):
        turns.clear()
        st.session_state.pop("ri_chat_error",None)
        st.session_state.pop("ri_chat_retry",None)
        st.rerun()
    st.caption("Answers use indexed abstracts. Check the original papers before citing a claim.")
    left,right=st.columns(2)
    mode=left.selectbox("Task",MODES,key="ri_chat_mode")
    category=right.selectbox("Primary category",[None]+list(FIELDS),
        format_func=lambda value:FIELDS.get(value,"All fields"),key="ri_chat_category")
    with st.expander("Retrieval settings"):
        count=st.slider("Maximum papers",1,10,5,key="ri_chat_count")
        weight=st.slider("Semantic weight (%)",0,100,80,5,key="ri_chat_alpha")/100
        st.caption("The remaining weight goes to keywords. Source numbering restarts with each answer.")
    suggestion=None
    if not turns:
        st.subheader("Start with a question")
        for i,col in enumerate(st.columns(3)):
            if col.button(PROMPTS[i],use_container_width=True,key=f"ri_prompt_{i}"):
                suggestion=PROMPTS[i]
    else:
        for turn in turns:
            show(st,turn)
    previous=""
    if turns and st.checkbox("Include the previous question for this follow-up",key="ri_chat_follow"):
        previous=turns[-1]["question"]
        st.caption("Only the previous question is included. Each answer retrieves its own papers.")
    retry=st.session_state.get("ri_chat_retry")
    if retry:
        st.error(st.session_state.get("ri_chat_error","Request failed."))
        st.caption(retry)
        if st.button("Retry last question",key="ri_retry_button"):
            suggestion=retry
    question=(st.chat_input("Ask about the papers in your collection…",max_chars=1500,key="ri_chat_input") or suggestion or "").strip()
    if not question:
        return
    with st.chat_message("user"):
        st.write(question)
    try:
        from src.rag.rag_engine import RAGEngine
        with st.spinner("Finding relevant abstracts and drafting an answer…"):
            engine=RAGEngine(search_engine=load_hybrid_engine(),model=os.getenv("OLLAMA_MODEL","llama3.2:3b"))
            turn=ask(engine,question,mode,category,count,weight,previous)
    except Exception as exc:
        st.session_state["ri_chat_retry"]=question
        st.session_state["ri_chat_error"]=f"Could not complete the request. {exc}"
        st.rerun()
        return
    st.session_state.pop("ri_chat_retry",None)
    st.session_state.pop("ri_chat_error",None)
    turns.append(turn)
    st.rerun()
