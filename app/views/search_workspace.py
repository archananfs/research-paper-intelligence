"""Shared Streamlit view for the semantic and hybrid search engines."""
from html import escape
import math
import re
from time import perf_counter

import pandas as pd

FIELDS = {"cs.AI":"Artificial Intelligence", "cs.LG":"Machine Learning",
          "cs.CV":"Computer Vision", "cs.CL":"Computation and Language",
          "cs.RO":"Robotics"}


def clean(value):
    return "" if value is None or pd.isna(value) else str(value).strip()


def link(pid):
    match = re.fullmatch(r"(?:https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/)?(\d{4}\.\d{4,5}(?:v\d+)?)(?:\.pdf)?",pid)
    return "https://arxiv.org/abs/" + match[1] if match else None


def run(engine, mode, query, category, k, alpha):
    args = dict(query=query.strip(), top_k=k, category=category)
    if mode == "hybrid":
        args.update(method="hybrid", alpha=alpha)
    start = perf_counter()
    frame = engine.search(**args)
    duration = perf_counter()-start
    return dict(papers=frame.head(k).to_dict("records"), query=args["query"],
                category=category, seconds=duration, alpha=alpha)


def score_label(row, mode):
    keys = ("hybrid_score","combined_score","final_score","score") if mode=="hybrid" else ("similarity_score","semantic_score","score")
    for key in keys:
        try:
            score = float(row.get(key))
        except (ValueError,TypeError):
            continue
        if math.isfinite(score):
            return ("Hybrid score" if mode=="hybrid" else "Similarity")+f" {score:.3f}"
    return ""


def render(categories, loader, open_recommendations, st, mode):
    hybrid = mode=="hybrid"
    key = "workspace_"+mode
    st.caption("LIBRARY   /   SEARCH")
    st.title("Hybrid search" if hybrid else "Semantic search")
    st.caption("Balance exact terms with the meaning of your question." if hybrid else
               "Describe a research problem in your own words.")
    with st.form(key+"_form"):
        query = st.text_input("Research question", max_chars=1500,
            placeholder="How can robots navigate unfamiliar indoor environments?")
        left,right = st.columns([3,1])
        category = left.selectbox("Primary category", [None]+list(categories),
            format_func=lambda c:"All categories" if c is None else FIELDS.get(c,c))
        k = right.selectbox("Results", [5,10,15,20],index=1)
        alpha = 1.0
        if hybrid:
            alpha = st.slider("Semantic weight",0,100,80,5,
                help="0 uses keywords only. 100 uses semantic similarity only. The remaining weight goes to keywords.")/100
        submitted = st.form_submit_button("Search papers",type="primary")
    if submitted:
        st.session_state.pop(key,None)
        if not query.strip():
            st.warning("Enter a question or a few keywords.")
            return
        try:
            with st.spinner("Ranking papers…"):
                st.session_state[key] = run(loader(),mode,query,category,k,alpha)
        except Exception as exc:
            st.error(f"Search failed. Check the current indexes and model. {exc}")
            return
    result = st.session_state.get(key)
    if result is None:
        st.info("Try a question about a method, a dataset or a problem you want to solve.")
        return
    rows = result["papers"]
    if not rows:
        st.info("No matches. Try all categories or broaden your search.")
        return
    cat = result["category"]
    summary = [f"{len(rows)} results",FIELDS.get(cat,cat or "All categories"),f'{result["seconds"]:.2f} s']
    if hybrid:
        pct = round(100*result["alpha"])
        summary += [f"{pct}% semantic",f"{100-pct}% keywords"]
    st.divider()
    st.markdown('<div style="font-size:1.15rem;font-weight:650;overflow-wrap:anywhere">Results for “'+escape(result["query"])+'”</div>',unsafe_allow_html=True)
    st.caption("  ·  ".join(summary))
    st.caption("Scores indicate relevance to this query. They are not probabilities.")
    for rank,row in enumerate(rows,1):
        category = clean(row.get("primary_category"))
        date = pd.to_datetime(row.get("published"),utc=True,errors="coerce")
        pid = clean(row.get("paper_id"))
        url = link(pid)
        title = clean(row.get("title")) or "Untitled paper"
        abstract = clean(row.get("abstract"))
        authors = clean(row.get("authors"))
        with st.container(border=True):
            tags=[f"#{rank:02d}",FIELDS.get(category,category),
                  date.strftime("%d %b %Y") if pd.notna(date) else "",score_label(row,mode)]
            st.markdown('<div style="font-size:.84rem;font-weight:600;opacity:.78">'+
                        ' &nbsp; · &nbsp; '.join(escape(v) for v in tags if v)+'</div>'+
                        '<div style="font-size:1.19rem;line-height:1.35;font-weight:650;margin-top:.5rem">'+
                        escape(title)+'</div>',unsafe_allow_html=True)
            if authors:
                st.caption(authors[:160]+("…" if len(authors)>160 else ""))
            if abstract:
                snippet=abstract[:230].rsplit(" ",1)[0]+"…" if len(abstract)>230 else abstract
                st.markdown('<div style="line-height:1.6">'+escape(snippet)+'</div>',unsafe_allow_html=True)
                if len(abstract)>230:
                    with st.expander("Full abstract"):
                        st.markdown('<div>'+escape(abstract)+'</div>',unsafe_allow_html=True)
            from views import saved_papers as _saves
            a, b, save_col = st.columns(3)
            _saves.save_button(save_col, row, f"{key}_{rank}")
            if url:
                a.link_button("Open on arXiv ↗",url,use_container_width=True)
            elif pid:
                a.caption(pid)
            if pid:
                b.button("Find similar",key=f"{key}_paper_{rank}_{pid}",on_click=open_recommendations,
                         args=(pid,),use_container_width=True)
