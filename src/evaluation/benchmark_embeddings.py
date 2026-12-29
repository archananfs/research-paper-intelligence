"""Offline evaluation on exported papers. Does not modify production indexes."""
import argparse
import csv
import hashlib
import html
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MODELS = {"tfidf":"TF-IDF", "minilm":"sentence-transformers/all-MiniLM-L6-v2",
          "e5":"intfloat/e5-small-v2", "bge":"BAAI/bge-small-en-v1.5",
          "scibert":"allenai/scibert_scivocab_uncased", "specter2":"allenai/specter2_base"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def snapshot(args):
    from src.shared import scientific_text as sci
    if args.input:
        path=Path(args.input).resolve()
    else:
        from src.shared.catalog import get_paper_metadata
        digest=hashlib.sha256(Path(get_paper_metadata()).read_bytes()).hexdigest()
        path=ROOT/f"data/processed/scientific/papers-v{sci.VERSION}-{digest[:16]}.jsonl"
    require(path.is_file(),"Run python -m src.shared.scientific_text --export for the current catalog.")
    raw=path.read_bytes()
    papers=[json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    require(len(papers)>=5,"At least five papers required. Use a larger mixed collection for useful results.")
    ids=[str(r["paper_id"]) for r in papers]
    require(len(set(ids))==len(ids) and all(ids),"Missing or duplicate paper IDs.")
    if args.domain!="all":
        from src.shared import domains
        rules=domains.registry()
        if args.domain not in rules:
            raise ValueError("Unknown rule ID. Try optics, physics, laser, quantum or all.")
        compiled=domains.compile_rules(rules,args.domain)
        pool={pid for pid,r in zip(ids,papers) if domains.hit(compiled,r["primary_category"],r.get("categories",""),
                domains.norm(r["title"])+"\n"+domains.norm(r["abstract"]),True)}
    else:
        pool=set(ids)
    docs=[(r["title"],r["abstract"]) for r in papers]
    queries=[]
    if args.judgments:
        require(args.domain=="all","Use --domain all with custom judgments.")
        with open(args.judgments,encoding="utf-8-sig") as file:
            for row in json.load(file):
                query=row["query"].strip()
                relevant=row["relevant"]
                require(query and isinstance(relevant,list) and relevant and set(relevant)<=pool,
                        "Each query needs a list of relevant paper IDs matching the exported IDs exactly.")
                queries.append([query,sorted(set(relevant))])
    else:
        candidates=[]
        for i,(title,abstract) in enumerate(docs):
            if ids[i] not in pool:
                continue
            text=" ".join(abstract.split())
            match=re.search(r"[.!?]\s+(?=[A-Z])",text)
            if not match:
                continue
            q=text[:match.start()+1]
            rest=text[match.end():]
            if 8<=len(q.split())<=60 and len(rest.split())>=25 and q.casefold() not in (title+" "+rest).casefold():
                candidates.append((i,q,rest))
        random.Random(42).shuffle(candidates)
        used=set()
        for i,q,rest in candidates:
            if q.casefold() in used:
                continue
            used.add(q.casefold())
            queries.append([q,[ids[i]]])
            docs[i]=(docs[i][0],rest)
            if len(queries)==args.queries:
                break
    require(queries,"No eligible queries. Import more papers or choose a broader domain.")
    return dict(snapshot=hashlib.sha256(raw).hexdigest(),ids=ids,docs=docs,queries=queries,
                task="user judgments" if args.judgments else "source recovery",domain=args.domain)


def metrics(ranking,relevant):
    relevant=set(relevant)
    ranks=[i+1 for i,pid in enumerate(ranking) if pid in relevant]
    discount=lambda n:1/math.log2(n+1)
    return {"hit@1":float(1 in ranks),"precision@5":len(ranks)/5,
            "recall@5":len(ranks)/len(relevant),"mrr@5":1/ranks[0] if ranks else 0.,
            "ndcg@5":sum(map(discount,ranks))/sum(discount(i+1) for i in range(min(len(relevant),5)))}


def encoder(name):
    if name=="tfidf":
        from sklearn.feature_extraction.text import TfidfVectorizer
        vectorizer=TfidfVectorizer(ngram_range=(1,2),max_features=40000,stop_words="english",sublinear_tf=True)
        return lambda rows,query: vectorizer.transform(rows) if query else vectorizer.fit_transform([a+". "+b for a,b in rows])
    if name in ("minilm","e5","bge"):
        from sentence_transformers import SentenceTransformer
        model=SentenceTransformer(MODELS[name],device="cpu")
        def encode(rows,query):
            texts=rows if query else [t+". "+a for t,a in rows]
            prefix=""
            if name=="e5":
                prefix="query: " if query else "passage: "
            elif name=="bge" and query:
                prefix="Represent this sentence for searching relevant passages: "
            return model.encode([prefix+s for s in texts],batch_size=16,show_progress_bar=False,
                                normalize_embeddings=True,convert_to_numpy=True)
        return encode
    import torch
    from transformers import AutoTokenizer,AutoModel
    tok=AutoTokenizer.from_pretrained(MODELS[name])
    if name=="specter2":
        from adapters import AutoAdapterModel
        model=AutoAdapterModel.from_pretrained(MODELS[name])
        for alias,adapter in [("paper","allenai/specter2"),("question","allenai/specter2_adhoc_query")]:
            model.load_adapter(adapter,source="hf",load_as=alias)
    else:
        model=AutoModel.from_pretrained(MODELS[name])
    model.eval()
    @torch.inference_mode()
    def encode(rows,query):
        if name=="specter2":
            model.set_active_adapters("question" if query else "paper")
        texts=rows if query else [t+tok.sep_token+a for t,a in rows]
        out=[]
        for i in range(0,len(texts),8):
            inputs=tok(texts[i:i+8],padding=True,truncation=True,max_length=512,return_tensors="pt")
            hidden=model(**inputs).last_hidden_state
            if name=="specter2":
                vec=hidden[:,0,:]
            else:
                mask=inputs["attention_mask"].unsqueeze(-1)
                vec=torch.nn.functional.normalize((hidden*mask).sum(1)/mask.sum(1),dim=1)
            out.append(vec.cpu().numpy())
        return np.vstack(out)
    return encode


def worker(folder,name,raw):
    from src.shared.scientific_text import normalize
    data=json.loads((folder/"task.json").read_text(encoding="utf-8"))
    docs=data["docs"]
    if not raw:
        docs=[(normalize(t),normalize(a)) for t,a in docs]
    encode=encoder(name)
    t=time.perf_counter()
    matrix=encode(docs,False)
    duration=time.perf_counter()-t
    size=matrix.nbytes if name!="tfidf" else sum(x.nbytes for x in (matrix.data,matrix.indices,matrix.indptr))
    encode(["warm up"],True)
    details=[]
    for q,gold in data["queries"]:
        t=time.perf_counter()
        v=encode([q if raw else normalize(q)],True)
        if name=="tfidf":
            scores=(matrix@v.T).toarray().ravel()
        elif name=="specter2":
            scores=-np.linalg.norm(matrix-v,axis=1)
        else:
            scores=matrix@v[0]
        require(np.isfinite(scores).all(),"Non-finite model scores.")
        ranked=[] if np.ptp(scores)==0 else [data["ids"][i] for i in np.argsort(-scores,kind="stable")[:5]
                                             if name!="tfidf" or scores[i]>0]
        ms=1000*(time.perf_counter()-t)
        details.append(dict(query=q,relevant=gold,top5=ranked,ms=ms,**metrics(ranked,gold)))
    summary=dict(model=name,**{k:round(float(np.mean([d[k] for d in details])),5) for k in metrics([],["x"])},
                 median_ms=round(float(np.median([d["ms"] for d in details])),2),
                 index_seconds=round(duration,2),matrix_MiB=round(size/1048576,3))
    (folder/(name+".json")).write_text(json.dumps(dict(summary=summary,details=details),indent=2),encoding="utf-8")


def report(folder,rows,data,raw):
    with (folder/"scores.csv").open("w",newline="",encoding="utf-8") as file:
        w=csv.DictWriter(file,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    desc=f"{data['task']} · {len(data['queries'])} queries · {len(data['ids'])} candidates · {data['domain']} · "+("original" if raw else "normalized")
    parts=["<!doctype html><meta charset=utf-8><title>Retrieval evaluation</title><style>body{font:16px system-ui;margin:5%;color:#183443}table{border-collapse:collapse;width:100%}td,th{padding:10px;text-align:right;border-bottom:1px solid #dae6ed}th{background:#123d47;color:white}progress{accent-color:#147d73;width:54%}</style>",
        "<h1>Retrieval evaluation</h1><p>"+html.escape(desc)+"</p>"]
    if data["task"]=="source recovery":
        parts.append("<p>One known target per query. Recall@5 equals hit rate at five. Maximum Precision@5 is 0.20. This measures source recovery, not topic relevance.</p>")
    parts.append("<h2>nDCG@5</h2>")
    for r in rows:
        parts.append(f'<p>{r["model"]} <progress max="1" value="{r["ndcg@5"]}"></progress> {r["ndcg@5"]:.3f}</p>')
    parts.append("<table><tr>"+"".join(f"<th>{k}</th>" for k in rows[0])+"</tr>")
    for r in rows:
        parts.append("<tr>"+"".join(f"<td>{v}</td>" for v in r.values())+"</tr>")
    parts.append("</table><p>CPU query time includes embedding and ranking. Matrix size excludes model weights. Peak RSS is sampled per process when psutil is available. Model downloads are excluded from indexing time.</p>")
    (folder/"report.html").write_text("".join(parts),encoding="utf-8")


def run(args):
    data=snapshot(args)
    folder=ROOT/"reports/milestone19"/datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    job=folder/"task.json"
    job.write_text(json.dumps(data),encoding="utf-8")
    print(f"{len(data['queries'])} queries against {len(data['ids'])} papers. Reports: {folder}",flush=True)
    meta={k:v for k,v in data.items() if k not in ("docs","ids")}
    meta.update(models={m:MODELS[m] for m in args.models},raw=args.raw,seed=42,python=sys.version)
    (folder/"run.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    try:
        import psutil
    except ImportError:
        psutil=None
    rows=[];failed=[]
    try:
        for name in dict.fromkeys(args.models):
            print("Testing",name,flush=True)
            proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),"--worker",str(folder),name]+(["--raw"] if args.raw else []))
            peak=0
            try:
                while proc.poll() is None:
                    if psutil:
                        try:
                            peak=max(peak,psutil.Process(proc.pid).memory_info().rss)
                        except psutil.Error:
                            pass
                    time.sleep(.15)
            except BaseException:
                if proc.poll() is None:
                    proc.terminate();proc.wait()
                raise
            if proc.returncode:
                failed.append(name)
                continue
            row=json.loads((folder/(name+".json")).read_text(encoding="utf-8"))["summary"]
            row["peak_RSS_MiB"]=round(peak/1048576,1) if peak else "unavailable"
            rows.append(row)
            print(row,flush=True)
            report(folder,rows,data,args.raw)
    finally:
        job.unlink(missing_ok=True)
    if failed:
        raise SystemExit("Incomplete benchmark. Failed models: "+", ".join(failed)+". Successful results retained.")


def test():
    one=metrics(["x","a"],["a"])
    require(one["precision@5"]==.2 and one["mrr@5"]==.5 and one["recall@5"]==1,"Single target")
    require(math.isclose(one["ndcg@5"],1/math.log2(3)),"Discount")
    require(metrics(["a","b"],["a","b"])["ndcg@5"]==1,"Multiple targets")
    require(not any(metrics([],["a"]).values()),"Missing target")
    print("PASS: known ranks, multiple relevant papers, no matches and discounted gain.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models",nargs="+",choices=MODELS,default=["tfidf","minilm"])
    p.add_argument("--domain",default="all",help="Select query sources only. All papers remain candidates.")
    p.add_argument("--queries",type=int,default=20)
    p.add_argument("--input",help="Optional Milestone 18 JSONL export")
    p.add_argument("--judgments",help='JSON list of {"query":"...", "relevant":["paper_id", ...]}')
    p.add_argument("--raw",action="store_true",help="Compare original notation using the same sample.")
    p.add_argument("--test",action="store_true")
    p.add_argument("--worker",nargs=2,help=argparse.SUPPRESS)
    args=p.parse_args()
    try:
        if args.test:
            test()
        elif args.worker:
            folder,model=args.worker
            require(model in MODELS,"Unknown model")
            worker(Path(folder),model,args.raw)
        else:
            require(args.queries>0,"Provide a positive number of queries.")
            run(args)
    except (OSError,ValueError,KeyError) as exc:
        sys.exit(f"Benchmark stopped: {exc}")
