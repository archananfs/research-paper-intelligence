"""Milestone 20. Install as src/classification/multilabel.py. Train outside Docker."""
import argparse
import ast
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import tempfile

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import precision_recall_fscore_support, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import LinearSVC

ROOT=Path(__file__).resolve().parents[2]
if __name__=="__main__":
    sys.path.insert(0,str(ROOT))
from src.shared import scientific_text as sci
from src.shared import domains

MODEL=ROOT/"models/scientific_multilabel.pkl"
REPORT=ROOT/"reports/milestone20"
NAMES={"cs.LG":"Machine Learning","cs.AI":"Artificial Intelligence","cs.CV":"Computer Vision",
       "cs.CL":"Computation and Language","cs.RO":"Robotics",**domains.LABELS}


def labels(primary,categories):
    parts=re.findall(r"[A-Za-z0-9]+(?:[.-][A-Za-z0-9]+)*",str(categories))
    return sorted({str(primary).strip(),*parts}-{"","nan","None","null","<NA>"})


def prepare(frame):
    required=["paper_id","title","abstract","primary_category","categories"]
    missing=set(required)-set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df=frame[required].copy().fillna("").astype(str)
    for col in required:
        df[col]=df[col].str.strip()
    if df.empty or df[required[:-1]].eq("").any().any():
        raise ValueError("The catalog must have nonempty IDs, titles, abstracts and primary categories.")
    ids=df.paper_id.str.replace(r"^https?://(?:www\.)?arxiv\.org/abs/","",regex=True).str.replace(r"v\d+$","",regex=True)
    if ids.duplicated().any():
        raise ValueError("Duplicate arXiv IDs or multiple versions detected. Deduplicate the catalog first.")
    df["tags"]=[labels(a,b) for a,b in zip(df.primary_category,df.categories)]
    df["body"]=df.abstract.map(sci.normalize)
    df["text"]=df.title.map(sci.normalize)+". "+df.body
    return df.reset_index(drop=True)


def load():
    from src.shared.catalog import get_paper_metadata
    raw=Path(get_paper_metadata()).read_bytes()
    frame=pd.read_csv(io.BytesIO(raw),dtype=str,keep_default_na=False)
    return prepare(frame),hashlib.sha256(raw).hexdigest()


def audit(df):
    counts=Counter(c for tags in df.tags for c in tags)
    totals={c:counts[c] for c in set(counts)|set(NAMES)}
    print("Papers:",len(df),"| Multiple arXiv labels:",sum(len(t)>1 for t in df.tags))
    for code,n in sorted(totals.items(),key=lambda x:(-x[1],x[0]))[:25]:
        print(f"{code:24} {n:6}  {NAMES.get(code,'')}")
    return counts


def fit(df,digest,minimum=10):
    if minimum<2 or df.body.str.casefold().nunique()<5:
        raise ValueError("Use at least five distinct abstracts and a minimum support of two or more.")
    train,test=next(GroupShuffleSplit(n_splits=1,test_size=.20,random_state=42).split(
        df,groups=df.body.str.casefold()))
    counts=Counter(c for tags in df.tags.iloc[train] for c in tags)
    codes=sorted(c for c,n in counts.items() if minimum<=n<=len(train)-minimum)
    if len(codes)<2:
        raise ValueError("Fewer than two eligible categories. Collect more examples before training.")
    positions={code:i for i,code in enumerate(codes)}
    y=MultiLabelBinarizer(classes=codes).fit_transform([[c for c in tags if c in positions] for tags in df.tags])
    vector=TfidfVectorizer(lowercase=False,ngram_range=(1,2),min_df=2,max_features=60000,sublinear_tf=True)
    x=vector.fit_transform(df.text.iloc[train])
    model=OneVsRestClassifier(LinearSVC(class_weight="balanced",random_state=42,max_iter=5000))
    model.fit(x,y[train])
    xt=vector.transform(df.text.iloc[test])
    pred=model.predict(xt)
    pred[xt.getnnz(axis=1)==0]=0
    gold=y[test]
    if not gold.any():
        raise ValueError("No eligible labels in the test set. Collect more examples.")
    p,r,f,s=precision_recall_fscore_support(gold,pred,average=None,zero_division=0)
    by_label=[]
    for i,c in enumerate(codes):
        by_label.append(dict(code=c,train_count=counts[c],test_count=int(s[i]),predictions=int(pred[:,i].sum()),
                             precision=float(p[i]),recall=float(r[i]),f1=float(f[i])))
    excluded=sorted(({c for row in df.tags for c in row}|set(NAMES))-set(codes))
    summary=dict(catalog_sha256=digest,sklearn=sklearn.__version__,normalizer=sci.VERSION,
        split_seed=42,train_papers=len(train),test_papers=len(test),min_examples=minimum,
        eligible_labels=len(codes),micro_f1=float(f1_score(gold,pred,average="micro",zero_division=0)),
        macro_f1=float(f.mean()),exact_match=float((pred==gold).all(axis=1).mean()),
        test_without_eligible_labels=int((gold.sum(axis=1)==0).sum()),
        test_no_prediction=int((pred.sum(axis=1)==0).sum()),
        excluded_train_counts={c:counts[c] for c in excluded})
    bundle=dict(model=model,vector=vector,codes=codes,metrics=summary,per_label=by_label)
    test_rows=[]
    for k,i in enumerate(test):
        test_rows.append({"paper_id":df.paper_id.iloc[i],"all_tags":df.tags.iloc[i],
                          "evaluated":[codes[j] for j in np.flatnonzero(gold[k])],
                          "predicted":[codes[j] for j in np.flatnonzero(pred[k])]})
    return bundle,test_rows


def predict(bundle,title,abstract):
    if bundle["metrics"]["normalizer"]!=sci.VERSION:
        raise ValueError("Scientific normalization changed. Retrain the multi-label model.")
    text=sci.normalize(title)+". "+sci.normalize(abstract)
    x=bundle["vector"].transform([text])
    if not x.nnz:
        return []
    scores=bundle["model"].decision_function(x)[0]
    return sorted([(c,float(s)) for c,s in zip(bundle["codes"],scores) if s>0],key=lambda x:-x[1])


def train(minimum):
    df,digest=load()
    audit(df)
    bundle,rows=fit(df,digest,minimum)
    MODEL.parent.mkdir(parents=True,exist_ok=True)
    REPORT.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=MODEL.parent) as tmp:
        staged=Path(tmp)/MODEL.name
        joblib.dump(bundle,staged,compress=3)
        predict(joblib.load(staged),df.title.iloc[0],df.abstract.iloc[0])
        if load()[1]!=digest:
            raise ValueError("Active catalog changed. Retry training.")
        staged.replace(MODEL)
    summary=bundle["metrics"]
    (REPORT/"metrics.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    (REPORT/"predictions.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    pd.DataFrame(bundle["per_label"]).to_csv(REPORT/"per_label.csv",index=False)
    print("Trained categories:",", ".join(bundle["codes"]))
    for key in ("train_papers","test_papers","micro_f1","macro_f1","exact_match","test_without_eligible_labels","test_no_prediction"):
        print(key,round(summary[key],4))
    print("Reports:",REPORT)


def render(st):
    st.title("Scientific paper classification")
    st.caption("A paper can have several arXiv labels. The model uses only the title and abstract.")
    if not MODEL.is_file():
        st.info("Train the multi-label classifier from the project root first.")
        st.code("python -m src.classification.multilabel --train")
        return
    try:
        bundle=joblib.load(MODEL)
        summary=bundle["metrics"]
        with st.expander("Model coverage and evaluation"):
            st.write("Training papers",summary["train_papers"]," · Test papers",summary["test_papers"])
            st.caption(f"Micro F1 {summary['micro_f1']:.3f} · Macro F1 {summary['macro_f1']:.3f} · Scores use eligible labels only.")
            st.dataframe(pd.DataFrame(bundle["per_label"]),hide_index=True)
            st.caption("Excluded categories and positive training counts")
            st.json(summary["excluded_train_counts"])
        with st.form("scientific_classifier_form"):
            title=st.text_input("Paper title",max_chars=1000)
            abstract=st.text_area("Abstract",height=220,max_chars=30000)
            submit=st.form_submit_button("Predict categories",type="primary")
        if not submit:
            return
        if not abstract.strip():
            st.warning("Enter an abstract.")
            return
        results=predict(bundle,title,abstract)
        st.subheader("Predicted arXiv categories")
        if results:
            st.dataframe(pd.DataFrame([{"Category":c,"Field":NAMES.get(c,c),"SVM margin":round(v,3)}
                                       for c,v in results]),hide_index=True)
            st.caption("Positive margins cross the decision boundary. They are not probabilities.")
        else:
            st.info("No trained category crossed the decision boundary.")
        rules=domains.registry()
        text=domains.norm(title)+"\n"+domains.norm(abstract)
        tags=[domains.path_label(rules,k) for k,v in rules.items() if v.terms and not v.both
              and domains.hit(domains.compile_rules({k:domains.Rule(v.name,terms=v.terms)},k),"","",text,False)]
        st.subheader("Keyword matches")
        st.caption("Separate title and abstract rules. Rules requiring a known arXiv category are excluded.")
        if tags:
            for tag in tags:
                st.text(tag)
        else:
            st.caption("No configured phrase matched.")
    except Exception as exc:
        st.error(f"Could not run scientific classification. {exc}")


def integrate(text):
    if "multilabel.render(st)" in text:
        return text
    nodes=list(ast.walk(ast.parse(text)))
    calls=[n for n in nodes if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
           and (getattr(n.value.func,"id","")=="_render_view_classification"
           or (getattr(n.value.func,"attr","")=="render"
           and getattr(getattr(n.value.func,"value",None),"id","")=="classification"))]
    if len(calls)!=1:
        raise ValueError("Cannot identify the original classification view. No changes made.")
    n=calls[0]
    lines=text.splitlines(keepends=True)
    pad=" "*n.col_offset
    original=lines[n.lineno-1:n.end_lineno]
    lines[n.lineno-1:n.end_lineno]=[
        pad+'mode = st.radio("Classifier", ["Primary category", "Multiple categories"], horizontal=True, key="rpi_classifier_mode")\n',
        pad+'if mode == "Multiple categories":\n',
        pad+'    from src.classification import multilabel\n',
        pad+'    multilabel.render(st)\n',
        pad+'else:\n']+["    "+line for line in original]
    result="".join(lines)
    compile(result,"app/app.py","exec")
    return result


def install():
    entry=ROOT/"app/app.py"
    raw=entry.read_bytes()
    text=raw.decode("utf-8-sig")
    result=integrate(text)
    if text==result:
        print("Already installed.")
        return
    backup=entry.with_suffix(".before20.bak")
    with backup.open("xb") as f:
        f.write(raw)
    temp=entry.with_suffix(".before20.tmp")
    with temp.open("x",encoding="utf-8",newline="\n") as f:
        f.write(result)
    if entry.read_bytes()!=raw:
        raise ValueError("app.py changed. Review the backup.")
    temp.replace(entry)
    print("Installed in Paper Classification. Backup:",backup)


def test():
    examples=[]
    for i in range(90):
        a,b,c=[("physics.optics","physics.optics, quant-ph","laser photon optics"),
               ("cs.LG","cs.LG, cs.AI","neural network training"),
               ("cs.RO","cs.RO","robot navigation control")][i%3]
        examples.append(dict(paper_id=str(i),title=c,abstract=f"Study {i} of {c}",primary_category=a,categories=b))
    examples[0]["categories"]+=", physics.atom-ph"
    df=prepare(pd.DataFrame(examples))
    bundle,rows=fit(df,"test")
    out={x[0] for x in predict(bundle,"laser","photon optics")}
    if not {"physics.optics","quant-ph"}<=out or "physics.atom-ph" in bundle["codes"]:
        raise AssertionError("Label learning or minimum support failed")
    if len(rows)+bundle["metrics"]["train_papers"]!=90:
        raise AssertionError("Split mismatch")
    if labels("cs.LG","['cs.LG', 'physics.optics']")!=["cs.LG","physics.optics"]:
        raise AssertionError("Category parsing failed")
    print("PASS: synthetic multi-label training, rare-label handling, held-out split and category parsing.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    for flag in ("audit","train","test","install"):
        mode.add_argument("--"+flag,action="store_true")
    parser.add_argument("--minimum",type=int,default=10)
    args=parser.parse_args()
    try:
        if args.train:
            train(args.minimum)
        elif args.audit:
            audit(load()[0])
        else:
            test()
            if args.install:
                install()
    except (ValueError,OSError) as exc:
        sys.exit(str(exc))
