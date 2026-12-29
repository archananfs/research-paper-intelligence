"""Milestone 20.5. Run python -m src.classification.model_management --install once."""
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
import uuid

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
from sklearn.multiclass import OneVsRestClassifier
from threadpoolctl import threadpool_limits

from src.classification import multilabel as ml
from src.shared import domains

HOME = ml.ROOT / "reports" / "model_management"
PAGES = ["Training dashboard", "Model comparison", "Training history", "Active model"]


def train_models(papers, digest, progress):
    progress(3, "Training Linear SVM")

    base, rows = ml.fit(papers, digest, minimum=10)
    codes = base['codes']
    holdout = [r['paper_id'] for r in rows]
    train = papers[~papers.paper_id.isin(holdout)].reset_index(drop=True)
    test = papers.set_index('paper_id').loc[holdout].reset_index()
    groups = train.body.str.casefold()
    assert set(groups).isdisjoint(test.body.str.casefold())

    lr = OneVsRestClassifier(LogisticRegression(class_weight='balanced', max_iter=1500, random_state=42))
    progress(12, 'Training logistic regression')
    lr.fit(base['vector'].transform(train.text), np.array([[int(k in t) for k in codes] for t in train.tags]))
    models = {'SVM': base['model'], 'LR': lr}
    def binary(frame):
        return np.array([[int(code in tags) for code in codes] for tags in frame.tags])

    def margins(model, matrix):
        values = np.asarray(model.decision_function(matrix), dtype=float)
        values[matrix.getnnz(axis=1) == 0] = -np.inf
        return values

    y = binary(train)
    scores_by_model = {name: np.full(y.shape, np.nan) for name in models}
    stable = np.ones(len(codes), dtype=bool)
    fold_ids = np.zeros(len(train), dtype=int)
    for fold, (a, b) in enumerate(GroupKFold(3).split(train, groups=groups), 1):
        assert set(groups.iloc[a]).isdisjoint(groups.iloc[b])
        fold_ids[b] = fold
        vector = clone(base['vector'])
        x = vector.fit_transform(train.text.iloc[a])
        valid = vector.transform(train.text.iloc[b])
        # A constant training label cannot produce a useful margin for this fold.
        for j in range(len(codes)):
            if np.unique(y[a,j]).size < 2:
                stable[j] = False
                for scores in scores_by_model.values():
                    scores[b,j] = -np.inf
                continue
            for name, estimator in models.items():
                fitted = clone(estimator.estimator).fit(x, y[a,j])
                scores_by_model[name][b,j] = margins(fitted, valid)
        progress(20+fold*18, f'Validation fold {fold} of 3 complete')
    assert all(not np.isnan(v).any() for v in scores_by_model.values()) and (fold_ids > 0).all()
    plans, thresholds = {}, {}
    for name, oof in scores_by_model.items():
        grid = sorted(range(-10,11), key=abs)
        cutoffs = np.zeros(len(codes))
        records = []
        for j, code in enumerate(codes):
            n = int(y[:,j].sum())
            scores = {g/20: f1_score(y[:,j], oof[:,j] > g/20, zero_division=0) for g in grid}
            best = max(scores, key=scores.get)
            if not stable[j] or min(n, len(y)-n) < 20:
                reason = 'Limited support'
            elif scores[best] - scores[0] < 0.01:
                reason = 'Keep default'
            else:
                cutoffs[j] = best
                reason = 'Adjusted'
            records.append([code, n, cutoffs[j], reason, scores[0] if stable[j] else np.nan,
                            scores[cutoffs[j]] if stable[j] else np.nan])
        plan = pd.DataFrame(records, columns=['Code','Train positives','Cutoff','Decision','Validation default','Validation chosen']).set_index('Code')
        plans[name] = plan
        thresholds[name] = cutoffs
    gold = binary(test)
    matrix = base['vector'].transform(test.text)
    summary, policies = {}, {}
    detail = pd.DataFrame({'Test positives':gold.sum(axis=0)}, index=codes)
    for name, estimator in models.items():
        raw = margins(estimator, matrix)
        detail[name+' cutoff'] = thresholds[name]
        for policy, cutoff in [('default',0), ('tuned',thresholds[name])]:
            key = name+' '+policy
            pred = raw > cutoff
            policies[key] = pred
            p,r,f,s = precision_recall_fscore_support(gold,pred,zero_division=0)
            detail[key+' precision'], detail[key+' recall'], detail[key+' F1'] = p,r,f
            summary[key] = [f1_score(gold,pred,average='micro',zero_division=0), f.mean(),
                            (gold == pred).all(axis=1).mean(), int((pred.sum(axis=1)==0).sum())]
    comparison = pd.DataFrame(summary,index=['Micro F1','Macro F1','Exact match','No prediction']).T
    assert np.isclose(comparison.loc['SVM default','Micro F1'],base['metrics']['micro_f1'])

    progress(85, "Checking saved predictions")
    run = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    with tempfile.TemporaryDirectory(dir=HOME) as tmp:
        folder = Path(tmp) / run
        folder.mkdir()
        bundle = dict(models=models, vector=base['vector'], codes=codes, thresholds=thresholds)
        file = folder / "models.pkl"
        joblib.dump(bundle, file, compress=3)
        check = joblib.load(file)
        for key, expected in policies.items():
            got = decisions(check, key, check['vector'].transform(test.text))[0]
            if not np.array_equal(expected, got):
                raise ValueError("Saved predictions failed verification.")
        comparison.to_csv(folder/"comparison.csv")
        detail.to_csv(folder/"labels.csv")
        pd.concat(plans).to_csv(folder/"validation.csv")
        pd.DataFrame({"paper_id": train.paper_id, "fold": fold_ids}).to_csv(folder/"folds.csv",index=False)
        audit = test[["paper_id"]].copy()
        for key, preds in {"Evaluated": gold, **policies}.items():
            audit[key] = [", ".join(np.array(codes)[row.astype(bool)]) for row in preds]
        audit.to_csv(folder/"predictions.csv",index=False)
        info = dict(run=run, sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                    metrics=base["metrics"], variants=list(policies))
        (folder/"info.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
        if ml.load()[1] != digest:
            raise RuntimeError("The collection changed. Retry after importing finishes.")
        folder.rename(HOME/run)
    return run


def decisions(bundle, key, matrix):
    name, mode = key.split()
    raw = bundle["models"][name].decision_function(matrix)
    cut = bundle["thresholds"][name] if mode == "tuned" else np.zeros(len(bundle["codes"]))
    return (raw > cut) & (matrix.getnnz(axis=1)[:,None] > 0), raw, cut


def train(progress):
    HOME.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect(HOME/"training.sqlite3",timeout=1)) as db:
        db.execute("BEGIN IMMEDIATE")
        with threadpool_limits(limits=1):
            return train_models(*ml.load(), progress)


def info(run):
    if not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[a-f0-9]{6}",run):
        raise ValueError("Invalid run ID.")
    return json.loads((HOME/run/"info.json").read_text(encoding="utf-8"))


def load(selection):
    import io
    run, key = selection
    record = info(run)
    meta = record["metrics"]
    if key not in record["variants"] or meta["normalizer"] != ml.sci.VERSION or meta["sklearn"] != sklearn.__version__:
        raise ValueError("Model version mismatch. Train again in this environment.")
    data = (HOME/run/"models.pkl").read_bytes()
    if hashlib.sha256(data).hexdigest() != record["sha256"]:
        raise ValueError("Saved model failed its integrity check.")
    return joblib.load(io.BytesIO(data))


def history():
    if not (HOME/"registry.sqlite3").exists():
        return []
    with closing(sqlite3.connect(HOME/"registry.sqlite3")) as db:
        return db.execute("SELECT stamp, run, variant FROM switches ORDER BY rowid DESC").fetchall()


def active():
    records = history()
    return records[0][1:] if records else ("","")


def switch(selection, expected, restore=False):
    if selection[0]:
        bundle = load(selection)
        decisions(bundle,selection[1],bundle["vector"].transform(["optical waveguides"]))
        if not restore and info(selection[0])["metrics"]["catalog_sha256"] != ml.load()[1]:
            raise ValueError("Catalog changed since this run. Train on the current catalog before activation.")
    elif not ml.MODEL.exists():
        raise ValueError("Original multi-label model is unavailable.")
    with closing(sqlite3.connect(HOME/"registry.sqlite3")) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS switches(stamp TEXT, run TEXT, variant TEXT)")
        current = db.execute("SELECT run,variant FROM switches ORDER BY rowid DESC LIMIT 1").fetchone()
        if (current or ("","")) != expected:
            raise RuntimeError("Another session changed the active model. Refresh the page.")
        db.execute("INSERT INTO switches VALUES(?,?,?)",(datetime.now(timezone.utc).isoformat(),*selection))


def label(selection):
    return " · ".join(selection) if selection[0] else "Original multi-label SVM"


def classify(st):
    try:
        selected = active()
        if not selected[0]:
            return ml.render(st)
        st.title("Scientific paper classification")
        st.caption(label(selected))
        with st.form("managed_classification"):
            title = st.text_input("Paper title",max_chars=1000)
            abstract = st.text_area("Abstract",height=220,max_chars=30000)
            if not st.form_submit_button("Predict categories",type="primary"):
                return
        if not abstract.strip():
            st.warning("Enter an abstract.")
            return
        bundle = load(selected)
        text = ml.sci.normalize(title)+". "+ml.sci.normalize(abstract)
        pred, raw, cuts = decisions(bundle,selected[1],bundle["vector"].transform([text]))
        rows = [{"Category":code,"Field":ml.NAMES.get(code,code),"Margin":raw[0,i],"Cutoff":cuts[i]}
                for i,code in enumerate(bundle["codes"]) if pred[0,i]]
        if rows:
            st.dataframe(pd.DataFrame(rows).sort_values("Margin",ascending=False).round(4),hide_index=True)
            st.caption("A margin above its cutoff selects the category. Margins are not probabilities.")
        else:
            st.info("No category crossed its cutoff.")
        rules = domains.registry()
        text = domains.norm(title)+"\n"+domains.norm(abstract)
        tags = [domains.path_label(rules,k) for k,v in rules.items() if v.terms and not v.both
                and domains.hit(domains.compile_rules({k:domains.Rule(v.name,terms=v.terms)},k),"","",text,False)]
        st.subheader("Keyword matches")
        st.text(" · ".join(tags) or "No configured phrase matched.")
    except Exception as exc:
        st.error(f"Classification unavailable. Check Active model for rollback. {exc}")


def render(st, page):
    try:
        panel(st,page)
    except Exception as exc:
        st.error(f"Model management could not complete this action. {exc}")


def panel(st,page):
    st.title(page)
    current = active()
    st.caption("Multiple categories  /  "+label(current))
    runs = sorted([p.parent.name for p in HOME.glob("*/info.json")], reverse=True)
    if page == PAGES[0]:
        papers,digest = ml.load()
        a,b,c = st.columns(3)
        a.metric("Papers",f"{len(papers):,}")
        b.metric("Multi-label",f"{sum(len(t)>1 for t in papers.tags):,}")
        c.metric("Primary categories",papers.primary_category.nunique())
        st.bar_chart(papers.primary_category.value_counts().rename("Papers"))
        st.subheader("Train and tune both classifiers")
        st.write("Linear SVM and logistic regression use the same test split. Three validation folds choose per-category cutoffs on training papers.")
        st.caption("Stay on this page until training finishes. Activation is a separate action.")
        if st.button("Start training",type="primary"):
            bar = st.progress(0)
            run = train(lambda n,msg:bar.progress(n,text=msg))
            bar.progress(100,text="Verified both models")
            st.success(f"Saved {run}. Open Model comparison to review all four variants.")
        return
    if page == PAGES[3]:
        switches = history()
        if current[0]:
            previous = switches[1][1:] if len(switches)>1 else ("","")
            if st.button("Roll back to "+label(previous)):
                switch(previous,current,True)
                st.rerun()
            if previous[0] and st.button("Restore original multi-label SVM"):
                switch(("",""),current,True)
                st.rerun()
        if switches:
            st.dataframe(pd.DataFrame(switches,columns=["Changed UTC","Run","Variant"]),hide_index=True)
        if current[0]:
            meta = info(current[0])["metrics"]
            if meta["catalog_sha256"] != ml.load()[1]:
                st.warning("The active model was trained on an earlier catalog.")
            st.json(meta)
        elif not ml.MODEL.exists():
            st.warning("No original multi-label model found. Train and activate a variant.")
        return
    if not runs:
        st.info("Use Training dashboard to create the first managed run.")
        return
    if page == PAGES[2]:
        rows = []
        for run in runs:
            meta = info(run)["metrics"]
            rows.append({"Run UTC":run,"Train":meta["train_papers"],"Test":meta["test_papers"],
                         "Labels":meta["eligible_labels"],"Catalog":meta["catalog_sha256"][:12],
                         "Active":current[1] if current[0]==run else ""})
        st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
        st.caption("Compare scores within the same catalog and test split. Notebook experiments are separate.")
        return
    run = st.selectbox("Training run · UTC",runs)
    folder = HOME/run
    stats = pd.read_csv(folder/"comparison.csv",index_col=0)
    detail = pd.read_csv(folder/"labels.csv",index_col=0)
    st.caption("LR = logistic regression. No prediction counts papers with no selected label.")
    st.dataframe(stats.round(4),use_container_width=True)
    st.bar_chart(stats[["Micro F1","Macro F1","Exact match"]],stack=False)
    st.subheader("Category performance")
    if st.checkbox("Only physics categories"):
        detail = detail[detail.index.isin(domains.LABELS)]
    st.dataframe(detail.round(4),use_container_width=True)
    st.caption("Check test positives before interpreting F1. Labels with no test positives cannot establish recall.")
    for filename in ["comparison.csv","labels.csv","validation.csv","predictions.csv"]:
        st.download_button("Download "+filename,(folder/filename).read_bytes(),run+"_"+filename)
    key = st.selectbox("Variant to use in Paper Classification",list(stats.index))
    st.caption("This changes Multiple categories for all users. Primary category stays unchanged.")
    if st.button("Activate "+key,type="primary",disabled=current==(run,key)):
        switch((run,key),current)
        st.rerun()


def install():
    import ast
    path = ml.ROOT/"app/app.py"
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig")
    if "model_management.classify(st)" in text:
        print("Already installed.")
        return
    nodes = list(ast.walk(ast.parse(text)))
    groups = [n for n in nodes if isinstance(n,ast.Assign) and any(getattr(t,"id","")=="GROUPS" for t in n.targets)]
    nav = [n for n in nodes if isinstance(n,ast.Assign) and ast.unparse(n)=="page = navigation()"]
    if len(groups)!=1 or len(nav)!=1 or text.count("multilabel.render(st)")!=1:
        raise ValueError("Expected the grouped sidebar and Milestone 20 classification view. app.py unchanged.")
    edits = [(groups[0], 'from src.classification import model_management\nGROUPS["Model management"] = list(zip(model_management.PAGES, ["model_training","bar_chart","history","check_circle"]))'),
             (nav[0], 'if page in model_management.PAGES:\n    model_management.render(st, page)\n    return')]
    lines = text.splitlines(keepends=True)
    for node,block in sorted(edits,key=lambda pair:pair[0].end_lineno,reverse=True):
        lines.insert(node.end_lineno, "".join(" "*node.col_offset+line+"\n" for line in block.splitlines()))
    changed = "".join(lines).replace("multilabel.render(st)","model_management.classify(st)")
    compile(changed,str(path),"exec")
    with path.with_suffix(".before205.bak").open("xb") as backup:
        backup.write(raw)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp)/"app.py"
        staged.write_bytes(changed.encode("utf-8"))
        if path.read_bytes()!=raw:
            raise RuntimeError("app.py changed. Review the backup.")
        staged.replace(path)
    print("Installed model management. Backup saved as app/app.before205.bak")


if __name__=="__main__":
    if sys.argv[1:] == ["--install"]:
        install()
    else:
        print(__doc__)
