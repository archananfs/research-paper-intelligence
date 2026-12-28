"""Research catalog hierarchy and Streamlit editor. No network access or model changes."""
import ast
from contextlib import closing
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import uuid

DB = Path(__file__).resolve().parents[2] / "data/personal/domains.sqlite3"
LABELS = {
    "physics.optics": "Optics", "physics.atom-ph": "Atomic Physics",
    "quant-ph": "Quantum Physics", "physics.app-ph": "Applied Physics",
    "physics.comp-ph": "Computational Physics", "physics.ins-det": "Instrumentation and Detectors",
    "cond-mat.mtrl-sci": "Materials Science", "cond-mat.quant-gas": "Quantum Gases",
    "cond-mat.mes-hall": "Mesoscale and Nanoscale Physics"
}


@dataclass(frozen=True)
class Rule:
    name: str
    parent: str = ""
    codes: tuple = ()
    terms: tuple = ()
    both: bool = False


def rule(name, parent="", codes="", terms=""):
    return Rule(name, parent, tuple(codes.split()), tuple(t.strip() for t in terms.split(",") if t.strip()))


# Built-in rules are available without a database. Empty groups match their descendants.
BUILTINS = {
    "ai":rule("AI & machine learning",codes="cs.AI cs.LG cs.CV cs.CL cs.RO"),
    "physics":rule("Physics",codes="physics.optics physics.atom-ph physics.app-ph quant-ph physics.comp-ph physics.ins-det cond-mat.mtrl-sci cond-mat.mes-hall cond-mat.quant-gas"),
    "interdisciplinary":rule("Interdisciplinary science"),
    "optics":rule("Optics and Photonics","physics","physics.optics",
                  "photonics, photonic, optical waveguide, optical waveguides, integrated optics"),
    "laser":rule("Laser Physics","physics",terms="laser, lasers, lasing, laser-induced, femtosecond pulses, mode locking"),
    "nano":rule("Nanophotonics","physics",terms="nanophotonics, nanophotonic, nano optics, plasmonic nanoantenna, optical metasurface, optical metasurfaces"),
    "plasmonics":rule("Surface Plasmonics","physics",terms="surface plasmon, surface plasmons, surface plasmonics, plasmonic, plasmonics"),
    "quantum_optics":rule("Quantum Optics","physics",terms="quantum optics, quantum optical, single photon, entangled photons, squeezed light, cavity qed"),
    "cold":rule("Cold Atom Physics","physics",terms="cold atom, cold atoms, ultracold atom, ultracold atoms, laser cooling, magneto optical trap, bose einstein condensate, bose einstein condensates"),
    "materials":rule("Materials Science","physics","cond-mat.mtrl-sci","materials science, materials discovery, material characterization"),
    "microscopy":rule("Electron Microscopy","physics",terms="electron microscopy, electron microscope, electron microscopes, cryo em, electron micrographs"),
    "computational":rule("Computational Physics","physics","physics.comp-ph","computational physics, computational electrodynamics, finite difference time domain"),
    "sciml":rule("Scientific Machine Learning","interdisciplinary",terms="scientific machine learning, sciml, physics informed neural network, physics informed neural networks, physics informed machine learning, neural operator, neural operators"),
    "instruments":rule("Instrumentation and Detectors","physics","physics.ins-det","scientific instrumentation, photon detector, photon detectors, photodetector, photodetectors"),
    "semiconductors":rule("Semiconductor Physics","physics",terms="semiconductor, semiconductors, quantum well, quantum wells, exciton, excitons"),
    "atomic":rule("Atomic Physics","physics","physics.atom-ph"),
    "quantum":rule("Quantum Physics","physics","quant-ph"),
    "applied":rule("Applied Physics","physics","physics.app-ph"),
    "nonlinear":rule("Nonlinear optics","optics",terms="nonlinear optics, nonlinear optical, second harmonic generation, four wave mixing"),
    "femto":rule("Femtosecond lasers","laser",terms="femtosecond laser, femtosecond lasers, femtosecond pulses"),
    "spr":rule("Surface plasmon resonance","plasmonics",terms="surface plasmon resonance"),
    "tem":rule("Transmission electron microscopy","microscopy",terms="transmission electron microscopy, transmission electron microscope"),
    "pinn":rule("Physics-informed neural networks","sciml",terms="physics informed neural network, physics informed neural networks"),
}
# Compatibility for callers reading the previous category-only mapping.
DOMAINS = {key:(r.name,r.codes) for key,r in BUILTINS.items()}
ALL = "all"


def connect(path):
    path.parent.mkdir(exist_ok=True,parents=True)
    db=sqlite3.connect(path,timeout=5)
    db.execute("""CREATE TABLE IF NOT EXISTS domain_rules (
        id TEXT PRIMARY KEY, parent TEXT NOT NULL, name TEXT NOT NULL,
        folded TEXT NOT NULL, codes TEXT NOT NULL, terms TEXT NOT NULL,
        both INTEGER NOT NULL, UNIQUE(parent,folded))""")
    return db


def registry(path=None):
    path=DB if path is None else Path(path)
    rules=dict(BUILTINS)
    if path.exists():
        with closing(connect(path)) as db:
            for uid,parent,name,codes,terms,both in db.execute(
                    "SELECT id,parent,name,codes,terms,both FROM domain_rules ORDER BY rowid"):
                rules[uid]=Rule(name,parent,tuple(json.loads(codes)),tuple(json.loads(terms)),bool(both))
    return rules


def chain(rules, key):
    ids=[]
    while key:
        if key in ids or key not in rules or len(ids)>=3:
            raise ValueError("Invalid domain hierarchy.")
        ids.insert(0,key)
        key=rules[key].parent
    return ids


def path_label(rules,key):
    return " / ".join(rules[k].name for k in chain(rules,key))


def norm(value):
    return " ".join(re.sub(r"[-‐‑–—_/]+"," ",str(value).casefold()).split())


def make_rule(rules,parent,name,codes,terms,both=False,editing=None):
    if len(chain(rules,parent))>=3:
        raise ValueError("A specialization cannot contain another level.")
    name=" ".join(name.split())
    if not 2<=len(name)<=75 or name.casefold() in ("all","all domains","all fields","all specializations"):
        raise ValueError("Enter a distinct name of 2 to 75 characters.")
    if any(k!=editing and r.parent==parent and r.name.casefold()==name.casefold() for k,r in rules.items()):
        raise ValueError("This name already exists under the selected parent.")
    codes=tuple(dict.fromkeys(re.split(r"[,;\s]+",codes.strip()))) if codes.strip() else ()
    if len(codes)>30 or any(not re.fullmatch(r"[a-z][a-z0-9-]*(?:\.[a-zA-Z0-9-]+)?",c) or len(c)>60 for c in codes):
        raise ValueError("Use exact arXiv codes separated by commas, such as physics.optics, quant-ph.")
    terms=tuple(dict.fromkeys(norm(t) for t in re.split(r"[,;\n]+",terms) if norm(t)))
    if len(terms)>40 or any(len(t)>100 or not any(c.isalnum() for c in t) for t in terms):
        raise ValueError("Use up to 40 phrases, each containing letters or numbers and at most 100 characters.")
    if not codes and not terms:
        raise ValueError("Supply at least one category or keyword phrase.")
    if both and not (codes and terms):
        raise ValueError("To require both, supply categories and phrases.")
    return Rule(name,parent,codes,terms,both)


def save(parent,name,codes,terms,both=False,editing=None,path=None):
    path=DB if path is None else Path(path)
    with closing(connect(path)) as db,db:
        db.execute("BEGIN IMMEDIATE")
        rules=registry(path)
        if editing and (editing in BUILTINS or editing not in rules or rules[editing].parent!=parent):
            raise ValueError("Only custom rules can be edited. Reload and retry.")
        r=make_rule(rules,parent,name,codes,terms,both,editing)
        key=editing or uuid.uuid4().hex
        db.execute("""INSERT INTO domain_rules VALUES(?,?,?,?,?,?,?)
            ON CONFLICT(id) DO UPDATE SET name=excluded.name, folded=excluded.folded,
            codes=excluded.codes,terms=excluded.terms,both=excluded.both""",
            (key,parent,r.name,r.name.casefold(),json.dumps(r.codes),json.dumps(r.terms),int(r.both)))
        return key


def remove(key,path=None):
    path=DB if path is None else Path(path)
    with closing(connect(path)) as db,db:
        db.execute("BEGIN IMMEDIATE")
        if key in BUILTINS or db.execute("SELECT 1 FROM domain_rules WHERE parent=?",(key,)).fetchone():
            raise ValueError("Built-ins and rules with children cannot be removed.")
        db.execute("DELETE FROM domain_rules WHERE id=?",(key,))


def descendants(rules,key):
    return [k for k in rules if key in chain(rules,k)]


def compile_rules(rules,key):
    if key not in rules:
        raise ValueError(f"Unknown domain {key}")
    output=[]
    for k in descendants(rules,key):
        r=rules[k]
        terms=[re.escape(norm(t)) for t in r.terms]
        pattern=re.compile(r"(?<!\w)(?:"+"|".join(terms)+r")(?!\w)") if terms else None
        output.append((set(r.codes),pattern,r.both))
    return output


def hit(compiled,primary,categories,text,crosslisted):
    codes={str(primary).strip()}
    if crosslisted:
        codes.update(re.findall(r"[A-Za-z0-9]+(?:[.-][A-Za-z0-9]+)*",str(categories)))
    for allowed,pattern,both in compiled:
        by_code=bool(codes & allowed)
        if by_code and not both:
            return True
        if pattern and (not both or by_code) and pattern.search(text):
            return True
    return False


def matches(primary,categories,domain,crosslisted=True,text="",rules=None):
    if domain==ALL:
        return True
    return hit(compile_rules(rules or registry(),domain),primary,categories,norm(text),crosslisted)


def select(frame,domain,crosslisted=True,rules=None):
    if domain==ALL:
        return frame
    compiled=compile_rules(rules or registry(),domain)
    def column(key):
        return frame[key].fillna("").astype(str) if key in frame else [""]*len(frame)
    rows=zip(frame["primary_category"],column("categories"),column("title"),column("abstract"))
    flags=[hit(compiled,p,c,norm(t)+"\n"+norm(a),crosslisted) for p,c,t,a in rows]
    return frame.loc[flags].copy().reset_index(drop=True)


def editor(st,rules,frame):
    custom=[k for k in rules if k not in BUILTINS]
    if st.session_state.pop("domain_editor_reset",False):
        st.session_state.pop("domain_edit_target",None)
        st.session_state.pop("domain_parent",None)
        st.session_state["domain_revision"]=st.session_state.get("domain_revision",0)+1
        st.success("Domain rules updated.")
    with st.expander("Manage domains",expanded=False):
        st.caption("Rules are shared by everyone using this installation. Changes affect browsing only.")
        target=st.selectbox("Action",[""]+custom,key="domain_edit_target",
            format_func=lambda k:"Add new" if not k else "Edit "+path_label(rules,k))
        old=rules[target] if target else Rule("")
        if target:
            parent=old.parent
            st.caption("Editing "+path_label(rules,target))
        else:
            parents=[""]+[k for k in rules if len(chain(rules,k))<3]
            parent=st.selectbox("Parent",parents,key="domain_parent",
                format_func=lambda k:path_label(rules,k) if k else "None · new top-level domain")
        kind=["domain","field","specialization"][len(chain(rules,parent))]
        with st.form("domain_form_"+target+"_"+parent+str(st.session_state.get("domain_revision",0))):
            name=st.text_input("Name",old.name,max_chars=75,placeholder="Example: Optical sensing")
            codes=st.text_input("arXiv categories (optional)",", ".join(old.codes),
                                placeholder="physics.optics, physics.ins-det")
            phrases=st.text_area("Title or abstract phrases (optional)",", ".join(old.terms),
                                 placeholder="optical sensor, optical sensors, fiber optic sensing")
            both=st.checkbox("Require both a category and a phrase",value=old.both)
            st.caption("Separate entries with commas. By default any code or phrase matches. Codes are case-sensitive and checked for format only.")
            preview=st.form_submit_button("Preview matches")
            submit=st.form_submit_button(("Update " if target else "Create ")+kind,type="primary")
        try:
            if preview:
                trial=dict(rules)
                trial[target or "trial"]=make_rule(rules,parent,name,codes,phrases,both,target)
                subset=select(frame,target or "trial",st.session_state.get("rpi_cross",True),trial)
                st.info(f"{len(subset):,} matching papers in the current catalog.")
                for title in subset.get("title",[])[:3]:
                    st.text(str(title))
            if submit:
                uid=save(parent,name,codes,phrases,both,target)
                st.session_state["domain_editor_reset"]=True
                st.session_state["domain_jump"]=uid
                st.rerun()
            if target:
                if any(r.parent==target for r in rules.values()):
                    st.caption("Remove child rules first to delete this entry.")
                else:
                    sure=st.checkbox("Remove this rule only. Keep all papers.",key="domain_confirm_"+target)
                    if st.button("Delete rule",disabled=not sure,key="domain_delete_"+target):
                        remove(target)
                        st.session_state["domain_editor_reset"]=True
                        st.session_state["domain_jump"]=parent
                        st.rerun()
        except (ValueError,OSError,sqlite3.Error) as exc:
            st.error(str(exc))


def browse(st,frame):
    try:
        rules=registry()
    except (OSError,sqlite3.Error,ValueError) as exc:
        st.error(f"Cannot open custom domains. Using built-ins. {exc}")
        rules=dict(BUILTINS)
    state=st.session_state
    jump=state.pop("domain_jump",None)
    current=state.get("rpi_domain",ALL) if jump is None else jump
    oldpath=chain(rules,current) if current in rules else []
    selected=""
    with st.sidebar:
        st.divider()
        for level,label in enumerate(["Domain","Field","Specialization"]):
            children=[k for k,r in rules.items() if r.parent==selected]
            if not children:
                break
            key="rpi_pick_"+str(level)+"_"+selected
            default=oldpath[level] if len(oldpath)>level and oldpath[level] in children else ALL
            if jump is not None or state.get(key) not in [ALL]+children:
                state[key]=default
            choice=st.selectbox(label,[ALL]+children,key=key,
                format_func=lambda k,title=label:"All "+title.lower()+"s" if k==ALL else rules[k].name)
            if choice==ALL:
                break
            selected=choice
        state.setdefault("rpi_show_cross",state.get("rpi_cross",True))
        include=st.checkbox("Include secondary arXiv categories",key="rpi_show_cross",
                            disabled="categories" not in frame)
        st.caption("Dashboard and Explore Papers only. Parents include all child matches.")
    choice=selected or ALL
    if state.get("rpi_domain")!=choice or state.get("rpi_cross")!=include or jump is not None:
        for field in ("ri_fields","ri_title","ri_page","ri_signature"):
            state.pop(field,None)
    state["rpi_domain"]=choice
    state["rpi_cross"]=include
    if os.getenv("RPI_DOMAIN_EDIT","1").lower() not in ("0","false","off"):
        editor(st,rules,frame)
    filtered=select(frame,choice,include,rules)
    if selected:
        st.caption(f"{path_label(rules,selected)} · {len(filtered):,} of {len(frame):,} papers")
        with st.expander("How papers match"):
            st.caption("Keyword matches use titles and abstracts even when secondary categories are off. Charts retain original primary categories.")
            for k in descendants(rules,selected):
                item=rules[k]
                st.text(item.name+" | "+(" AND " if item.both else " OR ").join(
                    s for s in (", ".join(item.codes),", ".join(item.terms)) if s))
        if filtered.empty:
            st.info("No matches in the current catalog. This filter does not download new papers.")
    return filtered

def integrate(source):
    if "domains.browse(" in source:
        raise ValueError("Domain selector already present.")
    tree=ast.parse(source)
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="main")
    route=next(n for n in main.body if isinstance(n,ast.If) and isinstance(n.test,ast.Compare)
               and isinstance(n.test.left,ast.Name) and n.test.left.id=="page"
               and getattr(n.test.comparators[0],"value",None) in ("Saved Papers","Dashboard"))
    call=next(n for n in ast.walk(main) if isinstance(n,ast.Call)
              and isinstance(n.func,ast.Attribute) and n.func.attr=="render"
              and isinstance(n.func.value,ast.Name) and n.func.value.id=="explore")
    if len(call.args)<3 or getattr(call.args[2],"id",None)!="load_dataset":
        raise ValueError("Unexpected Explore Papers arguments.")
    arg=call.args[2]
    lines=source.splitlines(keepends=True)
    raw=lines[arg.lineno-1].encode()
    lines[arg.lineno-1]=(raw[:arg.col_offset]+b"browse_dataset"+raw[arg.end_col_offset:]).decode()
    insert='''    from src.shared import domains
    CATEGORY_NAMES.update(domains.LABELS)
    if page in ("Dashboard", "Explore Papers"):
        df = domains.browse(st, df)
        if df.empty:
            return
        categories = sorted(df["primary_category"].dropna().unique())

    def browse_dataset():
        return df.copy()

    if hasattr(load_dataset, "clear"):
        browse_dataset.clear = load_dataset.clear

'''
    lines.insert(route.lineno-1,insert)
    result="".join(lines)
    compile(result,"app/app.py","exec")
    return result


def install():
    root=Path(__file__).resolve().parents[2]
    path=root/"app/app.py"
    if not path.is_file() or Path(__file__).resolve()!=root/"src/shared/domains.py":
        raise ValueError("Place domains.py in src/shared/ beside catalog.py.")
    original=path.read_bytes()
    if b"domains.browse(" in original:
        print("Existing selector detected. Restart the app to load the updated module.")
        return
    updated=integrate(original.decode("utf-8-sig"))
    backup=path.with_suffix(".before16.bak")
    if backup.exists():
        raise ValueError("Existing backup found. No changes made.")
    temp=path.with_suffix(".domain.tmp")
    with backup.open("xb") as f:
        f.write(original)
    with temp.open("x",encoding="utf-8",newline="\n") as f:
        f.write(updated)
    if path.read_bytes()!=original:
        raise ValueError("app.py changed while installing. Original kept.")
    temp.replace(path)
    print("Domain browsing installed. Backup:",backup)


def test():
    import tempfile
    import pandas as pd

    def check(value,message):
        if not value:
            raise AssertionError(message)

    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/"test.sqlite3"
        rules=registry(path)
        examples={"optics":"photonic circuits","laser":"laser cooling","nano":"nanophotonic antenna",
            "plasmonics":"surface plasmons","quantum_optics":"single-photon detector",
            "cold":"Ultracold atoms","materials":"materials discovery","microscopy":"electron microscopy",
            "computational":"computational physics","sciml":"physics-informed neural networks",
            "instruments":"photon detectors","semiconductors":"semiconductor device"}
        for k,text in examples.items():
            check(matches("cs.LG","",k,text=text,rules=rules),k)
        frame=pd.DataFrame({"primary_category":["cs.LG","physics.optics","quant-ph","cs.AI"],
            "categories":["cs.LG, physics.optics","physics.optics, quant-ph",None,"cs.AI, physics.opticsXYZ"],
            "title":["Fiber-optic sensing","Nonlinear optics","Light","Novelty"],
            "abstract":[None,"Frequency conversion","Cold atoms","Semiconductors"]})
        before=frame.copy()
        for key,cross,count in [("all",True,4),("ai",True,2),("quantum",True,2),
                 ("optics",True,2),("optics",False,1),("atomic",True,0),("applied",True,0),
                 ("physics",True,4),("nonlinear",True,1)]:
            check(len(select(frame,key,cross,rules))==count,key)
        root=save("","Engineering","eess.SY","",path=path)
        field=save(root,"Sensors","","sensor, sensors",path=path)
        spec=save(field,"Fibre sensing","physics.optics","fiber optic sensing",True,path=path)
        rules=registry(path)
        for key in (root,field,spec):
            check(len(select(frame,key,True,rules))==1,"hierarchical filtering")
        check(select(frame,spec,False,rules).empty,"AND rule")
        check(select(frame.drop(columns=["categories"]),spec,True,rules).empty,"no categories")
        for action in (lambda:save(root,"SENSORS","","term",path=path),
                       lambda:save(spec,"Fourth level","","term",path=path),
                       lambda:remove("optics",path),lambda:remove(field,path),
                       lambda:save("","Empty","","",path=path)):
            try:
                action()
            except ValueError:
                continue
            raise AssertionError("Invalid change accepted")
        save(field,"Test topic","","cold atoms",False,spec,path)
        check(registry(path)[spec].name=="Test topic","edit")
        for key in (spec,field,root):
            remove(key,path)
        check(registry(path)==BUILTINS,"delete")
        pd.testing.assert_frame_equal(before,frame)
    print("PASS: 12 fields, catalog filters, hierarchy, SQLite create/edit/delete and validation.")


if __name__=="__main__":
    try:
        if sys.argv[1:]==["--test"]:
            test()
        elif sys.argv[1:]==["--install"]:
            test()
            install()
        else:
            print("Use --install or --test.")
    except (ValueError, StopIteration, SyntaxError, OSError) as exc:
        sys.exit(f"Installation stopped. Check app/app.py and the module location. {exc}")
