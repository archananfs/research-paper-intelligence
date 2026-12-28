"""Scientific notation preview and reproducible export. Install in src/shared/."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
VERSION = "1.0"
GREEK = dict(zip("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega".split(),
                 "αβγδεζηθικλμνξοπρστυφχψω"))
GREEK.update({k.capitalize():v.upper() for k,v in list(GREEK.items())})
GREEK.update(times="×",pm="±",leq="≤",geq="≥",approx="≈",cdot="·",infty="∞",hbar="ℏ")
UNIT = ("nm|μm|µm|um|mm|cm|pm|fm|km|m|fs|ps|ns|μs|µs|us|ms|s|"
        "GHz|THz|MHz|kHz|mHz|Hz|meV|keV|MeV|GeV|eV|mW|MW|kW|GW|TW|W|"
        "nJ|pJ|μJ|µJ|uJ|mJ|J|mK|μK|µK|K|mV|kV|V|nmol|dBm|dB|mA|μA|µA|A|°C")
SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻","0123456789+-")
SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉","0123456789")
INLINE = re.compile(r"\$([^$\n]{1,200})\$")
ATOM = re.compile(r"(?:[a-zA-Zα-ωΑ-Ωℏ]+(?:[_^][+-]?\d+)?|[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?(?:\^[+-]?\d+)?)")


def normalize(value):
    """Conservative search copy. Never use as a replacement for source quotations."""
    s=unicodedata.normalize("NFC",str(value or "")).replace("−","-").replace("µ","μ")
    s=re.sub(r"\\([A-Za-z]+)",lambda m:GREEK.get(m[1],m[0]),s)
    s=re.sub(r"\\(?:mathrm|text|textrm|operatorname)\{("+UNIT+r")\}", r"\1",s)
    s=re.sub(r"\\(?:[,;: ]|quad\b|qquad\b)"," ",s)
    s=re.sub(r"([_^])\{([+-]?\d+)\}",r"\1\2",s)
    s=re.sub(r"[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+",lambda m:"^"+m[0].translate(SUP),s)
    s=re.sub(r"[₀₁₂₃₄₅₆₇₈₉]+",lambda m:"_"+m[0].translate(SUB),s)
    # Strip delimiters only around simple atoms, retaining complex expressions.
    s=INLINE.sub(lambda m:m[1] if ATOM.fullmatch(m[1]) else m[0],s)
    s=re.sub(r"(?<=\d)\s*μ\s+(?=[msKJA](?![A-Za-z]))"," μ",s)
    s=re.sub(r"(?<=\d)\s*("+UNIT+r")(?![A-Za-z])",r" \1",s)
    s=re.sub(r"(?<=\d) u([msJ])(?![A-Za-z])",r" μ\1",s)
    return " ".join(s.split())


def literal_match(text,query):
    # Case-sensitive by design: MHz/mHz and MW/mW have different meanings.
    q=normalize(query)
    if not q:
        return False
    start=r"(?<!\w)(?<!\d[.,])(?<![+^-])" if q[0].isdigit() else r"(?<!\w)"
    end=r"(?![\w^])(?![.,]\d)" if q[-1].isdigit() else r"(?!\w)"
    return bool(re.search(start+re.escape(q)+end,text))


def process(df):
    required={"paper_id","title","abstract"}
    if not required.issubset(df.columns):
        raise ValueError("Missing columns: "+", ".join(sorted(required-set(df.columns))))
    if df.empty or df["paper_id"].fillna("").astype(str).str.strip().eq("").any() or df["paper_id"].duplicated().any():
        raise ValueError("Expected a non-empty catalog with unique, non-empty paper IDs.")
    out=df.copy()
    for col in ["title","abstract"]:
        raw=df[col].fillna("").astype(str)
        out["normalized_"+col]=raw.map(normalize)
    out["scientific_text"]=out.normalized_title+"\n"+out.normalized_abstract
    out["changed"]=(out.normalized_title!=df.title.fillna(""))|(out.normalized_abstract!=df.abstract.fillna(""))
    return out


def load():
    from src.shared.catalog import get_paper_metadata
    import pandas as pd
    import io
    path=Path(get_paper_metadata())
    data=path.read_bytes()
    frame=pd.read_csv(io.BytesIO(data),dtype=str,keep_default_na=False)
    return path,hashlib.sha256(data).hexdigest(),process(frame)


def export(path,digest,frame,folder=None):
    folder=Path(folder) if folder else ROOT/"data/processed/scientific"
    folder.mkdir(parents=True,exist_ok=True)
    target=folder/f"papers-v{VERSION}-{digest[:16]}.jsonl"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError("Catalog changed during preview. Reload before exporting.")
    with tempfile.NamedTemporaryFile(dir=folder,delete=False,suffix=".tmp") as f:
        temp=Path(f.name)
    try:
        frame.to_json(temp,orient="records",lines=True,force_ascii=False)
        with temp.open(encoding="utf-8") as file:
            ids=[json.loads(line)["paper_id"] for line in file]
        if ids!=frame.paper_id.tolist():
            raise ValueError("Paper IDs changed during export.")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return target


def render(st):
    st.subheader("Scientific text")
    st.caption("Inspect a separate search copy. The original paper, classifier and live search indexes stay unchanged.")
    example=st.text_input("Try scientific notation",value=r"Laser at $\lambda$ = 1550nm with 100fs pulses and 10⁻³ mW",key="sci_demo")
    st.code(normalize(example),language=None)
    try:
        path,digest,frame=load()
    except (OSError,ValueError) as exc:
        st.error(str(exc))
        return
    a,b,c=st.columns(3)
    a.metric("Papers",f"{len(frame):,}")
    b.metric("Text changed",f"{int(frame.changed.sum()):,}")
    c.metric("Unchanged",f"{int((~frame.changed).sum()):,}")
    st.caption(f"Collection · {path.parent.parent.name} · Snapshot {digest[:10]}")
    query=st.text_input("Find notation in titles and abstracts",placeholder="1550 nm, 100 fs or λ",key="sci_lookup")
    changed=st.checkbox("Only show changed papers",key="sci_changed")
    view=frame[frame.changed] if changed else frame
    if query.strip():
        view=view[view.scientific_text.map(lambda text:literal_match(text,query)).astype(bool)]
        st.caption("Exact, case-sensitive phrase matching after normalization. No unit conversions.")
    if view.empty:
        st.info("No matches. Clear the query or turn off the changed-papers filter.")
    else:
        st.caption(f"{len(view):,} matching papers")
        pick=st.selectbox("Paper",view.index.tolist(),
             format_func=lambda i:f"{view.at[i,'paper_id']} · {view.at[i,'title'][:95]}",key="sci_paper")
        row=view.loc[pick]
        left,right=st.columns(2)
        left.markdown("**Original**")
        left.text(row.title+"\n\n"+row.abstract)
        right.markdown("**Normalized search copy**")
        right.text(row.normalized_title+"\n\n"+row.normalized_abstract)
    st.divider()
    st.caption("Export includes every paper in the active catalog, regardless of the preview filters.")
    if st.button("Export full scientific dataset",type="primary",key="sci_export"):
        try:
            from src.shared.catalog import get_paper_metadata
            if Path(get_paper_metadata())!=path:
                raise ValueError("A new catalog is active. Reload this page.")
            output=export(path,digest,frame)
            st.success(f"Saved {len(frame):,} papers to {output.relative_to(ROOT)}")
        except (ValueError,OSError) as exc:
            st.error(str(exc))


def integrate(source):
    tree=ast.parse(source)
    if "scientific_text.render(st)" in source:
        return source
    nodes=list(ast.walk(tree))
    radios=[n for n in nodes if isinstance(n,ast.Call) and getattr(n.func,"attr","")=="radio"
            and any(k.arg=="key" and getattr(k.value,"value",None)=="rpi_update_section" for k in n.keywords)]
    branches=[n for n in nodes if isinstance(n,ast.If) and isinstance(n.test,ast.Compare)
              and getattr(n.test.left,"id","")=="section" and
              getattr(n.test.comparators[0],"value",None)=="Domain collection"]
    if len(radios)!=1 or len(branches)!=1 or len(radios[0].args)<2:
        raise ValueError("Milestone 17 menu not recognized. No files changed.")
    opts=radios[0].args[1]
    if ast.literal_eval(opts)!=["Recent papers","Domain collection"]:
        raise ValueError("Custom update menu detected. No files changed.")
    lines=source.splitlines(keepends=True)
    raw=lines[opts.end_lineno-1].encode()
    pos=opts.end_col_offset-1
    lines[opts.end_lineno-1]=(raw[:pos]+b', "Scientific text"'+raw[pos:]).decode()
    node=branches[0]
    pad=" "*node.col_offset
    if not lines[node.lineno-1].startswith(pad+"if "):
        raise ValueError("Unexpected branch layout.")
    lines[node.lineno-1]=pad+'if section == "Scientific text":\n'+pad+'    from src.shared import scientific_text\n'+pad+'    scientific_text.render(st)\n'+pad+'el'+lines[node.lineno-1].lstrip()
    result="".join(lines)
    compile(result,"app/app.py","exec")
    return result


def install():
    entry=ROOT/"app/app.py"
    raw=entry.read_bytes()
    text=raw.decode("utf-8-sig")
    result=integrate(text)
    if result==text:
        print("Scientific text already installed.")
        return
    backup=entry.with_suffix(".before18.bak")
    with backup.open("xb") as f:
        f.write(raw)
    temp=entry.with_suffix(".before18.tmp")
    with temp.open("x",encoding="utf-8",newline="\n") as f:
        f.write(result)
    if entry.read_bytes()!=raw:
        raise ValueError("app.py changed. Review the backup.")
    temp.replace(entry)
    print("Installed under Live Research Updates. Backup:",backup)


def test():
    import pandas as pd
    examples=[
        (r"$\lambda$ = 1550\,\mathrm{nm}", "λ = 1550 nm"),
        ("10⁻³mW", "10^-3 mW"),("1.55µm", "1.55 μm"),("100fs", "100 fs"),
        ("SiO₂", "SiO_2"),("5MW and 5mW","5 MW and 5 mW"),
        (r"10^{-3} W", "10^-3 W"),(r"\alpha + \beta","α + β"),
        (r"\frac{a}{b}",r"\frac{a}{b}"),("1.2e-6m","1.2e-6 m"),
        ("671nm", "671 nm"), ("2 μm","2 μm"), ("3um","3 μm"),
        ("wavelength 1550nmol","wavelength 1550 nmol"),("p53mutation","p53mutation"),
        (r"1.55\,\mu\mathrm{m}","1.55 μm"),(r"1.55\mu m","1.55 μm"),
        ("10MHz and 10mHz","10 MHz and 10 mHz"), ("50 μs","50 μs")]
    for raw,expected in examples:
        result=normalize(raw)
        if result!=expected or normalize(result)!=result:
            raise AssertionError((raw,result,expected))
    if literal_match("1.55 μm","55 μm") or literal_match("10 MW","10 mW") or not literal_match("1550 nm","1550nm"):
        raise AssertionError("Incorrect literal search")
    sample=pd.DataFrame(dict(paper_id=["001.010","001.011"],title=["Laser","SiO₂"],abstract=["671nm","α"]))
    original=sample.copy()
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/"input.csv"
        sample.to_csv(path,index=False)
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        rows=process(sample)
        target=export(path,digest,rows,d)
        if json.loads(target.read_text(encoding="utf-8").splitlines()[0])["abstract"]!="671nm":
            raise AssertionError("Original text missing")
        pd.testing.assert_frame_equal(sample,original)
    print(f"PASS: {len(examples)} notation cases, literal search, source preservation and JSONL export.")


if __name__=="__main__":
    sys.path.insert(0,str(ROOT))
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    for flag in ("install","test","export"):
        mode.add_argument("--"+flag,action="store_true")
    args=parser.parse_args()
    try:
        if args.export:
            print(export(*load()))
        else:
            test()
            if args.install:
                install()
    except (ValueError,OSError,SyntaxError) as exc:
        sys.exit(str(exc))
