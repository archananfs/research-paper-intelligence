"""Install light and dark Streamlit themes. Run from the project root using Python 3.11+."""
from pathlib import Path
import re
import sys
import tomllib
from importlib.metadata import version, PackageNotFoundError

ROOT = Path(__file__).resolve().parent
CONFIG = '''
# Research Paper Intelligence | appearance
[theme.light]
primaryColor = "#106C65"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F5F7"
textColor = "#172F3D"
linkColor = "#09655E"
borderColor = "#CEDBE1"
chartCategoricalColors = ["#11796F","#3765B0","#8951B3","#B65327","#AC436F"]

[theme.light.sidebar]
backgroundColor = "#F3F7F9"
secondaryBackgroundColor = "#E1ECEF"
textColor = "#193746"

[theme.dark]
primaryColor = "#148079"
backgroundColor = "#101B26"
secondaryBackgroundColor = "#1A2B39"
textColor = "#E4EDF4"
linkColor = "#78DECA"
borderColor = "#3D5263"
chartCategoricalColors = ["#69D8C1","#91B8FF","#CFACFA","#FFB180","#FF96B9"]

[theme.dark.sidebar]
backgroundColor = "#0C1620"
secondaryBackgroundColor = "#1C3040"
textColor = "#E4EDF4"
'''
CSS = '''
    /* Reading room theme adjustments */
    [data-testid="stSidebar"] .ri-group {color:inherit!important;opacity:.78;
      margin:0!important;padding:18px 0 8px 12px!important;line-height:1.5!important}
    [data-testid="stSidebar"] button[kind]:hover {
      background:rgba(52,165,148,.16)!important;color:inherit!important}
    [data-testid="stSidebar"] button[kind="primary"],
    [data-testid="stSidebar"] button[kind="primary"]:hover {
      background:#115c5b!important;color:white!important}
    [data-testid="stSidebar"] button[kind]:focus-visible{
      outline:2px solid #39988d!important;outline-offset:2px}
    .ri-box,.paper-card,.prediction-card {border-color:rgba(126,149,169,.36)}
    .ri-muted {opacity:.82}
    .ri-hero .ri-heading {color:#fff}
    .ri-hero .ri-desc {color:#c3d6dc}
    '''

def plan(root):
    app=root/"app/app.py"
    cfg=root/".streamlit/config.toml"
    docker=root/"Dockerfile.research"
    ignore=root/"Dockerfile.research.dockerignore"
    if not app.is_file():
        raise ValueError("Place this script beside the app folder.")
    changes={}
    def read(path):
        return path.read_text(encoding="utf-8-sig") if path.exists() else ""
    existing=read(cfg)
    if "theme" in tomllib.loads(existing):
        raise ValueError("Existing theme found. No changes made. Run with --print to see the suggested settings.")
    settings=existing.rstrip()+"\n"+CONFIG
    tomllib.loads(settings)
    changes[cfg]=settings
    source=read(app)
    if source.count("def style():")!=1:
        raise ValueError("Cannot identify the style() function. No changes made.")
    start=source.index("def style():")
    end=source.find("</style>",start)
    if end<0 or "Reading room theme adjustments" in source:
        raise ValueError("Missing or previously modified style block.")
    updated=source[:end]+CSS+source[end:]
    compile(updated,str(app),"exec")
    changes[app]=updated
    if docker.exists():
        text=read(docker)
        if "COPY .streamlit/config.toml " not in text:
            if "COPY app/ app/" not in text:
                raise ValueError("Unexpected Dockerfile.research. No changes made.")
            changes[docker]=text.replace("COPY app/ app/", "COPY app/ app/\nCOPY .streamlit/config.toml .streamlit/config.toml",1)
        if not ignore.exists():
            ignore=root/".dockerignore"
        rules=read(ignore)
        changes[ignore]=rules.rstrip()+"\n!.streamlit/\n.streamlit/**\n!.streamlit/config.toml\n"
    return changes

def install(root):
    changes=plan(root)
    originals={p:p.read_bytes() if p.exists() else None for p in changes}
    backups={p:p.with_name(p.name+".before14f.bak") for p in changes if originals[p] is not None}
    if any(p.exists() for p in backups.values()):
        raise ValueError("A previous backup exists. No files replaced.")
    for p,b in backups.items():
        with b.open("xb") as f:
            f.write(originals[p])
    touched=[]
    try:
        for p,text in changes.items():
            p.parent.mkdir(parents=True,exist_ok=True)
            if (p.read_bytes() if p.exists() else None)!=originals[p]:
                raise ValueError("File changed during installation.")
            touched.append(p)
            p.write_text(text,encoding="utf-8",newline="\n")
    except BaseException:
        for p in reversed(touched):
            if originals[p] is None:
                p.unlink(missing_ok=True)
            else:
                p.write_bytes(originals[p])
        raise
    for p in changes:
        print("Updated",p.relative_to(root))
    print("Restart Streamlit or rebuild the Docker services. Use Settings to switch themes.")

if __name__=="__main__":
    if sys.argv[1:]==["--print"]:
        print(CONFIG)
        sys.exit()
    try:
        installed=version("streamlit")
        if tuple(map(int,installed.split(".")[:2])) < (1,51):
            sys.exit('Requires Streamlit 1.51 or newer. Run python -m pip install "streamlit>=1.51,<2"')
        for name in ("docker-constraints.txt","requirements-docker.txt"):
            file=ROOT/name
            if (ROOT/"Dockerfile.research").exists() and file.is_file():
                for v in re.findall(r"(?im)^streamlit\s*==\s*(\d+\.\d+)",file.read_text()):
                    if tuple(map(int,v.split("."))) < (1,51):
                        sys.exit(f"Update the streamlit pin in {name} to streamlit=={installed} before installing.")
        install(ROOT)
    except PackageNotFoundError:
        sys.exit("Activate the PyCharm environment containing Streamlit.")
    except (OSError,ValueError,SyntaxError) as err:
        sys.exit(str(err))
