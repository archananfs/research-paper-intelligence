"""Preview or apply a Streamlit page split. Run beside app/ using Python 3.11+."""
import argparse
import ast
import builtins
import keyword
import os
from pathlib import Path
import re
import shutil
import symtable
import tempfile

ROOT = Path(__file__).resolve().parent
APP = ROOT / "app"
ENTRY = APP / "app.py"
SLUGS = {"Paper Classification":"classification", "Explore Papers":"explore",
         "AI Semantic Search":"semantic_search", "Paper Recommendations":"recommendations",
         "AI Research Assistant":"research_assistant", "Live Research Updates":"live_updates",
         "About the Project":"about"}


def condition(node):
    if not isinstance(node, ast.If):
        return None
    t = node.test
    if isinstance(t, ast.Compare) and len(t.ops)==1 and isinstance(t.ops[0],ast.Eq):
        for a,b in [(t.left,t.comparators[0]),(t.comparators[0],t.left)]:
            if isinstance(a,ast.Name) and isinstance(b,ast.Constant) and isinstance(b.value,str):
                return a.id,b.value


def generated(source):
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    candidates = []
    for i, node in enumerate(tree.body):
        if not condition(node):
            continue
        key = condition(node)[0]
        branches = []
        current = node
        while condition(current) and condition(current)[0]==key:
            branches.append((condition(current)[1],current))
            if len(current.orelse)!=1 or not condition(current.orelse[0]):
                break
            current = current.orelse[0]
        if len(branches)>=2:
            candidates.append((i,key,branches))
    if len(candidates)!=1:
        raise SystemExit("Expected one top-level if/elif page menu. No changes made.")
    i,key,branches = candidates[0]
    if branches[-1][1].orelse:
        raise SystemExit("Custom fallback detected. Keep the existing app and review the menu manually.")
    before = ''.join(lines[:branches[0][1].lineno-1])
    after = ''.join(lines[branches[0][1].end_lineno:])
    if '_render_view_' in before:
        raise SystemExit("This app already appears split.")
    bindings = {s.get_name() for s in symtable.symtable(before,"app.py","exec").get_symbols()
                if s.is_assigned() or s.is_imported()}
    files = {}
    menu = []
    imports = []
    for index,(title,node) in enumerate(branches):
        slug = SLUGS.get(title,re.sub('[^a-z0-9]+','_',title.lower()).strip('_'))
        if not slug.isidentifier() or keyword.iskeyword(slug) or slug=='__init__':
            raise SystemExit(f"Unsupported page name {title!r}")
        dest = APP/'views'/f'{slug}.py'
        if dest in files:
            raise SystemExit(f"Duplicate page filename {slug}")
        first,last = node.body[0],node.body[-1]
        if first.lineno == node.lineno or first.col_offset==0:
            raise SystemExit("Expected indented page blocks.")
        # Keep original indentation, comments and multiline strings in each page.
        start = min([first.lineno]+[d.lineno for d in getattr(first,'decorator_list',[])])-1
        while start>node.lineno and (not lines[start-1].strip() or lines[start-1].lstrip().startswith('#')):
            start -= 1
        body = ''.join(lines[start:last.end_lineno]).rstrip()+'\n'
        block = ast.Module(body=node.body,type_ignores=[])
        if any(isinstance(n,(ast.Global,ast.Nonlocal)) for n in ast.walk(block)):
            raise SystemExit(f"Explicit scope declarations in {title}. Review manually.")
        names = {n.id for n in ast.walk(block) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load)}
        # Pass referenced app-level variables explicitly, including ones reassigned in a view.
        args = sorted(names & bindings)
        def external(table):
            refs = {s.get_name() for s in table.get_symbols() if s.is_global() and s.is_referenced()}
            for child in table.get_children():
                refs.update(external(child))
            return refs
        code = 'def render('+', '.join(args)+'):\n'+body
        unknown = external(symtable.symtable(code,str(dest),'exec')) - set(dir(builtins))
        if unknown:
            raise SystemExit(f"Unresolved names in {title}: {sorted(unknown)}. No changes made.")
        compiled = ast.parse(code)
        if ast.dump(ast.Module(body=compiled.body[0].body,type_ignores=[])) != ast.dump(block):
            raise SystemExit(f"Could not preserve body of {title}.")
        files[dest] = code
        alias = '_render_view_'+slug
        imports.append(f'from views.{slug} import render as {alias}')
        menu.append(('if' if index==0 else 'elif')+f' {key} == {title!r}:\n    {alias}('+', '.join(args)+')')
    stored = {n.id for _,node in branches for stmt in node.body for n in ast.walk(stmt)
              if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)}
    used = {n.id for stmt in tree.body[i+1:] for n in ast.walk(stmt)
            if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load)}
    if stored & used:
        raise SystemExit(f"Shared state after the menu requires manual review: {sorted(stored & used)}")
    init = APP/'views'/'__init__.py'
    if not init.exists():
        files[init]=''
    # Make the sibling views package importable from both PyCharm and Streamlit.
    setup = ('\nfrom pathlib import Path as _ViewPath\nimport sys as _view_sys\n'
             '_view_dir = str(_ViewPath(__file__).resolve().parent)\n'
             'if _view_dir not in _view_sys.path:\n    _view_sys.path.insert(0, _view_dir)\n')
    files[ENTRY] = before+setup+'\n'.join(imports)+'\n\n'+'\n'.join(menu)+'\n'+after
    for p,code in files.items():
        compile(code,str(p),'exec')
        if p!=ENTRY and p.exists():
            raise SystemExit(f"Will not overwrite {p}")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply',action='store_true')
    args=parser.parse_args()
    if not ENTRY.is_file() or ENTRY.is_symlink() or APP.is_symlink() or (APP/'views').is_symlink():
        raise SystemExit("Expected a local app/app.py beside this script.")
    old = ENTRY.read_bytes()
    files = generated(old.decode('utf-8-sig'))
    new = files.pop(ENTRY)
    for p in files:
        print("CREATE",p.relative_to(ROOT))
    print("UPDATE app/app.py")
    if not args.apply:
        print('Preview only. To proceed run python organize_app.py --apply')
        return
    backup = Path(tempfile.mkdtemp(prefix=ROOT.name+'-app-backup-',dir=ROOT.parent))
    print('Original file saved at',backup/'app.py')
    (backup/'app.py').write_bytes(old)
    (backup/'created.txt').write_text('\n'.join(str(p.relative_to(ROOT)) for p in files),encoding='utf-8')
    created=[]
    try:
        for path,code in files.items():
            path.parent.mkdir(exist_ok=True)
            with path.open('x',encoding='utf-8') as f:
                created.append(path)
                f.write(code)
        with tempfile.NamedTemporaryFile('w',dir=APP,delete=False,encoding='utf-8') as f:
            tmp=Path(f.name)
            created.append(tmp)
            f.write(new)
        if old!=ENTRY.read_bytes():
            raise SystemExit('app.py changed during the operation. Please retry.')
        shutil.copymode(ENTRY,tmp)
        os.replace(tmp,ENTRY)
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    print('Done. Restart with python -m streamlit run app/app.py')


if __name__=='__main__':
    main()
