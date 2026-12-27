"""Place beside src. Preview with python organize_src.py, then add --apply."""
import argparse
import ast
import json
import re
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GROUPS = {
    "collection": "data_collection build_classification_dataset arxiv_updater",
    "validation": "check_ml_dataset verify_classification_data verify_classification_dataset verify_data",
    "indexing": "generate_embeddings generate_tfidf",
    "search": "semantic_search lexical_search hybrid_search recommendation_engine",
    "classification": "train_classifier",
    "evaluation": "compare_search_methods",
    "pipeline": "update_pipeline",
    "shared": "catalog category_reference",
    "rag": "ollama_client context_builder prompt_templates rag_engine",
}
PACKAGES = {n:g for g, names in GROUPS.items() for n in names.split()}
BASE = r'Path\(\s*__file__\s*\)\.resolve\(\)'
PARENT = re.compile('('+BASE+r')(?:\.parents\[1\]|\.parent\.parent)(?!\.parent)')
DIRECT = re.compile(r'(?<![\w./\\])(?:python(?:\.exe)?|py)\s+(?:\.\\|\./)?src[/\\](\w+)\.py\b')


def plan():
    src = ROOT / 'src'
    if not src.is_dir():
        raise SystemExit('Put organize_src.py beside the src folder.')
    moves = {p:src/PACKAGES[p.stem]/p.name for p in src.glob('*.py') if p.stem in PACKAGES}
    if not moves:
        print('No recognized flat modules to move.')
        return {}, {}
    names = {p.stem:PACKAGES[p.stem] for p in moves}
    choices = '|'.join(map(re.escape, names))
    module = re.compile(r'(?<![\w.])src\.('+choices+r')\b')
    single = re.compile(r'(?m)^(\s*from\s+)src(\s+import\s+)('+choices+r')\b(?![ \t]*,)')
    bare = re.compile(r'(?m)^(\s*from\s+)('+choices+r')(\s+import\s+)')
    bare_import = re.compile(r'(?m)^(\s*)import[ \t]+('+choices+r')(?=[ \t]*(?:as\s|#|$))')
    paths = re.compile(r'\bsrc([/\\])('+choices+r')\.py\b')

    def edit(text):
        text = single.sub(lambda m:m[1]+'src.'+names[m[3]]+m[2]+m[3],text)
        text = bare.sub(lambda m:m[1]+'src.'+names[m[2]]+'.'+m[2]+m[3],text)
        text = bare_import.sub(lambda m:m[1]+'from src.'+names[m[2]]+' import '+m[2],text)
        text = module.sub(lambda m:'src.'+names[m[1]]+'.'+m[1],text)
        text = DIRECT.sub(lambda m:'python -m src.'+names[m[1]]+'.'+m[1] if m[1] in names else m[0],text)
        return paths.sub(lambda m:'src'+m[1]+names[m[2]]+m[1]+m[2]+'.py',text)

    files = set()
    for folder in ('src','tests','app','notebooks','milestone8'):
        for p in (ROOT/folder).rglob('*'):
            if p.suffix in ('.py','.ipynb','.md') and '.ipynb_checkpoints' not in p.parts:
                files.add(p)
    for pattern in ('*.bat','*.cmd','*.ps1','*.md','*.py'):
        files.update(ROOT.glob(pattern))
    files.discard(Path(__file__).resolve())
    writes = {}
    for p in sorted(files):
        if p.is_symlink() or not p.resolve().is_relative_to(ROOT):
            raise SystemExit(f'Check linked file manually: {p}')
        data = p.read_bytes()
        enc = 'utf-8-sig' if data.startswith(b'\xef\xbb\xbf') else 'utf-8'
        try:
            old = data.decode(enc)
        except UnicodeDecodeError:
            raise SystemExit(f'Save {p} as UTF-8 before running.')
        if p.suffix == '.ipynb':
            doc = json.loads(old)
            changed = False
            for cell in doc['cells']:
                source = cell['source']
                content = ''.join(source)
                revised = edit(content)
                if revised != content:
                    cell['source'] = revised if isinstance(source,str) else revised.splitlines(True)
                    changed = True
            if not changed:
                continue
            new = json.dumps(doc,ensure_ascii=False,indent=1)+'\n'
        else:
            new = edit(old)
        if p in moves:
            new = PARENT.sub(lambda m:m[1]+'.parents[2]',new)
            if re.search(BASE+r'\.parent\b',new):
                print('Check custom relative path:',p.relative_to(ROOT))
        if new == old and p not in moves:
            continue
        if p.suffix == '.py':
            tree = ast.parse(new, filename=str(p))
            for node in ast.walk(tree):
                if isinstance(node,ast.ImportFrom) and (
                    (node.module=='src' and any(a.name in names for a in node.names))
                    or (node.level and p in moves)):
                    raise SystemExit(f'Use explicit absolute imports in {p}:{node.lineno} first.')
        dest = moves.get(p,p)
        if dest != p and dest.exists():
            raise SystemExit(f'Existing destination: {dest}')
        writes[dest] = new.encode(enc)
    for dest in moves.values():
        init = dest.parent/'__init__.py'
        if not init.exists():
            writes[init] = b''
    return moves,writes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    moves,writes = plan()
    if not moves:
        return
    for p,d in sorted(moves.items()):
        print('MOVE', p.relative_to(ROOT), '->', d.relative_to(ROOT))
    for p in writes:
        if p.exists():
            print('EDIT',p.relative_to(ROOT))
        if not p.resolve().is_relative_to(ROOT):
            raise SystemExit('Destination outside project.')
    if not args.apply:
        print('Preview only. Run python organize_src.py --apply to proceed.')
        return
    backup = Path(tempfile.mkdtemp(prefix=ROOT.name+'-backup-',dir=ROOT.parent))
    print('Backup:',backup)
    originals = set(moves) | {p for p in writes if p.exists()}
    created = set(writes)-originals
    for p in originals:
        copy = backup/p.relative_to(ROOT)
        copy.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,copy)
    (backup/'new_paths.txt').write_text('\n'.join(str(p.relative_to(ROOT)) for p in created),encoding='utf-8')
    try:
        for p,data in writes.items():
            p.parent.mkdir(parents=True,exist_ok=True)
            with p.open('wb' if p in originals else 'xb') as f:
                f.write(data)
        for p in moves:
            p.unlink()
    except BaseException:
        for p in originals:
            shutil.copy2(backup/p.relative_to(ROOT),p)
        for p in created:
            p.unlink(missing_ok=True)
        raise
    print('Moved',len(moves),'modules. Run python -m pytest tests/ -q')


if __name__ == '__main__':
    main()
