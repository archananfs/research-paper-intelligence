"""Add manually reviewed Windows screenshots to README.md. Python standard library only."""
import argparse
from pathlib import Path
import struct
import shutil

ROOT=Path(__file__).resolve().parent
SHOTS={"dashboard":"Dashboard with collection statistics and paper cards",
       "search":"Hybrid search results with relevance scores",
       "pdf":"PDF reader with a page and its cited evidence"}
MARK="<!-- product-screenshots -->"
END="<!-- end-product-screenshots -->"


def validate(file):
    with file.open("rb") as stream:
        head=stream.read(24)
        if len(head)!=24 or head[:8]!=b"\x89PNG\r\n\x1a\n" or head[12:16]!=b"IHDR":
            raise ValueError(f"Expected a PNG screenshot: {file}")
        w,h=struct.unpack(">II",head[16:24])
        if not w or not h:
            raise ValueError("Invalid image dimensions")


def attach(root,folder):
    readme=root/"README.md"
    text=readme.read_text(encoding="utf-8-sig")
    if text.count(MARK)!=1:
        raise ValueError("Use the updated README.md with a product-screenshots marker.")
    if END in text:
        if text.count(END)!=1 or text.index(END)<text.index(MARK):
            raise ValueError("Check screenshot markers in README.md.")
        text=text[:text.index(MARK)]+MARK+text[text.index(END)+len(END):]
    files=[(folder/(key+".png"),label) for key,label in SHOTS.items() if (folder/(key+".png")).is_file()]
    if not files:
        raise ValueError("No matching PNGs in the selected folder.")
    dest=root/"docs/screenshots"
    for src,_ in files:
        validate(src)
        target=dest/src.name
        if target.exists() and src.read_bytes()!=target.read_bytes():
            raise ValueError(f"Review existing file before replacing it: {target}")
    dest.mkdir(parents=True,exist_ok=True)
    for src,_ in files:
        if not (dest/src.name).exists():
            shutil.copyfile(src,dest/src.name)
    images=[]
    for key,label in SHOTS.items():
        target=dest/(key+".png")
        if target.is_file():
            validate(target)
            images.append(f"![{label}](docs/screenshots/{target.name})")
    block="\n\n".join([MARK,"## Product screenshots",*images,END])
    updated=text.replace(MARK,block)
    temp=root/"README.screenshots.tmp"
    with temp.open("x",encoding="utf-8") as f:
        f.write(updated)
    temp.replace(readme)
    print(f"Linked {len(images)} screenshots. Review your Git diff before committing.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",nargs="?",type=Path,help="Folder with reviewed dashboard.png, search.png or pdf.png")
    args=parser.parse_args()
    try:
        if args.folder:
            attach(ROOT,args.folder)
        else:
            folder=Path.home()/"ResearchScreenshots"
            folder.mkdir(exist_ok=True)
            print("Save reviewed screenshots here:",folder)
            print("Use dashboard.png, search.png or pdf.png. Exclude notes and private papers.")
            print('Then run: python add_screenshots.py "'+str(folder)+'"')
    except (OSError,ValueError) as exc:
        parser.error(str(exc))
