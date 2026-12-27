"""Run python fix_review.py --apply, restart the API, then python fix_review.py --test."""
import argparse
import ast
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
TARGET = ROOT/"app/views/literature_review.py"
BACKUP = TARGET.with_suffix(".before-review-fix.bak")

PATCH = r'''
def _review_json(raw):
    """Allow a JSON object or a single fenced JSON block, never arbitrary prose."""
    if isinstance(raw,dict):
        return raw
    if not isinstance(raw,str):
        return {}
    raw=re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$","",raw,flags=re.I)
    try:
        value=json.loads(raw)
    except ValueError:
        return {}
    return value if isinstance(value,dict) else {}


def notes_for(client,topic,records):
    """Only keep 6–45 word continuous excerpts, linked to the exact passage."""
    if not records:
        return []
    allowed={r["id"]:r for r in records}
    payload=[{"id":r["id"],"text":r["text"]} for r in records]
    shape={"notes":[{"id":records[0]["id"],"quote":"copy a continuous excerpt from this passage"}]}
    prompt=("Question: "+topic+"\nChoose up to three excerpts on method, findings or limitations. "
            "Return only a JSON object with this shape: "+json.dumps(shape)+
            ". Use the actual integer id of the passage. Copy 6 to 45 consecutive words "
            "exactly including punctuation. No ellipses, brackets around IDs, or paraphrases. "
            "If irrelevant, return an empty notes array.\n"+json.dumps(payload,ensure_ascii=False))
    result=_review_json(client.generate(prompt=prompt,system_prompt=SYSTEM,temperature=0))
    kept=[]
    def accept(pid,quote):
        if type(pid) is not int or pid not in allowed or not isinstance(quote,str):
            return
        text=" ".join(allowed[pid]["text"].split())
        quote=" ".join(quote.split())
        if 6<=len(quote.split())<=45 and quote in text:
            kept.append(dict(allowed.pop(pid),quote=quote))
    candidates=result.get("notes")
    if isinstance(candidates,list):
        for entry in candidates:
            if isinstance(entry,dict):
                accept(entry.get("id"),entry.get("quote"))
            if len(kept)==3:
                break
    if kept or candidates==[]:
        return kept
    # One formatting retry. The model selects source sentences by number.
    options=[]
    for r in records:
        text=" ".join(r["text"].split())
        for sentence in re.split(r"(?<=[.!?])\s+",text):
            if 6<=len(sentence.split())<=45:
                options.append((r["id"],sentence))
    if not options:
        return []
    items=[dict(choice=i,excerpt=q) for i,(_,q) in enumerate(options,1)]
    prompt=("Question: "+topic+"\nChoose up to three numbered excerpts directly relevant "
            "to the question. Return only JSON with key choices and an array of integer "
            'choice numbers. Return {"choices":[]} if none is relevant.\n'+json.dumps(items,ensure_ascii=False))
    choices=_review_json(client.generate(prompt=prompt,system_prompt=SYSTEM,temperature=0)).get("choices")
    if isinstance(choices,list):
        for number in choices:
            if type(number) is int and 1<=number<=len(options):
                accept(*options[number-1])
            if len(kept)==3:
                break
    return kept


def synthesize(client,topic,notes):
    sources={n["id"]:n for n in notes}
    per_doc={n["doc"]:n["id"] for n in notes}
    if len(per_doc)<2:
        return {}
    data=[dict(id=n["id"],paper=n["doc"].split(" · ",1)[0],quote=n["quote"]) for n in notes]
    example={"Overview":{"text":"plain text without citations","ids":list(per_doc.values())[:2]}}
    sections={}
    for attempt in range(2):
        instructions=SECTIONS if not attempt else {"Overview":SECTIONS["Overview"]}
        prompt=("Question: "+topic+"\nWrite one concise paragraph per supported section. "
                "Return a JSON object using only these section names: "+json.dumps(instructions)+
                ". Structure: "+json.dumps(example)+
                ". Replace the example text. Put all citations in ids as integer quote IDs. "
                "No square brackets or citation markers inside text. Use only evidence that "
                "supports the claim. Omit unsupported sections. Return {} if insufficient.\nEvidence: "
                +json.dumps(data,ensure_ascii=False))
        raw=client.generate(prompt=prompt,system_prompt=SYSTEM,temperature=0)
        obj=_review_json(raw)
        for title in instructions:
            block=obj.get(title)
            if not isinstance(block,dict):
                continue
            text,ids=block.get("text"),block.get("ids")
            if not isinstance(text,str) or not text.strip() or "[" in text or "]" in text:
                continue
            if text.strip()==example["Overview"]["text"]:
                continue
            if not isinstance(ids,list) or not ids or any(type(i) is not int or i not in sources for i in ids):
                continue
            if title in ("Overview","Methods") and len({sources[i]["doc"] for i in ids})<2:
                continue
            sections[title]=" ".join(text.split())+" "+" ".join(f"[{i}]" for i in dict.fromkeys(ids))
        if sections or (isinstance(raw,str) and raw.strip()=="{}"):
            break
    return sections
'''


def apply():
    original=TARGET.read_bytes()
    text=original.decode("utf-8-sig")
    nodes={n.name:n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}
    if "_review_json" in nodes:
        print("Already installed.")
        return
    if BACKUP.exists() or not {"notes_for","synthesize","export"}<=nodes.keys():
        sys.exit("Backup exists or layout differs. No changes made.")
    first,last=nodes["notes_for"],nodes["synthesize"]
    if first.lineno>=last.lineno or any(first.lineno<n.lineno<last.lineno for n in nodes.values()):
        sys.exit("Unexpected function order. No changes made.")
    lines=text.splitlines(keepends=True)
    updated="".join(lines[:first.lineno-1])+PATCH+"".join(lines[last.end_lineno:])
    compile(updated,str(TARGET),"exec")
    temp=TARGET.with_suffix(".review.tmp")
    with BACKUP.open("xb") as f:
        f.write(original)
    with temp.open("x",encoding="utf-8",newline="\n") as f:
        f.write(updated)
    temp.replace(TARGET)
    print("Updated",TARGET,"\nBackup:",BACKUP)


def diagnose(result):
    notes=result.get("notes",[])
    sections=result.get("sections",{})
    docs=result.get("docs",[])
    covered=len({n["doc"] for n in notes})
    print("Model:", result.get("model","unknown"))
    print("Accepted quotes per paper:",[sum(n["doc"]==doc for n in notes) for doc in docs])
    print("Accepted sections:",", ".join(sections) or "none")
    if covered<2:
        sys.exit("FAIL: fewer than two papers supplied matching quotes. Check extraction and quote selection.")
    if not sections:
        sys.exit("FAIL: both papers supplied quotes, but no section passed the draft and citation checks.")
    if result.get("status")!="draft" or not result.get("markdown"):
        sys.exit("FAIL: inconsistent draft status or missing Markdown export.")
    print("PASS: review endpoint returned a validated draft. Check the claims separately.")


def test():
    import httpx
    from release_check import upload
    try:
        response=httpx.post("http://127.0.0.1:8000/literature-review",
            files=[upload(1),upload(2)],data={"topic":"Compare the measured response times."},
            timeout=300,trust_env=False)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        sys.exit(f"Review request failed: {exc}. Check FastAPI and Ollama.")
    diagnose(response.json())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--apply",action="store_true")
    group.add_argument("--test",action="store_true")
    args=parser.parse_args()
    apply() if args.apply else test()
