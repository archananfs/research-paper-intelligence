"""Run from the PyCharm project root with python -m milestone8."""
import argparse
import csv
import json
import math
import random
import statistics
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "reports" / "milestone8"
K = 5
WEIGHTS = {"lexical": 0, "semantic": 1, **{f"hybrid_{a}": a for a in (.2,.4,.6,.8)}}


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(engine, queries):
    # Keep one candidate per paper per query. Hide the ranking during review.
    rng = random.Random(42)
    tasks = []
    for split, query in queries:
        ranks, pool, timings = {}, {}, {}
        order = list(WEIGHTS)
        rng.shuffle(order)
        for name in order:
            method = name.split("_")[0]
            args = dict(query=query, method=method, alpha=WEIGHTS[name], top_k=K)
            start = time.perf_counter()
            frame = engine.search(**args)
            timings[name] = (time.perf_counter()-start)*1000
            ranks[name] = []
            for row in frame.to_dict("records"):
                pid = str(row["paper_id"])
                if pid in ranks[name]:
                    raise ValueError(f"Duplicate paper in {name}")
                ranks[name].append(pid)
                pool[pid] = dict(title=str(row["title"]), abstract=str(row["abstract"]))
        ids = sorted(pool)
        rng.shuffle(ids)
        if not ids:
            raise ValueError(f"No candidates for {query}")
        tasks.append(dict(split=split, query=query, ranks=ranks, ms=timings,
                          papers={pid:pool[pid] for pid in ids}, grades={}))
        print(query, "—", len(ids), "papers to review")
    return tasks


def prepare():
    from src.search.hybrid_search import HybridSearchEngine
    with (HERE/"queries.csv").open(encoding="utf-8-sig") as file:
        queries = [(r["split"].strip(), r["query"].strip()) for r in csv.DictReader(file)]
    if {s for s,q in queries} != {"dev","test"} or any(not q for s,q in queries):
        raise SystemExit("Supply non-empty queries in both dev and test.")
    if len({q.casefold() for s,q in queries}) != len(queries):
        raise SystemExit("Remove duplicate queries.")
    engine = HybridSearchEngine()
    engine.search("warm up", top_k=K)
    return collect(engine, queries)


def review(tasks, path):
    total = sum(len(t["papers"]) for t in tasks)
    done = sum(len(t["grades"]) for t in tasks)
    for task in tasks:
        for pid, paper in task["papers"].items():
            if pid in task["grades"]:
                continue
            print(f"\n[{done+1}/{total}] {task['query']}\n{paper['title']}\n\n{paper['abstract']}")
            while True:
                answer = input("\n0 unrelated | 1 partly relevant | 2 directly relevant | q pause > ").strip().lower()
                if answer == "q":
                    return
                if answer in {"0","1","2"}:
                    break
            task["grades"][pid] = int(answer)
            save(path, tasks)
            done += 1
    print("All papers reviewed. Run python -m milestone8 report")


def metrics(ids, grades):
    # Grades 1 and 2 are relevant for binary metrics. nDCG rewards grade 2 more.
    values = [grades[p] for p in ids[:K]]
    hits = [i for i,v in enumerate(values,1) if v > 0]
    positives = sum(v > 0 for v in grades.values())
    def dcg(vals):
        return sum((2**v-1)/math.log2(i+2) for i,v in enumerate(vals[:K]))
    ideal = dcg(sorted(grades.values(), reverse=True))
    return dict(precision=len(hits)/K,
                pool_recall=len(hits)/positives if positives else None,
                rr=1/hits[0] if hits else 0,
                ap=sum(j/r for j,r in enumerate(hits,1))/min(positives,K) if positives else None,
                ndcg=dcg(values)/ideal if ideal else None)


def summarize(tasks, names):
    details, means = [], []
    for name in names:
        rows = [dict(query=t["query"], method=name, ms=t["ms"][name],
                     **metrics(t["ranks"][name], t["grades"])) for t in tasks]
        details.extend(rows)
        valid = sum(r["ndcg"] is not None for r in rows)
        if not valid:
            raise ValueError("No relevant papers in this split. Review the query coverage.")
        avg = {key:statistics.mean(r[key] for r in rows if r[key] is not None)
               for key in ("precision","pool_recall","rr","ap","ndcg")}
        means.append(dict(method=name, alpha=WEIGHTS[name], queries=len(rows),
                          positive_queries=valid, **avg,
                          median_ms=statistics.median(r["ms"] for r in rows)))
    return means, details


def report(tasks, out):
    if any(t["papers"].keys() != t["grades"].keys() for t in tasks):
        raise ValueError("Missing grades in report input.")
    dev, dev_rows = summarize([t for t in tasks if t["split"]=="dev"], WEIGHTS)
    # Choose only among mixed weights. Break exact ties in favor of the smaller alpha.
    winner = max((r for r in dev if r["method"].startswith("hybrid")),
                 key=lambda r:r["ndcg"])
    test, test_rows = summarize([t for t in tasks if t["split"]=="test"],
                                ["lexical","semantic",winner["method"]])
    for name,rows in [("development",dev),("held_out",test),
                      ("development_details",dev_rows),("held_out_details",test_rows)]:
        write_csv(out/(name+".csv"), rows)
    print("Development-selected hybrid alpha =",winner["alpha"])
    print("Held-out results at rank",K)
    for r in test:
        print(f"{r['method']:12} P={r['precision']:.3f} MRR={r['rr']:.3f} nDCG={r['ndcg']:.3f}")
    print("Reports saved in",out)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def category_grades(tasks, metadata, targets):
    papers = {r["paper_id"]: r for r in metadata}
    if len(papers) != len(metadata):
        raise SystemExit("Duplicate paper IDs in metadata.")
    scored = []
    for task in tasks:
        target = targets.get(task["query"])
        if not target:
            raise SystemExit(f"Add an exact query and target to milestone8/targets.csv for {task['query']}")
        grades = {}
        for pid, candidate in task["papers"].items():
            row = papers.get(pid)
            if not row or row["title"].strip() != candidate["title"].strip():
                raise SystemExit(f"Restore the metadata used for this run. Paper mismatch at {pid}")
            tags = {s.strip() for s in row["categories"].split(",")}
            grades[pid] = 2 if row["primary_category"].strip()==target else int(target in tags)
        scored.append(dict(task, grades=grades, target=target))
    return scored


def sample(tasks):
    # Already graded pairs count first. Distribute new assignments across queries.
    groups = []
    rng = random.Random(42)
    for task in tasks:
        ids = sorted(task["papers"].keys() - task["grades"].keys())
        rng.shuffle(ids)
        groups.append(ids)
    remaining = max(0, 30 - sum(len(t["grades"]) for t in tasks))
    while remaining and any(groups):
        for task, ids in zip(tasks, groups):
            if ids and remaining:
                yield task, ids.pop()
                remaining -= 1


def process(out, mode):
    path = out/"review.json"
    if not path.exists():
        raise SystemExit("No saved review here. Check --run or run python -m milestone8 prepare.")
    tasks = json.loads(path.read_text(encoding="utf-8"))
    folder = out/"category_proxy"
    folder.mkdir(exist_ok=True)
    extra = folder/"manual.json"
    more = json.loads(extra.read_text(encoding="utf-8")) if extra.exists() else {}
    for task in tasks:
        task["grades"].update(more.get(task["query"], {}))
    meta = HERE.parent/"data"/"embeddings"/"paper_metadata.csv"
    if not meta.exists():
        raise SystemExit(f"Missing original embedding metadata at {meta}")
    targets = {r["query"].strip():r["target"].strip() for r in read_csv(HERE/"targets.csv")}
    scored = category_grades(tasks,read_csv(meta),targets)
    todo = list(sample(tasks))
    count = sum(len(t["grades"]) for t in tasks)
    print(f"Using {count} saved ratings. Optional reviews left: {len(todo)}")
    if mode=="rate":
        for i,(task,pid) in enumerate(todo,1):
            paper = task["papers"][pid]
            query = task["query"]
            print(f"\n[{i}/{len(todo)}] {query}\n{paper['title']}\n{paper['abstract']}")
            answer = ""
            while answer not in {"0","1","2","q"}:
                answer = input("0 unrelated | 1 partial | 2 direct | q pause > ").strip().lower()
            if answer=="q":
                break
            task["grades"][pid] = int(answer)
            more.setdefault(query,{})[pid] = int(answer)
            save(extra,more)

    rows = [dict(query=t["query"],paper_id=pid,target=s["target"],
                 category_grade=g,human_grade=t["grades"].get(pid,""))
            for t,s in zip(tasks,scored) for pid,g in s["grades"].items()]
    write_csv(folder/"grades.csv",rows)
    judged = [r for r in rows if r["human_grade"]!=""]
    if judged:
        matches = sum(r["human_grade"]==r["category_grade"] for r in judged)
        print(f"Exact human/category agreement: {matches}/{len(judged)}")
    print("Ranking metrics use category matches only. Human ratings are a separate check.")
    report(scored,folder)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command",choices=["prepare","rate","report"])
    parser.add_argument("--run",type=int,default=1)
    args = parser.parse_args()
    out = OUT/f"run_{args.run}"
    if args.command=="prepare":
        path = out/"review.json"
        if path.exists():
            raise SystemExit("Existing review preserved. Run python -m milestone8 report.")
        tasks = prepare()
        out.mkdir(parents=True,exist_ok=True)
        save(path,tasks)
    process(out,args.command)


if __name__=="__main__":
    main()
