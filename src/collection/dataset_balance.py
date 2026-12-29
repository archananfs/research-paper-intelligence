"""Research Paper Intelligence 20.2. Place in src/collection/dataset_balance.py."""
from contextlib import closing, contextmanager
from datetime import datetime, timezone, timedelta
from pathlib import Path
import inspect
import json
import sqlite3
import uuid

import pandas as pd

from src.collection import domain_collector as dc
from src.shared import domains
from src.shared.catalog import get_paper_metadata

HOME = Path(dc.DB).parent
STATE = HOME / "balance_plan.json"
NAMES = {"cs.AI": "Artificial Intelligence", "cs.LG": "Machine Learning",
         "cs.RO": "Robotics", "cs.CV": "Computer Vision",
         "cs.CL": "Computation and Language", **domains.LABELS}


def read_plan():
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else None


@contextmanager
def exclusive(expected):
    HOME.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(HOME / "balance_lock.sqlite3", timeout=1)) as db:
        db.execute("BEGIN IMMEDIATE")
        current = read_plan()
        if (current or {}).get("revision") != (expected or {}).get("revision"):
            raise RuntimeError("The plan changed in another session. Refresh this page.")
        yield


def save(plan):
    plan["revision"] = uuid.uuid4().hex
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    tmp.replace(STATE)


def catalog():
    frame = pd.read_csv(get_paper_metadata(), dtype=str, keep_default_na=False,
                        usecols=["paper_id", "primary_category"])
    frame["id"] = frame.paper_id.map(dc.canonical)
    return frame.drop_duplicates("id")


def counts(frame):
    return frame.primary_category.str.strip().value_counts().to_dict()


def create(targets, frame, days):
    end = datetime.now(timezone.utc).date()
    return dict(targets=targets, before=counts(frame), rows=[], offsets={}, exhausted=[],
                start=(end - timedelta(days=days-1)).strftime("%Y%m%d"),
                end=end.strftime("%Y%m%d"), done=False)


def reconcile(plan, frame):
    active = counts(frame)
    seen = set(frame.id)
    left = {c: max(0, n-active.get(c, 0)) for c, n in plan["targets"].items()}
    keep = []
    for row in plan["rows"]:
        code, pid = row["primary_category"], dc.canonical(row["paper_id"])
        if pid and pid not in seen and left.get(code, 0):
            keep.append(row)
            seen.add(pid)
            left[code] -= 1
    plan["rows"] = keep
    return left


def advance(plan, frame, fetch=dc.fetch):
    left = reconcile(plan, frame)
    todo = [c for c in left if left[c] and c not in plan["exhausted"]]
    if not todo:
        return False
    # Round-robin across categories so a sparse field cannot block the rest.
    code = min(todo, key=lambda c: plan["offsets"].get(c, 0))
    offset = plan["offsets"].get(code, 0)
    query = f"cat:{code} AND submittedDate:[{plan['start']}0000 TO {plan['end']}2359]"
    rows, scanned = fetch(query, offset, 100)
    for row in rows:
        day = row["published"][:10].replace("-", "")
        if row["primary_category"] == code and plan["start"] <= day <= plan["end"]:
            plan["rows"].append(row)
    reconcile(plan, frame)
    plan["offsets"][code] = offset + scanned
    if scanned < 100:
        plan["exhausted"].append(code)
    return True


def publish(plan):
    from src.pipeline.update_pipeline import run_update
    if "candidates" not in inspect.signature(run_update).parameters:
        raise RuntimeError("Restart with the updated pipeline supporting run_update(candidates=...).")
    reconcile(plan, catalog())
    added = 0
    if plan["rows"]:
        added = run_update(candidates=plan["rows"])["new_papers"]
    after = catalog()
    reconcile(plan, after)
    if plan["rows"]:
        raise RuntimeError("Some selected IDs are missing from the catalog. Review before retrying.")
    plan.update(done=True, after=counts(after), added=added)
    save(plan)


def render(st):
    st.subheader("Balance the research collection")
    st.caption("Primary arXiv categories only. Existing papers stay in the catalog. "
               "Keyword specializations remain available in the regular collector.")
    plan = read_plan()
    frame = catalog()
    active = counts(frame)
    auto = "balance_auto_revision"
    if plan and plan["done"]:
        st.success(f"Last import added {plan['added']:,} papers. The classifier is unchanged.")
        chart = pd.DataFrame([{"Category": c, "Before": plan["before"].get(c, 0),
                               "After": plan["after"].get(c, 0)}
                              for c in plan["targets"]]).set_index("Category")
        st.bar_chart(chart, stack=False)
        st.dataframe(chart, use_container_width=True)
    if not plan or plan["done"]:
        codes = sorted({c for rule in domains.registry().values() for c in rule.codes})
        chosen = st.multiselect("Categories", codes, default=[c for c in codes if c in domains.LABELS],
                                format_func=lambda c: f"{NAMES.get(c, c)}  ({c})" if c in NAMES else c)
        if not chosen:
            st.info("Select at least one category.")
            return
        target = st.number_input("Default target per category", 1, 5000, 300)
        days = st.number_input("Look back this many days", 1, 3650, 365)
        table = pd.DataFrame([dict(Category=c, Current=active.get(c, 0), Target=target) for c in chosen])
        edit = st.data_editor(table, disabled=["Category", "Current"], hide_index=True,
                              column_config={"Target": st.column_config.NumberColumn(
                                  min_value=1, max_value=5000, step=1, required=True)})
        targets = {r.Category: int(r.Target) for r in edit.itertuples()}
        need = sum(max(0, n-active.get(c, 0)) for c, n in targets.items())
        st.metric("Additional papers needed", f"{need:,}")
        if st.button("Save collection plan", type="primary", disabled=not need):
            with exclusive(plan):
                save(create(targets, frame, days))
            st.rerun()
        return

    left = reconcile(plan, frame)
    total = sum(max(0, n-active.get(c, 0)) for c, n in plan["targets"].items())
    ready = len(plan["rows"])
    st.progress(ready/total if total else 1.0, text=f"{ready:,} staged · {sum(left.values()):,} still needed")
    st.dataframe(pd.DataFrame([dict(Category=c, Current=active.get(c, 0), Target=n,
        Staged=max(0, n-active.get(c, 0))-left[c], Remaining=left[c],
        Status="Ready" if not left[c] else "Range exhausted" if c in plan["exhausted"] else "Open")
        for c, n in plan["targets"].items()]), hide_index=True, use_container_width=True)
    st.caption(f"Submission window {plan['start']} – {plan['end']} UTC. Progress is shared across sessions.")
    more = any(n and c not in plan["exhausted"] for c, n in left.items())
    if not more:
        st.session_state.pop(auto, None)
        if sum(left.values()):
            st.warning("Some targets remain short. Import available papers, then use a wider date range.")
    running = st.session_state.get(auto) == plan["revision"]
    if running and st.button("Pause after current batch"):
        st.session_state.pop(auto, None)
        st.rerun()
    if running or (more and st.button("Collect / resume", type="primary")):
        st.session_state.pop(auto, None)
        with st.spinner("Fetching up to 100 arXiv records and checking IDs…"):
            with exclusive(plan):
                advance(plan, catalog())
                save(plan)
        st.session_state[auto] = plan["revision"]
        st.rerun()
    if ready:
        with st.expander("Review staged titles"):
            st.dataframe(pd.DataFrame(plan["rows"])[["primary_category", "title", "paper_id"]],
                         hide_index=True, use_container_width=True)
        st.caption("Import closes this plan and rebuilds search indexes once. You can start another plan for any remaining gaps.")
        if st.button(f"Import {ready:,} into search"):
            with exclusive(plan), st.spinner("Publishing the updated catalog…"):
                publish(plan)
            st.cache_data.clear()
            st.cache_resource.clear()
            for key in ("workspace_semantic", "workspace_hybrid", "collector_result"):
                st.session_state.pop(key, None)
            st.rerun()
    if st.checkbox("Discard only this plan and its unpublished papers"):
        if st.button("Confirm discard"):
            with exclusive(plan):
                STATE.unlink()
            st.rerun()
