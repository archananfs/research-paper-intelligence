"""Run from the root with python -m unittest test_research_api -v."""
import json
import re
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
import pandas as pd
import pymupdf
from fastapi.testclient import TestClient
import research_api as api


class Tokenizer:
    def num_special_tokens_to_add(self, **kw):
        return 2

    def __call__(self,text,**kw):
        return {"offset_mapping":[m.span() for m in re.finditer(r"\S+",text)]}


def upload(i):
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((50,50),f"Study {i} reports a measured change in response time.")
        return ("files",(f"study{i}.pdf",pdf.tobytes(),"application/pdf"))


def generate(prompt, **kwargs):
    if "Choose up to three" in prompt:
        row = json.loads(prompt.splitlines()[-1])[0]
        return json.dumps({"notes":[{"id":row["id"],"quote":row["text"]}]})
    return json.dumps({"Overview":{"text":"Both discuss time.","ids":[1,2]}})


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.http = TestClient(api.app)
        self.addCleanup(self.http.close)
        self.frame = pd.DataFrame([dict(paper_id="a",primary_category="cs.RO"),
                                   dict(paper_id="b",primary_category="cs.CL")])
        encoder = SimpleNamespace(max_seq_length=256,tokenizer=Tokenizer(),
                                 encode=lambda texts,**kw:np.ones((len(texts),2)))
        self.engine=Mock()
        self.engine.semantic_engine.model=encoder
        self.engine.search.return_value=self.frame.head(1)
        self.engine.recommend.return_value=self.frame.tail(1)
        self.engine.paper_index={"a":0,"b":1}
        self.engine.ask.return_value={"answer":"Example [1]"}
        self.engine.predict.return_value=["cs.RO"]
        patches=patch.multiple(api,version=lambda:"test", papers_for=lambda v:self.frame,
            classifier=lambda:(self.engine,"Title + Abstract"), engine_for=lambda v:self.engine,
            recommender_for=lambda v:self.engine,make_rag=lambda e:e,
            client=lambda:SimpleNamespace(generate=generate))
        patches.start()
        self.addCleanup(patches.stop)

    def test_health(self):
        self.assertEqual(self.http.get("/health").json()["status"],"ok")

    def test_papers(self):
        r=self.http.get("/papers?category=cs.RO")
        self.assertEqual(r.json()["total"],1)

    def test_classify(self):
        self.assertEqual(self.http.post("/classify",json={"abstract":"A"}).status_code,422)
        self.assertEqual(self.http.post("/classify",json={"title":"T","abstract":"A"}).status_code,200)
        self.engine.predict.assert_called_once_with(["T A"])

    def test_search(self):
        self.assertEqual(self.http.post("/search",json={"query":"robot"}).json()["results"][0]["paper_id"],"a")
        for payload in [{"query":" "},{"query":"robot","alpha":2},{"query":"robot","top_k":0}]:
            self.assertEqual(self.http.post("/search",json=payload).status_code,422)

    def test_recommend(self):
        self.assertEqual(self.http.post("/recommend",json={"paper_id":"z"}).status_code,404)
        self.assertEqual(self.http.post("/recommend",json={"paper_id":"a"}).json()["results"][0]["paper_id"],"b")

    def test_ask(self):
        self.assertEqual(self.http.post("/ask",json={"question":"How?"}).json()["answer"],"Example [1]")

    def test_compare(self):
        r=self.http.post("/compare",files=[upload(1),upload(2)])
        self.assertEqual(len(r.json()["comparison"]),12)

    def test_duplicate(self):
        one=upload(1)
        self.assertEqual(self.http.post("/compare",files=[one,one]).status_code,422)

    def test_review(self):
        r=self.http.post("/literature-review",files=[upload(1),upload(2)],data={"topic":"Response time"})
        self.assertIn("Both discuss time.",r.json()["markdown"])
        self.assertEqual(len(r.json()["notes"]),2)
