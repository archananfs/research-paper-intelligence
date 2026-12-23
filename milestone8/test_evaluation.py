import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from milestone8.__main__ import collect, metrics, review, report


class Fake:
    def search(self, query, method, alpha, top_k):
        order = ["a","b"] if (query=="dev") == (alpha==.6) else ["b","a"]
        return pd.DataFrame([dict(paper_id=i,title=i,abstract="text") for i in order])


class Evaluation(unittest.TestCase):
    def setUp(self):
        self.tasks = collect(Fake(),[("dev","dev"),("test","test")])
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def test_metrics(self):
        m = metrics(["b","a"],{"a":2,"b":0,"c":1})
        self.assertEqual((m["precision"],m["rr"],m["pool_recall"],m["ap"]),(.2,.5,.5,.25))
        self.assertAlmostEqual(m["ndcg"],.5212960286)

    def test_no_hits(self):
        self.assertIsNone(metrics([],{"a":0})["ndcg"])
        self.assertEqual(metrics([],{"a":1})["ndcg"],0)

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            report(self.tasks,self.out)

    def test_resume_and_dedup(self):
        path = self.out/"review.json"
        with patch("builtins.input",side_effect=["2","q"]):
            review(self.tasks,path)
        tasks = json.loads(path.read_text())
        with patch("builtins.input",side_effect=["0","1","2"]):
            review(tasks,path)
        self.assertEqual(sum(len(t["grades"]) for t in tasks),4)

    def test_held_out_does_not_select_weight(self):
        for t in self.tasks:
            t["grades"]={"a":2,"b":0}
        report(self.tasks,self.out)
        rows = pd.read_csv(self.out/"held_out.csv")
        self.assertEqual(rows.method.tolist(),["lexical","semantic","hybrid_0.6"])
        self.assertLess(rows.ndcg.iloc[-1],1)


class Lightweight(unittest.TestCase):
    def test_limit(self):
        from milestone8.__main__ import sample
        tasks = [dict(papers=dict.fromkeys(range(20)),grades={}) for _ in range(10)]
        self.assertEqual(len(list(sample(tasks))),30)
        tasks[0]["grades"] = dict.fromkeys(range(18),0)
        self.assertEqual(len(list(sample(tasks))),12)
        tasks[1]["grades"] = dict.fromkeys(range(15),0)
        self.assertEqual(len(list(sample(tasks))),0)

    def test_legacy(self):
        import milestone8.__main__ as app
        with tempfile.TemporaryDirectory() as name, patch.object(app,"HERE",Path(name)/"milestone8"):
            app.HERE.mkdir()
            folder = Path(name)/"data"/"embeddings"
            folder.mkdir(parents=True)
            out = Path(name)
            tasks = collect(Fake(),[("dev","dev"),("test","test")])
            tasks[0]["grades"]["a"]=0
            app.save(out/"review.json",tasks)
            original = (out/"review.json").read_bytes()
            app.write_csv(folder/"paper_metadata.csv",
                [dict(paper_id="a",title="a",primary_category="x",categories="x, y"),
                 dict(paper_id="b",title="b",primary_category="z",categories="z")])
            app.write_csv(app.HERE/"targets.csv",[dict(query="dev",target="x"),dict(query="test",target="y")])
            app.process(out,"report")
            with patch("builtins.input",side_effect=["1","q"]):
                app.process(out,"rate")
            app.process(out,"report")
            rows=app.read_csv(out/"category_proxy"/"grades.csv")
            self.assertEqual(sorted(r["category_grade"] for r in rows),["0","0","1","2"])
            self.assertEqual(sorted(r["human_grade"] for r in rows),["","","0","1"])
            self.assertEqual(original,(out/"review.json").read_bytes())
