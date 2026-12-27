# Milestone 8 • Automatic category scoring

Copy the milestone8 folder into your PyCharm project beside src. Keep reports and data unchanged. Preserve custom queries.csv edits if you made any. No new dependencies.

## Existing runs

1. Exit the old grader with q. From the project root run `python -m milestone8 report`. No new judgments are required. Append `--run 2` for run_2, etc.
2. Open reports/milestone8/run_1/category_proxy. The original review.json and reports remain unchanged. grades.csv shows each automatic grade alongside any human grade. Exact agreement is printed when ratings exist. Use development.csv and held_out.csv to compare category alignment only.
3. Optionally run `python -m milestone8 rate`. The original ratings count toward a total budget of 30 query-paper pairs. If you already graded more than 30, all are used and no more are requested. New pairs are spread across queries, shuffled with seed 42. Enter 0 for unrelated, 1 for partial relevance, 2 for a direct answer, or q to pause. Each new rating is saved in category_proxy/manual.json. Rerun rate to resume. Human judgments never affect automatic rankings.

## New runs

Run `python -m milestone8 prepare --run 2` with an unused number to generate and score a new pool. The original metadata must be available in data/embeddings/paper_metadata.csv. For custom queries add matching rows to targets.csv. Choose a target category per query before running. Run `python -m unittest milestone8.test_evaluation` for the synthetic tests.

## Interpretation

The ten default targets are editable assumptions. A primary category match earns 2, a secondary match 1, all others 0. A paper about vision can still be unrelated to medical segmentation. This is a rough check of category alignment. Human grades measure topic relevance separately. The sample includes prior judgments and may be uneven, so exact agreement is descriptive only.

Development selects the mixed alpha with the highest category nDCG@5 among 0.2, 0.4, 0.6, 0.8. Smaller alpha breaks ties. The held-out report compares it to pure semantic and lexical search. Avoid claiming a search quality improvement based on these proxy scores alone.

## Reading the CSV columns

All cutoffs are five. Scores average over queries, equally weighted. Grades 1 and 2 both count as relevant for binary metrics.

- precision counts hits divided by five, including missing slots as misses.
- pool_recall divides hits by all relevant papers in the judged pool. Relevant papers outside the pool are unknown. This can overestimate corpus recall.
- rr averages reciprocal first relevant rank (MRR@5), with zero for no hit.
- ap averages precision at hit positions divided by min(5, relevant papers in pool) per query. The summary gives pooled MAP@5.
- ndcg uses gain 2^grade minus 1 and log base 2 discount, normalized by the best ordering of the pool.
- For queries without a judged positive, recall, AP and nDCG are undefined and excluded. Precision and RR retain zero. Check positive_queries against queries. A whole split with no positives stops the report.
- ms is wall time in milliseconds for one engine.search call after warmup. median_ms aggregates across queries. Milestone 7 computes both score types in every mode. These timings describe that implementation, so avoid drawing conclusions about standalone algorithm speed.

Ten questions are a pilot. Broaden the query set and obtain independent judgments before making strong generalization claims. This evaluation covers query retrieval only. Similar-paper recommendation quality needs separate paper-to-paper judgments.
