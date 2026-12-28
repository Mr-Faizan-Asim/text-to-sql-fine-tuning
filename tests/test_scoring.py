import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from common import extract_sql, has_outer_order, load_jsonl, run_sql, same_result
from robustness import lenient

DB = "CREATE TABLE t(a INT, b REAL); INSERT INTO t VALUES (1, 2.0), (2, 3.5), (3, NULL);"
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def test_queries_can_read_but_not_write():
    assert run_sql(DB, "SELECT a FROM t")[0] == [(1,), (2,), (3,)]
    assert run_sql(DB, "DELETE FROM t")[1]
    assert run_sql(DB, "not sql")[1]


def test_endless_query_is_stopped():
    q = "WITH RECURSIVE x(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM x) SELECT count(*) FROM x"
    assert "interrupted" in run_sql(DB, q, timeout=0.3)[1]


def test_row_order_matters_only_with_order_by():
    assert same_result("SELECT a", [(1,), (2,)], [(2,), (1,)])
    assert not same_result("SELECT a ORDER BY 1", [(1,), (2,)], [(2,), (1,)])
    assert not has_outer_order("SELECT ROW_NUMBER() OVER (ORDER BY a) FROM t")


def test_duplicate_rows_count():
    assert not same_result("SELECT a", [(1,)], [(1,), (1,)])


def test_sql_is_found_inside_chatty_replies():
    assert extract_sql("Sure, here it is with a join:\n```sql\nSELECT 1;\n```\nDone") == "SELECT 1"
    assert extract_sql("Here is the query with sums: SELECT a FROM t; done") == "SELECT a FROM t"
    assert extract_sql("WITH x AS (SELECT 1) SELECT * FROM x") == "WITH x AS (SELECT 1) SELECT * FROM x"


def test_lenient_score_allows_extra_columns_only():
    assert lenient("SELECT x", [(1,), (2,)], [("a", 2), ("b", 1)])
    assert not lenient("SELECT x", [(1, "a"), (2, "b")], [(1, "b", 0), (2, "a", 0)])
    assert not lenient("SELECT x", [(1, "a")], [(1,)])


def test_published_scores_match_the_saved_answers():
    """Re-run every saved answer for the headline model and compare with the published number."""
    test = {e["id"]: e for e in load_jsonl(os.path.join(RESULTS, "test.jsonl"))}
    correct = 0
    for r in load_jsonl(os.path.join(RESULTS, "runs", "Qwen2.5-Coder-0.5B", "fine_tuned.jsonl")):
        e = test[r["id"]]
        gold, _ = run_sql(e["context"], e["sql"])
        rows, err = run_sql(e["context"], extract_sql(r["reply"]))
        correct += err is None and same_result(e["sql"], gold, rows)
    assert (len(test), correct) == (2000, 1491)
