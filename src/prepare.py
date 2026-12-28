"""Filter the raw dataset to questions whose reference SQL really runs, and split it."""
import argparse, json, random
from multiprocessing import Pool
from common import *


def check(row):
    ex = dict(id=row["id"], domain=row["domain"], complexity=row["sql_complexity"],
              context=row["sql_context"].strip(), question=clean_ws(row["sql_prompt"]),
              sql=clean_ws(row["sql"]).rstrip("; "))
    if not is_select(ex["sql"]):
        return "not a SELECT", None
    if ";" in ex["sql"]:
        return "multiple statements", None
    rows, err = run_sql(ex["context"], ex["sql"])
    if err:
        return "does not run in SQLite", None
    if not rows or all(c is None for r in rows for c in r):
        return "empty result", None
    return "kept", ex


def filt(rows, workers):
    with Pool(workers) as p:
        res = p.map(check, rows, chunksize=200)
    return [e for s, e in res if e], dict(Counter(s for s, _ in res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=16000)
    ap.add_argument("--val", type=int, default=400)
    ap.add_argument("--test", type=int, default=2000)
    ap.add_argument("--raw", default="gretelai/synthetic_text_to_sql")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from datasets import load_dataset
    raw = load_dataset(a.raw)
    test, st_test = filt(list(raw["test"]), a.workers)
    train, st_train = filt(list(raw["train"]), a.workers)

    # Leakage guard: no question or schema from the test pool may appear in training.
    tq, tc = {key(e["question"]) for e in test}, {key(e["context"]) for e in test}
    before = len(train)
    train = [e for e in train if key(e["question"]) not in tq and key(e["context"]) not in tc]
    leaked = before - len(train)
    seen, uniq = set(), []
    for e in train:
        k = (key(e["question"]), key(e["context"]))
        if k not in seen:
            seen.add(k); uniq.append(e)
    seen, utest = set(), []
    for e in test:
        k = (key(e["question"]), key(e["context"]))
        if k not in seen:
            seen.add(k); utest.append(e)
    rng = random.Random(42)
    rng.shuffle(uniq); rng.shuffle(utest)
    shots = [e for e in uniq if len(e["context"]) < 500 and e["complexity"] in ("aggregation", "single join", "subqueries")]
    picked, kinds = [], set()
    for e in shots:
        if e["complexity"] not in kinds:
            kinds.add(e["complexity"]); picked.append(e)
    picked_ids = {e["id"] for e in picked}
    uniq = [e for e in uniq if e["id"] not in picked_ids]
    val, tr, te = uniq[:a.val], uniq[a.val:a.val + a.train], utest[:a.test]
    save_jsonl("train.jsonl", tr); save_jsonl("val.jsonl", val)
    save_jsonl("test.jsonl", te); save_jsonl("shots.jsonl", picked)
    info = dict(raw_train=len(raw["train"]), raw_test=len(raw["test"]), train_filter=st_train,
                test_filter=st_test, removed_for_overlap_with_test=leaked, usable_train=len(uniq),
                usable_test=len(utest), train=len(tr), val=len(val), test=len(te), shots=len(picked))
    json.dump(info, open("data_report.json", "w"), indent=2)
    print(json.dumps(info, indent=2))
