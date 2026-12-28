"""Two checks on the headline number.
1. Lenient score: also accept answers that hold every expected column plus extra ones.
2. Similarity: is the gain still there on questions unlike anything in training?"""
import itertools, json, sys
from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from common import *
from common import _norm

TAGS = ["base_zero_shot", "base_few_shot", "fine_tuned"]


def lenient(gold_sql, gold, pred):
    if same_result(gold_sql, gold, pred):
        return True
    g, p = _norm(gold), _norm(pred)
    if not p or len(g) != len(p) or len(p[0]) <= len(g[0]):
        return False
    ordered = has_outer_order(gold_sql)
    form = (lambda x: list(x)) if ordered else Counter
    cols = [[j for j in range(len(p[0])) if form([r[j] for r in p]) == form([r[i] for r in g])] for i in range(len(g[0]))]
    for pick in itertools.islice(itertools.product(*cols), 500):
        if len(set(pick)) == len(pick) and form([tuple(r[j] for j in pick) for r in p]) == form(g):
            return True
    return False


if __name__ == "__main__":
    test, train = load_jsonl("test.jsonl"), load_jsonl("train.jsonl")
    v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit([e["question"] for e in train])
    A, B = v.transform([e["question"] for e in test]), v.transform([e["question"] for e in train])
    sim = np.concatenate([(A[i:i + 200] @ B.T).max(axis=1).toarray().ravel() for i in range(0, A.shape[0], 200)])
    gold = [run_sql(e["context"], e["sql"])[0] for e in test]
    bins = [("very similar, 0.8 or more", sim >= .8), ("0.6 to 0.8", (sim >= .6) & (sim < .8)),
            ("0.4 to 0.6", (sim >= .4) & (sim < .6)), ("least similar, under 0.4", sim < .4)]
    out = {}
    for name in sys.argv[1:]:
        S, L = {}, {}
        for t in TAGS:
            P = load_jsonl(f"runs/{name}/{t}.jsonl")
            assert [r["id"] for r in P] == [e["id"] for e in test]
            S[t] = np.array([r["correct"] for r in P])
            L[t] = np.array([bool(r["valid"] and lenient(e["sql"], g, run_sql(e["context"], r["pred"])[0] or []))
                             for r, e, g in zip(P, test, gold)])
        out[name] = {"strict": {t: round(float(100 * S[t].mean()), 1) for t in TAGS},
                     "lenient": {t: round(float(100 * L[t].mean()), 1) for t in TAGS},
                     "by_similarity": {b: {"n": int(m.sum()), **{t: round(float(100 * S[t][m].mean()), 1) if m.any() else None for t in TAGS}}
                                       for b, m in bins}}
        print("\n" + name)
        for k in ("strict", "lenient"):
            print("  ", k.ljust(8), out[name][k])
        for b, d in out[name]["by_similarity"].items():
            print("  ", b.ljust(26), d)
    json.dump(out, open("robustness.json", "w"), indent=2)
