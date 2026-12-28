"""Shared pieces: data filtering, SQL execution scoring, prompts, generation."""
import json, math, random, re, sqlite3, time
from collections import Counter

SYSTEM = ("You are a text-to-SQL assistant. Given a SQLite schema and a question, "
          "reply with one valid SQLite query that answers the question. "
          "Reply with the SQL only, with no explanation.")

MAX_ROWS = 5000


def run_sql(context, query, timeout=2.0):
    """Build the example's database in memory, run `query`, return (rows, error)."""
    con = sqlite3.connect(":memory:")
    con.text_factory = lambda b: b.decode("utf-8", "replace")
    deadline = time.time() + timeout
    con.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 2000)
    try:
        con.executescript(context)
        con.execute("PRAGMA query_only = ON")      # model output can read, never write
        rows = con.execute(query).fetchmany(MAX_ROWS)
        return rows, None
    except Exception as e:                          # sqlite errors, timeouts, bad unicode
        return None, f"{type(e).__name__}: {e}"
    finally:
        con.close()


def _cell(v):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        f = float(v)
        if math.isnan(f) or math.isinf(f):
            return str(f)
        return round(f, 4)
    return v


def _norm(rows):
    return [tuple(_cell(c) for c in r) for r in rows]


def has_outer_order(sql):
    """True when ORDER BY applies to the outermost query (depth 0)."""
    depth, out = 0, []
    for ch in re.sub(r"'[^']*'", "''", sql):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0:
            out.append(ch)
    return re.search(r"\border\s+by\b", "".join(out), re.I) is not None


def same_result(gold_sql, gold_rows, pred_rows):
    """Row-for-row match. Order counts only when the reference query orders its output."""
    g, p = _norm(gold_rows), _norm(pred_rows)
    if has_outer_order(gold_sql):
        return g == p
    return Counter(g) == Counter(p)


def is_select(sql):
    return re.match(r"\s*(select|with)\b", sql, re.I) is not None


def clean_ws(s):
    return re.sub(r"\s+", " ", s).strip()


def key(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def extract_sql(text):
    """Pull the query out of a reply. Lenient on purpose, so the untuned model is
    not marked down for wrapping correct SQL in markdown or adding commentary."""
    m = re.search(r"```(?:\w+)?\s*(.*?)(?:```|$)", text, re.S)
    if m and m.group(1).strip():
        text = m.group(1)
    m = (re.search(r"^\s*(select|with)\b", text, re.I | re.M)      # a line that starts a query
         or re.search(r"\bselect\b", text, re.I))                  # else the first SELECT in the text
    if m:
        text = text[m.start():]
    return text.split(";")[0].strip()


def user_msg(ex):
    return f"Schema:\n{ex['context']}\n\nQuestion: {ex['question']}"


def messages(ex, shots=()):
    msgs = [{"role": "system", "content": SYSTEM}]
    for s in shots:
        msgs += [{"role": "user", "content": user_msg(s)},
                 {"role": "assistant", "content": s["sql"]}]
    msgs.append({"role": "user", "content": user_msg(ex)})
    return msgs


def prompt_text(tok, ex, shots=()):
    return tok.apply_chat_template(messages(ex, shots), tokenize=False, add_generation_prompt=True)


def generate(model, tok, examples, shots=(), batch_size=32, max_new_tokens=256, log=print):
    import torch
    tok.padding_side = "left"
    prompts = [prompt_text(tok, e, shots) for e in examples]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [None] * len(prompts)
    t0 = time.time()
    dev = next(model.parameters()).device
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tok.pad_token_id)
        for i, g in zip(idx, gen[:, enc["input_ids"].shape[1]:]):
            out[i] = tok.decode(g, skip_special_tokens=True)
        if (b // batch_size) % 10 == 0:
            log(f"  generated {min(b + batch_size, len(order))}/{len(order)} in {time.time() - t0:.0f}s")
    return out, time.time() - t0


def score(examples, replies):
    """Execution accuracy, validity and exact match, plus one record per question."""
    recs = []
    for ex, rep in zip(examples, replies):
        pred = extract_sql(rep)
        gold_rows, gerr = run_sql(ex["context"], ex["sql"])
        assert gerr is None, gerr
        rows, err = run_sql(ex["context"], pred) if pred else (None, "empty")
        ok = err is None and same_result(ex["sql"], gold_rows, rows)
        recs.append(dict(id=ex["id"], complexity=ex["complexity"], question=ex["question"],
                         gold=ex["sql"], pred=pred, valid=err is None, correct=bool(ok), error=err,
                         exact=key(pred) == key(ex["sql"])))
    n = len(recs)
    return dict(n=n, exec_acc=sum(r["correct"] for r in recs) / n,
                valid=sum(r["valid"] for r in recs) / n,
                exact=sum(r["exact"] for r in recs) / n), recs


def load_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f]


def save_jsonl(p, rows):
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
