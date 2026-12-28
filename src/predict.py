"""Ask the fine-tuned model a question about a database.

python src/predict.py --adapter runs/Qwen2.5-Coder-0.5B/adapter --schema examples/shop.sql \
    --question "Which customer spent the most?"
"""
import argparse, json, os, sqlite3
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from common import extract_sql, generate, run_sql


def quote(v):
    if v is None:
        return "NULL"
    if isinstance(v, (int, float)):
        return repr(v)
    return "'" + str(v).replace("'", "''") + "'"


def describe(path, rows=3):
    """Schema of a SQLite file plus a few sample rows, in the form the model was trained on."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    out = []
    for name, sql in con.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'").fetchall():
        out.append(sql + ";")
        sample = con.execute(f'SELECT * FROM "{name}" LIMIT ?', (rows,)).fetchall()
        if sample:
            out.append(f"INSERT INTO {name} VALUES " + ", ".join("(" + ", ".join(map(quote, r)) + ")" for r in sample) + ";")
    con.close()
    return "\n".join(out)


def run_on_file(path, sql):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)       # read only, whatever the model writes
    try:
        return con.execute(sql).fetchmany(50), None
    except sqlite3.Error as e:
        return None, str(e)
    finally:
        con.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--schema", help="a .sql file with CREATE TABLE and INSERT statements")
    src.add_argument("--db", help="a SQLite database file, opened read only")
    ap.add_argument("--question", action="append", required=True, help="repeat for several questions")
    a = ap.parse_args()

    base = json.load(open(os.path.join(a.adapter, "adapter_config.json")))["base_model_name_or_path"]
    cuda = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(a.adapter)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16 if cuda else torch.float32)
    model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload().eval().to("cuda" if cuda else "cpu")

    context = open(a.schema).read().strip() if a.schema else describe(a.db)
    replies, _ = generate(model, tok, [dict(context=context, question=q) for q in a.question], log=lambda *_: None)
    for q, r in zip(a.question, replies):
        sql = extract_sql(r)
        rows, err = run_sql(context, sql) if a.schema else run_on_file(a.db, sql)
        print(f"\nQuestion: {q}\nSQL:      {sql}\nResult:   {rows if err is None else err}")
