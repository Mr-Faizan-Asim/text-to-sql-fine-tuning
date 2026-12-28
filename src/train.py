"""Baseline eval, LoRA fine-tune, final eval for one model on one GPU."""
import argparse, gc, json, math, os, random, time
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, PeftModel, get_peft_model
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--bs", type=int, default=16, help="rows per optimiser step")
ap.add_argument("--micro_tokens", type=int, default=3072, help="tokens per forward pass; larger batches are split")
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--r", type=int, default=16)
ap.add_argument("--max_len", type=int, default=512)
ap.add_argument("--eval_every", type=int, default=250)
ap.add_argument("--gen_bs", type=int, default=32)
ap.add_argument("--limit", type=int, default=0, help="smoke test: use only this many rows per split")
a = ap.parse_args()

random.seed(42); torch.manual_seed(42)
cuda = torch.cuda.is_available()
dev = "cuda" if cuda else "cpu"
dtype = torch.float16 if cuda else torch.float32
out = f"runs/{a.name}"; os.makedirs(out, exist_ok=True)
T0 = time.time()


def log(*x):
    print(f"[{a.name} {(time.time() - T0) / 60:6.1f}m]", *x, flush=True)


tok = AutoTokenizer.from_pretrained(a.model)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token


def fresh():
    try:
        m = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype, attn_implementation="sdpa")
    except TypeError:                               # older transformers releases
        m = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype, attn_implementation="sdpa")
    return m.to(dev).eval()


train, val, test, shots = (load_jsonl(f"{s}.jsonl") for s in ("train", "val", "test", "shots"))
if a.limit:
    train, val, test = train[:a.limit], val[:a.limit // 4], test[:a.limit // 4]

res = dict(model=a.model, name=a.name, args=vars(a))
model = fresh()
res["total_params"] = sum(p.numel() for p in model.parameters())


def evaluate(m, tag, sh=()):
    replies, secs = generate(m, tok, test, sh, a.gen_bs, log=log)
    s, recs = score(test, replies)
    s["gen_seconds"] = round(secs, 1)
    res[tag] = s
    save_jsonl(f"{out}/{tag}.jsonl", [dict(r, reply=x) for r, x in zip(recs, replies)])
    log(tag, {k: round(v, 4) for k, v in s.items()})


log("baseline, no examples in the prompt"); evaluate(model, "base_zero_shot")
log("baseline, worked examples in the prompt"); evaluate(model, "base_few_shot", shots)


def encode(ex):
    p = tok(prompt_text(tok, ex), add_special_tokens=False)["input_ids"]
    y = tok(ex["sql"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return p + y, len(p)


enc_train = [e for e in map(encode, train) if len(e[0]) <= a.max_len]
enc_val = [e for e in map(encode, val) if len(e[0]) <= a.max_len]
res["train_used"], res["train_too_long"] = len(enc_train), len(train) - len(enc_train)
log(f"training rows {len(enc_train)}, dropped as too long {res['train_too_long']}")


def collate(batch):
    L = max(len(x) for x, _ in batch)
    ids = torch.full((len(batch), L), tok.pad_token_id); att = torch.zeros(len(batch), L, dtype=torch.long)
    lab = torch.full((len(batch), L), -100)
    for i, (x, n) in enumerate(batch):
        t = torch.tensor(x); ids[i, :len(x)] = t; att[i, :len(x)] = 1; lab[i, n:len(x)] = t[n:]
    return ids.to(dev), att.to(dev), lab.to(dev)


def batches(data, epoch):
    """Shuffle, then group similar lengths together so little time is spent on padding."""
    r = random.Random(1000 + epoch); idx = list(range(len(data))); r.shuffle(idx); bs = []
    for s in range(0, len(idx), a.bs * 25):
        chunk = sorted(idx[s:s + a.bs * 25], key=lambda i: len(data[i][0]))
        bs += [chunk[j:j + a.bs] for j in range(0, len(chunk), a.bs)]
    r.shuffle(bs)
    return bs


def micro(rows):
    """Split one batch into pieces that fit in GPU memory. Gradients are summed, so the result is the same."""
    out, cur = [], []
    for e in sorted(rows, key=lambda e: len(e[0])):
        if cur and (len(cur) + 1) * len(e[0]) > a.micro_tokens:
            out.append(cur); cur = []
        cur.append(e)
    return out + [cur]


def loss_sum(m, batch):
    """Cross entropy on the SQL tokens only. The output layer runs on just those positions."""
    ids, att, lab = collate(batch)
    core = m.get_base_model()
    h = core.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]
    y = lab[:, 1:]; keep = y != -100
    logits = core.lm_head(h[keep])
    return F.cross_entropy(logits.float(), y[keep], reduction="sum"), int(keep.sum())


cfg = LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, cfg)
for mod in model.modules():                         # keep one 16-bit copy of each layer input, not a 32-bit extra
    if hasattr(mod, "cast_input_dtype_enabled"):
        mod.cast_input_dtype_enabled = False
params = [p for p in model.parameters() if p.requires_grad]
for p in params:
    p.data = p.data.float()
res["trainable_params"] = sum(p.numel() for p in params)
log(f"trainable {res['trainable_params']:,} of {res['total_params']:,}")

opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
steps_per_epoch = len(batches(enc_train, 0))
total = max(1, int(steps_per_epoch * a.epochs)); warm = max(1, int(0.05 * total))
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: (s + 1) / warm if s < warm else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
scaler = torch.amp.GradScaler("cuda", enabled=cuda)
amp = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=cuda)


@torch.no_grad()
def val_loss():
    model.eval(); t = n = 0
    for i in range(0, len(enc_val), 8):
        with amp():
            l, k = loss_sum(model, enc_val[i:i + 8])
        t += l.item(); n += k
    model.train(); return t / n


def probe():
    """Try the longest batch first, so an out-of-memory error shows up now and not an hour in."""
    longest = sorted(enc_train, key=lambda e: -len(e[0]))[:a.bs]
    try:
        for b in micro(longest):
            with amp():
                l, k = loss_sum(model, b)
            (l / k * 1e-3).backward()
        return True
    except torch.cuda.OutOfMemoryError:
        return False


model.train()
if cuda:
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
while not probe():
    opt.zero_grad(set_to_none=True); gc.collect(); torch.cuda.empty_cache()
    a.micro_tokens //= 2
    log(f"longest batch did not fit, splitting to {a.micro_tokens} tokens")
    assert a.micro_tokens >= a.max_len, "not enough GPU memory for a single row"
opt.zero_grad(set_to_none=True)
if cuda:
    log(f"longest batch fits at {a.micro_tokens} tokens, peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")

hist, best, step, seen_tok, t_train = [], float("inf"), 0, 0, time.time()
v = val_loss(); hist.append(dict(step=0, val=v)); log(f"step 0/{total} val {v:.4f}")
run_l = run_n = 0
model.train(); epoch = 0
while step < total:
    bl = batches(enc_train, epoch); epoch += 1
    for idx in bl:
        if step >= total:
            break
        rows = [enc_train[i] for i in idx]
        ntok = sum(len(x) - n for x, n in rows)
        for b in micro(rows):
            with amp():
                l, k = loss_sum(model, b)
            scaler.scale(l / ntok).backward()
            run_l += l.item(); run_n += k; seen_tok += sum(len(x) for x, _ in b)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
        if step % 25 == 0 or step == total:
            tr = run_l / max(run_n, 1); run_l = run_n = 0
            hist.append(dict(step=step, train=tr))
            assert math.isfinite(tr), "training loss is not finite"
            if step % 100 == 0 or step == total:
                el = time.time() - t_train
                log(f"step {step}/{total} train {tr:.4f} {seen_tok / el:.0f} tok/s, about {el / step * (total - step) / 60:.0f} min left")
        if step % a.eval_every == 0 or step == total:
            v = val_loss(); hist.append(dict(step=step, val=v)); log(f"step {step} val {v:.4f}")
            if v < best:
                best = v; res["best_step"] = step; model.save_pretrained(f"{out}/adapter")
res.update(best_val=best, train_minutes=round((time.time() - t_train) / 60, 1), steps=total,
           peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None)
json.dump(hist, open(f"{out}/history.json", "w"))
tok.save_pretrained(f"{out}/adapter")

# Reload the best adapter from disk, so the scored model is exactly the saved one.
del model, opt, params
if cuda:
    torch.cuda.empty_cache()
model = PeftModel.from_pretrained(fresh(), f"{out}/adapter").merge_and_unload().eval()
log("fine-tuned model"); evaluate(model, "fine_tuned")
res["total_minutes"] = round((time.time() - T0) / 60, 1)
json.dump(res, open(f"{out}/results.json", "w"), indent=2)
log("done")
