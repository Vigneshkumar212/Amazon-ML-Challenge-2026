"""Generates ce_score_v8.ipynb (the Colab notebook for the fine-tuned cross-encoder matcher).
Run:  python code/business_entity_resolution/colab/make_notebook.py
"""
import json
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n")})


md("""
# v8 scoring-only run — reuses the fine-tuned cross-encoder saved on Drive

Fine-tunes **intfloat/multilingual-e5-small** (MIT licence, ~118M params) as a pair classifier on
the provided training pairs only, then scores validation/stage-2 pairs and test pairs.
The scores become one extra feature in the stage-2 LightGBM. No external data, no API calls.

**Before running:** Runtime → Change runtime type → **L4 GPU**, **High-RAM on**.
Upload the folder `ce_export_v8/` (4 parquet files) into `My Drive/ce_export/` (next to `ce_model/`).
Run all cells top to bottom. Every step saves to Drive and **resumes** if the session disconnects —
just reconnect and run all cells again.

Output to download when done: `My Drive/ce_export/scores_v8/`.
""")

code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
import torch, transformers, os, time, math, glob, shutil
print('torch', torch.__version__, '| transformers', transformers.__version__, '| cuda', torch.cuda.is_available())
os.environ['TOKENIZERS_PARALLELISM'] = 'true'
""")

code("""
from google.colab import drive
drive.mount('/content/drive')
BASE = '/content/drive/MyDrive/ce_export'          # folder you uploaded
OUT = BASE + '/scores_v8'                             # results (download this folder at the end)
CKPT = BASE + '/ce_model'                          # fine-tuned model is saved here
os.makedirs(OUT, exist_ok=True)
LOCAL = '/content/data'
os.makedirs(LOCAL, exist_ok=True)
for f in ['records_v8_train', 'records_v8_test', 'ce_v8_train_pairs', 'ce_v8_test_pairs']:
    if not os.path.exists(f'{LOCAL}/{f}.parquet'):
        shutil.copy(f'{BASE}/ce_export_v8/{f}.parquet', f'{LOCAL}/{f}.parquet')   # local disk is faster than Drive
print(sorted(os.listdir(LOCAL)))
""")

md("## Settings\n`PART_MOD`/`PART_REM` let you split test scoring across **two** Colab sessions "
   "(session A: `PART_REM=0`, session B: `PART_REM=1`, both `PART_MOD=2`) — only after training is done.")

code("""
MODEL = 'intfloat/multilingual-e5-small'
MAX_LEN = 128            # tokens per pair (name | address  [SEP]  name | address)
MAX_CHARS = 220          # pre-truncate each record's text
TRAIN_PAIRS = 3_000_000  # fine-tuning sample (from ce_train_pairs, 5M available)
HOLDOUT_Q = 0.01         # share of training queries held out to check the fine-tuned model
BATCH_TRAIN = 256
BATCH_INFER = 1024
LR = 5e-5
CHUNK = 1_000_000        # pairs per saved inference part (resume granularity)
PART_MOD, PART_REM = 1, 0
SEED = 42
torch.manual_seed(SEED)
""")

code("""
import pandas as pd, numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
tok = AutoTokenizer.from_pretrained(MODEL)

def load_text(path):
    r = pd.read_parquet(path)
    return dict(zip(r.entity_id.values, r.text.str.slice(0, MAX_CHARS).values))

def encode(df, text):
    \"\"\"Tokenise (query text, S1 text) pairs -> list of token-id lists (fast Rust tokenizer, batched).\"\"\"
    ids = []
    for i in range(0, len(df), 50_000):
        c = df.iloc[i:i + 50_000]
        enc = tok([text[q] for q in c.qid.values], [text[s] for s in c.s1.values],
                  truncation=True, max_length=MAX_LEN)
        ids.extend(enc['input_ids'])
    return ids

PAD = tok.pad_token_id
def collate(batch_ids):
    L = max(len(x) for x in batch_ids)
    arr = np.full((len(batch_ids), L), PAD, dtype=np.int64)
    for i, x in enumerate(batch_ids):
        arr[i, :len(x)] = x
    ids = torch.from_numpy(arr)
    return ids, (ids != PAD).long()

def length_batches(lengths, bs, shuffle, rng=None):
    \"\"\"Group similar lengths into the same batch (less padding = faster).\"\"\"
    order = np.argsort(lengths, kind='stable')
    batches = [order[i:i + bs] for i in range(0, len(order), bs)]
    if shuffle:
        rng.shuffle(batches)
    return batches
""")

md("## 1. Fine-tune (skipped automatically if a finished model is already on Drive)")

code("""
done_flag = CKPT + '/DONE'
if os.path.exists(done_flag):
    print('fine-tuned model found on Drive — skipping training')
elif True:
    raise SystemExit('ce_model/DONE not found on Drive - this notebook only scores with the saved model')
else:
    text_tr = load_text(f'{LOCAL}/records_train.parquet')
    pairs = pd.read_parquet(f'{LOCAL}/ce_train_pairs.parquet')
    qh = pd.util.hash_array(pairs.qid.values) % 1000
    hold = pairs[qh < HOLDOUT_Q * 1000]
    train = pairs[qh >= HOLDOUT_Q * 1000]
    train = train.sample(n=min(TRAIN_PAIRS, len(train)), random_state=SEED)
    print(f'train {len(train):,} pairs ({train.y.mean():.3f} pos) | holdout {len(hold):,}')
    t = time.time(); tr_ids = encode(train, text_tr); ho_ids = encode(hold, text_tr)
    print(f'tokenised in {time.time() - t:.0f}s')
    y_tr = train.y.values.astype(np.float32); y_ho = hold.y.values.astype(np.float32)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=1).cuda()
    rng = np.random.default_rng(SEED)
    batches = length_batches(np.array([len(x) for x in tr_ids]), BATCH_TRAIN, True, rng)
    steps = len(batches)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.05 * steps), steps)
    lossf = torch.nn.BCEWithLogitsLoss()
    model.train(); t = time.time(); run = 0.0
    for step, b in enumerate(batches):
        ids, att = collate([tr_ids[i] for i in b])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logit = model(input_ids=ids.cuda(non_blocking=True), attention_mask=att.cuda(non_blocking=True)).logits.squeeze(-1)
        loss = lossf(logit.float(), torch.from_numpy(y_tr[b]).cuda())
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        run = 0.98 * run + 0.02 * loss.item()
        if step % 500 == 0:
            el = time.time() - t
            print(f'step {step}/{steps}  loss {run:.4f}  {el/60:.1f} min  eta {(steps-step)*el/max(step,1)/60:.1f} min')
    model.save_pretrained(CKPT); tok.save_pretrained(CKPT)
    # holdout check
    model.eval(); preds = np.zeros(len(ho_ids), dtype=np.float32)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for b in length_batches(np.array([len(x) for x in ho_ids]), BATCH_INFER, False):
            ids, att = collate([ho_ids[i] for i in b])
            preds[b] = torch.sigmoid(model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits.float().squeeze(-1)).cpu().numpy()
    from sklearn.metrics import roc_auc_score, log_loss
    print(f'HOLDOUT  AUC {roc_auc_score(y_ho, preds):.4f}  logloss {log_loss(y_ho, np.clip(preds,1e-6,1-1e-6)):.4f}')
    open(done_flag, 'w').write('ok')
    del tr_ids, text_tr
""")

md("## 2. Score pairs (resumable — each 1M-pair part is saved to Drive)")

code("""
model = AutoModelForSequenceClassification.from_pretrained(CKPT).cuda().eval()

def score_file(name, records):
    pairs = pd.read_parquet(f'{LOCAL}/{name}.parquet')
    n_parts = math.ceil(len(pairs) / CHUNK)
    todo = [k for k in range(n_parts) if k % PART_MOD == PART_REM and not os.path.exists(f'{OUT}/{name}_part{k:03d}.parquet')]
    print(f'{name}: {len(pairs):,} pairs, {n_parts} parts, {len(todo)} to do')
    if not todo:
        return
    text = load_text(f'{LOCAL}/{records}.parquet')
    for k in todo:
        t = time.time()
        c = pairs.iloc[k * CHUNK:(k + 1) * CHUNK]
        ids = encode(c, text)
        out = np.zeros(len(ids), dtype=np.float32)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            for b in length_batches(np.array([len(x) for x in ids]), BATCH_INFER, False):
                i, a = collate([ids[j] for j in b])
                out[b] = torch.sigmoid(model(input_ids=i.cuda(non_blocking=True), attention_mask=a.cuda(non_blocking=True)).logits.float().squeeze(-1)).cpu().numpy()
        pd.DataFrame({'qid': c.qid.values, 's1': c.s1.values, 'ce': out}).to_parquet(f'{OUT}/{name}_part{k:03d}.parquet', index=False)
        print(f'  part {k+1}/{n_parts} done in {time.time()-t:.0f}s ({len(c)/(time.time()-t):,.0f} pairs/s)')

score_file('ce_v8_train_pairs', 'records_v8_train')
score_file('ce_v8_test_pairs', 'records_v8_test')
print('ALL DONE — download', OUT)
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
for c in nb["cells"]:
    c["source"] = [line + "\n" for line in c["source"].split("\n")]
    c["source"][-1] = c["source"][-1].rstrip("\n")
out = Path(__file__).with_name("ce_score_v8.ipynb")
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out)
