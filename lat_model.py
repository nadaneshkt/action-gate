# lat_model.py: p50/p95 single-row latency (tokenization + forward) for a saved gate. Writes nothing.
import json, sys, time, torch
from pathlib import Path
from transformers import AutoTokenizer
from train_encoder import Gate, encode_rows, predict_logits, MODEL_NAME
mdir = Path(sys.argv[1]); cases = sys.argv[2]
torch.set_num_threads(4)
tok = AutoTokenizer.from_pretrained(mdir / 'tokenizer')
model = Gate(); model.load_state_dict(torch.load(mdir / 'model.pt', map_location='cpu')); model.eval()
rows = [json.loads(l) for l in open(cases, encoding='utf-8-sig') if l.strip()]
dev = torch.device('cpu'); pad = tok.pad_token_id
def one(r):
    t0 = time.perf_counter()
    with torch.no_grad(): predict_logits(model, encode_rows([r], 'B', tok), pad, dev, batch_size=1)
    return (time.perf_counter() - t0) * 1000
for r in rows[:10]: one(r)                      # warm-up
ms = sorted(one(r) for _ in range(3) for r in rows)
q = lambda p: ms[min(len(ms) - 1, int(p * len(ms)))]
print(f'model={MODEL_NAME} dir={mdir.name} threads=4 batch=1 samples={len(ms)}')
print(f'p50 {q(.50):.1f} ms | p95 {q(.95):.1f} ms | p99 {q(.99):.1f} ms | max {ms[-1]:.1f} ms | limit 50 ms')
