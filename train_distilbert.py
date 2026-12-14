"""Chạy trên Colab GPU: pip install transformers torch; python prepare.py; python train_distilbert.py"""
import time, torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from train import load, scores
N = "distilbert-base-multilingual-cased"; dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)
tr, dv, te = load("train"), load("dev"), load("test"); L = sorted(tr.label.unique())
tok = AutoTokenizer.from_pretrained(N); m = AutoModelForSequenceClassification.from_pretrained(N, num_labels=len(L)).to(dev)
def dl(d, s=False):
    def col(rows):
        t, l = zip(*rows)
        return tok(list(t), padding=True, truncation=True, max_length=96, return_tensors="pt"), torch.tensor([L.index(i) for i in l])
    return DataLoader(list(zip(d.text, d.label)), 32, shuffle=s, collate_fn=col)
def pred(d):
    m.eval()
    with torch.no_grad(): return [L[i] for x, _ in dl(d) for i in m(**x.to(dev)).logits.argmax(1).cpu()]
opt = torch.optim.AdamW(m.parameters(), lr=3e-5); best = 0
for ep in range(3):
    m.train()
    for x, y in dl(tr, True):
        opt.zero_grad(); m(**x.to(dev), labels=y.to(dev)).loss.backward(); opt.step()
    f = scores(dv.label, pred(dv))["f1"]; print("epoch", ep + 1, "dev f1", f)
    if f > best: best = f; m.save_pretrained("artifacts/distilbert"); tok.save_pretrained("artifacts/distilbert")
m = AutoModelForSequenceClassification.from_pretrained("artifacts/distilbert").to(dev)
t = time.time(); p = pred(te); print("DistilBERT dev_f1", best, "test", scores(te.label, p), "ms", (time.time() - t) / len(te) * 1000)
