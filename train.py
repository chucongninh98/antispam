"""So sánh SVM, RF, Bi-GRU: chọn theo macro-F1 trên dev, báo cáo trên test. Đăng ký mô hình vào MLflow Registry."""
import json, os, sqlite3, time, joblib, mlflow, mlflow.sklearn, numpy as np, pandas as pd, torch
from torch import nn
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
from common import clean

def load(split):
    d = pd.read_csv(f"data/{split}.csv").dropna()
    if split == "train" and os.path.exists("data/feedback.db"):
        with sqlite3.connect("data/feedback.db") as c:
            fb = pd.read_sql("select text,label from feedback", c)
        fb["text"] = fb.text.map(clean); d = pd.concat([d, fb])
    return d

def scores(y, p):
    return {"f1": f1_score(y, p, average="macro"), "acc": accuracy_score(y, p)}

class BiGRU(nn.Module):
    def __init__(s, v, k):
        super().__init__(); s.e = nn.Embedding(v, 100, padding_idx=0)
        s.g = nn.GRU(100, 64, batch_first=True, bidirectional=True); s.d = nn.Dropout(.3); s.o = nn.Linear(128, k)
    def forward(s, x):
        p = nn.utils.rnn.pack_padded_sequence(s.e(x), (x != 0).sum(1).clamp(min=1), batch_first=True, enforce_sorted=False)
        return s.o(s.d(torch.cat(tuple(s.g(p)[1]), 1)))

def bigru(tr, dv, te, labels, epochs=5):
    torch.manual_seed(42)
    words = Counter(w for t in tr.text for w in t.split())
    vocab = {w: i + 2 for i, (w, n) in enumerate(words.most_common(20000)) if n > 1}
    def enc(ts):
        x = torch.zeros(len(ts), 60, dtype=torch.long)
        for i, t in enumerate(ts):
            ids = [vocab.get(w, 1) for w in t.split()][:60]; x[i, :len(ids)] = torch.tensor(ids)
        return x
    X, y = enc(tr.text), torch.tensor([labels.index(l) for l in tr.label])
    w = (len(y) / (len(labels) * torch.bincount(y).float())).sqrt()
    m = BiGRU(20002, len(labels)); opt = torch.optim.Adam(m.parameters(), 2e-3); best = None
    def pred(d):
        m.eval(); t0 = time.time()
        with torch.no_grad(): p = [labels[i] for b in enc(d.text).split(256) for i in m(b).argmax(1)]
        return p, (time.time() - t0) / len(d) * 1000
    for ep in range(epochs):
        m.train()
        for i in torch.randperm(len(y)).split(64):
            opt.zero_grad(); nn.functional.cross_entropy(m(X[i]), y[i], w).backward(); opt.step()
        s = scores(dv.label, pred(dv)[0]); print("bigru epoch", ep + 1, round(s["f1"], 4), flush=True)
        if best is None or s["f1"] > best[0]: best = (s["f1"], {k: v.clone() for k, v in m.state_dict().items()})
    m.load_state_dict(best[1]); p, ms = pred(te)
    return best[0], p, ms

if __name__ == "__main__":
    tr, dv, te = load("train"), load("dev"), load("test"); labels = sorted(tr.label.unique())
    mlflow.set_tracking_uri("sqlite:///mlflow.db"); mlflow.set_experiment("antispam")
    os.makedirs("artifacts", exist_ok=True); res, preds, models = {}, {}, {}
    for name, clf in [("SVM", LinearSVC(C=0.5, class_weight="balanced")),
                      ("Random Forest", RandomForestClassifier(100, class_weight="balanced", min_samples_leaf=2, random_state=42)),
                      ("Bi-GRU", None)]:
        t0 = time.time()
        with mlflow.start_run(run_name=name):
            if clf is None:
                dev_f1, p, ms = bigru(tr, dv, te, labels)
            else:
                m = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)), ("clf", clf)]).fit(tr.text, tr.label)
                dev_f1 = scores(dv.label, m.predict(dv.text))["f1"]
                t1 = time.time(); p = m.predict(te.text); ms = (time.time() - t1) / len(te) * 1000
                models[name] = m
            res[name] = {"dev_f1": dev_f1, **scores(te.label, p), "ms": ms, "train_s": time.time() - t0}
            preds[name] = p; mlflow.log_metrics(res[name]); print(name, res[name], flush=True)
    best = max(models, key=lambda n: res[n]["dev_f1"])  # mô hình phục vụ: tốt nhất trong nhóm sklearn
    joblib.dump(models[best], "artifacts/model.joblib")
    with mlflow.start_run(run_name="register"):
        mlflow.sklearn.log_model(models[best], name="model", registered_model_name="antispam", serialization_format="cloudpickle")
    json.dump({"results": res, "served": best, "labels": labels,
               "report": {n: classification_report(te.label, p, output_dict=True) for n, p in preds.items()},
               "cm": confusion_matrix(te.label, preds[best], labels=labels).tolist(),
               "vihsd_f1": {n: f1_score(te.label[te.source == "vihsd"], np.array(p)[te.source == "vihsd"], average="macro", labels=["clean", "offensive", "hate"]) for n, p in preds.items()},
               "dist": {s: d.label.value_counts().to_dict() for s, d in [("train", tr), ("dev", dv), ("test", te)]}},
              open("artifacts/metrics.json", "w"), indent=1)
    print("served:", best)
