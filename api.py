import sqlite3, joblib, json, math, pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from qdrant_client import QdrantClient, models
from fastapi import FastAPI
from pydantic import BaseModel, Field
from common import clean

app = FastAPI(title="Anti-Spam API")
model = joblib.load("artifacts/model.joblib")
# Vector DB: tìm tin vi phạm tương tự (Qdrant nhúng, trong bộ nhớ)
bad = pd.read_csv("data/train.csv").query("label != 'clean'").reset_index(drop=True)
X = model[0].transform(bad.text); svd = TruncatedSVD(100, random_state=42)
V = normalize(svd.fit_transform(X))
vdb = QdrantClient(":memory:")
vdb.create_collection("bad", vectors_config=models.VectorParams(size=100, distance=models.Distance.COSINE))
vdb.upload_collection("bad", vectors=V, payload=bad[["text", "label"]].to_dict("records"), ids=list(range(len(bad))))
ref = json.load(open("artifacts/metrics.json"))["dist"]["train"]

def db():
    c = sqlite3.connect("data/feedback.db")
    c.execute("create table if not exists log(text,label,ts default current_timestamp)")
    c.execute("create table if not exists feedback(text,label,ts default current_timestamp)")
    return c
class Msg(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
class Feedback(Msg):
    label: str

@app.post("/predict")
def predict(m: Msg):
    label = str(model.predict([clean(m.text)])[0])
    with db() as c: c.execute("insert into log(text,label) values(?,?)", (m.text, label))
    return {"label": label}
@app.post("/feedback")
def feedback(f: Feedback):
    from fastapi import HTTPException
    if f.label not in model.classes_: raise HTTPException(422, "Nhãn không hợp lệ")
    with db() as c: c.execute("insert into feedback(text,label) values(?,?)", (f.text, f.label))
    return {"ok": True}
@app.post("/similar")
def similar(m: Msg):
    v = normalize(svd.transform(model[0].transform([clean(m.text)])))[0]
    return [{"score": p.score, **p.payload} for p in vdb.query_points("bad", query=v.tolist(), limit=3).points]
def psi(log):
    """Drift của phân bố nhãn dự đoán so với tập train; > 0.2 là đáng chú ý (cần >= 100 dự đoán)."""
    n = sum(log.values())
    if n < 100: return None
    return sum((p - q) * math.log(p / q) for p, q in ((max(log.get(k, 0) / n, 1e-4), v / sum(ref.values())) for k, v in ref.items()))

@app.get("/stats")
def stats():
    with db() as c:
        log = dict(c.execute("select label,count(*) from log group by label"))
        return {"predictions": log, "drift_psi": psi(log),
                "feedback": c.execute("select count(*) from feedback").fetchone()[0], "labels": list(model.classes_)}
