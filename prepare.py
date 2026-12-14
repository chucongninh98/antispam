"""Gộp ViHSD (UIT) + SMS spam tiếng Việt (bản dịch) -> data/{train,dev,test}.csv"""
import os, pandas as pd
os.makedirs("data", exist_ok=True)
from sklearn.model_selection import train_test_split
from common import clean
S = "https://raw.githubusercontent.com/HuynhPhong385/Vietnamese-SMS-Spam-Detection/main/data/dataset/dataset.csv"
Z = "https://raw.githubusercontent.com/sonlam1102/vihsd/main/data/vihsd.zip"
import io, zipfile, urllib.request
z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(Z).read()))
sms = pd.read_csv(S).rename(columns={"texts_vi": "text", "labels": "label"})
sms["label"] = sms.label.map({"ham": "clean", "spam": "spam"})
sms = sms.drop_duplicates("text")
a, te = train_test_split(sms, test_size=.2, stratify=sms.label, random_state=42)
tr, dv = train_test_split(a, test_size=.125, stratify=a.label, random_state=42)
seen = set()
for name, s in [("test", te), ("dev", dv), ("train", tr)]:
    h = pd.read_csv(z.open(f"vihsd/{name}.csv")).rename(columns={"free_text": "text"})
    h["label"] = h.label_id.map({0: "clean", 1: "offensive", 2: "hate"})
    d = pd.concat([h.assign(source="vihsd"), s.assign(source="sms")])[["text", "label", "source"]].dropna()
    d["text"] = d.text.map(clean)
    d = d[(d.text != "") & ~d.text.isin(seen)].drop_duplicates("text")
    seen |= set(d.text)
    d.to_csv(f"data/{name}.csv", index=False); print(name, len(d), d.label.value_counts().to_dict())
