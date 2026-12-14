from fastapi.testclient import TestClient
from api import app
def test_predict():
    r = TestClient(app).post("/predict", json={"text": "vay tien nhanh"})
    assert r.status_code == 200 and "label" in r.json()
