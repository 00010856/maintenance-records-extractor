from fastapi.testclient import TestClient

from mrex.api import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_extract_text_document():
    body = b"Work Order No: WO-5521\nAsset ID: GEN-0088\nStatus: Completed\nTechnician: Ana Costa\n"
    r = client.post("/extract", files={"file": ("wo.txt", body, "text/plain")})
    assert r.status_code == 200
    data = r.json()
    assert data["source"] == "wo.txt"
    assert data["record"]["work_order_number"] == "WO-5521"


def test_rejects_unknown_type():
    r = client.post("/extract", files={"file": ("x.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 415
