from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from backend.main import app
from backend.inference import LIMIT
SAMPLES = Path(__file__).resolve().parents[2] / "frontend/public/samples"


@pytest.fixture(scope="module")
def api():
    with TestClient(app) as client:
        yield client


def test_metadata(api):
    assert api.get("/health").json() == {"status": "ok", "model_loaded": True}
    assert api.get("/model-info").json()["training_samples"] == 2800
    metrics = api.get("/metrics").json()
    assert sum(map(sum, metrics["confusion_matrix"])) == metrics["test_samples"] == 600
    assert api.get("/docs").is_success
    assert "/predict" in api.get("/openapi.json").json()["paths"]


@pytest.mark.parametrize(
    "path,expected",
    [("0.jpg", "Crack"), ("1.jpg", "No crack")],
)
def test_prediction(api, path, expected):
    data = (SAMPLES / path).read_bytes()
    r = api.post("/predict", files={"file": ("surface.jpg", data, "image/jpeg")})
    assert r.status_code == 200, r.text
    p = r.json()
    assert p["predicted_class"] == expected
    assert p["crack_probability"] + p["non_crack_probability"] == pytest.approx(1)
    assert p["inference_ms"] > 0
    assert p["model_version"] == api.get("/model-info").json()["version"]


@pytest.mark.parametrize(
    "mime,body,code",
    [
        ("image/jpeg", b"bad", 422),
        ("text/plain", b"bad", 415),
        ("image/png", b"x" * (LIMIT + 1), 413),
    ],
)
def test_bad_files(api, mime, body, code):
    assert (
        api.post("/predict", files={"file": ("a.jpg", body, mime)}).status_code == code
    )


def test_multiple(api):
    assert (
        api.post(
            "/predict", files=[("file", ("a", b"a")), ("file", ("b", b"b"))]
        ).status_code
        == 422
    )

