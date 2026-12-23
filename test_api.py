import pytest
from fastapi.testclient import TestClient

from main import app


client = TestClient(app)


@pytest.fixture
def sample_payload():
    return {
        "age": 37,
        "workclass": "Private",
        "fnlgt": 178356,
        "education": "HS-grad",
        "education-num": 10,
        "marital-status": "Married-civ-spouse",
        "occupation": "Prof-specialty",
        "relationship": "Husband",
        "race": "White",
        "sex": "Male",
        "capital-gain": 0,
        "capital-loss": 0,
        "hours-per-week": 40,
        "native-country": "United-States",
    }


def test_get_root():
    """Verify the welcome endpoint."""
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Welcome to the Census Income Prediction API!"
    }


def test_post_inference(sample_payload):
    """Verify successful model inference."""
    response = client.post("/data/", json=sample_payload)

    assert response.status_code == 200
    assert response.json()["result"] in {"<=50K", ">50K"}


def test_missing_feature(sample_payload):
    """Verify missing required fields are rejected."""
    del sample_payload["age"]

    response = client.post("/data/", json=sample_payload)

    assert response.status_code == 422


def test_invalid_feature_type(sample_payload):
    """Verify invalid input types are rejected."""
    sample_payload["age"] = "invalid"

    response = client.post("/data/", json=sample_payload)

    assert response.status_code == 422
