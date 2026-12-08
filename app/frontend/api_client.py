
import requests

from app.config import API_BASE_URL


def get_health():

    response = requests.get(
        f"{API_BASE_URL}/health",
        timeout=10
    )

    response.raise_for_status()

    return response.json()


def get_features():

    response = requests.get(
        f"{API_BASE_URL}/features",
        timeout=10
    )

    response.raise_for_status()

    return response.json()["features"]


def get_model_info():

    response = requests.get(
        f"{API_BASE_URL}/model-info",
        timeout=10
    )

    response.raise_for_status()

    return response.json()


def predict(features: dict):

    response = requests.post(
        f"{API_BASE_URL}/predict",
        json={"features": features},
        timeout=30
    )

    response.raise_for_status()

    return response.json()


def predict_batch(uploaded_file):

    response = requests.post(
        f"{API_BASE_URL}/predict-batch",
        files={
            "file": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                "text/csv"
            )
        },
        timeout=120
    )

    response.raise_for_status()

    return response.json()
