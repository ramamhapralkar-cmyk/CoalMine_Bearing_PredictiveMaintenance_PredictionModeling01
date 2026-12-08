
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "models"

MODEL_PATH = MODEL_DIR / "best_model.pkl"
TRANSFORMER_PATH = MODEL_DIR / "transformer.pkl"

API_TITLE = "Coal Mine Predictive Maintenance API"
API_VERSION = "1.0.0"

API_HOST = "127.0.0.1"
API_PORT = 8000

API_BASE_URL = f"http://{API_HOST}:{API_PORT}"
