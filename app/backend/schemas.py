
from pydantic import BaseModel, Field, ConfigDict
from typing import Union


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: dict[str, Union[float, str, None]] = Field(
        ...,
        description="Sensor and operational feature values"
    )


class PredictionResponse(BaseModel):
    prediction: Union[int, str]
    prediction_label: str
    failure_probability: float | None = None
    message: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    transformer_loaded: bool
