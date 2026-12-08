
from fastapi import FastAPI, HTTPException, UploadFile, File
import pandas as pd
from io import BytesIO

from app.config import API_TITLE, API_VERSION

from app.backend.schemas import (
    PredictionRequest,
    PredictionResponse,
    HealthResponse
)

from app.backend.services import (
    load_artifacts,
    predict_single,
    get_feature_metadata,
    get_model_information,
    validate_features
)


app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description="Predictive maintenance API for coal mining equipment"
)


@app.get("/")
def home():
    return {
        "message": "Coal Mine Predictive Maintenance API",
        "documentation": "/docs"
    }


@app.get("/health", response_model=HealthResponse)
def health_check():

    try:
        load_artifacts()

        return {
            "status": "healthy",
            "model_loaded": True,
            "transformer_loaded": True
        }

    except Exception as error:

        return {
            "status": f"error: {error}",
            "model_loaded": False,
            "transformer_loaded": False
        }


@app.get("/features")
def get_features():

    try:
        return {
            "features": get_feature_metadata()
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


@app.get("/model-info")
def model_info():

    try:
        return get_model_information()

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(request: PredictionRequest):

    try:
        result = predict_single(request.features)
        return result

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


@app.post("/predict-batch")
async def predict_batch(file: UploadFile = File(...)):

    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a CSV file."
        )

    try:
        contents = await file.read()

        df = pd.read_csv(BytesIO(contents))

        _, _, feature_columns = load_artifacts()

        missing_columns = [
            col for col in feature_columns
            if col not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

        # Ignore identifiers, timestamps and target columns.
        input_df = df[feature_columns].copy()

        model, transformer, _ = load_artifacts()

        transformed_data = transformer.transform(input_df)

        predictions = model.predict(transformed_data)

        result = input_df.copy()
        result["predicted_failure"] = predictions

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(transformed_data)

            classes = getattr(model, "classes_", [])

            failure_index = next(
                (
                    i for i, value in enumerate(classes)
                    if str(value).lower() in ("1", "true", "yes")
                ),
                None
            )

            if failure_index is not None:
                result["failure_probability"] = probabilities[
                    :, failure_index
                ]

        return {
            "total_records": len(result),
            "predictions": result.to_dict(orient="records")
        }

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
