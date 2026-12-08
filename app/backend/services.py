
import pickle
import pandas as pd

from functools import lru_cache
from pathlib import Path

from app.config import MODEL_PATH, TRANSFORMER_PATH


def load_pickle(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Artifact not found: {path}")

    with open(path, "rb") as file:
        return pickle.load(file)


@lru_cache(maxsize=1)
def load_artifacts():
    model = load_pickle(MODEL_PATH)
    transformer_bundle = load_pickle(TRANSFORMER_PATH)

    # Support dictionary-based transformer bundles
    if isinstance(transformer_bundle, dict):

        transformer = (
            transformer_bundle.get("preprocessor")
            or transformer_bundle.get("transformer")
        )

        feature_columns = transformer_bundle.get("feature_columns")

    else:
        transformer = transformer_bundle
        feature_columns = None

    if transformer is None:
        raise ValueError("Could not identify the fitted transformer.")

    # Derive feature columns from the fitted transformer if necessary
    if feature_columns is None:
        feature_columns = getattr(
            transformer,
            "feature_names_in_",
            None
        )

    if feature_columns is None:
        raise ValueError(
            "Feature columns are missing. "
            "Save feature_columns in your transformer bundle."
        )

    return model, transformer, list(feature_columns)


def get_feature_metadata():

    model, transformer, feature_columns = load_artifacts()

    numeric_features = set()
    categorical_features = set()

    # Identify numeric/categorical columns from a fitted
    # sklearn ColumnTransformer where possible.
    fitted_transformer = transformer

    if hasattr(fitted_transformer, "named_steps"):
        steps = list(fitted_transformer.named_steps.values())

        for step in steps:
            if hasattr(step, "transformers_"):
                fitted_transformer = step
                break

    if hasattr(fitted_transformer, "transformers_"):

        for name, _, columns in fitted_transformer.transformers_:

            if isinstance(columns, str):
                columns = [columns]

            if hasattr(columns, "tolist"):
                columns = columns.tolist()

            if not isinstance(columns, (list, tuple)):
                continue

            if "num" in name.lower():
                numeric_features.update(columns)

            elif "cat" in name.lower():
                categorical_features.update(columns)

    metadata = []

    for column in feature_columns:

        if column in categorical_features:
            feature_type = "categorical"

        elif column in numeric_features:
            feature_type = "numeric"

        else:
            # Coal sensor datasets are generally numeric.
            # Change this fallback if your dataset has
            # categorical model inputs.
            feature_type = "numeric"

        metadata.append({
            "name": column,
            "type": feature_type
        })

    return metadata


def validate_features(features: dict):

    _, _, feature_columns = load_artifacts()

    missing_columns = [
        col for col in feature_columns
        if col not in features
    ]

    extra_columns = [
        col for col in features
        if col not in feature_columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing features: {missing_columns}"
        )

    if extra_columns:
        raise ValueError(
            f"Unexpected features: {extra_columns}"
        )

    return feature_columns


def predict_single(features: dict):

    model, transformer, feature_columns = load_artifacts()

    validate_features(features)

    # Maintain exactly the same column order used during training.
    input_df = pd.DataFrame(
        [[features[col] for col in feature_columns]],
        columns=feature_columns
    )

    # Apply the fitted preprocessing transformer.
    transformed_data = transformer.transform(input_df)

    # Predict using the existing FLAML-selected model.
    prediction = model.predict(transformed_data)[0]

    prediction_value = prediction.item() if hasattr(
        prediction, "item"
    ) else prediction

    probability = None

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(transformed_data)[0]

        classes = getattr(model, "classes_", [])

        # Find the probability corresponding to failure class 1.
        failure_index = None

        for index, class_value in enumerate(classes):
            if str(class_value).lower() in ("1", "true", "yes"):
                failure_index = index
                break

        if failure_index is not None:
            probability = float(probabilities[failure_index])

    if str(prediction_value).lower() in ("1", "true", "yes"):
        label = "Failure predicted"
        message = "The model predicts a failure within 7 days."

    else:
        label = "No failure predicted"
        message = "The model does not predict a failure within 7 days."

    return {
        "prediction": prediction_value,
        "prediction_label": label,
        "failure_probability": probability,
        "message": message
    }


def get_model_information():

    model, transformer, feature_columns = load_artifacts()

    return {
        "model_type": type(model).__name__,
        "transformer_type": type(transformer).__name__,
        "total_features": len(feature_columns),
        "features": feature_columns
    }
