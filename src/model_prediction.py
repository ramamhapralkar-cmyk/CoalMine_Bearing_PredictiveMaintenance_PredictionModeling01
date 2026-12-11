from src.logger import logger

def model_predictor(automl , X_test_transform):
    try:
        logger.info("Starting model Prediction...")
        y_pred = automl.predict(X_test_transform)

        return y_pred

    except Exception as e:
        logger.exception(f"Error in model_predictor : {e}")

    raise