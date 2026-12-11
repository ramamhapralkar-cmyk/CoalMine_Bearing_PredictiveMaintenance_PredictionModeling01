from sklearn.metrics import classification_report
from src.logger import logger


def model_evaluate(y_test, y_pred):

    try:

        logger.info("Starting model evaluation...")

        report = classification_report(
            y_test,
            y_pred
        )

        logger.info("Model Evaluation completed successfully")

        logger.info(f"Classification Report:\n{report}")

        return report

    except Exception as e:

        logger.exception(f"Error in model_evaluate: {e}")

        raise