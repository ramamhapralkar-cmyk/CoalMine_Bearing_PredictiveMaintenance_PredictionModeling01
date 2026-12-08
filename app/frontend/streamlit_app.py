
import streamlit as st
import pandas as pd
import requests

from app.frontend.api_client import (
    get_health,
    get_features,
    get_model_info,
    predict,
    predict_batch
)


st.set_page_config(
    page_title="Coal Mine Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)


st.title("Coal Mine Predictive Maintenance")
st.caption("ML-powered equipment failure prediction")


# --------------------------------------------------
# API CONNECTION
# --------------------------------------------------

try:
    health = get_health()

    if not health["model_loaded"]:
        st.error("ML model is not loaded. Check the backend.")
        st.stop()

    st.success("Backend connected | ML artifacts loaded")

except requests.RequestException:
    st.error(
        "Cannot connect to FastAPI. "
        "Start the backend on port 8000."
    )
    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Single Prediction",
        "Batch Prediction",
        "Model Information"
    ]
)


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.subheader("System Overview")

    model_info = get_model_info()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Model",
        model_info["model_type"]
    )

    col2.metric(
        "Input Features",
        model_info["total_features"]
    )

    col3.metric(
        "System Status",
        "Online"
    )

    st.info(
        "This application predicts whether equipment "
        "is likely to experience a failure within 7 days."
    )


# --------------------------------------------------
# SINGLE PREDICTION
# --------------------------------------------------

elif page == "Single Prediction":

    st.subheader("Equipment Failure Prediction")

    features_metadata = get_features()

    with st.form("prediction_form"):

        st.write("Enter equipment sensor measurements.")

        input_values = {}

        columns = st.columns(2)

        for index, feature in enumerate(features_metadata):

            name = feature["name"]
            feature_type = feature["type"]

            with columns[index % 2]:

                if feature_type == "categorical":

                    input_values[name] = st.text_input(
                        name.replace("_", " ").title(),
                        key=f"input_{name}"
                    )

                else:

                    input_values[name] = st.number_input(
                        name.replace("_", " ").title(),
                        value=0.0,
                        format="%.4f",
                        key=f"input_{name}"
                    )

        submitted = st.form_submit_button(
            "Predict Failure",
            type="primary",
            use_container_width=True
        )

    if submitted:

        try:
            result = predict(input_values)

            st.divider()
            st.subheader("Prediction Result")

            if str(result["prediction"]).lower() in (
                "1", "true", "yes"
            ):
                st.error(result["prediction_label"])

            else:
                st.success(result["prediction_label"])

            col1, col2 = st.columns(2)

            col1.metric(
                "Predicted Class",
                str(result["prediction"])
            )

            probability = result["failure_probability"]

            if probability is not None:
                col2.metric(
                    "Failure Probability",
                    f"{probability * 100:.2f}%"
                )
            else:
                col2.metric(
                    "Failure Probability",
                    "Not available"
                )

            st.write(result["message"])

        except requests.HTTPError as error:

            st.error(
                f"Prediction request failed: {error.response.text}"
            )

        except Exception as error:

            st.error(f"Error: {error}")


# --------------------------------------------------
# BATCH PREDICTION
# --------------------------------------------------

elif page == "Batch Prediction":

    st.subheader("Batch Equipment Prediction")

    st.write(
        "Upload a CSV containing all the model input features. "
        "Additional columns, such as IDs and timestamps, are ignored."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        preview = pd.read_csv(uploaded_file)

        st.write("Dataset Preview")
        st.dataframe(preview.head())

        if st.button("Run Batch Prediction"):

            try:
                result = predict_batch(uploaded_file)

                result_df = pd.DataFrame(
                    result["predictions"]
                )

                st.success(
                    f"Completed predictions for "
                    f"{result['total_records']} records."
                )

                st.dataframe(result_df)

                csv_data = result_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download Predictions",
                    data=csv_data,
                    file_name="maintenance_predictions.csv",
                    mime="text/csv"
                )

            except requests.HTTPError as error:

                st.error(
                    f"Batch prediction failed: {error.response.text}"
                )

            except Exception as error:

                st.error(f"Error: {error}")


# --------------------------------------------------
# MODEL INFORMATION
# --------------------------------------------------

elif page == "Model Information":

    st.subheader("Model Information")

    model_info = get_model_info()

    st.json(model_info)

    st.write("Model Features")

    st.dataframe(
        pd.DataFrame({
            "Feature Name": model_info["features"]
        }),
        use_container_width=True
    )


st.divider()

st.caption(
    "Coal Mine Predictive Maintenance | "
    "Streamlit + FastAPI + Pydantic + FLAML"
)
