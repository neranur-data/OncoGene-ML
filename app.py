import streamlit as st

# Page configuration
st.set_page_config(
    page_title="OncoGene-ML",
    page_icon="🧬",
    layout="wide"
)

# Application title
st.title("🧬 OncoGene-ML")

st.subheader("Lung Cancer Gene Expression Classification")

st.write(
    "A machine learning application for classifying "
    "lung tissue using gene expression data."
)

st.divider()

st.warning(
    "For research and educational purposes only. "
    "Not intended for clinical diagnosis."
)

# Load the trained machine learning pipeline
import joblib

@st.cache_resource
def load_model():
    return joblib.load(
        "models/random_forest_pipeline.joblib"
    )

model = load_model()

st.success("Machine learning model loaded successfully.")

# Upload gene expression data
import pandas as pd

st.divider()

st.header("Upload Gene Expression Data")

st.info(
    "Upload a CSV file containing compatible "
    "RMA-normalized GPL96 gene expression values."
)

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)

    st.success("File uploaded successfully.")

    st.write("Dataset Shape:", data.shape)

    st.subheader("Data Preview")
    st.dataframe(data.head())


    # Validate uploaded gene expression data
import numpy as np

if uploaded_file is not None:

    expected_features = model.feature_names_in_.tolist()

    missing_features = [
        feature for feature in expected_features
        if feature not in data.columns
    ]

    if missing_features:
        st.error(
            f"Missing required features: {len(missing_features)}"
        )

    else:
        input_data = data[expected_features].apply(
            pd.to_numeric, errors="coerce"
        )

        if input_data.empty:
            st.error("The uploaded file contains no samples.")

        elif not np.isfinite(input_data.to_numpy()).all():
            st.error("Invalid or missing expression values.")

        else:
            st.success("Data validation successful.")
            st.write("Required features:", len(expected_features))
                        # Generate predictions
            if st.button("Predict", type="primary"):

                predictions = model.predict(input_data)

                results = pd.DataFrame({
                    "Sample_ID": data["Sample_ID"].values
                    if "Sample_ID" in data.columns
                    else data.index + 1,

                    "Prediction": [
                        "Tumor" if p == 1 else "Non-Tumor"
                        for p in predictions
                    ]
                })

                st.subheader("Prediction Results")
                st.dataframe(results)

                st.success("Prediction completed successfully.")
                                # Display prediction summary
                st.subheader("Prediction Summary")

                col1, col2, col3 = st.columns(3)

                col1.metric("Total Samples", len(results))

                col2.metric(
                    "Predicted Tumor",
                    int((predictions == 1).sum())
                )

                col3.metric(
                    "Predicted Non-Tumor",
                    int((predictions == 0).sum())
                )

                # Visualize prediction distribution
                st.bar_chart(
                    results["Prediction"].value_counts()
                )
                                # Download prediction results
                st.download_button(
                    label="Download Prediction Results",
                    data=results.to_csv(index=False),
                    file_name="oncogene_predictions.csv",
                    mime="text/csv",
                    on_click="ignore"
                )
# Display model evaluation results
st.divider()

st.header("Model Performance")

st.caption(
    "Evaluation on 24 held-out tissue samples "
    "from the GSE10072 dataset."
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", "95.83%")
col2.metric("Precision", "92.86%")
col3.metric("Recall", "100%")
col4.metric("F1-Score", "96.30%")

st.image(
    "results/confusion_matrix.png",
    caption="Random Forest - Confusion Matrix",
    width=500
)

st.subheader("Exploratory Data Analysis")

col1, col2 = st.columns(2)

col1.image(
    "results/target_distribution.png",
    caption="Original Tissue Distribution"
)

col2.image(
    "results/pca_visualization.png",
    caption="PCA of Lung Tissue Samples"
)

st.info(
    "This model was developed using a small research "
    "dataset. External validation is required before "
    "any clinical application."
)                