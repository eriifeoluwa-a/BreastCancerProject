import streamlit as st
import joblib
import numpy as np
import os

# Configure the Streamlit application interface
st.set_page_config(
    page_title="Tumor Classification Model",
    page_icon="🔬",
    layout="wide"
)

# Load pre-trained classification model and feature scaling utility
@st.cache_resource
def load_model_artifacts():
    """Load machine learning model and preprocessing scaler from disk."""
    try:
        model_path = 'model/breast_cancer_model.pkl'
        scaler_path = 'model/scaler.pkl'
        
        if not os.path.exists(model_path) or not os.path.exists(scaler_path):
            raise FileNotFoundError("Required model files not found in /model/ directory")
        
        model = joblib.load(model_path)
        preprocessing_scaler = joblib.load(scaler_path)
        return model, preprocessing_scaler
    except Exception as error:
        st.error(f"Failed to load model artifacts: {error}")
        return None, None

# Initialize model and scaler
classifier, scaler = load_model_artifacts()

# Application title and description
st.title("Tumor Classification System")
st.markdown("A machine learning-based application for tumor classification analysis.")
st.markdown("---")

# Sidebar configuration for user inputs
with st.sidebar:
    st.header("Clinical Feature Parameters")
    st.info("Enter the measured characteristics from diagnostic imaging.")
    
    # Collect user input for five diagnostic features
    mean_radius = st.number_input(
        "Radius Measurement",
        min_value=0.0,
        format="%.3f",
        help="Average distance from center to edge"
    )
    
    mean_texture = st.number_input(
        "Texture Index",
        min_value=0.0,
        format="%.3f",
        help="Standard deviation of gray-scale values"
    )
    
    mean_perimeter = st.number_input(
        "Perimeter Measurement",
        min_value=0.0,
        format="%.3f",
        help="Average size of outer boundary"
    )
    
    mean_area = st.number_input(
        "Area Measurement",
        min_value=0.0,
        format="%.3f",
        help="Average region enclosed"
    )
    
    mean_smoothness = st.number_input(
        "Smoothness Factor",
        min_value=0.0,
        format="%.5f",
        help="Local variation in radius lengths"
    )

# Main prediction interface
st.subheader("Analysis & Classification")

col1, col2 = st.columns(2)

with col1:
    if st.button("Analyze Tumor Characteristics", use_container_width=True):
        if classifier is None or scaler is None:
            st.error("Model failed to load. Cannot proceed with analysis.")
        else:
            # Prepare feature vector
            feature_vector = np.array([[mean_radius, mean_texture, mean_perimeter, mean_area, mean_smoothness]])
            
            # Apply feature scaling
            normalized_features = scaler.transform(feature_vector)
            
            # Execute model prediction
            classification_result = classifier.predict(normalized_features)
            prediction_probability = classifier.predict_proba(normalized_features)
            
            # Present classification outcome
            st.markdown("---")
            st.subheader("Classification Result")
            
            if classification_result[0] == 0:
                st.error("⚠️ **Classification: Malignant**")
                st.write(f"Confidence: {prediction_probability[0][0]*100:.2f}%")
                st.write("The analyzed tissue sample exhibits characteristics consistent with cancerous growth.")
            else:
                st.success("✓ **Classification: Benign**")
                st.write(f"Confidence: {prediction_probability[0][1]*100:.2f}%")
                st.write("The analyzed tissue sample exhibits characteristics consistent with non-cancerous growth.")

# Legal and ethical notice
st.markdown("---")
st.markdown(
    """
    **Important Notice:** This application is provided for educational and research purposes only. 
    It should not be relied upon as a substitute for professional medical diagnosis or clinical judgment. 
    Always consult qualified healthcare professionals for medical decision-making.
    """
)