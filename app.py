"""
Heart Disease Prediction Web App
Built with Streamlit
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 0rem;
    }
    .stAlert {
        padding: 1rem;
        margin: 1rem 0;
    }
    h1 {
        color: #FF4B4B;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .disease {
        background-color: #FFE5E5;
        border-left: 5px solid #FF4B4B;
    }
    .healthy {
        background-color: #E5FFE5;
        border-left: 5px solid #4BFF4B;
    }
    </style>
""", unsafe_allow_html=True)

# Load model
@st.cache_resource
def load_model():
    try:
        with open('heart_disease_model.pkl', 'rb') as f:
            model_package = pickle.load(f)
        return model_package
    except FileNotFoundError:
        st.error("⚠️ Model file not found! Please run 03_Modeling.py first.")
        st.stop()

# Load the model
model_package = load_model()
model = model_package['model']
scaler = model_package['scaler']
feature_names = model_package['feature_names']

# Title and description
st.title("🫀 Heart Disease Prediction System")
st.markdown("### AI-Powered Risk Assessment Tool")
st.markdown("---")

# Sidebar - Information
with st.sidebar:
    st.header("ℹ️ About")
    st.info("""
    This ML model predicts the likelihood of heart disease based on clinical parameters.
    
    **Model Performance:**
    - Accuracy: {:.1f}%
    - Recall: {:.1f}%
    - ROC-AUC: {:.3f}
    
    **Trained on:** {} patients
    """.format(
        model_package['performance']['accuracy'] * 100,
        model_package['performance']['recall'] * 100,
        model_package['performance']['roc_auc'],
        model_package['training_samples']
    ))
    
    st.markdown("---")
    
    st.header("📊 Risk Levels")
    st.markdown("""
    - 🟢 **Low Risk:** < 40%
    - 🟡 **Moderate Risk:** 40-70%
    - 🔴 **High Risk:** > 70%
    """)
    
    st.markdown("---")
    
    st.warning("⚠️ **Disclaimer:** This tool is for educational purposes only. Always consult healthcare professionals for medical advice.")

# Main content - Tabs
tab1, tab2, tab3, tab4 = st.tabs(["🩺 Single Prediction", "📋 Batch Prediction", "📊 Model Info", "📖 Guide"])

# TAB 1: Single Prediction
with tab1:
    st.header("Patient Information")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("Demographics")
        age = st.slider("Age (years)", 29, 77, 54, help="Patient's age in years")
        sex = st.selectbox("Sex", options=[1, 0], format_func=lambda x: "Male" if x == 1 else "Female")
        
    with col2:
        st.subheader("Vital Signs")
        trestbps = st.number_input("Resting Blood Pressure (mm Hg)", 90, 200, 120, 
                                    help="Blood pressure at rest")
        chol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200,
                               help="Serum cholesterol level")
        thalach = st.number_input("Max Heart Rate Achieved", 70, 210, 150,
                                  help="Maximum heart rate during exercise")
        
    with col3:
        st.subheader("Clinical Tests")
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", 
                          options=[0, 1], 
                          format_func=lambda x: "Yes" if x == 1 else "No")
        exang = st.selectbox("Exercise Induced Angina", 
                            options=[0, 1],
                            format_func=lambda x: "Yes" if x == 1 else "No")
        oldpeak = st.number_input("ST Depression (oldpeak)", 0.0, 6.2, 1.0, 0.1,
                                 help="ST depression induced by exercise")
    
    col4, col5 = st.columns(2)
    
    with col4:
        st.subheader("Additional Parameters")
        cp = st.selectbox("Chest Pain Type", 
                         options=[0, 1, 2, 3],
                         format_func=lambda x: {
                             0: "Typical Angina",
                             1: "Atypical Angina", 
                             2: "Non-Anginal Pain",
                             3: "Asymptomatic"
                         }[x])
        
        restecg = st.selectbox("Resting ECG", 
                              options=[0, 1, 2],
                              format_func=lambda x: {
                                  0: "Normal",
                                  1: "ST-T Wave Abnormality",
                                  2: "Left Ventricular Hypertrophy"
                              }[x])
        
    with col5:
        st.write("")  # Spacing
        st.write("")  # Spacing
        slope = st.selectbox("ST Slope", 
                            options=[0, 1, 2],
                            format_func=lambda x: {
                                0: "Upsloping",
                                1: "Flat",
                                2: "Downsloping"
                            }[x])
        
        ca = st.selectbox("Number of Major Vessels (0-4)", options=[0, 1, 2, 3, 4])
        thal = st.selectbox("Thalassemia", 
                           options=[0, 1, 2, 3],
                           format_func=lambda x: {
                               0: "Normal",
                               1: "Fixed Defect",
                               2: "Reversible Defect",
                               3: "Other"
                           }[x])
    
    st.markdown("---")
    
    # Predict button
    if st.button("🔍 Predict Heart Disease Risk", use_container_width=True, type="primary"):
        # Prepare input
        input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg, 
                               thalach, exang, oldpeak, slope, ca, thal]])
        input_df = pd.DataFrame(input_data, columns=feature_names)
        
        # Scale continuous features
        continuous_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
        input_df[continuous_features] = scaler.transform(input_df[continuous_features])
        
        # Make prediction
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0, 1]
        
        # Display results
        st.markdown("---")
        st.header("🏥 Prediction Results")
        
        # Result box
        if prediction == 1:
            st.markdown(f"""
            <div class="prediction-box disease">
                <h2>❤️ Heart Disease Detected</h2>
                <h3>Probability: {probability*100:.1f}%</h3>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="prediction-box healthy">
                <h2>✅ No Heart Disease Detected</h2>
                <h3>Probability of Disease: {probability*100:.1f}%</h3>
            </div>
            """, unsafe_allow_html=True)
        
        # Risk level and recommendations
        col_res1, col_res2 = st.columns(2)
        
        with col_res1:
            if probability > 0.7:
                st.error("🔴 **High Risk**")
                st.markdown("""
                **Recommendations:**
                - Immediate medical consultation required
                - Schedule comprehensive cardiac evaluation
                - Consider stress test and ECG
                - Review lifestyle factors with cardiologist
                """)
            elif probability > 0.4:
                st.warning("🟡 **Moderate Risk**")
                st.markdown("""
                **Recommendations:**
                - Schedule check-up with your doctor
                - Monitor blood pressure regularly
                - Consider cholesterol screening
                - Maintain healthy lifestyle
                """)
            else:
                st.success("🟢 **Low Risk**")
                st.markdown("""
                **Recommendations:**
                - Continue healthy lifestyle practices
                - Regular exercise and balanced diet
                - Annual health check-ups
                - Monitor blood pressure
                """)
        
        with col_res2:
            # Probability gauge
            fig = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = probability * 100,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Risk Score"},
                gauge = {
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "darkred" if probability > 0.7 else "orange" if probability > 0.4 else "green"},
                    'steps': [
                        {'range': [0, 40], 'color': "lightgreen"},
                        {'range': [40, 70], 'color': "lightyellow"},
                        {'range': [70, 100], 'color': "lightcoral"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 70
                    }
                }
            ))
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)

# TAB 2: Batch Prediction
with tab2:
    st.header("📋 Batch Prediction")
    st.markdown("Upload a CSV file with patient data for batch predictions")
    
    # Sample data download
    sample_data = pd.DataFrame({
        'age': [63, 37, 41],
        'sex': [1, 1, 0],
        'cp': [3, 2, 1],
        'trestbps': [145, 130, 130],
        'chol': [233, 250, 204],
        'fbs': [1, 0, 0],
        'restecg': [0, 1, 0],
        'thalach': [150, 187, 172],
        'exang': [0, 0, 0],
        'oldpeak': [2.3, 3.5, 1.4],
        'slope': [0, 0, 2],
        'ca': [0, 0, 0],
        'thal': [1, 2, 2]
    })
    
    st.download_button(
        label="📥 Download Sample CSV Template",
        data=sample_data.to_csv(index=False),
        file_name="sample_patients.csv",
        mime="text/csv"
    )
    
    # File upload
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        # Read CSV
        batch_data = pd.read_csv(uploaded_file)
        
        st.subheader("Uploaded Data Preview")
        st.dataframe(batch_data.head())
        
        if st.button("🔍 Predict for All Patients", type="primary"):
            # Prepare data
            input_df = batch_data.copy()
            
            # Scale continuous features
            continuous_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
            input_df[continuous_features] = scaler.transform(input_df[continuous_features])
            
            # Make predictions
            predictions = model.predict(input_df)
            probabilities = model.predict_proba(input_df)[:, 1]
            
            # Add results to original data
            batch_data['Prediction'] = ['Disease' if p == 1 else 'Healthy' for p in predictions]
            batch_data['Probability'] = [f"{p*100:.1f}%" for p in probabilities]
            batch_data['Risk_Level'] = ['High' if p > 0.7 else 'Moderate' if p > 0.4 else 'Low' for p in probabilities]
            
            # Display results
            st.subheader("🏥 Prediction Results")
            st.dataframe(batch_data)
            
            # Statistics
            col_stat1, col_stat2, col_stat3 = st.columns(3)
            
            with col_stat1:
                disease_count = sum(predictions)
                st.metric("Patients with Disease", disease_count)
            
            with col_stat2:
                healthy_count = len(predictions) - disease_count
                st.metric("Healthy Patients", healthy_count)
            
            with col_stat3:
                avg_risk = probabilities.mean() * 100
                st.metric("Average Risk", f"{avg_risk:.1f}%")
            
            # Download results
            st.download_button(
                label="📥 Download Results",
                data=batch_data.to_csv(index=False),
                file_name="prediction_results.csv",
                mime="text/csv"
            )
            
            # Visualization
            st.subheader("📊 Risk Distribution")
            risk_counts = batch_data['Risk_Level'].value_counts()
            fig = px.pie(values=risk_counts.values, names=risk_counts.index, 
                        title="Risk Level Distribution",
                        color=risk_counts.index,
                        color_discrete_map={'Low':'green', 'Moderate':'orange', 'High':'red'})
            st.plotly_chart(fig, use_container_width=True)

# TAB 3: Model Information
with tab3:
    st.header("📊 Model Information")
    
    col_info1, col_info2 = st.columns(2)
    
    with col_info1:
        st.subheader("🤖 Model Details")
        st.markdown(f"""
        - **Model Type:** {model_package['model_name']}
        - **Training Date:** {model_package['training_date']}
        - **Training Samples:** {model_package['training_samples']:,}
        - **Features:** {len(feature_names)}
        """)
        
        st.subheader("📈 Performance Metrics")
        perf = model_package['performance']
        
        metrics_df = pd.DataFrame({
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'],
            'Score': [
                f"{perf['accuracy']*100:.2f}%",
                f"{perf['precision']*100:.2f}%",
                f"{perf['recall']*100:.2f}%",
                f"{perf['f1_score']*100:.2f}%",
                f"{perf['roc_auc']:.4f}"
            ]
        })
        st.table(metrics_df)
    
    with col_info2:
        st.subheader("🔍 Feature List")
        for i, feature in enumerate(feature_names, 1):
            st.text(f"{i:2}. {feature}")
        
        # Performance visualization
        st.subheader("📊 Performance Overview")
        metrics_chart = pd.DataFrame({
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
            'Score': [
                perf['accuracy'],
                perf['precision'],
                perf['recall'],
                perf['f1_score']
            ]
        })
        
        fig = px.bar(metrics_chart, x='Metric', y='Score', 
                    title="Model Performance Metrics",
                    color='Score',
                    color_continuous_scale='RdYlGn')
        fig.update_layout(yaxis_range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)

# TAB 4: User Guide
with tab4:
    st.header("📖 User Guide")
    
    st.markdown("""
    ## How to Use This App
    
    ### 🩺 Single Prediction
    1. Navigate to the "Single Prediction" tab
    2. Enter patient information in all fields
    3. Click "Predict Heart Disease Risk"
    4. Review the results and recommendations
    
    ### 📋 Batch Prediction
    1. Download the sample CSV template
    2. Fill in your patient data
    3. Upload the CSV file
    4. Click "Predict for All Patients"
    5. Download the results
    
    ## 📊 Understanding Results
    
    ### Probability Score
    - The model outputs a probability (0-100%)
    - Higher percentage = higher likelihood of disease
    
    ### Risk Levels
    - 🟢 **Low Risk (0-40%):** Continue healthy lifestyle
    - 🟡 **Moderate Risk (40-70%):** Schedule medical check-up
    - 🔴 **High Risk (70-100%):** Seek immediate medical attention
    
    ## 📝 Feature Definitions
    
    | Feature | Description | Normal Range |
    |---------|-------------|--------------|
    | Age | Patient's age in years | 29-77 |
    | Sex | Gender (Male/Female) | - |
    | Chest Pain | Type of chest pain | 4 types |
    | Resting BP | Blood pressure at rest | 90-140 mm Hg |
    | Cholesterol | Serum cholesterol | <200 mg/dl |
    | Fasting Blood Sugar | >120 mg/dl? | Yes/No |
    | Resting ECG | ECG results | 3 types |
    | Max Heart Rate | Maximum during exercise | 70-210 |
    | Exercise Angina | Chest pain during exercise | Yes/No |
    | ST Depression | Exercise-induced | 0.0-6.2 |
    | ST Slope | Slope type | 3 types |
    | Major Vessels | Number colored by fluoroscopy | 0-4 |
    | Thalassemia | Blood disorder test | 4 types |
    
    ## ⚠️ Important Notes
    
    - This tool is for **educational purposes only**
    - Always consult qualified healthcare professionals
    - Not a substitute for medical diagnosis
    - Based on historical data patterns
    - Individual results may vary
    
    ## 🔒 Privacy
    
    - No data is stored or transmitted
    - All processing happens locally
    - Your information remains private
    
    ## 📞 Support
    
    For questions or issues:
    - Check the documentation
    - Review the model information tab
    - Consult healthcare professionals for medical advice
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p>Heart Disease Prediction System | Built with ❤️ using Streamlit</p>
    <p>⚠️ For Educational Purposes Only | Not for Medical Diagnosis</p>
</div>
""", unsafe_allow_html=True)
