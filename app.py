
"""
Streamlit Dashboard - Customer Churn Prediction System
"""

from pathlib import Path
import pickle
import json

import pandas as pd
import numpy as np
import streamlit as st


# ---------------------------------------------------------
# FILE LOCATIONS
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "processed_data.pkl"
MODEL_FILE = BASE_DIR / "trained_models.pkl"
RESULTS_FILE = BASE_DIR / "model_comparison_results.csv"


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction System",
    page_icon="📊",
    layout="wide"
)


# ---------------------------------------------------------
# LOAD DATA AND MODEL
# ---------------------------------------------------------

@st.cache_resource
def load_system():

    with open(DATA_FILE, "rb") as file:
        data = pickle.load(file)

    with open(MODEL_FILE, "rb") as file:
        model_data = pickle.load(file)

    customers = data["full_data"]
    model = model_data["best_model"]
    preprocessor = model_data["preprocessor"]

    feature_columns = list(preprocessor.feature_names_in_)

    return customers, model, preprocessor, feature_columns, model_data


def get_system():

    try:
        return load_system()

    except FileNotFoundError as error:
        st.error(f"Required file not found: {error}")
        st.info("Please run RUN_ALL.py first.")
        st.stop()

    except Exception as error:
        st.error(f"Could not load the system: {error}")
        st.stop()


# ---------------------------------------------------------
# PREDICTION FUNCTIONS
# ---------------------------------------------------------

def predict_customers(customers, model, preprocessor, feature_columns):

    customer_features = customers[feature_columns].copy()

    processed_features = preprocessor.transform(customer_features)

    predictions = model.predict(processed_features)

    probabilities = model.predict_proba(processed_features)

    classes = list(model.classes_)
    churn_index = classes.index(1)

    churn_probabilities = probabilities[:, churn_index]

    results = customers.copy()

    results["Churn_Probability"] = churn_probabilities
    results["Predicted_Churn"] = predictions

    results["Risk_Level"] = results["Churn_Probability"].apply(
        get_risk_level
    )

    return results


def predict_single_customer(customer, model, preprocessor, feature_columns):

    customer_df = pd.DataFrame([customer])

    customer_features = customer_df[feature_columns]

    processed_features = preprocessor.transform(customer_features)

    prediction = int(model.predict(processed_features)[0])

    probabilities = model.predict_proba(processed_features)

    classes = list(model.classes_)
    churn_index = classes.index(1)

    churn_probability = float(probabilities[0][churn_index])

    return {
        "prediction": prediction,
        "churn_probability": churn_probability,
        "risk_level": get_risk_level(churn_probability)
    }


def get_risk_level(probability):

    if probability >= 0.70:
        return "HIGH"

    elif probability >= 0.40:
        return "MEDIUM"

    return "LOW"


# ---------------------------------------------------------
# CUSTOMER ANALYSIS
# ---------------------------------------------------------

def get_risk_factors(customer):

    factors = []

    if customer.get("Contract") == "Month-to-month":
        factors.append("Customer has a month-to-month contract.")

    if customer.get("tenure", 0) <= 12:
        factors.append("Customer has been with the company for 12 months or less.")

    if customer.get("MonthlyCharges", 0) >= 80:
        factors.append("Customer has relatively high monthly charges.")

    if customer.get("TechSupport") == "No":
        factors.append("Customer does not have technical support.")

    if customer.get("OnlineSecurity") == "No":
        factors.append("Customer does not have online security.")

    if customer.get("PaymentMethod") == "Electronic check":
        factors.append("Customer uses electronic check as a payment method.")

    return factors


def get_recommendations(risk_level):

    if risk_level == "HIGH":
        return [
            "Offer a suitable long-term contract.",
            "Review the customer's monthly charges.",
            "Provide a personalized retention offer.",
            "Offer technical support or online security services."
        ]

    elif risk_level == "MEDIUM":
        return [
            "Contact the customer to understand their needs.",
            "Review available service packages.",
            "Offer suitable additional services."
        ]

    return [
        "Maintain good customer service.",
        "Continue monitoring customer satisfaction.",
        "Inform the customer about available services."
    ]


# ---------------------------------------------------------
# MAIN APPLICATION
# ---------------------------------------------------------

def main():

    st.title("📊 Customer Churn Prediction System")

    st.write(
        "An interactive machine learning system that predicts "
        "whether customers may leave a telecommunications company."
    )

    st.markdown("---")

    customers, model, preprocessor, feature_columns, model_data = get_system()

    # Sidebar navigation

    st.sidebar.title("Navigation")

    page = st.sidebar.radio(
        "Choose a page:",
        [
            "Dashboard",
            "Customer Analysis",
            "Predict New Customer",
            "Find At-Risk Customers",
            "System Analytics",
            "ML Models & Performance",
            "Visualizations"
        ]
    )

    # Generate predictions for the existing customers

    with st.spinner("Preparing customer predictions..."):

        prediction_results = predict_customers(
            customers,
            model,
            preprocessor,
            feature_columns
        )

    # -----------------------------------------------------
    # PAGE 1: DASHBOARD
    # -----------------------------------------------------

    if page == "Dashboard":

        st.header("System Dashboard")

        total_customers = len(prediction_results)

        churned_customers = (
            prediction_results["Churn"] == "Yes"
        ).sum()

        predicted_churn = (
            prediction_results["Predicted_Churn"] == 1
        ).sum()

        churn_rate = (
            churned_customers / total_customers
        ) * 100

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Customers", f"{total_customers:,}")

        col2.metric("Actual Churned Customers", f"{churned_customers:,}")

        col3.metric("Predicted Churned Customers", f"{predicted_churn:,}")

        col4.metric("Actual Churn Rate", f"{churn_rate:.2f}%")

        st.markdown("---")

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Actual Customer Churn")

            actual_counts = (
                prediction_results["Churn"]
                .value_counts()
                .reindex(["No", "Yes"], fill_value=0)
            )

            st.bar_chart(actual_counts)

        with col2:

            st.subheader("Predicted Customer Risk")

            risk_counts = (
                prediction_results["Risk_Level"]
                .value_counts()
                .reindex(["LOW", "MEDIUM", "HIGH"], fill_value=0)
            )

            st.bar_chart(risk_counts)

        st.markdown("---")

        st.subheader("Customer Data Preview")

        display_columns = [
            "customerID",
            "Contract",
            "tenure",
            "MonthlyCharges",
            "Churn",
            "Risk_Level",
            "Churn_Probability"
        ]

        st.dataframe(
            prediction_results[display_columns].head(20),
            use_container_width=True
        )

    # -----------------------------------------------------
    # PAGE 2: CUSTOMER ANALYSIS
    # -----------------------------------------------------

    elif page == "Customer Analysis":

        st.header("Individual Customer Analysis")

        customer_id = st.text_input(
            "Enter Customer ID:",
            placeholder="Example: 7590-VHVEG"
        )

        if st.button("Analyze Customer", type="primary"):

            customer = customers[
                customers["customerID"].astype(str) == customer_id.strip()
            ]

            if customer.empty:

                st.error("Customer ID was not found.")

            else:

                customer_data = customer.iloc[0].to_dict()

                result = predict_single_customer(
                    customer_data,
                    model,
                    preprocessor,
                    feature_columns
                )

                st.success("Customer found successfully.")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Contract",
                    customer_data["Contract"]
                )

                col2.metric(
                    "Customer Tenure",
                    f"{customer_data['tenure']} months"
                )

                col3.metric(
                    "Monthly Charges",
                    f"${customer_data['MonthlyCharges']:.2f}"
                )

                st.markdown("---")

                st.subheader("Prediction Results")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Churn Probability",
                    f"{result['churn_probability']:.2%}"
                )

                col2.metric(
                    "Risk Level",
                    result["risk_level"]
                )

                prediction_text = (
                    "Likely to Churn"
                    if result["prediction"] == 1
                    else "Likely to Stay"
                )

                col3.metric("Prediction", prediction_text)

                st.progress(result["churn_probability"])

                st.markdown("---")

                st.subheader("Risk Factors")

                factors = get_risk_factors(customer_data)

                if factors:

                    for factor in factors:
                        st.write(f"• {factor}")

                else:

                    st.info("No major risk factors identified.")

                st.subheader("Recommended Actions")

                recommendations = get_recommendations(
                    result["risk_level"]
                )

                for recommendation in recommendations:
                    st.write(f"• {recommendation}")

                st.caption(
                    "These are suggested retention actions, "
                    "not actions automatically performed by the system."
                )

    # -----------------------------------------------------
    # PAGE 3: PREDICT NEW CUSTOMER
    # -----------------------------------------------------

    elif page == "Predict New Customer":

        st.header("Predict Churn for a New Customer")

        st.write(
            "Enter the customer's information to estimate "
            "their probability of leaving the company."
        )

        with st.form("new_customer_form"):

            col1, col2 = st.columns(2)

            with col1:

                gender = st.selectbox(
                    "Gender",
                    ["Female", "Male"]
                )

                senior = st.selectbox(
                    "Senior Citizen",
                    [0, 1],
                    format_func=lambda x: "Yes" if x == 1 else "No"
                )

                partner = st.selectbox(
                    "Has Partner",
                    ["Yes", "No"]
                )

                dependents = st.selectbox(
                    "Has Dependents",
                    ["Yes", "No"]
                )

                tenure = st.number_input(
                    "Tenure (months)",
                    min_value=0,
                    max_value=100,
                    value=12
                )

                phone_service = st.selectbox(
                    "Phone Service",
                    ["Yes", "No"]
                )

                multiple_lines = st.selectbox(
                    "Multiple Lines",
                    ["No", "Yes", "No phone service"]
                )

                internet_service = st.selectbox(
                    "Internet Service",
                    ["DSL", "Fiber optic", "No"]
                )

                online_security = st.selectbox(
                    "Online Security",
                    ["Yes", "No", "No internet service"]
                )

                online_backup = st.selectbox(
                    "Online Backup",
                    ["Yes", "No", "No internet service"]
                )

            with col2:

                device_protection = st.selectbox(
                    "Device Protection",
                    ["Yes", "No", "No internet service"]
                )

                tech_support = st.selectbox(
                    "Tech Support",
                    ["Yes", "No", "No internet service"]
                )

                streaming_tv = st.selectbox(
                    "Streaming TV",
                    ["Yes", "No", "No internet service"]
                )

                streaming_movies = st.selectbox(
                    "Streaming Movies",
                    ["Yes", "No", "No internet service"]
                )

                contract = st.selectbox(
                    "Contract",
                    ["Month-to-month", "One year", "Two year"]
                )

                paperless_billing = st.selectbox(
                    "Paperless Billing",
                    ["Yes", "No"]
                )

                payment_method = st.selectbox(
                    "Payment Method",
                    [
                        "Electronic check",
                        "Mailed check",
                        "Bank transfer (automatic)",
                        "Credit card (automatic)"
                    ]
                )

                monthly_charges = st.number_input(
                    "Monthly Charges",
                    min_value=0.0,
                    value=70.0,
                    step=1.0
                )

                total_charges = st.number_input(
                    "Total Charges",
                    min_value=0.0,
                    value=840.0,
                    step=1.0
                )

            submitted = st.form_submit_button(
                "Predict Customer Churn",
                type="primary"
            )

        if submitted:

            new_customer = {
                "gender": gender,
                "SeniorCitizen": senior,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless_billing,
                "PaymentMethod": payment_method,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges
            }

            try:

                result = predict_single_customer(
                    new_customer,
                    model,
                    preprocessor,
                    feature_columns
                )

                st.success("Prediction completed.")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Churn Probability",
                    f"{result['churn_probability']:.2%}"
                )

                col2.metric(
                    "Risk Level",
                    result["risk_level"]
                )

                prediction_text = (
                    "Likely to Churn"
                    if result["prediction"] == 1
                    else "Likely to Stay"
                )

                col3.metric("Prediction", prediction_text)

                st.progress(result["churn_probability"])

                st.subheader("Suggested Retention Actions")

                for recommendation in get_recommendations(
                    result["risk_level"]
                ):
                    st.write(f"• {recommendation}")

            except Exception as error:

                st.error(f"Could not make prediction: {error}")

    # -----------------------------------------------------
    # PAGE 4: FIND AT-RISK CUSTOMERS
    # -----------------------------------------------------

    elif page == "Find At-Risk Customers":

        st.header("Find Customers at Risk of Churning")

        risk_level = st.selectbox(
            "Select Risk Level:",
            ["HIGH", "MEDIUM", "LOW"]
        )

        filtered = prediction_results[
            prediction_results["Risk_Level"] == risk_level
        ].copy()

        filtered = filtered.sort_values(
            "Churn_Probability",
            ascending=False
        )

        st.metric(
            f"{risk_level} Risk Customers",
            f"{len(filtered):,}"
        )

        display_columns = [
            "customerID",
            "Contract",
            "tenure",
            "MonthlyCharges",
            "Churn_Probability",
            "Risk_Level"
        ]

        st.dataframe(
            filtered[display_columns],
            use_container_width=True
        )

        csv_data = filtered[display_columns].to_csv(index=False)

        st.download_button(
            "Download Customer Results",
            data=csv_data,
            file_name=f"{risk_level.lower()}_risk_customers.csv",
            mime="text/csv"
        )

    # -----------------------------------------------------
    # PAGE 5: SYSTEM ANALYTICS
    # -----------------------------------------------------

    elif page == "System Analytics":

        st.header("System-Wide Analytics")

        risk_counts = (
            prediction_results["Risk_Level"]
            .value_counts()
            .reindex(["HIGH", "MEDIUM", "LOW"], fill_value=0)
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("High Risk", int(risk_counts["HIGH"]))

        col2.metric("Medium Risk", int(risk_counts["MEDIUM"]))

        col3.metric("Low Risk", int(risk_counts["LOW"]))

        st.markdown("---")

        st.subheader("Risk Distribution")

        st.bar_chart(risk_counts)

        st.markdown("---")

        st.subheader("Churn by Contract Type")

        contract_analysis = pd.crosstab(
            prediction_results["Contract"],
            prediction_results["Churn"]
        )

        st.bar_chart(contract_analysis)

        st.markdown("---")

        st.subheader("Average Churn Probability by Contract")

        average_probability = (
            prediction_results.groupby("Contract")["Churn_Probability"]
            .mean()
            .sort_values(ascending=False)
        )

        st.bar_chart(average_probability)

        st.markdown("---")

        st.subheader("Churn by Internet Service")

        internet_analysis = pd.crosstab(
            prediction_results["InternetService"],
            prediction_results["Churn"]
        )

        st.bar_chart(internet_analysis)

        st.markdown("---")

        st.subheader("Customer Tenure Distribution")

        st.bar_chart(
            prediction_results["tenure"].value_counts().sort_index()
        )

    # -----------------------------------------------------
    # PAGE 6: ML MODELS AND PERFORMANCE
    # -----------------------------------------------------

    elif page == "ML Models & Performance":

        st.header("Machine Learning Models & Performance")

        st.write(
            "The system compares Logistic Regression and "
            "Support Vector Machine (SVM)."
        )

        st.markdown("---")

        st.subheader("Selected Model")

        st.write(
            f"**Best Model:** {model_data['best_model_name']}"
        )

        if RESULTS_FILE.exists():

            results = pd.read_csv(RESULTS_FILE)

            st.subheader("Model Comparison")

            st.dataframe(
                results,
                use_container_width=True
            )

            metric_columns = [
                column for column in
                ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
                if column in results.columns
            ]

            if metric_columns:

                st.subheader("Performance Metrics")

                chart_data = results.set_index("Model")[metric_columns]

                st.bar_chart(chart_data)

        else:

            st.warning("Model comparison results file was not found.")

        st.markdown("---")

        st.subheader("Algorithms Used")

        st.write("**1. Logistic Regression**")

        st.write(
            "A classification algorithm that estimates the probability "
            "that a customer will leave or stay."
        )

        st.write("**2. Support Vector Machine (SVM)**")

        st.write(
            "A classification algorithm that finds a decision boundary "
            "to separate customers who churn from customers who stay."
        )

        st.markdown("---")

        st.subheader("Evaluation Metrics")

        st.write(
            "- Accuracy: Percentage of correct predictions."
        )

        st.write(
            "- Precision: How many customers predicted to churn actually churned."
        )

        st.write(
            "- Recall: How many actual churned customers the model identified."
        )

        st.write(
            "- F1-Score: Balance between precision and recall."
        )

        st.write(
            "- ROC-AUC: Measures how well the model separates the two classes."
        )

 
    # -----------------------------------------------------
    # PAGE 7: VISUALIZATIONS
    # -----------------------------------------------------

    elif page == "Visualizations":

        st.header("Generated Project Visualizations")

        visualization_files = [
            ("1_data_exploration.png", "Customer Data Exploration"),
            ("2_model_evaluation.png", "Model Evaluation"),
            ("visualization_1_data_overview.png", "Customer Data Overview"),
            ("visualization_2_correlation_analysis.png", "Correlation Analysis"),
            ("visualization_3_predictive_insights.png", "Predictive Insights")
        ]

        for filename, title in visualization_files:

            image_path = BASE_DIR / filename

            if image_path.exists():

                st.subheader(title)

                try:
                    image_bytes = image_path.read_bytes()
                    st.image(image_bytes, use_column_width=True)
                except Exception as e:
                    st.error(f"Could not display {filename}: {e}")

                st.markdown("---")

            else:
                st.warning(
                    f"{filename} has not been generated yet."
                )

    # -----------------------------------------------------
    # FOOTER
    # -----------------------------------------------------

    st.markdown("---")

    st.caption(
        "Customer Churn Prediction System | "
        "Machine Learning Project | Logistic Regression and SVM"
    )


if __name__ == "__main__":
    main()
