
"""
Stage 3: Customer Churn Multi-Agent System

This module contains four agents:
1. ML Prediction Agent - Predicts customer churn.
2. Reasoning Agent - Identifies possible churn factors.
3. Retention Action Agent - Suggests retention actions.
4. Reporting Agent - Generates churn analytics and reports.
"""

import pandas as pd
import numpy as np
import pickle
import json
from pathlib import Path
from datetime import datetime
import warnings

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent


# ============================================================================
# AGENT 1: MACHINE LEARNING PREDICTION AGENT
# ============================================================================

class MLPredictionAgent:
    """Predicts whether a customer is likely to leave the company."""

    def __init__(self):
        print("Initializing ML Prediction Agent...")

        with open(BASE_DIR / "trained_models.pkl", "rb") as file:
            model_data = pickle.load(file)

        self.model = model_data["best_model"]
        self.model_name = model_data["best_model_name"]
        self.preprocessor = model_data["preprocessor"]

        # Use the exact input columns and order used during model training.
        self.feature_names = list(self.preprocessor.feature_names_in_)

        print(f"Loaded model: {self.model_name}")

    def predict_single_customer(self, customer_data):
        """Predict churn for one customer."""

        customer_features = {
            feature: customer_data.get(feature, np.nan)
            for feature in self.feature_names
        }

        customer_df = pd.DataFrame([customer_features])

        # Apply the same preprocessing used during model training.
        processed_customer = self.preprocessor.transform(customer_df)

        prediction = int(self.model.predict(processed_customer)[0])
        probabilities = self.model.predict_proba(processed_customer)[0]

        # Churn is encoded as 1.
        churn_probability = float(probabilities[1])
        stay_probability = float(probabilities[0])

        if churn_probability >= 0.70:
            risk_level = "HIGH"
        elif churn_probability >= 0.40:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        return {
            "customer_id": str(customer_data.get("customerID", "Unknown")),
            "prediction": "CHURN" if prediction == 1 else "STAY",
            "churn_probability": round(churn_probability, 4),
            "stay_probability": round(stay_probability, 4),
            "risk_level": risk_level,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

    def predict_batch(self, customers_df):
        """Predict churn for multiple customers."""

        predictions = []

        for _, customer in customers_df.iterrows():
            predictions.append(
                self.predict_single_customer(customer.to_dict())
            )

        return pd.DataFrame(predictions)


# ============================================================================
# AGENT 2: REASONING AND DECISION AGENT
# ============================================================================

class ReasoningDecisionAgent:
    """Identifies possible churn factors and recommends retention actions."""

    def __init__(self):
        print("Initializing Reasoning & Decision Agent...")

    def _get_number(self, customer_data, column, default=0):
        try:
            value = customer_data.get(column, default)
            if pd.isna(value):
                return default
            return float(value)
        except (ValueError, TypeError):
            return default

    def identify_churn_factors(self, customer_data):
        """Identify customer characteristics that may be linked to churn."""

        factors = []

        contract = str(customer_data.get("Contract", "Unknown"))
        tenure = self._get_number(customer_data, "tenure")
        monthly_charges = self._get_number(
            customer_data, "MonthlyCharges"
        )
        internet_service = str(
            customer_data.get("InternetService", "Unknown")
        )
        tech_support = str(
            customer_data.get("TechSupport", "Unknown")
        )
        online_security = str(
            customer_data.get("OnlineSecurity", "Unknown")
        )
        payment_method = str(
            customer_data.get("PaymentMethod", "Unknown")
        )

        if contract == "Month-to-month":
            factors.append("Customer has a month-to-month contract")

        if tenure <= 12:
            factors.append("Customer has a short service history")

        if monthly_charges >= 80:
            factors.append("Customer has relatively high monthly charges")

        if tech_support == "No" and internet_service != "No":
            factors.append("Customer does not have technical support")

        if online_security == "No" and internet_service != "No":
            factors.append("Customer does not have online security")

        if payment_method == "Electronic check":
            factors.append("Customer uses electronic check payments")

        if not factors:
            factors.append("No major risk factors identified by the rules")

        return factors

    def analyze_and_decide(self, prediction, customer_data):
        """Combine the model prediction with rule-based analysis."""

        risk_level = prediction["risk_level"]
        factors = self.identify_churn_factors(customer_data)

        recommendations = []

        if risk_level == "HIGH":
            priority = "URGENT"
            recommendations.append(
                "Prioritize this customer for a retention review"
            )
        elif risk_level == "MEDIUM":
            priority = "MODERATE"
            recommendations.append(
                "Contact the customer with relevant service information"
            )
        else:
            priority = "LOW"
            recommendations.append(
                "Continue normal customer engagement"
            )

        if "month-to-month contract" in " ".join(factors).lower():
            recommendations.append(
                "Explain the benefits of longer-term contract options"
            )

        if "short service history" in " ".join(factors).lower():
            recommendations.append(
                "Offer onboarding support and check customer satisfaction"
            )

        if "high monthly charges" in " ".join(factors).lower():
            recommendations.append(
                "Review available plans that may better fit the customer's needs"
            )

        if any("technical support" in factor.lower() for factor in factors):
            recommendations.append(
                "Explain available technical support services"
            )

        if any("online security" in factor.lower() for factor in factors):
            recommendations.append(
                "Provide information about online security options"
            )

        if any("electronic check" in factor.lower() for factor in factors):
            recommendations.append(
                "Explain the available payment methods"
            )

        return {
            "customer_id": prediction["customer_id"],
            "risk_level": risk_level,
            "churn_probability": prediction["churn_probability"],
            "priority": priority,
            "possible_churn_factors": factors,
            "recommendations": recommendations,
            "decision_timestamp": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        }


# ============================================================================
# AGENT 3: CUSTOMER RETENTION ACTION AGENT
# ============================================================================

class RetentionActionAgent:
    """Creates simulated retention action plans based on agent decisions."""

    def __init__(self):
        print("Initializing Customer Retention Action Agent...")
        self.action_records = []

    def execute_actions(self, decision):
        """Create a suggested action plan. No real customer is contacted."""

        actions = []

        if decision["risk_level"] == "HIGH":
            actions.append("Flag customer for priority retention review")
            actions.append("Recommend a personalized retention offer")

        elif decision["risk_level"] == "MEDIUM":
            actions.append("Recommend a customer satisfaction follow-up")
            actions.append("Review suitable service plan options")

        else:
            actions.append("Continue regular customer engagement")

        actions.extend(decision["recommendations"])

        action_report = {
            "customer_id": decision["customer_id"],
            "risk_level": decision["risk_level"],
            "total_actions": len(actions),
            "suggested_actions": actions,
            "action_timestamp": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        }

        self.action_records.append(action_report)

        return action_report

    def get_all_actions(self):
        """Return all generated action plans."""

        return pd.DataFrame(self.action_records)


# ============================================================================
# AGENT 4: REPORTING AND ANALYTICS AGENT
# ============================================================================

class ReportingAnalyticsAgent:
    """Generates reports about customer churn predictions and risk levels."""

    def __init__(self):
        print("Initializing Reporting & Analytics Agent...")

    def generate_risk_distribution_report(self, predictions_df):
        """Count customers in each predicted risk category."""

        total = len(predictions_df)

        counts = predictions_df["risk_level"].value_counts().to_dict()

        high = counts.get("HIGH", 0)
        medium = counts.get("MEDIUM", 0)
        low = counts.get("LOW", 0)

        report = {
            "report_type": "Customer Churn Risk Distribution",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "total_customers": total,
            "risk_breakdown": {
                "HIGH": high,
                "MEDIUM": medium,
                "LOW": low
            },
            "risk_percentages": {
                "HIGH": round(high / total * 100, 2) if total else 0,
                "MEDIUM": round(medium / total * 100, 2) if total else 0,
                "LOW": round(low / total * 100, 2) if total else 0
            },
            "high_and_medium_risk_customers": high + medium
        }

        return report

    def generate_segment_analysis(self, predictions_df, customers_df):
        """Compare predicted churn risk across customer groups."""

        merged = predictions_df.merge(
            customers_df,
            left_on="customer_id",
            right_on="customerID",
            how="left"
        )

        segment_analysis = {}

        for column in ["Contract", "InternetService", "PaymentMethod"]:
            if column not in merged.columns:
                continue

            segment_analysis[column] = {}

            for segment in merged[column].dropna().unique():
                segment_data = merged[merged[column] == segment]

                segment_analysis[column][str(segment)] = {
                    "customer_count": int(len(segment_data)),
                    "high_risk_count": int(
                        (segment_data["risk_level"] == "HIGH").sum()
                    ),
                    "average_churn_probability": round(
                        float(segment_data["churn_probability"].mean()), 4
                    )
                }

        return {
            "report_type": "Customer Segment Analysis",
            "segments": segment_analysis
        }

    def create_dashboard_summary(self, risk_report, segment_report):
        """Create a readable text summary of the reports."""

        breakdown = risk_report["risk_breakdown"]
        percentages = risk_report["risk_percentages"]

        dashboard = f"""
============================================================
          CUSTOMER CHURN PREDICTION - DASHBOARD
============================================================
Generated: {risk_report['timestamp']}

CUSTOMER RISK DISTRIBUTION
------------------------------------------------------------
Total Customers Analyzed: {risk_report['total_customers']}

High Risk:   {breakdown['HIGH']} ({percentages['HIGH']}%)
Medium Risk: {breakdown['MEDIUM']} ({percentages['MEDIUM']}%)
Low Risk:    {breakdown['LOW']} ({percentages['LOW']}%)

High and Medium Risk Customers:
{risk_report['high_and_medium_risk_customers']}

CUSTOMER SEGMENT ANALYSIS
------------------------------------------------------------
"""

        for category, segments in segment_report["segments"].items():
            dashboard += f"\n{category}:\n"

            for segment, stats in segments.items():
                dashboard += (
                    f"  {segment}: "
                    f"{stats['customer_count']} customers, "
                    f"{stats['high_risk_count']} high-risk, "
                    f"average churn probability "
                    f"{stats['average_churn_probability']}\n"
                )

        dashboard += "\n============================================================\n"

        return dashboard


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("STAGE 3: CUSTOMER CHURN MULTI-AGENT SYSTEM")
    print("=" * 60)

    # Load the original customer data.
    with open(BASE_DIR / "processed_data.pkl", "rb") as file:
        processed_data = pickle.load(file)

    customers = processed_data["full_data"].copy()

    # Initialize the four agents.
    agent1 = MLPredictionAgent()
    agent2 = ReasoningDecisionAgent()
    agent3 = RetentionActionAgent()
    agent4 = ReportingAnalyticsAgent()

    print("\nAll four agents initialized successfully.")

    # Process a sample of customers.
    sample_size = min(100, len(customers))
    sample_customers = customers.sample(
        n=sample_size, random_state=42
    )

    all_predictions = []
    all_decisions = []
    all_actions = []

    print(f"\nProcessing {sample_size} customers...")

    for index, (_, customer) in enumerate(
        sample_customers.iterrows(), start=1
    ):
        customer_dict = customer.to_dict()

        prediction = agent1.predict_single_customer(customer_dict)
        decision = agent2.analyze_and_decide(
            prediction, customer_dict
        )
        action = agent3.execute_actions(decision)

        all_predictions.append(prediction)
        all_decisions.append(decision)
        all_actions.append(action)

        if index % 20 == 0:
            print(f"Processed {index}/{sample_size} customers")

    predictions_df = pd.DataFrame(all_predictions)
    decisions_df = pd.DataFrame(all_decisions)
    actions_df = pd.DataFrame(all_actions)

    # Generate reports.
    risk_report = agent4.generate_risk_distribution_report(
        predictions_df
    )

    segment_report = agent4.generate_segment_analysis(
        predictions_df, customers
    )

    dashboard = agent4.create_dashboard_summary(
        risk_report, segment_report
    )

    print("\n" + dashboard)

    # Save generated results.
    predictions_df.to_csv(
        BASE_DIR / "agent_predictions.csv", index=False
    )
    decisions_df.to_csv(
        BASE_DIR / "agent_decisions.csv", index=False
    )
    actions_df.to_csv(
        BASE_DIR / "agent_actions.csv", index=False
    )

    all_reports = {
        "risk_distribution": risk_report,
        "segment_analysis": segment_report
    }

    with open(BASE_DIR / "analytics_reports.json", "w") as file:
        json.dump(all_reports, file, indent=4)

    print("Results saved:")
    print("- agent_predictions.csv")
    print("- agent_decisions.csv")
    print("- agent_actions.csv")
    print("- analytics_reports.json")

    print("\nSTAGE 3 COMPLETED SUCCESSFULLY!")
