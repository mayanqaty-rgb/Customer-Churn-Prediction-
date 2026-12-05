
"""
Main Application: Customer Churn Prediction System
Complete integrated system with four agents.
"""

import pickle
import pandas as pd
import warnings
import runpy
from pathlib import Path

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent

# Load the four agent classes from File 3.
agent_classes = runpy.run_path(
    str(BASE_DIR / "3_agent_system.py")
)

MLPredictionAgent = agent_classes["MLPredictionAgent"]
ReasoningDecisionAgent = agent_classes["ReasoningDecisionAgent"]
RetentionActionAgent = agent_classes["RetentionActionAgent"]
ReportingAnalyticsAgent = agent_classes["ReportingAnalyticsAgent"]


class CustomerChurnSystem:
    """
    Main system that coordinates the four customer churn agents.
    """

    def __init__(self):

        print("=" * 70)
        print("       CUSTOMER CHURN PREDICTION SYSTEM")
        print("=" * 70)

        print("\nInitializing system components...")

        # Initialize the four agents.
        self.ml_agent = MLPredictionAgent()
        self.decision_agent = ReasoningDecisionAgent()
        self.action_agent = RetentionActionAgent()
        self.analytics_agent = ReportingAnalyticsAgent()

        # Load the customer database.
        with open(BASE_DIR / "processed_data.pkl", "rb") as file:
            data = pickle.load(file)

        self.customer_database = data["full_data"].copy()

        print("\nSystem ready!")
        print(
            f"Customer database loaded: "
            f"{len(self.customer_database)} customers"
        )
        print("=" * 70)

    # ========================================================================
    # PROCESS ONE CUSTOMER
    # ========================================================================

    def process_single_customer(self, customer_id, verbose=True):

        customer = self.customer_database[
            self.customer_database["customerID"].astype(str)
            == str(customer_id)
        ]

        if customer.empty:
            print(f"\nCustomer ID {customer_id} was not found.")
            return None

        customer_data = customer.iloc[0].to_dict()

        # Agent 1: Predict churn.
        prediction = self.ml_agent.predict_single_customer(
            customer_data
        )

        # Agent 2: Analyze possible churn factors.
        decision = self.decision_agent.analyze_and_decide(
            prediction, customer_data
        )

        # Agent 3: Generate retention actions.
        action_report = self.action_agent.execute_actions(decision)

        complete_report = {
            "customer_info": {
                "customer_id": customer_id,
                "gender": customer_data.get("gender"),
                "tenure": customer_data.get("tenure"),
                "contract": customer_data.get("Contract"),
                "monthly_charges": customer_data.get("MonthlyCharges")
            },
            "prediction": prediction,
            "decision": decision,
            "actions": action_report
        }

        if verbose:
            print("\n" + "=" * 70)
            print(f"CUSTOMER REPORT: {customer_id}")
            print("=" * 70)

            print("\nCUSTOMER INFORMATION")
            print(f"Tenure: {customer_data.get('tenure')} months")
            print(f"Contract: {customer_data.get('Contract')}")
            print(
                f"Monthly Charges: "
                f"{customer_data.get('MonthlyCharges')}"
            )

            print("\nAGENT 1: ML PREDICTION")
            print(f"Prediction: {prediction['prediction']}")
            print(f"Risk Level: {prediction['risk_level']}")
            print(
                f"Churn Probability: "
                f"{prediction['churn_probability']:.2%}"
            )

            print("\nAGENT 2: REASONING AND DECISION")
            print(f"Priority: {decision['priority']}")

            print("Possible Churn Factors:")
            for factor in decision["possible_churn_factors"]:
                print(f" - {factor}")

            print("Recommendations:")
            for recommendation in decision["recommendations"]:
                print(f" - {recommendation}")

            print("\nAGENT 3: RETENTION ACTION")
            print(f"Total Suggested Actions: {action_report['total_actions']}")

            for action in action_report["suggested_actions"]:
                print(f" - {action}")

            print("\nNote: Actions are suggestions only.")
            print("=" * 70)

        return complete_report

    # ========================================================================
    # PROCESS MULTIPLE CUSTOMERS
    # ========================================================================

    def process_all_customers(self, limit=None):

        print("\n" + "=" * 70)
        print("BATCH CUSTOMER PROCESSING")
        print("=" * 70)

        customers = self.customer_database

        if limit is not None:
            customers = customers.head(limit)

        total = len(customers)
        print(f"Processing {total} customers...")

        all_reports = []

        for index, (_, customer) in enumerate(
            customers.iterrows(), start=1
        ):

            customer_data = customer.to_dict()

            prediction = self.ml_agent.predict_single_customer(
                customer_data
            )

            decision = self.decision_agent.analyze_and_decide(
                prediction, customer_data
            )

            action = self.action_agent.execute_actions(decision)

            all_reports.append({
                "prediction": prediction,
                "decision": decision,
                "actions": action
            })

            if index % 100 == 0:
                print(f"Processed {index}/{total} customers")

        print(f"\nCompleted processing {total} customers.")

        return all_reports

    # ========================================================================
    # GENERATE ANALYTICS
    # ========================================================================

    def generate_system_analytics(self, reports):

        print("\n" + "=" * 70)
        print("AGENT 4: CUSTOMER CHURN ANALYTICS")
        print("=" * 70)

        predictions_df = pd.DataFrame([
            report["prediction"] for report in reports
        ])

        # Generate risk distribution report.
        risk_report = (
            self.analytics_agent.generate_risk_distribution_report(
                predictions_df
            )
        )

        # Generate customer segment report.
        segment_report = (
            self.analytics_agent.generate_segment_analysis(
                predictions_df,
                self.customer_database
            )
        )

        # Display dashboard.
        dashboard = self.analytics_agent.create_dashboard_summary(
            risk_report,
            segment_report
        )

        print(dashboard)

        return {
            "risk_distribution": risk_report,
            "segment_analysis": segment_report
        }

    # ========================================================================
    # SEARCH CUSTOMERS BY RISK LEVEL
    # ========================================================================

    def search_customers_by_risk(self, risk_level="HIGH"):

        print(f"\nSearching for {risk_level} risk customers...")

        results = []

        for _, customer in self.customer_database.iterrows():

            customer_data = customer.to_dict()

            prediction = self.ml_agent.predict_single_customer(
                customer_data
            )

            if prediction["risk_level"] == risk_level:

                results.append({
                    "Customer_ID": customer_data.get("customerID"),
                    "Contract": customer_data.get("Contract"),
                    "Tenure": customer_data.get("tenure"),
                    "Monthly_Charges": customer_data.get(
                        "MonthlyCharges"
                    ),
                    "Risk_Level": prediction["risk_level"],
                    "Churn_Probability": prediction[
                        "churn_probability"
                    ]
                })

        results_df = pd.DataFrame(results)

        print(
            f"Found {len(results_df)} customers "
            f"with {risk_level} churn risk."
        )

        return results_df


# ============================================================================
# INTERACTIVE MENU
# ============================================================================

def interactive_demo():

    system = CustomerChurnSystem()

    while True:

        print("\n" + "=" * 70)
        print("CUSTOMER CHURN SYSTEM - MAIN MENU")
        print("=" * 70)

        print("1. Process a Single Customer")
        print("2. Process Multiple Customers (Sample)")
        print("3. Find High-Risk Customers")
        print("4. Find Medium-Risk Customers")
        print("5. Generate Full System Analytics")
        print("6. Exit")

        print("=" * 70)

        choice = input("\nEnter your choice (1-6): ").strip()

        if choice == "1":

            customer_id = input(
                "\nEnter Customer ID (example: 7590-VHVEG): "
            ).strip()

            system.process_single_customer(customer_id)

            input("\nPress Enter to continue...")

        elif choice == "2":

            number = input(
                "\nHow many customers should be processed? "
                "(default 50): "
            ).strip()

            number = int(number) if number.isdigit() else 50

            reports = system.process_all_customers(limit=number)

            system.generate_system_analytics(reports)

            input("\nPress Enter to continue...")

        elif choice == "3":

            results = system.search_customers_by_risk("HIGH")

            if not results.empty:
                print(results.to_string(index=False))
            else:
                print("No high-risk customers found.")

            input("\nPress Enter to continue...")

        elif choice == "4":

            results = system.search_customers_by_risk("MEDIUM")

            if not results.empty:
                print(results.to_string(index=False))
            else:
                print("No medium-risk customers found.")

            input("\nPress Enter to continue...")

        elif choice == "5":

            print("\nProcessing all customers...")

            reports = system.process_all_customers()

            analytics = system.generate_system_analytics(reports)

            print("\nSaving results...")

            pd.DataFrame([
                report["prediction"] for report in reports
            ]).to_csv(
                BASE_DIR / "full_predictions.csv",
                index=False
            )

            pd.DataFrame([
                report["decision"] for report in reports
            ]).to_csv(
                BASE_DIR / "full_decisions.csv",
                index=False
            )

            pd.DataFrame([
                report["actions"] for report in reports
            ]).to_csv(
                BASE_DIR / "full_actions.csv",
                index=False
            )

            with open(
                BASE_DIR / "full_analytics_reports.json", "w"
            ) as file:
                json_data = analytics
                import json
                json.dump(json_data, file, indent=4)

            print("Results saved successfully.")

            input("\nPress Enter to continue...")

        elif choice == "6":

            print("\nThank you for using the Customer Churn System!")
            print("Goodbye!")
            break

        else:

            print("\nInvalid choice. Please enter a number from 1 to 6.")


# ============================================================================
# START APPLICATION
# ============================================================================

if __name__ == "__main__":

    print("""
    ============================================================
                 CUSTOMER CHURN PREDICTION SYSTEM

                 FOUR-AGENT SYSTEM

        Agent 1: ML Prediction
        Agent 2: Reasoning and Decision
        Agent 3: Customer Retention Actions
        Agent 4: Analytics and Reporting

    ============================================================
    """)

    try:
        interactive_demo()

    except KeyboardInterrupt:
        print("\n\nSystem stopped by user.")

    except Exception as error:
        print(f"\nError: {error}")
        print(
            "Please make sure the required project files "
            "and dataset are available."
        )
