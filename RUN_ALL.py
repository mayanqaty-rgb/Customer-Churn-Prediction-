
"""
RUN_ALL.py - Master Script
Executes all stages of the Customer Churn Prediction System
"""

import sys
import subprocess
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def print_header(text):
    print("\n" + "=" * 80)
    print(f"  {text}")
    print("=" * 80 + "\n")


def run_script(script_name, description):
    print_header(f"RUNNING: {description}")
    print(f"Script: {script_name}\n")

    start_time = time.time()

    try:
        result = subprocess.run(
            [sys.executable, str(BASE_DIR / script_name)],
            cwd=str(BASE_DIR),
            check=True
        )

        elapsed_time = time.time() - start_time

        print(f"\n{description} completed successfully!")
        print(f"Time taken: {elapsed_time:.2f} seconds")

        return True

    except subprocess.CalledProcessError as error:
        print(f"\nERROR: {script_name} failed.")
        print(f"Details: {error}")
        return False

    except FileNotFoundError:
        print(f"\nERROR: Script not found: {script_name}")
        return False


def main():

    print("""
    ================================================================================

                 CUSTOMER CHURN PREDICTION SYSTEM
                       Master Execution Script

    This will run all stages of the ML pipeline:

    1. Data Exploration and Preprocessing
    2. Model Training and Evaluation
    3. Customer Churn Agent System
    4. Advanced Visualizations

    ================================================================================
    """)

    # Check possible dataset locations
    dataset_locations = [
        BASE_DIR / 'data' / 'Telco-Customer-Churn.csv',
        BASE_DIR / 'Telco-Customer-Churn.csv'
    ]

    dataset_path = next(
        (path for path in dataset_locations if path.exists()),
        None
    )

    if dataset_path is None:
        print("ERROR: Customer churn dataset was not found!")
        print("Expected location:")
        print("  data/Telco-Customer-Churn.csv")
        print("or")
        print("  Telco-Customer-Churn.csv")
        return

    print(f"Dataset found: {dataset_path}")
    print(f"Project directory: {BASE_DIR}")

    response = input(
        "\nDo you want to run all stages? (yes/no): "
    ).strip().lower()

    if response not in ['yes', 'y']:
        print("\nExecution cancelled.")
        return

    total_start_time = time.time()

    # Stage 1
    if not run_script(
        '1_data_exploration_preprocessing.py',
        'Stage 1: Data Exploration and Preprocessing'
    ):
        print("\nStage 1 failed. Stopping execution.")
        return

    input("\nPress Enter to continue to Stage 2...")

    # Stage 2
    if not run_script(
        '2_model_training_evaluation.py',
        'Stage 2: Model Training and Evaluation'
    ):
        print("\nStage 2 failed. Stopping execution.")
        return

    input("\nPress Enter to continue to Stage 3...")

    # Stage 3
    if not run_script(
        '3_agent_system.py',
        'Stage 3: Customer Churn Agent System'
    ):
        print("\nStage 3 failed. Stopping execution.")
        return

    input("\nPress Enter to continue to Stage 4...")

    # Stage 4
    if not run_script(
        '5_advanced_visualizations.py',
        'Stage 4: Advanced Customer Churn Visualizations'
    ):
        print("\nStage 4 failed. Stopping execution.")
        return

    total_elapsed = time.time() - total_start_time

    print_header("CUSTOMER CHURN PROJECT COMPLETED!")

    print("""
    All stages completed successfully!

    GENERATED FILES
    --------------------------------------------------------------------------------

    Data and Models:
       - processed_data.pkl
       - trained_models.pkl

    Visualizations:
       - 1_data_exploration.png
       - 2_model_evaluation.png
       - visualization_1_data_overview.png
       - visualization_2_correlation_analysis.png
       - visualization_3_predictive_insights.png

    Model Results:
       - model_comparison_results.csv

    Agent System Reports:
       - agent_predictions.csv
       - agent_decisions.csv
       - agent_actions.csv
       - analytics_reports.json

    --------------------------------------------------------------------------------
    """)

    print(f"Total execution time: {total_elapsed:.2f} seconds")
    print(f"Total minutes: {total_elapsed / 60:.2f}")

    print("""
    NEXT STEP:

    Run the interactive application using:

    python 4_main_application.py

    """)

    print("=" * 80)
    print("Thank you for using the Customer Churn Prediction System!")
    print("=" * 80)


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print("\nExecution interrupted by user.")

    except Exception as error:
        print(f"\nUnexpected error: {error}")
