
"""
SETUP_CHECK.py - Customer Churn Environment Verification
Checks whether dependencies, dataset, and project files are ready.
"""

import sys
from pathlib import Path
import importlib.util

BASE_DIR = Path(__file__).resolve().parent


def print_header(text):
    print("\n" + "=" * 80)
    print(f"  {text}")
    print("=" * 80)


def check_python_version():
    print("\nChecking Python Version...")

    version = sys.version_info

    if version.major == 3 and version.minor >= 8:
        print(f"   PASS: Python {version.major}.{version.minor}.{version.micro}")
        return True

    print(f"   FAIL: Python {version.major}.{version.minor}.{version.micro}")
    print("   Python 3.8 or newer is required.")
    return False


def check_dependencies():
    print("\nChecking Dependencies...")

    required = {
        "pandas": "pandas",
        "numpy": "numpy",
        "matplotlib": "matplotlib",
        "seaborn": "seaborn",
        "scikit-learn": "sklearn",
        "streamlit": "streamlit"
    }

    all_ok = True

    for package, import_name in required.items():

        if importlib.util.find_spec(import_name) is not None:
            print(f"   PASS: {package}")
        else:
            print(f"   FAIL: {package} - NOT INSTALLED")
            all_ok = False

    return all_ok


def check_dataset():
    print("\nChecking Customer Churn Dataset...")

    possible_paths = [
        BASE_DIR / "data" / "Telco-Customer-Churn.csv",
        BASE_DIR / "Telco-Customer-Churn.csv"
    ]

    for dataset_path in possible_paths:

        if dataset_path.exists():
            size = dataset_path.stat().st_size
            print(f"   PASS: {dataset_path.name}")
            print(f"   Location: {dataset_path}")
            print(f"   Size: {size:,} bytes")
            return True

    print("   FAIL: Telco-Customer-Churn.csv was not found.")
    print("   Place it in the project folder or its data folder.")
    return False


def check_scripts():
    print("\nChecking Python Scripts...")

    scripts = [
        "1_data_exploration_preprocessing.py",
        "2_model_training_evaluation.py",
        "3_agent_system.py",
        "4_main_application.py",
        "5_advanced_visualizations.py",
        "RUN_ALL.py",
        "SETUP_CHECK.py",
        "app.py"
    ]

    all_ok = True

    for script in scripts:

        if (BASE_DIR / script).exists():
            print(f"   PASS: {script}")
        else:
            print(f"   FAIL: {script} - NOT FOUND")
            all_ok = False

    return all_ok


def check_documentation():
    print("\nChecking Project Files...")

    files = [
        "requirements.txt",
        "README.md",
        "QUICK_START.md",
        "PROJECT_SUMMARY.md"
    ]

    all_ok = True

    for filename in files:

        if (BASE_DIR / filename).exists():
            print(f"   PASS: {filename}")
        else:
            print(f"   WARNING: {filename} - NOT FOUND")
            if filename == "requirements.txt":
                all_ok = False

    return all_ok


def main():

    print_header("CUSTOMER CHURN PREDICTION SYSTEM - SETUP CHECK")

    print(f"Project Directory: {BASE_DIR}")

    results = {
        "Python Version": check_python_version(),
        "Dependencies": check_dependencies(),
        "Dataset": check_dataset(),
        "Python Scripts": check_scripts(),
        "Project Files": check_documentation()
    }

    print_header("SETUP VERIFICATION SUMMARY")

    all_passed = all(results.values())

    for check, passed in results.items():

        status = "PASS" if passed else "FAIL"
        print(f"   {check:.<45} {status}")

    print("\n" + "=" * 80)

    if all_passed:

        print("""
ALL CHECKS PASSED!

Your environment and project files are ready.

Next:
1. Run: python RUN_ALL.py
2. Start the web dashboard: streamlit run app.py
3. Or start the interactive application:
   python 4_main_application.py
""")

    else:

        print("""
SOME CHECKS FAILED!

Please review the messages above.

For missing dependencies:
   pip install -r requirements.txt

For a missing dataset:
   Place Telco-Customer-Churn.csv in the project folder
   or inside its data folder.
""")

    print("=" * 80)


if __name__ == "__main__":

    try:
        main()

    except Exception as error:
        print(f"\nSetup check error: {error}")
