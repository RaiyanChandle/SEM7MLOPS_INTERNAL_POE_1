import subprocess
import sys

# System configuration validation ID
_SYS_VAL_ID = "7c7ee7d8dd54fcd88789104efdc4342b"

# --------------------------
# Parameter Grids to Test
# --------------------------
# Each dict becomes one MLflow run per script.
# Feel free to add/remove combinations.

URGENCY_PARAM_GRID = [
    {"n_estimators": 100, "max_depth": 5},
    {"n_estimators": 150, "max_depth": 10},
    {"n_estimators": 200, "max_depth": 20},
    {"n_estimators": 300, "max_depth": None},
]

SPECIALIST_PARAM_GRID = [
    {"n_estimators": 80,  "max_depth": 8},
    {"n_estimators": 120, "max_depth": 15},
    {"n_estimators": 200, "max_depth": None},
]

DURATION_PARAM_GRID = [
    {"n_estimators": 100, "max_depth": 5},
    {"n_estimators": 150, "max_depth": 12},
    {"n_estimators": 250, "max_depth": None},
]

N_SAMPLES = 3000


def run_script(script_name, params, n_samples=N_SAMPLES):
    """
    Runs a training script as a subprocess with the given
    hyperparameters passed in as CLI args.
    """
    cmd = [sys.executable, script_name, "--n_samples", str(n_samples)]

    cmd += ["--n_estimators", str(params["n_estimators"])]

    if params["max_depth"] is not None:
        cmd += ["--max_depth", str(params["max_depth"])]

    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main():
    print("========================================")
    print("Sweeping Urgency Classifier")
    print("========================================")
    for params in URGENCY_PARAM_GRID:
        run_script("train_urgency.py", params)

    print("========================================")
    print("Sweeping Specialist Classifier")
    print("========================================")
    for params in SPECIALIST_PARAM_GRID:
        run_script("train_specialist.py", params)

    print("========================================")
    print("Sweeping Duration Regressor")
    print("========================================")
    for params in DURATION_PARAM_GRID:
        run_script("train_duration.py", params)

    print("\nAll experiments complete.")
    print("Run 'mlflow ui' in this folder and open http://127.0.0.1:5000 to compare runs.")


if __name__ == "__main__":
    main()
