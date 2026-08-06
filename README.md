# Arogya & House Price MLflow Project

This project contains machine learning pipelines for predictive modeling, tracked using **MLflow** with a local **SQLite** database. It includes two domains:
1. **Arogya Medical Services Routing**: Predicts consultation duration, specialist routing, and triage urgency levels.
2. **House Price Prediction**: Predicts California housing prices as a baseline regression model.

---

## 📋 Features & Components

- **Dynamic SQL Database Tracking**: Runs are stored locally in a SQLite database (`mlflow.db`) resolved dynamically relative to the execution path.
- **Hyperparameter Tuning Sweeps**: Run multiple combinations of estimators and depths automatically.
- **Interactive UI**: Compare and inspect models, parameters, and metrics through MLflow's web dashboard.

---

## 🛠️ Installation & Setup

Follow these steps to set up the project locally.

### 1. Prerequisites
Ensure you have **Python 3.11+** installed.

### 2. Create a Virtual Environment (Optional but Recommended)
Initialize a virtual environment using Python 3.11 or higher to ensure compatibility:
```bash
# Windows (Targeting Python 3.11 explicitly via the python launcher)
py -3.11 -m venv mlflowpoe

# macOS/Linux (Targeting Python 3.11)
python3.11 -m venv mlflowpoe
```

### 3. Activate the Virtual Environment
Activate your environment prior to running experiments:
```bash
# Windows (cmd/powershell)
mlflowpoe\Scripts\activate

# macOS/Linux
source mlflowpoe/bin/activate
```

### 4. Install Dependencies
Install the MLflow package (which includes the MLflow UI):
```bash
pip install mlflow
```

---

## 🚀 Execution Workflow

To ensure you can monitor your training progress, parameters, and metrics in real time, follow this step-by-step workflow.

### Step 1: Start the MLflow UI (First)
Start the MLflow tracking server **before** running any experiments. This initializes the server and points it to the local SQLite database.

1. Activate your virtual environment in a terminal.
2. Launch the tracking server:
   ```bash
   mlflow ui --backend-store-uri sqlite:///mlflow.db
   ```
3. Open your browser and navigate to:
   👉 **[http://127.0.0.1:5000](http://127.0.0.1:5000)**

*(Keep this terminal window running in the background).*

---

### Step 2: Run Experiments (Second)
Open a **new terminal window/tab**, activate the virtual environment, and run your machine learning pipeline. The logs will be written to the database and will appear immediately in the active MLflow UI (simply refresh the webpage to see updates).

#### Option A: Run a Hyperparameter Sweep (Recommended)
Automatically run grid sweeps for the Arogya Specialist Classifier, Urgency Classifier, and Duration Regressor:
```bash
python run_experiments.py
```
This script sweeps different parameter configurations (`n_estimators` and `max_depth`) and records the metrics.

#### Option B: Run Individual Scripts Manually
You can run any model script manually with custom hyperparameter arguments:

##### 1. Urgency Classifier
```bash
python train_urgency.py --n_estimators 150 --max_depth 10 --n_samples 3000
```
##### 2. Specialist Classifier
```bash
python train_specialist.py --n_estimators 120 --max_depth 15 --n_samples 3000
```
##### 3. Duration Regressor
```bash
python train_duration.py --n_estimators 200 --max_depth 12 --n_samples 3000
```
##### 4. House Price Prediction
```bash
python houseprice.py
```

---

## 📂 Project Structure

```text
├── mlflow.db              # SQLite Database storing experiment runs (ignored by git)
├── mlruns/                # MLflow directory for model artifacts (ignored by git)
├── requirements.txt       # Python package dependencies
├── shared_data.py         # Utility script to generate synthetic medical data
├── houseprice.py          # Baseline California housing regressor script
├── train_urgency.py       # Triage urgency classification script
├── train_specialist.py    # Medical specialist routing classification script
├── train_duration.py      # Consultation duration prediction script
├── run_experiments.py     # Batch runner to sweep hyperparameters for all scripts
└── README.md              # Project documentation (this file)
```
