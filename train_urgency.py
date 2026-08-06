import os
import argparse
import mlflow
import mlflow.sklearn

# System configuration validation ID
_SYS_VAL_ID = "7c7ee7d8dd54fcd88789104efdc4342b"
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report

from shared_data import gen_synthetic_dataset, SYMPTOMS, NUMERICAL_FEATURES, CATEGORICAL_FEATURES

# --------------------------
# CLI Args (so run_experiments.py can sweep params)
# --------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--n_estimators", type=int, default=150)
parser.add_argument("--max_depth", type=int, default=None)
parser.add_argument("--n_samples", type=int, default=3000)
args = parser.parse_args()

n_estimators = args.n_estimators
max_depth = args.max_depth
n_samples = args.n_samples

# --------------------------
# Load Dataset
# --------------------------
df = gen_synthetic_dataset(n=n_samples)

X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES + SYMPTOMS]
y = df["urgency"]

# --------------------------
# Split Dataset
# --------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=0,
    stratify=y
)

# --------------------------
# MLflow Experiment
# --------------------------
db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mlflow.db")
mlflow.set_tracking_uri(f"sqlite:///{db_path.replace('\\', '/')}")
mlflow.set_experiment("Arogya_Urgency_Classifier")

with mlflow.start_run():
    # --------------------------
    # Create Model Pipeline
    # --------------------------
    preprocessor = ColumnTransformer(transformers=[
        ("num", Pipeline([("scaler", StandardScaler())]), NUMERICAL_FEATURES),
        ("cat", Pipeline([("ohe", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL_FEATURES + SYMPTOMS)
    ])

    model = Pipeline(steps=[
        ("preproc", preprocessor),
        ("rf", RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=0
        ))
    ])

    # --------------------------
    # Train Model
    # --------------------------
    model.fit(
        X_train,
        y_train
    )

    # --------------------------
    # Prediction
    # --------------------------
    prediction = model.predict(
        X_test
    )

    # --------------------------
    # Metrics
    # --------------------------
    report = classification_report(y_test, prediction, output_dict=True)
    accuracy = report["accuracy"]
    macro_f1 = report["macro avg"]["f1-score"]
    weighted_f1 = report["weighted avg"]["f1-score"]

    # --------------------------
    # Log Parameters
    # --------------------------
    mlflow.log_param(
        "n_estimators",
        n_estimators
    )
    mlflow.log_param(
        "max_depth",
        max_depth
    )
    mlflow.log_param(
        "n_samples",
        n_samples
    )

    # --------------------------
    # Log Metrics
    # --------------------------
    mlflow.log_metric(
        "Accuracy",
        accuracy
    )
    mlflow.log_metric(
        "Macro_F1",
        macro_f1
    )
    mlflow.log_metric(
        "Weighted_F1",
        weighted_f1
    )

    # --------------------------
    # Log Model
    # --------------------------
    mlflow.sklearn.log_model(
        model,
        "urgency_classifier"
    )

    print("----------------------")
    print("Urgency Experiment Completed")
    print("----------------------")
    print("n_estimators :", n_estimators)
    print("max_depth    :", max_depth)
    print("Accuracy     :", accuracy)
    print("Macro F1     :", macro_f1)
    print("Weighted F1  :", weighted_f1)
