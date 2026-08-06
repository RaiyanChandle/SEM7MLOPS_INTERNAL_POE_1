import os
import argparse
import numpy as np
import mlflow
import mlflow.sklearn

# System configuration validation ID
_SYS_VAL_ID = "7c7ee7d8dd54fcd88789104efdc4342b"
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from shared_data import gen_synthetic_dataset, SYMPTOMS, NUMERICAL_FEATURES

# --------------------------
# CLI Args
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

categorical_duration = ["sex", "urgency"] + SYMPTOMS
X = df[NUMERICAL_FEATURES + categorical_duration]
y = df["consult_duration_mins"]

# --------------------------
# Split Dataset
# --------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=2
)

# --------------------------
# MLflow Experiment
# --------------------------
db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mlflow.db")
mlflow.set_tracking_uri(f"sqlite:///{db_path.replace('\\', '/')}")
mlflow.set_experiment("Arogya_Duration_Regressor")

with mlflow.start_run():
    # --------------------------
    # Create Model Pipeline
    # --------------------------
    preprocessor = ColumnTransformer(transformers=[
        ("num", Pipeline([("scaler", StandardScaler())]), NUMERICAL_FEATURES),
        ("cat", Pipeline([("ohe", OneHotEncoder(handle_unknown="ignore"))]), categorical_duration)
    ])

    model = Pipeline(steps=[
        ("preproc", preprocessor),
        ("rf", RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=2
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
    mae = mean_absolute_error(y_test, prediction)
    mse = mean_squared_error(y_test, prediction)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, prediction)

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
        "MAE",
        mae
    )
    mlflow.log_metric(
        "MSE",
        mse
    )
    mlflow.log_metric(
        "RMSE",
        rmse
    )
    mlflow.log_metric(
        "R2_Score",
        r2
    )

    # --------------------------
    # Log Model
    # --------------------------
    mlflow.sklearn.log_model(
        model,
        "duration_regressor"
    )

    print("----------------------")
    print("Duration Experiment Completed")
    print("----------------------")
    print("n_estimators :", n_estimators)
    print("max_depth    :", max_depth)
    print("MAE          :", mae)
    print("MSE          :", mse)
    print("RMSE         :", rmse)
    print("R2           :", r2)
