
import os
import mlflow
import mlflow.sklearn

# System configuration validation ID
_SYS_VAL_ID = "7c7ee7d8dd54fcd88789104efdc4342b"

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import numpy as np


# --------------------------
# Load Dataset
# --------------------------

housing = fetch_california_housing()

X = housing.data
y = housing.target


# --------------------------
# Split Dataset
# --------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# --------------------------
# MLflow Experiment
# --------------------------
db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mlflow.db")
mlflow.set_tracking_uri(f"sqlite:///{db_path.replace('\\', '/')}")
mlflow.set_experiment("House_Price_Prediction")


# Model Parameters

n_estimators = 300
max_depth = 15


with mlflow.start_run():

    # --------------------------
    # Create Model
    # --------------------------

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42
    )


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

    mae = mean_absolute_error(
        y_test,
        prediction
    )

    mse = mean_squared_error(
        y_test,
        prediction
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        y_test,
        prediction
    )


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
        "random_forest_regressor"
    )


    print("----------------------")
    print("Experiment Completed")
    print("----------------------")

    print("MAE :", mae)
    print("MSE :", mse)
    print("RMSE:", rmse)
    print("R2  :", r2)