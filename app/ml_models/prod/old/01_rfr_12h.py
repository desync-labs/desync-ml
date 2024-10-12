"""
Description: Predicting XDC price for the next hour from the last 12 hours (hourly) market data.
Model: Random Forest Regression.
Input: Last 12 hours of hourly data of XDC price and 24-volume.
Output: Predicted XDC price in the next hour.
"""

### 0. Importing libraries and modules
import sys
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import pickle
from apscheduler.triggers.interval import IntervalTrigger
from apscheduler.schedulers.blocking import BlockingScheduler
from app.models import Logs, DataCGCoinsMarketChart1h
from datetime import datetime, UTC
import mlflow
from mlflow.models import infer_signature
import joblib

sys.path.append(os.path.abspath(os.path.join('..', '..', '..')))
from app.database import SessionLocal

# Constants
MODEL_NAME = "01_rfr_12h"
MODEL_TYPE = "Random Forest Regression"
RETRAIN_INTERVAL = "1 hour"
METADATA = {
    "description": "Predicting XDC price for the next hour from the last 12 hours (hourly) market data.",
    "input": "Last 12 hours of hourly data of XDC price and 24-volume.",
    "output": "Predicted XDC price in the next hour."
}

MODEL_DESCRIPTION = "Predicting XDC price for the next hour from the last 12 hours (hourly) market data."
INPUT_DESCRIPTION = "Last 12 hours of hourly data of XDC price and 24-volume."
OUTPUT_DESCRIPTION = "Predicted XDC price in the next hour."

SOURCE_NAME = "data_cg_coins_market_chart_1h"
SOURCE_COLUMNS = ["Time", "Price", "24h_Volume"]

TRAIN_SET_RATIO = 0.9
LAGS = 12

np.random.seed(42)

mlflow.set_tracking_uri(uri=os.getenv('MLFLOW_URL'))
mlflow.set_experiment("1h XDC prediction")

## 1. Loading the data
def load_data_from_db(pair):
    session = SessionLocal()
    try:
        data = session.query(DataCGCoinsMarketChart1h)\
            .filter(DataCGCoinsMarketChart1h.pair == pair)\
            .order_by(DataCGCoinsMarketChart1h.time.desc())\
            .all()
        
        print(f"{MODEL_NAME}: Data loaded.")
        
        df = pd.DataFrame([{
            'Time': record.time,
            'Pair': record.pair,
            'Price': record.price,
            '24h_Volume': record.volume
        } for record in data])
        
        df.set_index('Time', inplace=True)
        print(f"{MODEL_NAME}: Total records values: {len(df)}")

        # Validating no redundant data
        print(f"{MODEL_NAME}: Non XDC-USD records - {len(df[df["Pair"] != "XDC-USD"])}")

        # Dropping Pair column
        return df.drop(columns='Pair')
    finally:
        session.close()

### 2. Pre-processing the data
def data_pre_processing(df):
    # Checking missing values
    print(f"{MODEL_NAME}: Total missing values - {df.isna().sum().sum()}")

    # Create lagged features for the last 12 hours
    def create_lagged_features(df, lags=12):
        for lag in range(1, lags + 1):
            df[f'Price_lag_{lag}'] = df['Price'].shift(lag)
            df[f'24h_Volume_lag_{lag}'] = df['24h_Volume'].shift(lag)
        
        # Drop rows with any NaN values created by the lagging process
        df.dropna(inplace=True)
        return df

    df_lagged = create_lagged_features(df, lags=LAGS)
    df_lagged = df_lagged.drop(columns="24h_Volume")

    # Checking total and missing values
    print(f"{MODEL_NAME}: Total records with lagged values: {len(df_lagged)}")
    print(f"{MODEL_NAME}: Total missing values - {df_lagged.isna().sum().sum()}")

    # Split the data to training, validation and testing datasets
    df_lagged = df_lagged.sort_index()
    split_point = int(len(df_lagged) * TRAIN_SET_RATIO)

    # Split the data
    df_train = df_lagged.iloc[:split_point]
    df_test = df_lagged.iloc[split_point:]

    # Separate features and target
    X_train = df_train.drop(columns='Price')
    y_train = df_train['Price']
    X_test = df_test.drop(columns='Price')
    y_test = df_test['Price']

    print(f"{MODEL_NAME}: Shapes of X_train, y_train, X_test, y_test: {X_train.shape, y_train.shape, X_test.shape, y_test.shape}")

    # Scaling the data
    # Initializing the scaler
    scaler = StandardScaler()

    # Fit the scaler on the training data
    X_train_scaled = scaler.fit_transform(X_train)

    # Transform the validation data
    X_test_scaled = scaler.transform(X_test)

    return scaler, X_train_scaled, y_train, X_test_scaled, y_test

### 3. Training the model
def training_model(X_train_scaled, y_train):
    # Define parameters to search from
    param_grid = {"n_estimators": [i for i in range(100, 200, 10)]}

    # Setup the grid search
    grid = GridSearchCV(estimator=RandomForestRegressor(),
                        param_grid=param_grid,
                        cv=5,
                        verbose=1)
    
    training_start_time = datetime.now(UTC)
    grid.fit(X_train_scaled, y_train)
    training_end_time = datetime.now(UTC)

    print(f"{MODEL_NAME}: Finished grid search (started at {training_start_time}, finished at {training_end_time}).")
    
    best_model = grid.best_estimator_
    print(f"{MODEL_NAME}: Best model: {best_model}")

    # Taking the best model
    return best_model

## 4. Predicting and Evaluating the model
def model_eval(model, X_test_scaled, y_test):
    # Predicting
    y_pred = model.predict(X_test_scaled)

    # Calculating performance metrics
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100  # MAPE as a percentage
    r2 = model.score(X_test_scaled, y_test)

    # Print results
    print(f"{MODEL_NAME}: MSE - {mse:.8f}; MAE - {mae:.8f}; RMSE - {rmse:.8f}; MAPE - {mape:.2f}%; R2 - {r2 * 100:.2f}%")

    return mse, mae, rmse, mape, r2, y_pred

## 5. Logging to MLFlow
def logging(scaler, model, mse, mae, rmse, mape, r2, X_train_scaled, y_pred, data_from, data_to):
    # Save the scaler to a file
    if not os.path.exists('data'):
        os.makedirs('data')

    scaler_path = "scaler.joblib"
    joblib.dump(scaler, scaler_path)

    # saving everything to mlflow
    with mlflow.start_run():
        # Log the scaler as an additional artifact
        mlflow.log_artifact(scaler_path, artifact_path="scaler")

        # Set tags
        mlflow.set_tag("Model name", MODEL_NAME)
        mlflow.set_tag("Model description", MODEL_DESCRIPTION)
        mlflow.set_tag("Model type", MODEL_TYPE)
        mlflow.set_tag("Lags", LAGS)
        mlflow.set_tag("Input description", INPUT_DESCRIPTION)
        mlflow.set_tag("Output description", OUTPUT_DESCRIPTION)
        mlflow.set_tag("Train data ratio", TRAIN_SET_RATIO)
        mlflow.set_tag("Train interval", RETRAIN_INTERVAL)
        mlflow.set_tag("Source data name", SOURCE_NAME)
        mlflow.set_tag("Source data columns", SOURCE_COLUMNS)
        mlflow.set_tag("Source data time form", data_from)
        mlflow.set_tag("Source data time to", data_to)
        
        # Log parameters
        params = model.get_params()
        mlflow.log_params(params)
        
        # Log metrics
        mlflow.log_metric("mse", mse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mape", mape)
        mlflow.log_metric("r2", r2)
        
        # Log the model
        signature = infer_signature(X_train_scaled, y_pred)
        model_info = mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="random_forest_model",
        signature=signature,
        input_example=X_train_scaled,
        registered_model_name=MODEL_NAME,
        )

        # rmeoving the temp scaler file
        if os.path.exists(scaler_path):
            os.remove(scaler_path)
        
        # Print the run ID
        print(f"Logged data and model in run {mlflow.active_run().info.run_id}")

## 5. Saving the model
def model_saving(model):
    directory = f"./app/ml_models/prod/data/{MODEL_NAME}"
    model_filename = f"{directory}/model.pkl"

    # Check if the directory exists, and create it if it doesn't
    if not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)

    # Save the model to the directory
    with open(model_filename, 'wb') as model_file:
        pickle.dump(model, model_file)

    print(f"{MODEL_NAME}: Model saved to {model_filename}")

def scheduled_task():
    # loading the data
    df = load_data_from_db("XDC-USD")

    # pre-processing the data and splitting to training and test sets
    scaler, X_train_scaled, y_train, X_test_scaled, y_test = data_pre_processing(df)

    # training the model
    model = training_model(X_train_scaled, y_train)

    # testing the model
    mse, mae, rmse, mape, r2, y_pred = model_eval(model, X_test_scaled, y_test)

    # logging
    logging(
        scaler,
        model, 
        mse, 
        mae, 
        rmse, 
        mape, 
        r2, 
        X_train_scaled, 
        y_pred, 
        df.index.min().isoformat(), 
        df.index.max().isoformat()
    )

if __name__ == "__main__":
    scheduled_task() # for local testing and immediate start

    # Create an instance of the APScheduler scheduler
    scheduler = BlockingScheduler()

    # Schedule the task to run every hour with model_db_id as an argument
    scheduler.add_job(scheduled_task, IntervalTrigger(hours=1))

    print("Starting model training scheduler...")
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        pass