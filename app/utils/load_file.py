import os
import mlflow.sklearn
import mlflow
from mlflow.tracking import MlflowClient
import joblib

mlflow.set_tracking_uri(uri=os.getenv('MLFLOW_URL'))
        
def load_model_mlflow(model_name):
    # Load model from the moelflow
    model_uri = f"models:/{model_name}/latest"

    # Load the model
    model = mlflow.sklearn.load_model(model_uri)

    if not model:
        print(f"Model '{model_name}' does not exist.")
        return None

    print("Model loaded successfully")
    
    return model

def load_scaler_mlflow(model_name):
    # loading the scaler
    client = mlflow.tracking.MlflowClient()

    # Get latest model version and associated run ID
    model_version_details = client.get_latest_versions(model_name, stages=["None"])[0]
    run_id = model_version_details.run_id

    # Path to scaler in artifacts
    artifact_path = "scaler/scaler.joblib"

    # Download scaler artifact
    scaler_uri = client.download_artifacts(run_id, artifact_path)

    # Load the scaler
    scaler_loaded = joblib.load(scaler_uri)

    print("Scaler loaded successfully.")
    
    return scaler_loaded

def get_latest_run(experiment_name: str, model_name: str):
    client = MlflowClient()

    # Get the experiment by name
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        return None
    
    experiment_id = experiment.experiment_id

    runs = client.search_runs(
        experiment_ids=[experiment_id],  # Search within the specific experiment
        filter_string=f"tags.`Model name` = '{model_name}'",  # Search by model name tag
        order_by=["end_time DESC"],  # Order by end time to get the latest run
        max_results=1
    )

    if not runs:
        return None
    
    latest_run = runs[0]
    run_id = latest_run.info.run_id

    # Retrieve details of the latest run
    run_info = client.get_run(run_id)
    run_data = run_info.data
    
    # Fetch metrics, parameters, and timestamps from the run
    metrics = run_data.metrics
    finished_time = run_info.info.end_time  # This returns the timestamp when the run ended
    
    return {"finished_time": finished_time, "mse": metrics["mse"]}