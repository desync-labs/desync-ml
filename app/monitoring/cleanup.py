import sys
import os
from datetime import datetime, timedelta, UTC
import mlflow
import shutil
from mlflow.tracking import MlflowClient
from dotenv import load_dotenv

from apscheduler.triggers.interval import IntervalTrigger
from apscheduler.schedulers.blocking import BlockingScheduler

sys.path.append(os.path.abspath(os.path.join('..', '..', '..')))

# Load environment variables
load_dotenv()

mlflow.set_tracking_uri(uri=os.getenv('MLFLOW_URL'))

# Constants
CHECKING_INTERVAL_HOURS = 24 # Running cleanup check-up every N hours
AGE_THRESHOLD_DAYS = int(os.getenv('ARTIFACT_DELETION_AGE_THRESHOLD_DAYS', 30)) # How old artifacts should be deleted (in days)
MLFLOW_ARTIFACTS_ROOT = "./mlartifacts"  # Root directory of MLflow artifacts

def cleanup() -> None:
    client = MlflowClient()

    # Get all experiments
    experiments = client.search_experiments()

    for experiment in experiments:
        try:
            print(f"Processing experiment: {experiment.name} (ID: {experiment.experiment_id})")
            
            # Use pagination to get all runs
            runs = []
            next_page_token = None
            while True:
                page = client.search_runs(
                    experiment_ids=[experiment.experiment_id],
                    max_results=1000,  # Adjust this value based on your needs
                    page_token=next_page_token
                )
                runs.extend(page)
                next_page_token = page.token
                if next_page_token is None:
                    break

            print(f"Found {len(runs)} runs for experiment {experiment.name}")

            for run in runs:
                if run.info.end_time is None:
                    continue
                
                end_time = datetime.fromtimestamp(run.info.end_time / 1000.0, UTC)
                days_old = (datetime.now(UTC) - end_time).days

                if days_old > AGE_THRESHOLD_DAYS:
                    # Construct the path to the artifacts folder
                    artifacts_path = os.path.join(MLFLOW_ARTIFACTS_ROOT, experiment.experiment_id, run.info.run_id, "artifacts")
                    
                    if os.path.exists(artifacts_path):
                        try:
                            shutil.rmtree(artifacts_path)
                            print(f"Deleted artifacts for run {run.info.run_id} ({days_old} days old)")
                        except Exception as e:
                            print(f"Error deleting artifacts for run {run.info.run_id}: {str(e)}")
                    else:
                        print(f"Artifacts path does not exist: {artifacts_path}")

        except Exception as e:
            print(f"Error processing experiment '{experiment.name}': {str(e)}")

    print("Cleanup process completed.")

if __name__ == "__main__":
    cleanup()

    # Create an instance of the APScheduler scheduler
    scheduler = BlockingScheduler()

    # Schedule the task to run every CHECKING_INTERVAL_HOURS
    scheduler.add_job(cleanup, IntervalTrigger(hours=CHECKING_INTERVAL_HOURS))

    print("Starting cleanup scheduler...")
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        pass
