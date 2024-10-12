import sys
import os
from datetime import datetime, UTC
import requests
import json

from apscheduler.triggers.interval import IntervalTrigger
from apscheduler.schedulers.blocking import BlockingScheduler

sys.path.append(os.path.abspath(os.path.join('..', '..', '..')))
from app.database import SessionLocal
from app.utils.cache_price import get_all_cached_price_records
from app.utils.data import get_latest_hourly_records_for_pairs, get_latest_daily_records_for_pairs
from app.utils.misc import is_valid_number
from app.utils.load_file import get_latest_run

# Constants
ENVIRONMENT=os.getenv('ENVIRONMENT')
SLACK_WEBHOOK_URL=os.getenv('SLACK_WEBHOOK_URL')
CHECKING_INTERVAL_MINUTES = 10 # Running monitoring check-up every N minutes
CACHE_PRICE_INTERVAL_MINUTES = 10 # If the cache price has not been updated for this many minutes, raise slack alert
HOURLY_DATA_INTERVAL_HOURS = 2 # If latest hourly data is older than this many hours, raise slack alert
DAILY_DATA_INTERVAL_HOURS = 26 # If latest daily data is older than this many hours, raise slack alert

MODELS = [
    {"model": "06_xdc_1m_from_xdc_8h_multi", "experiment": "1 month XDC prediction", "data_type": "hourly"},
    {"model": "07_xdc_2m_from_xdc_8h_multi", "experiment": "2 months XDC prediction", "data_type": "hourly"},
    {"model": "08_xdc_3m_from_xdc_8h_multi", "experiment": "3 months XDC prediction", "data_type": "hourly"},
    {"model": "09_xdc_6m_from_xdc_7d_multi", "experiment": "6 months XDC prediction", "data_type": "daily"},
    {"model": "10_cgo_1m_from_cgo_8h_multi", "experiment": "1 month CGO prediction", "data_type": "hourly"},
    {"model": "11_cgo_2m_from_cgo_8h_multi", "experiment": "2 months CGO prediction", "data_type": "hourly"},
    {"model": "12_cgo_3m_from_cgo_7d_multi", "experiment": "3 months CGO prediction", "data_type": "daily"},
    {"model": "13_cgo_6m_from_cgo_7d_multi", "experiment": "6 months CGO prediction", "data_type": "daily"},
]

DATA_ASSET_PAIRS = [
    "XDC-USD",
    "BTC-USD",
    "ETH-USD",
    "SOL-USD",
    "CGO-USD",
]

def checking_cache() -> None:
    service_name = "cache"
    session = SessionLocal()
    
    try:
        # get cached prices from DB
        price_records = get_all_cached_price_records(session)

        # Iterate through the array of models
        for model in MODELS:
            model_name = model['model']
            
            if not price_records[model_name]:
                slack_alert(service_name, f"No record in cache_price table for model [{model_name}]")
                continue
            
            price = price_records[model_name]["price"]
            updated_at = price_records[model_name]["updated_at"].replace(tzinfo=UTC)
            
            # Check if the price is not a number (NaN or None)
            if not is_valid_number(price):
                slack_alert(service_name, f"Invalid price for model [{model_name}].")
                continue

            time_now = datetime.now(UTC)
            time_diff = time_now - updated_at
            time_diff_minutes = time_diff.total_seconds() / 60

            # If the difference between now and the updated_at is larger than CACHE_PRICE_INTERVAL_MINUTES, send a Slack alert
            if time_diff_minutes > CACHE_PRICE_INTERVAL_MINUTES:
                slack_alert(service_name, f"Price for model [{model_name}] has not been updated in the last {CACHE_PRICE_INTERVAL_MINUTES} minutes.")
    finally:
        session.close()

    print(f"[{service_name}]\tDone checking.")

def checking_data():
    service_name = "data_workers"
    session = SessionLocal()
    
    try:
        # Checking records for hourly data
        latest_records = get_latest_hourly_records_for_pairs(session, DATA_ASSET_PAIRS)
        checking_data_impl(service_name, latest_records, "DataCGCoinsMarketChart1h", HOURLY_DATA_INTERVAL_HOURS)
        
        # Checking records for daily data
        latest_records = get_latest_daily_records_for_pairs(session, DATA_ASSET_PAIRS)
        checking_data_impl(service_name, latest_records, "DataCGCoinsMarketChart1d", DAILY_DATA_INTERVAL_HOURS)
    finally:
        session.close()
    
    print(f"[{service_name}]\tDone checking.")

def checking_data_impl(service_name, latest_records, data_table, time_interval_hours) -> None:
    for pair in DATA_ASSET_PAIRS:
        if not latest_records[pair]:
            slack_alert(service_name, f"No record in [{data_table}] table for pair [{pair}]")
            continue
        
        price = latest_records[pair]["price"]
        mcap = latest_records[pair]["mcap"]
        volume = latest_records[pair]["volume"]
        time = latest_records[pair]["time"].replace(tzinfo=UTC)

        # Check if the price is a valid number
        if not is_valid_number(price):
            slack_alert(service_name, f"Invalid price for pair [{pair}] in [{data_table}].")
            continue

        # Check if the mcap is a valid number
        if not is_valid_number(mcap):
            slack_alert(service_name, f"Invalid mcap for pair [{pair}] in [{data_table}].")
            continue

        # Check if the volume is a valid number
        if not is_valid_number(volume):
            slack_alert(service_name, f"Invalid volume for pair [{pair}] in [{data_table}].")
            continue

        time_now = datetime.now(UTC)
        time_diff = time_now - time
        time_diff_hours = time_diff.total_seconds() / 3600

        # If the difference between now and the updated_at is larger than CACHE_PRICE_INTERVAL_MINUTES, send a Slack alert
        if time_diff_hours > time_interval_hours:
            slack_alert(service_name, f"Market data for pair [{pair}] has not been updated in the last {time_interval_hours} hours in [{data_table}].")

def checking_model_training():
    service_name = "model_training"

    for model in MODELS:
        model_name = model["model"]
        run_info = get_latest_run(model["experiment"], model_name)

        if not run_info:
            slack_alert(service_name, f"Model [{model_name}] experiment or run not found.")

        mse = run_info["mse"]
        time = run_info["finished_time"]

        # Check if the MSE is a valid number
        if not is_valid_number(mse):
            slack_alert(service_name, f"Invalid MSE for [{model_name}].")
            continue

        time_now = datetime.now(UTC)
        time_as_datetime = datetime.fromtimestamp(time / 1000, tz=UTC)
        time_diff = time_now - time_as_datetime
        time_diff_hours = time_diff.total_seconds() / 3600

        # If the difference between now and the updated_at is larger than CACHE_PRICE_INTERVAL_MINUTES, send a Slack alert
        time_interval_hours = HOURLY_DATA_INTERVAL_HOURS if model["data_type"] == "hourly" else DAILY_DATA_INTERVAL_HOURS
        
        if time_diff_hours > time_interval_hours:
            slack_alert(service_name, f"Model [{model_name}] has not been updated in the last {time_interval_hours} hours.")

    print(f"[{service_name}]\tDone checking.")

def slack_alert(service_name, message: str) -> None:
    print(f"[{service_name}]\t{message}")
    
    if ENVIRONMENT != "DEV":
        # Create the payload with the message
        payload = {
            "text": f"[{ENVIRONMENT}] [{service_name}] {message}"
        }
        
        # Send the POST request to the Slack webhook URL
        response = requests.post(
            SLACK_WEBHOOK_URL, 
            data=json.dumps(payload),
            headers={'Content-Type': 'application/json'}
        )
        
        # Check if the request was successful
        if response.status_code != 200:
            print(f"Request to Slack returned an error {response.status_code}, the response is: {response.text}")

def scheduled_task() -> None:
    checking_cache()
    checking_data()
    checking_model_training()

if __name__ == "__main__":
    scheduled_task()

    # Create an instance of the APPScheduler scheduler
    scheduler = BlockingScheduler()

    # Schedule the task to run every minute
    scheduler.add_job(scheduled_task, IntervalTrigger(minutes=CHECKING_INTERVAL_MINUTES))

    print("Starting monitoring scheduler...")
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        pass