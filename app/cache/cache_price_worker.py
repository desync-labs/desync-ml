import sys
import os
from datetime import datetime, UTC

from apscheduler.triggers.interval import IntervalTrigger
from apscheduler.schedulers.blocking import BlockingScheduler

sys.path.append(os.path.abspath(os.path.join('..', '..', '..')))
from app.database import SessionLocal
from app.utils.cache_price import get_price

# Constants
CHECKING_INTERVAL_MINUTES = 1

MODELS = [
    {"model": "06_xdc_1m_from_xdc_8h_multi", "pair": "XDC-USD", "lags": 8, "data_type": "hourly"},
    {"model": "07_xdc_2m_from_xdc_8h_multi", "pair": "XDC-USD", "lags": 8, "data_type": "hourly"},
    {"model": "08_xdc_3m_from_xdc_8h_multi", "pair": "XDC-USD", "lags": 8, "data_type": "hourly"},
    {"model": "09_xdc_6m_from_xdc_7d_multi", "pair": "XDC-USD", "lags": 7, "data_type": "daily"},
    {"model": "10_cgo_1m_from_cgo_8h_multi", "pair": "CGO-USD", "lags": 8, "data_type": "hourly"},
    {"model": "11_cgo_2m_from_cgo_8h_multi", "pair": "CGO-USD", "lags": 8, "data_type": "hourly"},
    {"model": "12_cgo_3m_from_cgo_7d_multi", "pair": "CGO-USD", "lags": 7, "data_type": "daily"},
    {"model": "13_cgo_6m_from_cgo_7d_multi", "pair": "CGO-USD", "lags": 7, "data_type": "daily"},
]

def scheduled_task():
    session = SessionLocal() # Create a new session
    
    try:
        # Iterate through the array of models
        for model in MODELS:
            model_name = model['model']
            pair = model['pair']
            lags = model['lags']
            data_type = model['data_type']

            timestamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
            print(f"\n\n{timestamp}\t[{model_name}]\t Checking cache")

            get_price(session, model_name, pair, lags, data_type)
    finally:
        session.close() # Close the session

if __name__ == "__main__":
    scheduled_task()

    # Create an instance of the APPScheduler scheduler
    scheduler = BlockingScheduler()

    # Schedule the task to run every minute
    scheduler.add_job(scheduled_task, IntervalTrigger(minutes=CHECKING_INTERVAL_MINUTES))

    print("Starting price caching scheduler...")
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        pass