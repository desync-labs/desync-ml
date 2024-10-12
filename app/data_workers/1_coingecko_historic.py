from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.interval import IntervalTrigger
from datetime import datetime, timedelta, UTC
import requests
import math
from sqlalchemy.orm import Session
from app.models import DataCGCoinsMarketChart1h, Logs, DataWorkers
from app.utils.model_training_queue import add_hourly_data_dependent_models
import os
from dotenv import load_dotenv
from app.database import SessionLocal
import traceback

load_dotenv()

WORKER_NAME = "1_coingecko_historic"
WORKER_INTERVAL = "1 hour"
WORKER_METADATA = {
    "name": WORKER_NAME,
    "interval": WORKER_INTERVAL,
    "source": "Coingecko",
    "url": "https://pro-api.coingecko.com/api/v3/coins/.../market_chart?vs_currency=usd",
    "description": "Retrieves hourly market data for an asset (price, market cap, 24-h volume). Manually processing last-day data so it fits 1-hour time series, since it is 5-min for the last day. More: https://docs.coingecko.com/reference/coins-id-market-chart"
    }

COINGECKO_IDS = {
    "XDC-USD": "xdce-crowd-sale",
    "BTC-USD": "bitcoin",
    "ETH-USD": "ethereum",
    "SOL-USD": "solana",
    "CGO-USD": "comtech-gold",
}

def get_last_record_time(session: Session, asset_pair):
    last_record = session.query(DataCGCoinsMarketChart1h).filter(DataCGCoinsMarketChart1h.pair == asset_pair).order_by(DataCGCoinsMarketChart1h.time.desc()).first()
    if last_record and last_record.time:
        return last_record.time.replace(tzinfo=UTC)
    return None

def fetch_data_from_api(days, asset_pair):
    url = f"https://pro-api.coingecko.com/api/v3/coins/{COINGECKO_IDS[asset_pair]}/market_chart?vs_currency=usd&days={days}"
    headers = {
        "accept": "application/json",
        "x-cg-pro-api-key": os.getenv('COINGECKO_API')
    }
    response = requests.get(url, headers=headers)
    return response.json()

def process_and_store_data(session: Session, asset_pair, data, last_time):
    earliest_per_hour = {}

    # We should record only those price points that came later than the next hour of the last record
    last_time_hour_later = None
    if last_time:
        timestamp = last_time.replace(minute=0, second=0, microsecond=0)
        last_time_hour_later = timestamp + timedelta(hours=1)
        last_time_hour_later = int(last_time_hour_later.timestamp() * 1000)

    # Populate the dictionary with the earliest timestamp per hour (because it gives 5-min data for the last hour or day)
    for point in data['prices']:
        timestamp = datetime.fromtimestamp(point[0] / 1000, UTC)
        hour = timestamp.replace(minute=0, second=0, microsecond=0)
        hour = int(hour.timestamp() * 1000)
        
        # to avoid duplicates, we are not recording those records that are before last_time
        if (not last_time) or (point[0] >= last_time_hour_later):
            if hour not in earliest_per_hour or point[0] < earliest_per_hour[hour]:
                earliest_per_hour[hour] = point[0]

    added_records = 0

    # Process and store the data
    for point in data['prices']:
        timestamp = datetime.fromtimestamp(point[0] / 1000, UTC)
        hour = timestamp.replace(minute=0, second=0, microsecond=0)
        hour = int(hour.timestamp() * 1000)

        if hour in earliest_per_hour and point[0] == earliest_per_hour[hour]:
            price = point[1]
            mcap = next((item[1] for item in data['market_caps'] if item[0] == point[0]), None)
            volume = next((item[1] for item in data['total_volumes'] if item[0] == point[0]), None)
            
            if not session.query(DataCGCoinsMarketChart1h).filter_by(time=timestamp, pair=asset_pair).first():
                new_record = DataCGCoinsMarketChart1h(
                    pair=asset_pair,
                    time=timestamp,
                    price=price,
                    mcap=mcap,
                    volume=volume,
                    updated_at=datetime.now(UTC)
                )
                session.add(new_record)
                session.commit()
                added_records = added_records + 1
    
    return added_records

def retrieve_data(asset_pair):
    added_records = 0
    session = SessionLocal()

    try:
        last_time = get_last_record_time(session, asset_pair)
        if last_time:
            days_since_last_record = math.ceil((datetime.now(UTC) - last_time).total_seconds() / 86400)
        else:
            days_since_last_record = 90

        data = fetch_data_from_api(days_since_last_record, asset_pair)
        added_records = process_and_store_data(session, asset_pair, data, last_time)
        
        print(f"Fetched and stored {added_records} data points for {asset_pair} for the past {days_since_last_record} days.")
        log_entry = Logs(
            type="INFO",
            emitter=WORKER_NAME,
            message=f"Fetched and stored {added_records} data points for {asset_pair} for the past {days_since_last_record} days."
        )
        session.add(log_entry)
        session.commit()
    except Exception as e:
        print(f"An error occurred ({asset_pair}): {e}")
        traceback.print_exc()
        log_entry = Logs(
            type="ERROR",
            emitter=WORKER_NAME,
            message=f"An error occurred ({asset_pair}): {str(e)}"
        )
        session.add(log_entry)
        session.commit()
    finally:
        session.close()
    print(f"{WORKER_NAME}: Scheduled task running at {datetime.now()}")

    return added_records


# Function to be scheduled
def scheduled_task():
    session = SessionLocal()
    try:
        # retrieving the data
        total_datapoints_retrieved = 0

        for pair in COINGECKO_IDS.keys():
            result = retrieve_data(pair)
            total_datapoints_retrieved = total_datapoints_retrieved + result

        # Update the last_ran_at time for the worker
        worker_record = session.query(DataWorkers).filter_by(name=WORKER_NAME).first()
        if worker_record:
            worker_record.last_ran_at = datetime.now(UTC)
            worker_record.active = True
            log_entry = Logs(
                type="INFO",
                emitter=WORKER_NAME,
                message="Updated last_ran_at"
            )
            session.add(log_entry)
            session.commit()

            print(f"{WORKER_NAME}: Updated last_ran_at for worker")

            # add models to a training queue
            if total_datapoints_retrieved > 0:
                add_hourly_data_dependent_models(session, WORKER_NAME)
                print(f"{WORKER_NAME}: Added dependent models to model training queue.")
            
    except Exception as e:
        session.rollback()
        print(f"{WORKER_NAME}: An error occurred while running scheduled task: {e}")
        log_entry = Logs(
            type="ERROR",
            emitter=WORKER_NAME,
            message=f"An error occurred while running scheduled task: {str(e)}"
        )
        session.add(log_entry)
        session.commit()
    finally:
        session.close()
    print(f"Scheduled task running at {datetime.now()}")


def check_and_create_worker():
    session = SessionLocal()
    try:
        record = session.query(DataWorkers).filter_by(name=WORKER_NAME).first()
        
        if record is None:
            new_record = DataWorkers(
                name=WORKER_NAME,
                active=True,
                last_ran_at=None,
                interval=WORKER_INTERVAL,
                metadata_json=WORKER_METADATA
            )
            session.add(new_record)
            log_entry = Logs(
                type="INFO",
                emitter=WORKER_NAME,
                message=f"Worker created in the db."
            )
            session.add(log_entry)
            session.commit()
            print(f"Worker {WORKER_NAME} created in the db.")
    
    except Exception as e:
        session.rollback()
        log_entry = Logs(
            type="ERROR",
            emitter=WORKER_NAME,
            message=f"An error occurred: {str(e)}"
        )
        session.add(log_entry)
        session.commit()
        print(f"{WORKER_NAME}: An error occurred: {e}")
    
    finally:
        session.close()

# Create an instance of the APScheduler scheduler
scheduler = BlockingScheduler()

# Schedule the task to run every hour
scheduler.add_job(scheduled_task, IntervalTrigger(minutes=10))
# scheduler.add_job(scheduled_task, IntervalTrigger(seconds=10))


if __name__ == "__main__":
    check_and_create_worker()
    
    print("Starting data retrieving scheduler...")
    scheduled_task() # for immediate start
    try:
        scheduler.start()
        pass
    except (KeyboardInterrupt, SystemExit):
        pass
