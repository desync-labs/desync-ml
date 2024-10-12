from app.models import CachePrice
from datetime import datetime, UTC, timedelta
from app.utils.predict_price import predict_price

CACHE_REFRESH_INTERVAL_MINUTES = 5

# get cached price for an asset. If no cached price or it is older than 5 min, run a model and cache new price
def get_price(db, model_name, pair, lags, data_type="hourly"):
    # getting cached price
    cache_record = db.query(CachePrice).filter(CachePrice.model_name == model_name).first()

    # checking if the price is not outdated (below 5 min)
    if cache_record:
        time_diff = datetime.now(UTC) - cache_record.updated_at.replace(tzinfo=UTC)
        if time_diff < timedelta(minutes=CACHE_REFRESH_INTERVAL_MINUTES) and cache_record.price:
            return cache_record.price
    
    # running a model
    price = predict_price(db, pair, model_name, lags, data_type)

    # saving new price
    if cache_record:
        cache_record.price = price
        cache_record.updated_at = datetime.now(UTC)
        db.commit()
    else:
        new_cache_record = CachePrice(
            model_name=model_name,
            price=price,
            updated_at=datetime.now(UTC)
        )
        db.add(new_cache_record)
        db.commit()
    
    timestamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
    print(f"{timestamp}\t[{model_name}]\t Cache updated: {price}")
    
    return price

# Get all cached price records from the database
def get_all_cached_price_records(db):
    cache_prices = db.query(CachePrice).all()

    cached_prices_dict = {}
    for price in cache_prices:
        cached_prices_dict[price.model_name] = {
            "price": price.price,
            "updated_at": price.updated_at
        }

    return cached_prices_dict