from app.models import DataCGCoinsMarketChart1h, DataCGCoinsMarketChart1d
from app.utils.load_file import load_model_mlflow, load_scaler_mlflow
import pandas as pd

# How many % up and down from the current price the predicted price can go
# Acts as a guardrails against model halucination
PRICE_GUARDRAIL_MARGIN = 0.3

def predict_price(db, pair, model_name, lags, data_type="hourly"):
    db_table = DataCGCoinsMarketChart1h if data_type == "hourly" else DataCGCoinsMarketChart1d

    # Load the data from db
    records = db.query(db_table)\
                .filter(db_table.pair == pair)\
                .order_by(db_table.time.desc())\
                .limit(lags)\
                .all()
    
    # Convert records to a DataFrame
    df = pd.DataFrame([{
        'Time': record.time,
        'Price': record.price,
        '24h_Volume': record.volume
    } for record in records])
    
    df = df.set_index('Time').sort_index()
    curr_price = df.iloc[-1]['Price']

    # create lagged features
    lagged_data = {}
    for i in range(1, len(df) + 1):
        lagged_data[f'Price_lag_{i}'] = df.iloc[-i]['Price']
        lagged_data[f'24h_Volume_lag_{i}'] = df.iloc[-i]['24h_Volume']
    lagged_df = pd.DataFrame([lagged_data])
    
    # Load the scaler
    scaler = load_scaler_mlflow(model_name)
    
    # Scale the data
    df_scaled = scaler.transform(lagged_df)
     
    # Load the model
    model = load_model_mlflow(model_name)

    if not model:
        return {"error": "Something went wrong, cannot load model."}
    
    # Make the prediction
    price = model.predict(df_scaled)
    price = float(price[0])

    min_price = curr_price * (1 - PRICE_GUARDRAIL_MARGIN)
    if price < min_price or price < 0:
        return max(min_price, 0)

    max_price = curr_price * (1 + PRICE_GUARDRAIL_MARGIN)
    if price > max_price:
        return max_price

    return price
