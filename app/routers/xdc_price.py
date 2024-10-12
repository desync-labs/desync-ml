from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.database import get_db
from app.utils.cache_price import get_price

PAIR = "XDC-USD"

router = APIRouter()

@router.get("/get-xdc-price-1m")
async def get_xdc_price_1m(db: Session = Depends(get_db)):
    model_name = "06_xdc_1m_from_xdc_8h_multi"
    lags = 8

    price = get_price(db, model_name, PAIR, lags)

    return {"price": price}

@router.get("/get-xdc-price-2m")
async def get_xdc_price_2m(db: Session = Depends(get_db)):
    model_name = "07_xdc_2m_from_xdc_8h_multi"
    lags = 8

    price = get_price(db, model_name, PAIR, lags)
    
    return {"price": price}

@router.get("/get-xdc-price-3m")
async def get_xdc_price_3m(db: Session = Depends(get_db)):
    model_name = "08_xdc_3m_from_xdc_8h_multi"
    lags = 8

    price = get_price(db, model_name, PAIR, lags)
    
    return {"price": price}

@router.get("/get-xdc-price-6m")
async def get_xdc_price_6m(db: Session = Depends(get_db)):
    model_name = "09_xdc_6m_from_xdc_7d_multi"
    lags = 7

    price = get_price(db, model_name, PAIR, lags, "daily")
    
    return {"price": price}
