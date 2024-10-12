from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.database import get_db
from app.utils.cache_price import get_price

PAIR = "CGO-USD"

router = APIRouter()

@router.get("/get-cgo-price-1m")
async def get_cgo_price_1m(db: Session = Depends(get_db)):
    model_name = "10_cgo_1m_from_cgo_8h_multi"
    lags = 8

    price = get_price(db, model_name, PAIR, lags)
    
    return {"price": price}

@router.get("/get-cgo-price-2m")
async def get_cgo_price_2m(db: Session = Depends(get_db)):
    model_name = "11_cgo_2m_from_cgo_8h_multi"
    lags = 8

    price = get_price(db, model_name, PAIR, lags)
    
    return {"price": price}

@router.get("/get-cgo-price-3m")
async def get_cgo_price_3m(db: Session = Depends(get_db)):
    model_name = "12_cgo_3m_from_cgo_7d_multi"
    lags = 7

    price = get_price(db, model_name, PAIR, lags, "daily")
    
    return {"price": price}

@router.get("/get-cgo-price-6m")
async def get_cgo_price_6m(db: Session = Depends(get_db)):
    model_name = "13_cgo_6m_from_cgo_7d_multi"
    lags = 7

    price = get_price(db, model_name, PAIR, lags, "daily")
    
    return {"price": price}
