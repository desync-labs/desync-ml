from datetime import datetime, UTC
from datetime import timedelta
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from app.database import get_db
from gql import gql, Client
from gql.transport.requests import RequestsHTTPTransport
import os

MIN_DEPOSIT = 1
MIN_N_OF_DAYS = 7
SUBGRAPH_URL = os.getenv("SPLYCE_VAULT_SUBGRAPH_URL")

router = APIRouter()

@router.get("/get-vault-ai-suggestion")
async def get_vault_ai_suggestion(
    investment_amount: int,
    liquidity_preference: int,
    number_of_days: int,
    risk_tolerance: str,
    db: Session = Depends(get_db)
):
    # Check that the investment amount is not less than the MIN_DEPOSIT
    if investment_amount < MIN_DEPOSIT:
        raise HTTPException(status_code=400, detail=f"Investment amount must be at least {MIN_DEPOSIT}.")

    # Validate liquidity_preference
    if liquidity_preference < 0 or liquidity_preference > investment_amount:
        raise HTTPException(status_code=400, detail="Liquidity preference must be non-negative and not exceed the investment amount.")

    # Validate number_of_days
    if number_of_days < MIN_N_OF_DAYS:
        raise HTTPException(status_code=400, detail=f"Number of days must be at least {MIN_N_OF_DAYS}.")

    # Validate risk_tolerance
    valid_risk_levels = ["low", "medium", "high"]
    if risk_tolerance not in valid_risk_levels:
        raise HTTPException(status_code=400, detail="Invalid risk_tolerance. Must be 'low', 'medium', or 'high'.")

    # Calculate the investment end date based on the provided number of days
    invest_until = datetime.now(UTC) + timedelta(days=number_of_days)

    # Get list of vaults from subgraph
    transport = RequestsHTTPTransport(url=SUBGRAPH_URL)
    client = Client(transport=transport, fetch_schema_from_transport=True)

    query = gql("""
    {
      vaults (where: {shutdown: false}) {
        id,
        shutdown, 
        strategies {
            apr
            id
            lockPeriodEnds
        }
      }
    }
    """)

    result = client.execute(query)

    return {"success": True, "result": result}
