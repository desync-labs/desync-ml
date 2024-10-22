from app.models import ModelTrainingQueue, ModelTrainingStatus
from datetime import datetime, UTC
from sqlalchemy import delete, asc, update
from app.database import SessionLocal
import os

PATIENCE_INTERVAL_MINUTES = int(os.getenv('PATIENCE_INTERVAL_MINUTES', 10))

HOURLY_DATA_DEPENDENT_MODELS = [
    "06_xdc_1m_from_xdc_8h_multi",
    "07_xdc_2m_from_xdc_8h_multi",
    "08_xdc_3m_from_xdc_8h_multi",
    "10_cgo_1m_from_cgo_8h_multi",
    "11_cgo_2m_from_cgo_8h_multi",
]

DAILY_DATA_DEPENDENT_MODELS = [
    "09_xdc_6m_from_xdc_7d_multi",
    "12_cgo_3m_from_cgo_7d_multi",
    "13_cgo_6m_from_cgo_7d_multi",
]

XDC_DEPENDENT_MODELS = [
    "06_xdc_1m_from_xdc_8h_multi",
    "07_xdc_2m_from_xdc_8h_multi",
    "08_xdc_3m_from_xdc_8h_multi",
    "09_xdc_6m_from_xdc_7d_multi",
]

CGO_DEPENDENT_MODELS = [
    "10_cgo_1m_from_cgo_8h_multi",
    "11_cgo_2m_from_cgo_8h_multi",
    "12_cgo_3m_from_cgo_7d_multi",
    "13_cgo_6m_from_cgo_7d_multi",
]

def add_hourly_data_dependent_models(db, data_worker):
    add_dependent_models(db, data_worker, HOURLY_DATA_DEPENDENT_MODELS)

def add_daily_data_dependent_models(db, data_worker):
    add_dependent_models(db, data_worker, DAILY_DATA_DEPENDENT_MODELS)

# Adding models to the training queue unless there are already there and are PENDING
def add_dependent_models(db, data_worker, dependent_models):
    # Get the list of models from the database that are currently pending (querying just the model names)
    pending_models = db.query(ModelTrainingQueue.model_name).filter_by(status=ModelTrainingStatus.PENDING).all()
    pending_model_names = [model.model_name for model in pending_models]  # Extract model names from the result
    
    # Iterate over the dependent models
    for model_name in dependent_models:
        if model_name not in pending_model_names:
            curr_datetime = datetime.now(UTC)
            # If the model is not in the list of pending models, add it to the database
            new_model_entry = ModelTrainingQueue(
                model_name=model_name,
                data_worker=data_worker,
                status=ModelTrainingStatus.PENDING,
                updated_at=curr_datetime,
                added_at=curr_datetime
            )
            db.add(new_model_entry)

    # Commit the transaction to save the changes
    db.commit()

def reset_training_status_to_pending(asset: str):
    # Determine the dependent models based on the asset
    dependent_models = XDC_DEPENDENT_MODELS if asset == "XDC" else CGO_DEPENDENT_MODELS
    
    session = SessionLocal()

    try:
        # Iterate through dependent_models and update the status from TRAINING to PENDING if it matches
        for model_name in dependent_models:
            session.execute(
                update(ModelTrainingQueue)
                .where(ModelTrainingQueue.model_name == model_name)
                .where(ModelTrainingQueue.status == ModelTrainingStatus.TRAINING)
                .values(
                    status=ModelTrainingStatus.PENDING,
                    updated_at=datetime.now(UTC)
                )
            )

            # Query to find all models with PENDING status for this model_name
            pending_models = session.query(ModelTrainingQueue).filter_by(
                model_name=model_name,
                status=ModelTrainingStatus.PENDING
            ).order_by(ModelTrainingQueue.added_at).all()

            # If more than one PENDING model is found, delete the later ones
            if len(pending_models) > 1:
                # Keep the first one and delete the rest
                for model in pending_models[1:]:
                    session.delete(model)
        
        session.commit()
    finally:
        session.close()

# If the model is next in the list, it should start training.
# If the model is not the first in the list, but the first model is already training for too long, it also should start training.
# Otherwise it should not stat training.
def should_start_training(model_name: str) -> bool:
    session = SessionLocal()

    # Get all non-DONE records, ordered by id
    try:
        records = session.query(ModelTrainingQueue).filter(
            ModelTrainingQueue.status != ModelTrainingStatus.DONE
        ).order_by(ModelTrainingQueue.id).all()
    finally:
        session.close()

    # If there are no records, or the model is not in the list, return False
    if not records or model_name not in [record.model_name for record in records]:
        print("Current model is not in pending queue.")
        return False

    first_record = records[0]

    # If the model is first in the list and is pending, it should start training
    if first_record.model_name == model_name and first_record.status == ModelTrainingStatus.PENDING:
        print("Current model is first in the pending queue, start training...")
        return True

    # If the first model is pending, the current model should not start training
    if first_record.status == ModelTrainingStatus.PENDING:
        print("Another model is about to start training.")
        return False

    # Calculate time difference between the first model's `updated_at` and now
    time_diff_minutes = (datetime.now(UTC) - first_record.updated_at.replace(tzinfo=UTC)).total_seconds() / 60

    # Find the position of the model in the list
    position_in_list = next((i for i, record in enumerate(records) if record.model_name == model_name), None)

    # If the first model has been training for too long, allow the current model to start
    result = time_diff_minutes > position_in_list * PATIENCE_INTERVAL_MINUTES
    if result:
        print("Other models are training for too long, starting training...")
    else:
        print("Other models are currently training.")

    return result

def set_model_status_training(model_name):
    session = SessionLocal()

    try:
        session.execute(
            update(ModelTrainingQueue)
            .where(ModelTrainingQueue.model_name == model_name)
            .where(ModelTrainingQueue.status == ModelTrainingStatus.PENDING)
            .values(
                status=ModelTrainingStatus.TRAINING,
                updated_at=datetime.now(UTC)
            )
        )
        session.commit()
    finally:
        session.close()

def set_model_status_done(model_name):
    session = SessionLocal()

    try:
        session.execute(
            update(ModelTrainingQueue)
            .where(ModelTrainingQueue.model_name == model_name)
            .where(ModelTrainingQueue.status == ModelTrainingStatus.TRAINING)
            .values(
                status=ModelTrainingStatus.DONE,
                updated_at=datetime.now(UTC)
            )
        )
        session.commit()
    finally:
        session.close()