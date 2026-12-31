"""
Fast API Server file

It contains two endpoints:
POST /predict
GET /result/{task_id}
"""

import json
import logging
import logging.config
import os
import uuid
from pathlib import Path
from typing import Literal

import redis
from fastapi import FastAPI
from pydantic import BaseModel, Field


# ============================================================================
# 1) Pydantic Models (Datenmodelle)
# ============================================================================
class PassengerBase(BaseModel):
    """Base Model for Passenger data"""

    Age: int = Field(
        ...,
        ge=1,
        le=100,
        title="Passenger's Age",
        description="The age must be between 1 and 100.",
    )
    SibSp: int = Field(
        ...,
        ge=0,
        title="No. of Sibling/Spouse",
        description="Number of siblings and spouses of the passenger",
    )
    Parch: int = Field(
        ...,
        ge=0,
        title="No. of Parent/Children",
        description="Number of parents and children of the passenger",
    )
    Fare: float = Field(..., ge=1.0, title="Fare", description="Price of the ticket")
    Sex: Literal["female", "male"] = Field(
        ...,
        title="Passenger's sex",
        description="Passenger's sex has to be female or male.",
    )
    # NOTE - Not sure, if literal or just str
    Embarked: Literal["S", "Q", "C"] = Field(
        ...,
        title="Port of embarkation",
        description="Port of embarkation has to be S, Q or C.",
    )


# ============================================================================
# 2) Logging Setup
# ============================================================================

# Full path to the logging config file
BASE_DIR = Path(__file__).resolve().parent

# Loading the logging config file for the logger
logging.config.fileConfig(
    str(os.path.join(BASE_DIR, "logging.conf")), disable_existing_loggers=False
)

# Created logger object for logging
logger = logging.getLogger(__name__)


# ============================================================================
# 3) FastAPI App and REDIS
# ============================================================================

app = FastAPI(
    title="Titanic Survivor Prediction API",
    description="A simple API for predicting whether a passenger would survive the Titanic disaster",
    version="1.0.0",
)

redis_client = redis.Redis(
    host=os.getenv("REDIS_HOST", "localhost"),
    port=int(os.getenv("REDIS_PORT", "6379")),
    decode_responses=True,
)

logger.info("Connection to REDIS created.")

# ============================================================================
# 4) API Endpoints
# ============================================================================


@app.get("/")
def root():
    """Welcome Message"""
    logger.info("Welcome message accessed.")
    return {
        "message": "Welcome to the Titanic survivor predictor API!",
        "docs": "Go to /docs for the interactive documentation",
    }


@app.post("/predict", response_model=dict[str, str], status_code=201)
def predict_survivorship(passenger: PassengerBase):
    """
    Pushes a prediction job into the REDIS queue.

    - **Age**: Age of the passenger
    - **SibSp**: Number of siblings and spouse of passenger
    - **Parch**: Number of parents and children of passenger
    - **Fare**: Price of the ticket
    - **Sex**: Sex of passenger
    - **Embarked**: Port of embarkation
    """

    logger.info("POST /predict was called.")
    # task_id is created using the uuid function
    # uuid4 - Generates a random unique identifier
    task_id = str(uuid.uuid4())
    logger.info("task_id was created.")

    # TODO - Issue with the order results in data not found
    # TODO - add error handling - redis not available
    # Then the passenger data is set using the id 'task:...'
    redis_client.set(f"task:{task_id}", json.dumps(passenger.model_dump()))
    logger.info(
        "Passenger data was pushed pushed to REDIS queue using 'task:{task_id}'."
    )

    # task_id is pushed to REDIS queue called 'prediction_queue'
    redis_client.rpush("prediction_queue", task_id)
    logger.info("Task id was pushed to the prediction_queue.")

    logger.info("POST /predict was finished. taks_id is returned.")
    return {"task_id": task_id}


@app.get("/result/{task_id}", response_model=dict[str, int], status_code=201)
def get_prediction_result(task_id: str):
    """
    Gets the result of the prediction based on task_id from the REDIS queue.

    - **task_id**: Task id that was given when a prediction was requested
    """
    # TODO - Add error handling, task id not existing
    #       redis not available
    logger.info("GET /result/{task_id} was called.")

    prediction = redis_client.get(f"prediction:{task_id}")
    logger.info("Prediction result was retrieved from the REDIS queue.")

    logger.info("GET /result/{task_id} was finished.")
    # return prediction_json
    return json.loads(prediction)
