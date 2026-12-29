from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
import logging

import ml.model as ml

# ============================================================================
# 1) Pydantic Models (Datenmodelle)
# ============================================================================
class PassengerBase(BaseModel):
    """Base Model for Passenger data"""
    #TODO - Change the fields
    age: int = Field(..., ge=1, le=100, title="Passenger's Age", description="The age must be between 1 and 100.")
    sibsp: int = Field(..., ge=0, title="No. of Sibling/Spouse", description="Number of siblings and spouses of the passenger") #NOTE - Not sure if there are other check
    parch: int = Field(..., ge=0, title="No. of Parent/Children", description="Number of parents and children of the passenger")
    fare: float = Field(..., ge=1.0, title="Fare", description="Price of the ticket")
    sex: Literal['female', 'male'] = Field(..., title="Passenger's sex", description="Passenger's sex has to be female or male.")
    #TODO - Not sure, if literal or just str
    embarked: Literal['S', 'Q', 'C'] = Field(..., title="Port of embarkation", description="Port of embarkation has to be S, Q or C.")
      
#TODO - Not sure if TaskIdBase and PredictionBase needed      
class TaskIdBase(BaseModel):
    """Base Model for REDIS task id"""
    task_id: float = Field(...)
    
class PredictionBase(BaseModel):
    """Base Model for Prediction value"""
    prediction: float = Field(...)
    
# ============================================================================
# 2) In-Memory Datenbank (Liste von Büchern)
# ============================================================================
#TODO - Should i load the model here?
model = ml.load_model()

# ============================================================================
# 3) FastAPI App erstellen
# ============================================================================

app = FastAPI(
    title="Titanic Survivor Prediction API",
    description="A simple API for predicting whether a passenger would survive the Titanic disaster",
    version="1.0.0"
)

# ============================================================================
# 4) API Endpoints
# ============================================================================

@app.get("/")
def root():
    """Welcome Message"""
    return {
        "message": "Welcome to the Titanic survivor predictor API!",
        "docs": "Go to /docs for the interactive documentation"
    }

@app.post("/predict", response_model=TaskIdBase, status_code=201)
def predict_survivorship(passenger: PassengerBase):
    """
    Erstellt ein neues Buch.
    
    - **id**: Eindeutige Buch-ID (muss angegeben werden)
    - **title**: Buchtitel
    - **overview**: Beschreibung des Buches
    - **year**: Erscheinungsjahr
    - **rating**: Bewertung (0-10)
    - **category**: Kategorie (z.B. sci-fi, fantasy, etc.)
    """
    #TODO 
    #POST /predict
    # Accepts input JSON
    # Validates it using Pydantic models
    # Pushes a job into a Redis queue
    # Returns a task_id
    
    return books_db


@app.get("/result/{task_id}", response_model=PredictionBase, status_code=201)
def get_prediction_result(task_id: int):
    #TODO - implement
    
    #GET /result/{task_id}
    #Retrieves the prediction result from Redis
    #Returns the final output

#What you must implement
#A proper FastAPI project structure - done?
#Type-hinted Pydantic request/response models - done?
#Clear error handling
#Logging using Python’s logging module