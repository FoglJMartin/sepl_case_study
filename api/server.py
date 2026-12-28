from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from typing import List, Optional

import ml.model as ml

# ============================================================================
# 1) Pydantic Models (Datenmodelle)
# ============================================================================
class PassengerBase(BaseModel):
    """Base Model for Passenger data"""
    #TODO - Change the fields
    title: str = Field(..., min_length=1, max_length=200)
    overview: str = Field(..., min_length=1, max_length=2000)
    year: int = Field(..., ge=0, le=2100)
    rating: float = Field(..., ge=0, le=10)
    category: str = Field(..., min_length=1, max_length=50)
      
class PredictionBase(BaseModel):
    """Base Model for Prediction result"""
    #TODO - Not sure if needed
    rating: float = Field(..., ge=0, le=10)
    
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
    """Willkommens-Nachricht"""
    return {
        "message": "Willkommen zur Books API!",
        "docs": "Gehen Sie zu /docs für die interaktive Dokumentation"
    }

@app.post("/books", response_model=List[Book], status_code=201)
def create_book(book: BookCreate):
    """
    Erstellt ein neues Buch.
    
    - **id**: Eindeutige Buch-ID (muss angegeben werden)
    - **title**: Buchtitel
    - **overview**: Beschreibung des Buches
    - **year**: Erscheinungsjahr
    - **rating**: Bewertung (0-10)
    - **category**: Kategorie (z.B. sci-fi, fantasy, etc.)
    """
    # Prüfen, ob ID bereits existiert
    if any(b.id == book.id for b in books_db):
        raise HTTPException(
            status_code=400,
            detail=f"Buch mit ID {book.id} existiert bereits"
        )
    
    # Neues Buch zur Datenbank hinzufügen
    new_book = Book(**book.model_dump())
    books_db.append(new_book)
    
    return books_db