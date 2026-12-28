"""
Model
This file contains the following functions:
    - load_model
    - predict
"""
import joblib


def load_model():
    """
    Loads the model pkl file from the models folder

    Returns
    -------
    model: model.pkl file from the models folder
    """
    return joblib.load(r".\models\model.pkl")

def predict(model, passenger_data):
    """
    Predicts the outcome
    
    Parameters
    ----------
    model: machine learning model
    passenger_data: data about the passenger
    
    Returns
    -------
    prediction: predicted value
    """
    prediction = model.predict(passenger_data)
    return prediction
