"""
Model
This file contains the following functions:
    - load_model
    - predict
"""
import joblib
import pandas as pd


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

def main():
    passenger_data = pd.DataFrame([{
    "Age": 25,
    "SibSp": 0,
    "Parch": 0,
    "Fare": None,
    "Pclass": 3,
    "Sex": "female",
    "Embarked": "S"
    }])
    model = load_model()
    prediction = predict(model, passenger_data)
    print("Predicted value was ", prediction)
    
main()