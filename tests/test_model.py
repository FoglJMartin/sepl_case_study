import pandas as pd

from ml.model import load_model, predict


def test_model_prediction():
    model = load_model()

    passenger_data = pd.DataFrame(
        [
            {
                "Age": 25,
                "SibSp": 0,
                "Parch": 0,
                "Fare": 7.25,
                "Pclass": 3,
                "Sex": "male",
                "Embarked": "S",
            }
        ]
    )

    result = predict(model, passenger_data)

    assert len(result) == 1
    assert result[0] in (0, 1)
